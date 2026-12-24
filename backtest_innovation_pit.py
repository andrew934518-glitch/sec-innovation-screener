"""
SEC Innovation Screener — S&P 500 PIT + SEC EDGAR (filed 기준) 10년 간이 백테스트
- 카드 등록 불필요 / 무료 공개 데이터(hanshof & fja05680 S&P 500 PIT + SEC EDGAR XBRL + yfinance)
- 선행편향 0%(filed <= 기준일 & 60일 절단 검증), 편입편향 차단(PIT vs Static 비교)
- 잔여 한계(상폐주 주가 누락)는 대시보드 상단에 실제 PIT 커버리지(%)로 투명 표기
"""

import csv
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

TZ_KR = timezone(timedelta(hours=9))

# ---------------------------------------------------------------------------
# 기본 설정 (노션 스캐너 기준과 동일하게 고정)
# ---------------------------------------------------------------------------
START_DATE = "2017-01-01"       # 백테스트 평가 시작 (2016년은 200일선·52주 고점 워밍업)
PRICE_FETCH_START = "2015-10-01"
COST_BPS = 15.0                 # 개별주 편도 거래비용 + 슬리피지 15bps
STRESS_COST_BPS = 30.0          # 스트레스 테스트 30bps
MAX_SLOTS = 10                  # 최대 보유 종목 수 (초기 종목당 10%)
BUFFER_RANK = 20                # 전략 A 회전율 억제 버퍼
WINNER_CAP = 0.20               # 전략 B/C 승자 개별 비중 상한 (20%)
TRAILING_STOP = 0.22            # 전략 B/C 고점 대비 트레일링 스톱 (-22%)
LOOKAHEAD_CUTOFF = 60           # 선행편향 절단 테스트 (최근 60거래일)
SAFE_ASSET = "SHY"

# 게이트 임계치 (sec_innovation_screener 기준)
GATE_REV_YOY = 0.15             # 매출 YoY >= 15%
GATE_RULE40 = 35.0              # Rule of 40 >= 35
GATE_NEAR_HIGH = 0.80           # 52주 고점 대비 -20% 이내
GATE_ADV_USD = 20_000_000.0     # 20일 평균 일거래대금 >= $20M

CACHE_DIR = Path("cache_backtest")
SEC_CACHE_DIR = CACHE_DIR / "sec_pit_quarters"
OUT_HTML = Path("docs/innovation_backtest_pit.html")
OUT_CSV = Path("innovation_backtest_rebal_log.csv")

PIT_CSV_URLS = [
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/sp_500_historical_components.csv",
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/master/sp_500_historical_components.csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes.csv",
]

# SEC XBRL US-GAAP 폴백 태그 우선순위
XBRL_TAGS = {
    "rev": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
    ],
    "gp": [
        "GrossProfit",
    ],
    "cor": [
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "CostOfGoodsSold",
    ],
    "opinc": [
        "OperatingIncomeLoss",
    ],
    "ocf": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
}

DELISTED_SUFFIX_RE = re.compile(r"-\d{6}$")


def get_sec_headers() -> dict[str, str]:
    ua = os.getenv("SEC_USER_AGENT", "").strip()
    if not ua or "@" not in ua:
        print(
            "[설정 필요] .env 또는 GitHub Secrets에 SEC_USER_AGENT='QuantScanner your@email.com' 을 설정해 주세요.\n"
            "(SEC EDGAR 공식 Fair Access 규칙상 이메일이 포함된 User-Agent가 필수입니다.)"
        )
        sys.exit(1)
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def normalize_yf_ticker(raw: str) -> str | None:
    """
    '-YYYYMM' 접미사는 과거 상폐 후 티커가 재사용된 기업.
    티커 재사용 왜곡을 막기 위해 접미사를 벗기지 않고 미매칭(None) 처리한다.
    """
    t = str(raw).strip().upper()
    if not t or DELISTED_SUFFIX_RE.search(t):
        return None
    return t.replace(".", "-")


def date_str_to_int(s: str) -> int:
    return int(s.replace("-", "")[:8])


def parse_ymd(s: str) -> datetime:
    return datetime.strptime(s[:10], "%Y-%m-%d")


@lru_cache(maxsize=None)
def _int_to_ordinal(d: int) -> int:
    return datetime(d // 10000, (d // 100) % 100, d % 100).toordinal()


def _days_between_int(d1: int, d2: int) -> int:
    return _int_to_ordinal(d2) - _int_to_ordinal(d1)


# ---------------------------------------------------------------------------
# 1. S&P 500 PIT 편입·편출 이력 로드 (다중 소스 + GitHub API 자동 탐색)
# ---------------------------------------------------------------------------
def load_sp500_pit() -> tuple[list[tuple[pd.Timestamp, list[str]]], list[str]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "sp500_pit.csv"
    gh_headers = {"User-Agent": "sec-innovation-screener-backtest"}

    use_cache = (
        cache_file.exists()
        and cache_file.stat().st_size > 10_000
        and (time.time() - cache_file.stat().st_mtime) < 7 * 86400
    )
    if not use_cache:
        candidate_urls = list(PIT_CSV_URLS)

        # GitHub API로 최신 날짜가 붙은 CSV 파일명도 자동 탐색해 후보에 추가
        for repo in ("hanshof/sp500_constituents", "fja05680/sp500"):
            try:
                api_r = requests.get(
                    f"https://api.github.com/repos/{repo}/contents",
                    headers={**gh_headers, "Accept": "application/vnd.github.v3+json"},
                    timeout=15,
                )
                if api_r.ok:
                    found = []
                    for item in api_r.json():
                        fname = str(item.get("name", ""))
                        dl = item.get("download_url")
                        if dl and fname.lower().endswith(".csv") and "historical" in fname.lower():
                            found.append((fname, dl))
                    # 파일명 역순(최신 날짜 우선)으로 추가
                    for _, dl in sorted(found, reverse=True):
                        if dl not in candidate_urls:
                            candidate_urls.append(dl)
            except Exception as exc:
                print(f"[PIT WARN] GitHub API 탐색 실패({repo}): {exc}")

        downloaded = False
        for url in candidate_urls:
            try:
                r = requests.get(url, headers=gh_headers, timeout=30)
                if r.ok and len(r.text) > 10_000 and "," in r.text[:300]:
                    cache_file.write_text(r.text, encoding="utf-8")
                    downloaded = True
                    print(f"[PIT] S&P 500 이력 다운로드 완료: {url.split('/')[-1]} ({len(r.text):,} bytes)")
                    break
                else:
                    print(f"[PIT WARN] HTTP {r.status_code} ({len(r.text)} bytes): {url}")
            except Exception as exc:
                print(f"[PIT WARN] {url} 요청 예외: {exc}")

        if not downloaded and not cache_file.exists():
            raise RuntimeError("S&P 500 PIT CSV 다운로드에 실패했습니다.")

    # 2열 quoted 문자열 포맷과 다중열 포맷 모두 지원하는 범용 파서
    snapshots: list[tuple[pd.Timestamp, list[str]]] = []
    with cache_file.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            dt = pd.to_datetime(row[0].strip(), errors="coerce")
            if pd.isna(dt):
                continue
            if len(row) == 2:
                raw_list = [x.strip().upper() for x in row[1].replace('"', "").split(",") if x.strip()]
            else:
                raw_list = [x.strip().upper() for x in row[1:] if x.strip()]
            if raw_list:
                snapshots.append((pd.Timestamp(dt).normalize(), raw_list))

    if not snapshots:
        raise RuntimeError("S&P 500 PIT CSV에서 유효한 스냅샷을 파싱하지 못했습니다.")

    snapshots.sort(key=lambda x: x[0])

    # 백테스트 기간(2016-01-01 이후)에 한 번이라도 등장한 모든 유효 티커 수집
    cutoff_ts = pd.Timestamp("2016-01-01")
    all_yf_tickers: set[str] = set()
    for dt, members in snapshots:
        if dt >= cutoff_ts:
            for m in members:
                nt = normalize_yf_ticker(m)
                if nt:
                    all_yf_tickers.add(nt)

    prior = [s for s in snapshots if s[0] < cutoff_ts]
    if prior:
        for m in prior[-1][1]:
            nt = normalize_yf_ticker(m)
            if nt:
                all_yf_tickers.add(nt)

    print(
        f"[PIT] 스냅샷 {len(snapshots)}건 로드 "
        f"({snapshots[0][0].date()}~{snapshots[-1][0].date()}) | "
        f"2016년 이후 조회 대상 고유 티커 {len(all_yf_tickers)}개"
    )
    return snapshots, sorted(all_yf_tickers)


def get_pit_members_at(snapshots: list[tuple[pd.Timestamp, list[str]]], as_of: pd.Timestamp) -> list[str]:
    lo, hi = 0, len(snapshots) - 1
    ans = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if snapshots[mid][0] <= as_of:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return snapshots[ans][1]


# ---------------------------------------------------------------------------
# 2. yfinance 주가·거래대금 일괄 다운로드 + 로컬 캐시
# ---------------------------------------------------------------------------
def fetch_price_panels(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_cache = CACHE_DIR / "prices_close.pkl"
    vol_cache = CACHE_DIR / "prices_vol.pkl"

    if (
        close_cache.exists()
        and vol_cache.exists()
        and (time.time() - close_cache.stat().st_mtime) < 24 * 3600
    ):
        close_df = pd.read_pickle(close_cache)
        vol_df = pd.read_pickle(vol_cache)
        print(f"[PRICE] 로컬 캐시 로드 완료: {close_df.shape[1]}개 티커 × {len(close_df)}거래일")
        return close_df, vol_df

    benchmarks = ["SPY", "QQQ", SAFE_ASSET]
    full_list = sorted(set(tickers) | set(benchmarks))

    close_parts = []
    vol_parts = []
    batch_size = 90
    print(f"[PRICE] yfinance 배치 다운로드 시작 ({len(full_list)}개 티커)...")
    for start_i in range(0, len(full_list), batch_size):
        batch = full_list[start_i : start_i + batch_size]
        try:
            raw = yf.download(
                tickers=batch,
                start=PRICE_FETCH_START,
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                c_part = raw["Close"].copy()
                v_part = raw["Volume"].copy()
            else:
                sym = batch[0]
                c_part = raw[["Close"]].rename(columns={"Close": sym})
                v_part = raw[["Volume"]].rename(columns={"Volume": sym})
            close_parts.append(c_part)
            vol_parts.append(v_part)
        except Exception as exc:
            print(f"  [PRICE WARN] batch {start_i} 오류: {exc}")
        print(f"  진행: {min(start_i + batch_size, len(full_list))}/{len(full_list)}")

    close_df = pd.concat(close_parts, axis=1)
    vol_df = pd.concat(vol_parts, axis=1)
    close_df = close_df.loc[:, ~close_df.columns.duplicated()].sort_index()
    vol_df = vol_df.loc[:, ~vol_df.columns.duplicated()].sort_index()

    if close_df.index.tz is not None:
        close_df.index = close_df.index.tz_localize(None)
        vol_df.index = vol_df.index.tz_localize(None)
    close_df.index = close_df.index.normalize()
    vol_df.index = vol_df.index.normalize()

    # SPY 거래일 캘린더 기준 정렬 (상장 전 구간은 bfill 절대 금지)
    master_idx = close_df["SPY"].replace(0, np.nan).dropna().index
    close_df = close_df.reindex(master_idx).replace(0, np.nan)
    vol_df = vol_df.reindex(master_idx)

    # 벤치마크만 결측 보정, 개별주는 최대 2일 인과 ffill만 허용
    for b in benchmarks:
        close_df[b] = close_df[b].ffill().bfill()
    stock_cols = [c for c in close_df.columns if c not in benchmarks]
    close_df[stock_cols] = close_df[stock_cols].ffill(limit=2)

    valid_cols = [c for c in close_df.columns if close_df[c].notna().sum() >= 60]
    close_df = close_df[valid_cols].copy()
    vol_df = vol_df[valid_cols].copy()

    close_df.to_pickle(close_cache)
    vol_df.to_pickle(vol_cache)
    print(f"[PRICE] 다운로드 & 캐시 저장 완료: 유효 티커 {len(valid_cols)}개")
    return close_df, vol_df


# ---------------------------------------------------------------------------
# 3. SEC EDGAR XBRL 공시일(filed) 기반 원시 기간 데이터 수집 & 캐시
# ---------------------------------------------------------------------------
def load_sec_cik_map(headers: dict[str, str]) -> dict[str, str]:
    cik_cache = CACHE_DIR / "sec_company_tickers.json"
    if cik_cache.exists() and (time.time() - cik_cache.stat().st_mtime) < 7 * 86400:
        data = json.loads(cik_cache.read_text(encoding="utf-8"))
    else:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=20)
        r.raise_for_status()
        data = r.json()
        cik_cache.write_text(json.dumps(data), encoding="utf-8")

    mapping: dict[str, str] = {}
    for item in data.values():
        tk = str(item.get("ticker", "")).strip().upper()
        cik = str(item.get("cik_str", "")).zfill(10)
        if tk:
            mapping[tk] = cik
            mapping[tk.replace("-", ".")] = cik
            mapping[tk.replace(".", "-")] = cik
    return mapping


def extract_compact_facts(facts_json: dict) -> dict[str, list[list]]:
    """
    companyfacts JSON에서 핵심 6개 항목의 (start_int, end_int, filed_int, dur_days, val)
    레코드만 압축 추출 (2014년 이후 10-Q/10-K만 보관 → 파일 크기 98% 축소).
    """
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    out: dict[str, list[list]] = {}

    for metric, tag_list in XBRL_TAGS.items():
        records: list[list] = []
        seen_priority: dict[tuple[int, int, int], int] = {}

        for prio, tag in enumerate(tag_list):
            if tag not in us_gaap:
                continue
            units = us_gaap[tag].get("units", {}).get("USD", [])
            for item in units:
                form = str(item.get("form", ""))
                if not (form.startswith("10-Q") or form.startswith("10-K")):
                    continue
                s_str = item.get("start")
                e_str = item.get("end")
                f_str = item.get("filed")
                val = item.get("val")
                if not (s_str and e_str and f_str) or val is None:
                    continue
                if e_str < "2014-01-01":
                    continue
                try:
                    dt_s = parse_ymd(s_str)
                    dt_e = parse_ymd(e_str)
                    dur = (dt_e - dt_s).days
                except Exception:
                    continue
                if not (
                    (70 <= dur <= 115)
                    or (160 <= dur <= 205)
                    or (250 <= dur <= 295)
                    or (330 <= dur <= 400)
                ):
                    continue
                s_int = date_str_to_int(s_str)
                e_int = date_str_to_int(e_str)
                f_int = date_str_to_int(f_str)
                key = (s_int, e_int, f_int)
                if key not in seen_priority or prio < seen_priority[key]:
                    seen_priority[key] = prio
                    records.append([s_int, e_int, f_int, dur, float(val), prio])

        dedup: dict[tuple[int, int, int], list] = {}
        for rec in records:
            key = (rec[0], rec[1], rec[2])
            if key not in dedup or rec[5] < dedup[key][5]:
                dedup[key] = rec
        out[metric] = [[r[0], r[1], r[2], r[3], r[4]] for r in dedup.values()]

    return out


def fetch_sec_pit_database(tickers: list[str], headers: dict[str, str]) -> dict[str, dict[str, list[list]]]:
    SEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cik_map = load_sec_cik_map(headers)

    db: dict[str, dict[str, list[list]]] = {}
    to_fetch: list[tuple[str, str]] = []

    for tk in tickers:
        cfile = SEC_CACHE_DIR / f"{tk}.json"
        if cfile.exists():
            try:
                db[tk] = json.loads(cfile.read_text(encoding="utf-8"))
                continue
            except Exception:
                pass
        cik = cik_map.get(tk) or cik_map.get(tk.replace("-", "."))
        if cik:
            to_fetch.append((tk, cik))

    if to_fetch:
        print(f"[SEC] 미캐시 종목 {len(to_fetch)}개 XBRL 공시 다운로드 시작 (초당 ~8회 속도 준수)...")
        sess = requests.Session()
        sess.headers.update(headers)
        for idx_i, (tk, cik) in enumerate(to_fetch, start=1):
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            cfile = SEC_CACHE_DIR / f"{tk}.json"
            try:
                resp = sess.get(url, timeout=20)
                if resp.status_code == 200:
                    compact = extract_compact_facts(resp.json())
                    cfile.write_text(json.dumps(compact), encoding="utf-8")
                    db[tk] = compact
                elif resp.status_code == 404:
                    cfile.write_text(json.dumps({}), encoding="utf-8")
            except Exception as exc:
                if idx_i <= 5:
                    print(f"  [SEC WARN] {tk}({cik}) 실패: {exc}")
            time.sleep(0.125)
            if idx_i % 50 == 0 or idx_i == len(to_fetch):
                print(f"  SEC 수집 진행: {idx_i}/{len(to_fetch)} (총 캐시 {len(db)}개)")
    else:
        print(f"[SEC] 전체 {len(db)}개 종목 로컬 XBRL 캐시 로드 완료")

    return db


# ---------------------------------------------------------------------------
# 4. 엄격 Point-in-Time(filed <= as_of) 단독 분기 복원 및 펀더멘털 산출
# ---------------------------------------------------------------------------
def build_pit_quarters(records: list[list], as_of_int: int) -> dict[int, float]:
    """
    filed <= as_of_int 인 레코드만 사용해 {period_end_int: standalone_quarter_val} 복원.
    """
    if not records:
        return {}

    latest_by_span: dict[tuple[int, int], tuple[int, int, float]] = {}
    for s_int, e_int, f_int, dur, val in records:
        if f_int > as_of_int:
            continue
        key = (s_int, e_int)
        prev = latest_by_span.get(key)
        if prev is None or f_int > prev[0]:
            latest_by_span[key] = (f_int, dur, val)

    if not latest_by_span:
        return {}

    q_direct: dict[int, float] = {}
    by_start: dict[int, dict[int, tuple[int, float]]] = {}

    for (s_int, e_int), (_, dur, val) in latest_by_span.items():
        if 70 <= dur <= 115:
            q_direct[e_int] = val
            by_start.setdefault(s_int, {})[1] = (e_int, val)
        elif 160 <= dur <= 205:
            by_start.setdefault(s_int, {})[2] = (e_int, val)
        elif 250 <= dur <= 295:
            by_start.setdefault(s_int, {})[3] = (e_int, val)
        elif 330 <= dur <= 400:
            by_start.setdefault(s_int, {})[4] = (e_int, val)

    quarters = dict(q_direct)
    for s_int, buckets in by_start.items():
        if 2 in buckets and 1 in buckets:
            e2, v2 = buckets[2]
            if e2 not in quarters:
                quarters[e2] = v2 - buckets[1][1]
        if 3 in buckets and 2 in buckets:
            e3, v3 = buckets[3]
            if e3 not in quarters:
                quarters[e3] = v3 - buckets[2][1]
        if 4 in buckets and 3 in buckets:
            e4, v4 = buckets[4]
            if e4 not in quarters:
                quarters[e4] = v4 - buckets[3][1]

    return quarters


def find_yoy_match(quarters: dict[int, float], target_end: int) -> float | None:
    best_e = None
    best_diff = 999
    for e_int in quarters:
        if e_int >= target_end:
            continue
        days = _days_between_int(e_int, target_end)
        if 340 <= days <= 390:
            diff = abs(days - 365)
            if diff < best_diff:
                best_diff = diff
                best_e = e_int
    return quarters[best_e] if best_e is not None else None


def compute_pit_fundamentals(
    sec_entry: dict[str, list[list]],
    as_of_int: int,
) -> dict[str, float | bool] | None:
    if not sec_entry:
        return None

    rev_q = build_pit_quarters(sec_entry.get("rev", []), as_of_int)
    if len(rev_q) < 6:
        return None

    sorted_ends = sorted(rev_q.keys())
    q0 = sorted_ends[-1]
    q1 = sorted_ends[-2]

    if _days_between_int(q0, as_of_int) > 220:
        return None

    rev0 = rev_q[q0]
    rev1 = rev_q[q1]
    rev0_yoy_base = find_yoy_match(rev_q, q0)
    rev1_yoy_base = find_yoy_match(rev_q, q1)
    if not (rev0_yoy_base and rev1_yoy_base and rev0_yoy_base > 0 and rev1_yoy_base > 0):
        return None

    rev_yoy = rev0 / rev0_yoy_base - 1.0
    rev_yoy_prev = rev1 / rev1_yoy_base - 1.0
    rev_accel = rev_yoy - rev_yoy_prev

    last4 = sorted_ends[-4:]
    if _days_between_int(last4[0], last4[-1]) > 320:
        return None
    ttm_rev = sum(rev_q[e] for e in last4)
    if ttm_rev <= 0:
        return None

    gp_q = build_pit_quarters(sec_entry.get("gp", []), as_of_int)
    if q0 not in gp_q:
        cor_q = build_pit_quarters(sec_entry.get("cor", []), as_of_int)
        for e_int in list(rev_q.keys()):
            if e_int not in gp_q and e_int in cor_q:
                gp_q[e_int] = rev_q[e_int] - cor_q[e_int]

    gpm_chg = np.nan
    if q0 in gp_q and rev0 > 0:
        gp_base = find_yoy_match(gp_q, q0)
        if gp_base is not None:
            gpm_chg = (gp_q[q0] / rev0) - (gp_base / rev0_yoy_base)

    op_q = build_pit_quarters(sec_entry.get("opinc", []), as_of_int)
    opm_chg = np.nan
    if q0 in op_q and rev0 > 0:
        op_base = find_yoy_match(op_q, q0)
        if op_base is not None:
            opm_chg = (op_q[q0] / rev0) - (op_base / rev0_yoy_base)

    margin_up = (
        (np.isfinite(gpm_chg) and gpm_chg > 0.0)
        or (np.isfinite(opm_chg) and opm_chg > 0.0)
    )
    margin_both_down = (
        (np.isfinite(gpm_chg) and gpm_chg < 0.0)
        and (np.isfinite(opm_chg) and opm_chg < 0.0)
    )
    margin_score_val = float(
        np.nanmax([gpm_chg if np.isfinite(gpm_chg) else -9.0, opm_chg if np.isfinite(opm_chg) else -9.0])
    )
    if margin_score_val <= -8.0:
        margin_score_val = 0.0

    ocf_q = build_pit_quarters(sec_entry.get("ocf", []), as_of_int)
    ocf_ends = sorted(e for e in ocf_q if e <= q0)
    if len(ocf_ends) < 4:
        return None
    ttm_ocf = sum(ocf_q[e] for e in ocf_ends[-4:])

    capex_q = build_pit_quarters(sec_entry.get("capex", []), as_of_int)
    cap_ends = sorted(e for e in capex_q if e <= q0)
    ttm_capex = sum(abs(capex_q[e]) for e in cap_ends[-4:]) if len(cap_ends) >= 4 else 0.0

    ttm_fcf = ttm_ocf - ttm_capex
    fcf_margin = ttm_fcf / ttm_rev
    rule_of_40 = rev_yoy * 100.0 + fcf_margin * 100.0

    passed_fund = (
        (rev_yoy >= GATE_REV_YOY)
        and (rev_accel > 0.0)
        and margin_up
        and (ttm_ocf > 0.0)
        and (rule_of_40 >= GATE_RULE40)
    )

    return {
        "rev_yoy": float(rev_yoy),
        "rev_accel": float(rev_accel),
        "gpm_chg": float(gpm_chg) if np.isfinite(gpm_chg) else 0.0,
        "opm_chg": float(opm_chg) if np.isfinite(opm_chg) else 0.0,
        "margin_up": bool(margin_up),
        "margin_both_down": bool(margin_both_down),
        "margin_best": float(margin_score_val),
        "ttm_ocf": float(ttm_ocf),
        "rule_of_40": float(rule_of_40),
        "passed_fund": bool(passed_fund),
    }


# ---------------------------------------------------------------------------
# 5. 시점별 스캔 및 포트폴리오 시뮬레이션 엔진
# ---------------------------------------------------------------------------
def precompute_price_indicators(close_df: pd.DataFrame, vol_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sma200 = close_df.rolling(200, min_periods=180).mean()
    high52 = close_df.rolling(252, min_periods=180).max()
    adv20 = (close_df * vol_df).rolling(20, min_periods=10).mean()
    ret6m = close_df.pct_change(126, fill_method=None)
    ret12m = close_df.pct_change(252, fill_method=None)
    return {
        "sma200": sma200,
        "high52": high52,
        "adv20": adv20,
        "ret6m": ret6m,
        "ret12m": ret12m,
    }


def scan_candidates_at(
    idx_i: int,
    as_of_ts: pd.Timestamp,
    universe_yf: list[str],
    close_df: pd.DataFrame,
    ind: dict[str, pd.DataFrame],
    sec_db: dict[str, dict[str, list[list]]],
) -> pd.DataFrame:
    as_of_int = int(as_of_ts.strftime("%Y%m%d"))
    c_row = close_df.iloc[idx_i]
    s200_row = ind["sma200"].iloc[idx_i]
    h52_row = ind["high52"].iloc[idx_i]
    adv_row = ind["adv20"].iloc[idx_i]
    r6_row = ind["ret6m"].iloc[idx_i]
    r12_row = ind["ret12m"].iloc[idx_i]

    rows = []
    for sym in universe_yf:
        if sym not in close_df.columns or sym not in sec_db:
            continue
        px = c_row[sym]
        s200 = s200_row[sym]
        h52 = h52_row[sym]
        adv = adv_row[sym]
        if not (pd.notna(px) and pd.notna(s200) and pd.notna(h52) and pd.notna(adv)):
            continue
        if px <= s200 or px < GATE_NEAR_HIGH * h52 or adv < GATE_ADV_USD:
            continue

        f = compute_pit_fundamentals(sec_db[sym], as_of_int)
        if f is None or not f["passed_fund"]:
            continue

        r6 = float(r6_row[sym]) if pd.notna(r6_row[sym]) else 0.0
        r12 = float(r12_row[sym]) if pd.notna(r12_row[sym]) else r6
        mom = 0.5 * r6 + 0.5 * r12
        near_h = float(px / h52)

        rows.append({
            "ticker": sym,
            "rev_yoy": f["rev_yoy"],
            "rev_accel": f["rev_accel"],
            "margin_best": f["margin_best"],
            "rule_of_40": f["rule_of_40"],
            "mom": mom,
            "near_h": near_h,
        })

    if not rows:
        return pd.DataFrame(columns=["ticker", "score"])

    cdf = pd.DataFrame(rows)
    for col in ("rev_yoy", "rev_accel", "margin_best", "rule_of_40", "mom", "near_h"):
        cdf[f"r_{col}"] = cdf[col].rank(pct=True)

    cdf["score"] = (
        0.20 * cdf["r_rev_yoy"]
        + 0.15 * cdf["r_rev_accel"]
        + 0.10 * cdf["r_margin_best"]
        + 0.15 * cdf["r_rule_of_40"]
        + 0.25 * cdf["r_mom"]
        + 0.15 * cdf["r_near_h"]
    )
    return cdf.sort_values(["score", "ticker"], ascending=[False, True]).reset_index(drop=True)


def run_rebalance_strategy(
    close_df: pd.DataFrame,
    ind: dict[str, pd.DataFrame],
    sec_db: dict[str, dict[str, list[list]]],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
    use_pit: bool = True,
    cost_bps: float = COST_BPS,
    rebal_indices: list[int] | None = None,
) -> dict:
    idx = close_df.index
    n = len(idx)
    if rebal_indices is None:
        start_ts = pd.Timestamp(START_DATE)
        rebal_indices = [
            i for i in range(252, n - 2)
            if idx[i] >= start_ts and idx[i].month != idx[i + 1].month
        ]
    if not rebal_indices:
        raise RuntimeError("유효한 월말 리밸런싱 시점이 없습니다.")

    static_members_yf = sorted({
        nt for m in snapshots[-1][1]
        if (nt := normalize_yf_ticker(m)) is not None and nt in close_df.columns
    })

    exec_weights: dict[int, dict[str, float]] = {}
    held_list: list[str] = []
    coverage_log: list[tuple[str, float, int]] = []
    rebal_logs: list[dict] = []

    for i in rebal_indices:
        dt = idx[i]
        if use_pit:
            raw_members = get_pit_members_at(snapshots, dt)
            univ_yf = []
            for m in raw_members:
                nt = normalize_yf_ticker(m)
                if nt and nt in close_df.columns and pd.notna(close_df[nt].iloc[i]):
                    univ_yf.append(nt)
            cov_pct = (len(univ_yf) / max(1, len(raw_members))) * 100.0
        else:
            univ_yf = [s for s in static_members_yf if pd.notna(close_df[s].iloc[i])]
            cov_pct = 100.0

        cand_df = scan_candidates_at(i, dt, univ_yf, close_df, ind, sec_db)
        pass_cnt = len(cand_df)
        coverage_log.append((dt.strftime("%Y-%m-%d"), cov_pct, pass_cnt))

        ranked_tickers = cand_df["ticker"].tolist()
        buf_set = set(ranked_tickers[:BUFFER_RANK])
        univ_set = set(univ_yf)

        kept = [s for s in held_list if s in buf_set and s in univ_set][:MAX_SLOTS]
        new_picks = list(kept)
        for s in ranked_tickers:
            if len(new_picks) >= MAX_SLOTS:
                break
            if s not in new_picks:
                new_picks.append(s)

        held_list = new_picks
        w_map: dict[str, float] = {}
        slot_w = 1.0 / MAX_SLOTS
        for s in new_picks:
            w_map[s] = slot_w
        cash_w = max(0.0, 1.0 - len(new_picks) * slot_w)
        if cash_w > 1e-9:
            w_map[SAFE_ASSET] = cash_w

        exec_weights[i + 1] = w_map
        rebal_logs.append({
            "date": dt.strftime("%Y-%m-%d"),
            "cov_pct": round(cov_pct, 1),
            "gate_passed": pass_cnt,
            "picks": ", ".join(new_picks) if new_picks else "SHY 100%",
            "equity_pct": round((1.0 - cash_w) * 100.0, 1),
        })

    ret_df = close_df.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    eq_exp = np.zeros(n, dtype=float)

    cur_w: dict[str, float] = {SAFE_ASSET: 1.0}
    for t in range(1, n):
        gross_r = 0.0
        next_w: dict[str, float] = {}
        for sym, wt in cur_w.items():
            r_sym = float(ret_df[sym].iloc[t]) if sym in ret_df.columns else 0.0
            gross_r += wt * r_sym
            next_w[sym] = wt * (1.0 + r_sym)
        tot = sum(next_w.values())
        if tot > 0:
            cur_w = {k: v / tot for k, v in next_w.items() if v > 1e-9}
        eq_exp[t] = 1.0 - cur_w.get(SAFE_ASSET, 0.0)

        cost = 0.0
        if t in exec_weights:
            tgt = exec_weights[t]
            keys = set(cur_w.keys()) | set(tgt.keys())
            traded = sum(abs(tgt.get(k, 0.0) - cur_w.get(k, 0.0)) for k in keys)
            cost = traded * (cost_bps / 10000.0)
            one_way_to[t] = traded / 2.0
            cur_w = dict(tgt)

        net_rets[t] = gross_r - cost

    return {
        "net_r": pd.Series(net_rets, index=idx),
        "one_way_to": pd.Series(one_way_to, index=idx),
        "eq_exp": pd.Series(eq_exp, index=idx),
        "exec_weights": exec_weights,
        "oos_start": rebal_indices[0] + 1,
        "coverage_log": coverage_log,
        "rebal_logs": rebal_logs,
    }


def run_let_winners_run_strategy(
    close_df: pd.DataFrame,
    ind: dict[str, pd.DataFrame],
    sec_db: dict[str, dict[str, list[list]]],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
    use_spy_brake: bool = False,
    cost_bps: float = COST_BPS,
) -> dict:
    idx = close_df.index
    n = len(idx)
    start_ts = pd.Timestamp(START_DATE)
    month_ends = {
        i for i in range(252, n - 2)
        if idx[i] >= start_ts and idx[i].month != idx[i + 1].month
    }
    first_rebal = min(month_ends)

    ret_df = close_df.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    eq_exp = np.zeros(n, dtype=float)

    cur_w: dict[str, float] = {SAFE_ASSET: 1.0}
    peak_px: dict[str, float] = {}
    pending_target: dict[str, float] | None = None
    pending_new_entries: list[str] = []

    for t in range(1, n):
        gross_r = 0.0
        next_w: dict[str, float] = {}
        for sym, wt in cur_w.items():
            r_sym = float(ret_df[sym].iloc[t]) if sym in ret_df.columns else 0.0
            gross_r += wt * r_sym
            next_w[sym] = wt * (1.0 + r_sym)
        tot = sum(next_w.values())
        if tot > 0:
            cur_w = {k: v / tot for k, v in next_w.items() if v > 1e-9}

        for sym in list(cur_w.keys()):
            if sym == SAFE_ASSET:
                continue
            p_now = close_df[sym].iloc[t]
            if pd.notna(p_now):
                peak_px[sym] = max(peak_px.get(sym, float(p_now)), float(p_now))

        eq_exp[t] = 1.0 - cur_w.get(SAFE_ASSET, 0.0)

        cost = 0.0
        if pending_target is not None:
            keys = set(cur_w.keys()) | set(pending_target.keys())
            traded = sum(abs(pending_target.get(k, 0.0) - cur_w.get(k, 0.0)) for k in keys)
            cost = traded * (cost_bps / 10000.0)
            one_way_to[t] = traded / 2.0
            cur_w = dict(pending_target)
            for s in list(peak_px.keys()):
                if s not in cur_w:
                    del peak_px[s]
            for s in pending_new_entries:
                p_ent = close_df[s].iloc[t]
                if pd.notna(p_ent):
                    peak_px[s] = float(p_ent)
            pending_target = None
            pending_new_entries = []

        net_rets[t] = gross_r - cost

        if t < first_rebal or t >= n - 1:
            continue

        held_stocks = [s for s in cur_w if s != SAFE_ASSET]
        to_sell: set[str] = set()

        for s in held_stocks:
            p_now = close_df[s].iloc[t]
            s200 = ind["sma200"][s].iloc[t]
            if pd.isna(p_now):
                to_sell.add(s)
                continue
            pk = peak_px.get(s, float(p_now))
            if float(p_now) <= pk * (1.0 - TRAILING_STOP):
                to_sell.add(s)
            elif pd.notna(s200) and float(p_now) < float(s200):
                to_sell.add(s)

        is_rebal = t in month_ends
        new_entries: list[str] = []
        tgt_w = dict(cur_w)

        if is_rebal:
            dt = idx[t]
            as_of_int = int(dt.strftime("%Y%m%d"))
            raw_members = get_pit_members_at(snapshots, dt)
            univ_yf = [
                nt for m in raw_members
                if (nt := normalize_yf_ticker(m)) is not None
                and nt in close_df.columns
                and pd.notna(close_df[nt].iloc[t])
            ]
            univ_set = set(univ_yf)

            for s in held_stocks:
                if s in to_sell:
                    continue
                if s not in univ_set:
                    to_sell.add(s)
                    continue
                f = compute_pit_fundamentals(sec_db.get(s, {}), as_of_int)
                if f is not None and f["rev_accel"] < 0.0 and f["margin_both_down"]:
                    to_sell.add(s)

        for s in to_sell:
            sold_w = tgt_w.pop(s, 0.0)
            tgt_w[SAFE_ASSET] = tgt_w.get(SAFE_ASSET, 0.0) + sold_w

        if is_rebal:
            for s in list(tgt_w.keys()):
                if s != SAFE_ASSET and tgt_w[s] > WINNER_CAP:
                    excess = tgt_w[s] - WINNER_CAP
                    tgt_w[s] = WINNER_CAP
                    tgt_w[SAFE_ASSET] = tgt_w.get(SAFE_ASSET, 0.0) + excess

            spy_ok = True
            if use_spy_brake:
                spy_px = close_df["SPY"].iloc[t]
                spy_s200 = ind["sma200"]["SPY"].iloc[t]
                spy_ok = bool(pd.notna(spy_s200) and spy_px >= spy_s200)

            cur_stocks = [s for s in tgt_w if s != SAFE_ASSET]
            free_slots = MAX_SLOTS - len(cur_stocks)
            cash_avail = tgt_w.get(SAFE_ASSET, 0.0)

            if spy_ok and free_slots > 0 and cash_avail >= 0.05:
                cand_df = scan_candidates_at(t, idx[t], univ_yf, close_df, ind, sec_db)
                for sym in cand_df["ticker"].tolist():
                    if free_slots <= 0 or cash_avail < 0.05:
                        break
                    if sym in tgt_w:
                        continue
                    alloc = min(1.0 / MAX_SLOTS, cash_avail)
                    tgt_w[sym] = alloc
                    cash_avail -= alloc
                    free_slots -= 1
                    new_entries.append(sym)
                if cash_avail > 1e-6:
                    tgt_w[SAFE_ASSET] = cash_avail
                else:
                    tgt_w.pop(SAFE_ASSET, None)

        if to_sell or new_entries or is_rebal:
            tot_tgt = sum(tgt_w.values())
            if tot_tgt > 0:
                tgt_w = {k: v / tot_tgt for k, v in tgt_w.items() if v > 1e-6}
            diff = sum(abs(tgt_w.get(k, 0.0) - cur_w.get(k, 0.0)) for k in set(tgt_w) | set(cur_w))
            if diff > 1e-4:
                pending_target = tgt_w
                pending_new_entries = new_entries

    return {
        "net_r": pd.Series(net_rets, index=idx),
        "one_way_to": pd.Series(one_way_to, index=idx),
        "eq_exp": pd.Series(eq_exp, index=idx),
        "oos_start": first_rebal + 1,
    }


def verify_no_lookahead(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    sec_db: dict[str, dict[str, list[list]]],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
    full_res: dict,
    cutoff: int = LOOKAHEAD_CUTOFF,
) -> dict:
    if len(close_df) <= 300 + cutoff:
        return {"passed": False, "detail": "데이터 부족"}

    c_tr = close_df.iloc[:-cutoff].copy()
    v_tr = vol_df.iloc[:-cutoff].copy()
    ind_tr = precompute_price_indicators(c_tr, v_tr)
    res_tr = run_rebalance_strategy(c_tr, ind_tr, sec_db, snapshots, use_pit=True, cost_bps=COST_BPS)

    check_end = len(c_tr) - 2
    max_w_diff = 0.0
    for t_exec, wt in res_tr["exec_weights"].items():
        if t_exec >= check_end:
            continue
        wf = full_res["exec_weights"].get(t_exec, {})
        for k in set(wf) | set(wt):
            max_w_diff = max(max_w_diff, abs(wf.get(k, 0.0) - wt.get(k, 0.0)))

    s_idx = full_res["oos_start"]
    r_f = full_res["net_r"].iloc[s_idx:check_end]
    r_t = res_tr["net_r"].iloc[s_idx:check_end]
    max_r_diff = float(np.max(np.abs(r_f.values - r_t.values))) if len(r_f) else 0.0

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    detail = (
        f"PASS ({cutoff}d 절단 · {len(r_f)}거래일 100% 일치)"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


# ---------------------------------------------------------------------------
# 6. 성과 지표 및 다크 HTML 대시보드 생성
# ---------------------------------------------------------------------------
def calc_mdd_duration(eq: pd.Series) -> int:
    hwm = eq.cummax().values
    vals = eq.values
    max_d, cur_d = 0, 0
    for v, p in zip(vals, hwm):
        if v >= p - 1e-12:
            cur_d = 0
        else:
            cur_d += 1
            if cur_d > max_d:
                max_d = cur_d
    return int(max_d)


def calc_metrics(r: pd.Series, to: pd.Series | None = None, exp: pd.Series | None = None) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if (years > 0 and eq.iloc[-1] > 0) else 0.0
    vol = float(r.std() * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / r.std()) * np.sqrt(252.0)) if (len(r) > 1 and r.std() > 0) else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0
    mdd_days = calc_mdd_duration(eq)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean()) if len(m_ret) else 0.0
    ann_to = float(to.sum() / years * 100.0) if (to is not None and years > 0) else 0.0
    avg_exp = float(exp.mean() * 100.0) if (exp is not None and len(exp) > 0) else 100.0

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_days": mdd_days,
        "mdd_mo": mdd_days / 21.0,
        "calmar": calmar,
        "win_rate": win_rate * 100.0,
        "ann_to": ann_to,
        "avg_exp": avg_exp,
        "equity": eq,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SEC Innovation Screener — S&amp;P 500 PIT + SEC filed 10년 간이 백테스트</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 8px; overflow-x: hidden;
  }
  .card { max-width: 1180px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 12px 14px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10.5px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 12px 0 5px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 240px; margin-top: 8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 10px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { padding: 4px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #18271e; }
  tr.hl2 { background: #152230; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .note { margin-top: 8px; font-size: 10.5px; color: #8b949e; line-height: 1.5; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 8px 10px; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>SEC Innovation Screener — S&amp;P 500 PIT + SEC XBRL(filed) 10년 간이 백테스트</h2>
    <div class="meta">검증 기간: __PERIOD__ | 거래비용: 편도 15bps (익거래일 t+1 체결) | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>

  <div class="section-title">1. 핵심 성과 비교 (PIT 월간리밸런싱 · 노션 원안 Let Winners Run · 하락장 브레이크 vs Static 대조군 · 벤치마크)</div>
  <table>
    <thead>
      <tr>
        <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
        <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>평균 주식노출</th><th>연 회전율</th>
      </tr>
    </thead>
    <tbody>__PERF_ROWS__</tbody>
  </table>

  <div class="chart-box"><canvas id="eqChart"></canvas></div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">2. 편입 편향 거품 &amp; 비용 30bps 스트레스 진단</div>
      <table>
        <thead><tr><th>진단 항목</th><th>수치</th><th>해석</th></tr></thead>
        <tbody>__DIAG_ROWS__</tbody>
      </table>
    </div>

    <div class="panel">
      <div class="section-title" style="margin-top:0;">3. 최근 12개월 리밸런싱 스냅샷 (전략 A · PIT 기준)</div>
      <table>
        <thead><tr><th>기준일</th><th>커버리지</th><th>통과수</th><th>주식비중</th><th>선정 종목 (Top 10)</th></tr></thead>
        <tbody>__REBAL_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">4. 연도별 수익률 비교 (2022년 긴축장 방어력 및 강세장 알파 확인)</div>
  <table>
    <thead>
      <tr>
        <th>연도</th><th>전략 A (PIT 월간)</th><th>전략 B (PIT 원안)</th>
        <th>전략 C (B+SPY200)</th><th>대조군 (Static)</th><th>SPY</th><th>QQQ</th>
      </tr>
    </thead>
    <tbody>__YEARLY_ROWS__</tbody>
  </table>

  <div class="note">
    <b>[해석 주의사항 — 정직한 백테스트 기준]</b><br />
    1) 본 결과는 <b>S&amp;P 500 PIT 편입·편출 이력</b>으로 미래 승자 미리 담기(편입 편향)를 차단하고, <b>SEC XBRL 공시일(filed)</b>로 재무 선행편향을 0%로 차단했습니다.<br />
    2) 단, 무료 <code>yfinance</code> 특성상 <b>파산·인수합병으로 완전히 상장폐지된 기업의 과거 주가는 누락</b>되어 있으므로(상단 PIT 커버리지 % 참조), 수익률은 <b>"참고용 상한선"</b>으로 해석하고 <b>2022년 낙폭·회복기간·청산 룰 작동 여부</b> 확인 및 위성 비중 한도 설정 용도로 활용하세요. 실전 최종 판정은 매주 자동 봉인 중인 <code>1-3 주간 검증 대시보드</code>로 확정합니다.
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: d.labels,
    datasets: [
      { label: '전략 A: PIT 월간 Top10 (Buf20)', data: d.a, borderColor: '#3fb950', borderWidth: 2.2, pointRadius: 0 },
      { label: '전략 B: PIT 노션 원안 (Let Winners Run)', data: d.b, borderColor: '#58a6ff', borderWidth: 2.0, pointRadius: 0 },
      { label: '전략 C: PIT 원안 + SPY 200d 브레이크', data: d.c, borderColor: '#39c5cf', borderWidth: 1.6, borderDash: [3, 2], pointRadius: 0 },
      { label: '대조군: Static (편입편향 미제거)', data: d.st, borderColor: '#ff7b72', borderWidth: 1.3, borderDash: [5, 3], pointRadius: 0 },
      { label: 'QQQ 단순보유', data: d.qqq, borderColor: '#bc8cff', borderWidth: 1.2, pointRadius: 0 },
      { label: 'SPY 단순보유', data: d.spy, borderColor: '#8b949e', borderWidth: 1.1, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', font: { size: 10 }, boxWidth: 12 } },
      tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}` } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 12, font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' }, title: { display: true, text: '기준=100 (로그)', color: '#8b949e', font: { size: 9.5 } } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    headers = get_sec_headers()
    snapshots, all_tickers = load_sp500_pit()
    close_df, vol_df = fetch_price_panels(all_tickers)

    valid_stocks = [c for c in close_df.columns if c not in ("SPY", "QQQ", SAFE_ASSET)]
    sec_db = fetch_sec_pit_database(valid_stocks, headers)
    ind = precompute_price_indicators(close_df, vol_df)

    print("[BT] 백테스트 4종 + 30bps 스트레스 + 60일 절단 선행편향 검증 실행 중...")
    res_a = run_rebalance_strategy(close_df, ind, sec_db, snapshots, use_pit=True, cost_bps=COST_BPS)
    res_a_30 = run_rebalance_strategy(close_df, ind, sec_db, snapshots, use_pit=True, cost_bps=STRESS_COST_BPS)
    res_static = run_rebalance_strategy(close_df, ind, sec_db, snapshots, use_pit=False, cost_bps=COST_BPS)
    res_b = run_let_winners_run_strategy(close_df, ind, sec_db, snapshots, use_spy_brake=False, cost_bps=COST_BPS)
    res_c = run_let_winners_run_strategy(close_df, ind, sec_db, snapshots, use_spy_brake=True, cost_bps=COST_BPS)
    la = verify_no_lookahead(close_df, vol_df, sec_db, snapshots, res_a, cutoff=LOOKAHEAD_CUTOFF)

    oos_s = res_a["oos_start"]
    sl = slice(oos_s, None)
    daily_ret = close_df.pct_change(fill_method=None).fillna(0.0)

    r_a = res_a["net_r"].iloc[sl]
    r_a30 = res_a_30["net_r"].iloc[sl]
    r_st = res_static["net_r"].iloc[sl]
    r_b = res_b["net_r"].iloc[sl]
    r_c = res_c["net_r"].iloc[sl]
    r_spy = daily_ret["SPY"].iloc[sl]
    r_qqq = daily_ret["QQQ"].iloc[sl]

    m_a = calc_metrics(r_a, res_a["one_way_to"].iloc[sl], res_a["eq_exp"].iloc[sl])
    m_a30 = calc_metrics(r_a30, res_a_30["one_way_to"].iloc[sl], res_a_30["eq_exp"].iloc[sl])
    m_st = calc_metrics(r_st, res_static["one_way_to"].iloc[sl], res_static["eq_exp"].iloc[sl])
    m_b = calc_metrics(r_b, res_b["one_way_to"].iloc[sl], res_b["eq_exp"].iloc[sl])
    m_c = calc_metrics(r_c, res_c["one_way_to"].iloc[sl], res_c["eq_exp"].iloc[sl])
    m_spy = calc_metrics(r_spy)
    m_qqq = calc_metrics(r_qqq)

    pd.DataFrame(res_a["rebal_logs"]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    covs = [x[1] for x in res_a["coverage_log"]]
    cov_first, cov_last, cov_avg = covs[0], covs[-1], float(np.mean(covs))
    avg_passed = float(np.mean([x[2] for x in res_a["coverage_log"]]))
    bubble_pp = m_st["cagr"] - m_a["cagr"]

    la_cls = "ok" if la["passed"] else "danger"
    badges = "".join([
        f"<span class='pill {la_cls}'>선행편향(filed+가격): {la['detail']}</span>",
        f"<span class='pill blue'>PIT 커버리지: {cov_first:.1f}% → {cov_last:.1f}% (평균 {cov_avg:.1f}%)</span>",
        f"<span class='pill warn'>편입편향 거품(Static-PIT): {bubble_pp:+.2f}%p/년</span>",
        f"<span class='pill'>월평균 게이트 통과: {avg_passed:.1f}종목 (S&amp;P 500 내)</span>",
    ])

    perf_list = [
        ("전략 A: PIT 월간 리밸런싱 Top10 (Buffer 20 · SHY 대피)", m_a, "hl"),
        ("전략 B: PIT 노션 원안 (Let Winners Run · -22% 스톱 · 200d)", m_b, "hl2"),
        ("전략 C: PIT 노션 원안 + SPY 200일선 브레이크", m_c, ""),
        ("대조군: Static 현재 S&amp;P 500 고정 (편입편향 미제거)", m_st, ""),
        ("QQQ 단순보유 (성장주 벤치마크)", m_qqq, ""),
        ("SPY 단순보유 (시장 벤치마크)", m_spy, ""),
    ]
    perf_rows = []
    for lbl, m, rc in perf_list:
        attr = f" class='{rc}'" if rc else ""
        sh_c = "pos" if m["sharpe"] >= 1.0 else ("ok" if m["sharpe"] >= 0.85 else "warn")
        exp_s = f"{m['avg_exp']:.1f}%" if "단순보유" not in lbl else "100.0%"
        to_s = f"{m['ann_to']:.0f}%" if m["ann_to"] > 0 else "0%"
        perf_rows.append(
            f"<tr{attr}><td><b>{lbl}</b></td><td>{m['cagr']:+.2f}%</td>"
            f"<td class='{sh_c}'>{m['sharpe']:.2f}</td><td>{m['mdd']:.1f}%</td>"
            f"<td>{m['mdd_days']}일 ({m['mdd_mo']:.1f}m)</td><td>{m['calmar']:.2f}</td>"
            f"<td>{m['win_rate']:.1f}%</td><td>{exp_s}</td><td>{to_s}</td></tr>"
        )

    diag_rows = "".join([
        f"<tr><td><b>편입 편향 거품 (Static − PIT)</b></td><td class='warn'>{bubble_pp:+.2f}%p/년</td><td>Static {m_st['cagr']:+.2f}% → PIT {m_a['cagr']:+.2f}%</td></tr>",
        f"<tr><td>비용 2배 스트레스 (편도 30bps)</td><td class='ok'>{m_a30['cagr']:+.2f}% (샤프 {m_a30['sharpe']:.2f})</td><td>15bps 대비 CAGR {m_a30['cagr']-m_a['cagr']:+.2f}%p</td></tr>",
        f"<tr><td>전략 A vs SPY 초과수익 / MDD</td><td class='{'pos' if m_a['cagr']>m_spy['cagr'] else 'danger'}'>{m_a['cagr']-m_spy['cagr']:+.2f}%p / {m_a['mdd']-m_spy['mdd']:+.1f}%p</td><td>SPY CAGR {m_spy['cagr']:+.2f}% · MDD {m_spy['mdd']:.1f}%</td></tr>",
        f"<tr><td>전략 B(원안) vs QQQ 초과수익 / MDD</td><td class='{'pos' if m_b['cagr']>m_qqq['cagr'] else 'danger'}'>{m_b['cagr']-m_qqq['cagr']:+.2f}%p / {m_b['mdd']-m_qqq['mdd']:+.1f}%p</td><td>QQQ CAGR {m_qqq['cagr']:+.2f}% · MDD {m_qqq['mdd']:.1f}%</td></tr>",
        f"<tr><td>SEC XBRL 매칭 완료 종목 수</td><td class='ok'>{len(sec_db)}개</td><td>S&amp;P 500 PIT 유효 주가 {len(valid_stocks)}개 중</td></tr>",
    ])

    rebal_rows = []
    for rec in reversed(res_a["rebal_logs"][-12:]):
        rebal_rows.append(
            f"<tr><td>{rec['date']}</td><td>{rec['cov_pct']:.1f}%</td>"
            f"<td>{rec['gate_passed']}</td><td>{rec['equity_pct']:.0f}%</td>"
            f"<td>{rec['picks']}</td></tr>"
        )

    yr_df = pd.DataFrame({
        "a": r_a, "b": r_b, "c": r_c, "st": r_st, "spy": r_spy, "qqq": r_qqq,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.iterrows():
        cells = []
        for col in ("a", "b", "c", "st", "spy", "qqq"):
            v = float(row_y[col])
            cc = "pos" if v > 0 else ("danger" if v < 0 else "")
            cells.append(f"<td class='{cc}'>{v:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{dt_y.year}</b></td>{''.join(cells)}</tr>")

    eq_df = pd.DataFrame({
        "a": m_a["equity"] * 100.0,
        "b": m_b["equity"] * 100.0,
        "c": m_c["equity"] * 100.0,
        "st": m_st["equity"] * 100.0,
        "qqq": m_qqq["equity"] * 100.0,
        "spy": m_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "a": [round(float(x), 2) for x in eq_df["a"]],
        "b": [round(float(x), 2) for x in eq_df["b"]],
        "c": [round(float(x), 2) for x in eq_df["c"]],
        "st": [round(float(x), 2) for x in eq_df["st"]],
        "qqq": [round(float(x), 2) for x in eq_df["qqq"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    period_str = f"{close_df.index[oos_s].strftime('%Y-%m-%d')} ~ {close_df.index[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__DIAG_ROWS__", diag_rows)
        .replace("__REBAL_ROWS__", "".join(rebal_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ 백테스트 결과 요약 ================")
    print(f"기간: {period_str} | 선행편향 검증: {la['detail']}")
    print(f"PIT 커버리지: {cov_first:.1f}% -> {cov_last:.1f}% (평균 {cov_avg:.1f}%) | 편입편향 거품: {bubble_pp:+.2f}%p/년")
    for lbl, m, _ in perf_list:
        print(
            f"  - {lbl:<42} | CAGR {m['cagr']:+6.2f}% | Sharpe {m['sharpe']:4.2f} | "
            f"MDD {m['mdd']:6.1f}% ({m['mdd_days']}d) | Exp {m['avg_exp']:5.1f}% | TO {m['ann_to']:4.0f}%"
        )
    print(f"\nHTML 리포트 저장 완료: {OUT_HTML.resolve()}")
    print(f"리밸런싱 로그 저장 완료: {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
