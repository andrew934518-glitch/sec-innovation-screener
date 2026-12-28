import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
load_dotenv()

# ======================== 설정값 ========================
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    raise RuntimeError("SEC_USER_AGENT 환경변수가 비어 있습니다. .env 또는 GitHub Secrets에 등록해 주세요.")

START_DATE = "2015-01-01"          # 200일선 워밍업 포함 (실제 이벤트 검증은 2016-01-01부터)
EVAL_START = "2016-01-01"
SPLIT_DATE = "2021-01-01"          # 전반기(IS) / 후반기(OOS) 분리 기준일

# 초대형~소형주까지 고르게 커버하기 위해 SEC 목록에서 구간별 샘플링 (총 ~600종목)
TOP_LARGE_N = 300                  # 상위 300종목 전원 포함
MID_SMALL_START = 300
MID_SMALL_END = 1800
MID_SMALL_STEP = 5                 # 300~1800위 구간에서 5칸 간격으로 300종목 추출

CROSS_PAIRS = [
    (5, 20),
    (5, 120),
    (5, 200),
    (20, 120),
    (20, 200),
    (120, 200),
]
HORIZONS = [5, 20, 60, 120, 252]
COOLDOWN_DAYS = 20                 # 동일 종목·동일 조합 재신호 쿨다운 (거래일)
MIN_PRICE_USD = 2.0                # 동전주 제외
MIN_ADV20_USD = 2_000_000          # 최소 일평균 거래대금 $2M

# 시총 구간 (단위: USD 십억, $B)
MCAP_BUCKETS = [
    ("<$1B", 0.0, 1.0),
    ("$1B-$5B", 1.0, 5.0),
    ("$5B-$20B", 5.0, 20.0),
    ("$20B-$100B", 20.0, 100.0),
    (">=$100B", 100.0, 1e9),
]
# 누적 컷오프 비교용 (실전 기준점 탐색)
MCAP_CUTOFFS_B = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]

# 시총 구간별 왕복 거래비용 + 슬리피지 (bps)
def get_roundtrip_cost(mcap_b: float) -> float:
    if mcap_b < 1.0:
        return 0.0060  # 60 bps
    if mcap_b < 5.0:
        return 0.0040  # 40 bps
    if mcap_b < 20.0:
        return 0.0030  # 30 bps
    return 0.0020      # 20 bps


CACHE_DIR = Path("cache_mcap_bt")
SHARES_CACHE_FILE = CACHE_DIR / "sec_shares_cache.json"
OUT_EVENTS_CSV = Path("ma_cross_mcap_events.csv")
OUT_SUMMARY_CSV = Path("ma_cross_mcap_summary.csv")
OUT_HTML = Path("docs/ma_cross_mcap_backtest.html")

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
SHARES_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
]
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A")
KST = timezone(timedelta(hours=9))


def fetch_stratified_universe() -> dict[str, dict]:
    """초대형~소형주까지 시총 스펙트럼이 고르게 섞이도록 SEC 티커 목록에서 추출."""
    res = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=20)
    res.raise_for_status()
    raw = res.json()

    clean_list = []
    seen = set()
    for item in raw.values():
        t = str(item.get("ticker", "")).strip().upper()
        if not t or len(t) > 5 or t in seen:
            continue
        if any(ch in t for ch in (".", "/", "$")) and t != "BRK-B":
            continue
        seen.add(t)
        clean_list.append((t, str(item["cik_str"]).zfill(10), str(item.get("title", "")).strip()))

    selected = clean_list[:TOP_LARGE_N] + clean_list[MID_SMALL_START:MID_SMALL_END:MID_SMALL_STEP]
    return {t: {"cik": cik, "title": title} for t, cik, title in selected}


def fetch_sec_shares_history(cik: str) -> list[dict]:
    """공시일(filed) 기준 과거 발행주식수 시계열 추출 (선행편향 0%)."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    res = requests.get(url, headers=SEC_HEADERS, timeout=20)
    if res.status_code != 200:
        return []

    facts = res.json().get("facts", {})
    records = []
    for taxonomy, tag in SHARES_TAGS:
        node = facts.get(taxonomy, {}).get(tag)
        if not node:
            continue
        units = node.get("units", {}).get("shares", [])
        for rec in units:
            if rec.get("form", "") not in VALID_FORMS:
                continue
            filed = str(rec.get("filed", ""))[:10]
            val = rec.get("val")
            if not filed or val is None or val <= 0:
                continue
            records.append({"filed": filed, "shares": float(val)})
        if len(records) >= 8:
            break

    if not records:
        return []

    # 동일 공시일에 여러 값이 있으면 가장 최신 end/큰 값 기준 정리
    df = pd.DataFrame(records).sort_values("filed").drop_duplicates(subset=["filed"], keep="last")
    return df.to_dict(orient="records")


def load_shares_cache() -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if SHARES_CACHE_FILE.exists():
        try:
            return json.loads(SHARES_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_shares_cache(cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SHARES_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def collect_all_shares(universe: dict[str, dict]) -> dict[str, pd.DataFrame]:
    cache = load_shares_cache()
    calls = 0
    out = {}

    print(f"[1/4] SEC EDGAR 발행주식수 시계열 수집 중 (대상 {len(universe)}종목)...")
    for idx, (sym, meta) in enumerate(universe.items(), start=1):
        if sym in cache:
            recs = cache[sym]
        else:
            t0 = time.monotonic()
            try:
                recs = fetch_sec_shares_history(meta["cik"])
            except Exception:
                recs = []
            cache[sym] = recs
            calls += 1
            elapsed = time.monotonic() - t0
            if elapsed < 0.115:
                time.sleep(0.115 - elapsed)
            if calls % 100 == 0:
                save_shares_cache(cache)
                print(f"    ... 진행 {idx}/{len(universe)} (신규 SEC 호출 {calls}건)")

        if recs:
            df = pd.DataFrame(recs)
            df["filed"] = pd.to_datetime(df["filed"])
            out[sym] = df.sort_values("filed").reset_index(drop=True)

    save_shares_cache(cache)
    print(f"    -> SEC 주식수 확보 완료: {len(out)}종목 (신규 호출 {calls}건)")
    return out


def reconstruct_ticker_panel(sym: str, shares_df: pd.DataFrame) -> pd.DataFrame | None:
    """단일 종목의 Adj Close(수익률·이평선용) + 복원된 과거 시총(mcap_b) 생성."""
    try:
        hist = yf.Ticker(sym).history(start=START_DATE, auto_adjust=False, actions=True)
    except Exception:
        return None
    if hist is None or hist.empty or len(hist) < 260:
        return None

    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    hist = hist[["Close", "Adj Close", "Volume", "Stock Splits"]].dropna(subset=["Close", "Adj Close"])
    if len(hist) < 260:
        return None

    # 액면분할 역적용: 과거 실제 미조정 주가 복원
    # Yahoo Close는 이후 분할로 나누어져 있으므로, t일 이후 발생한 모든 분할 배수를 곱해 원복
    splits = hist["Stock Splits"].replace(0.0, 1.0).fillna(1.0)
    # 미래 분할 누적곱 (t일 당일 분할은 이미 반영됐으므로 shift(-1) 후 역방향 cumprod)
    future_split_mult = splits.shift(-1).fillna(1.0).iloc[::-1].cumprod().iloc[::-1]
    unadj_close = hist["Close"] * future_split_mult

    df = pd.DataFrame(
        {
            "date": hist.index,
            "adj_close": hist["Adj Close"].values,
            "unadj_close": unadj_close.values,
            "volume": hist["Volume"].values,
        }
    ).sort_values("date")

# 공시일(filed <= date) 기준 가장 최근 발행주식수 매핑 (선행편향 0%)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    s_df = shares_df.rename(columns={"filed": "date"}).copy()
    s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[ns]")

    merged = pd.merge_asof(
        df,
        s_df,
        on="date",
        direction="backward",
    )
    merged["mcap_b"] = (merged["unadj_close"] * merged["shares"]) / 1e9
    merged["adv20"] = (merged["adj_close"] * merged["volume"]).rolling(20).mean()

    # 이평선 계산 (Adj Close 기준)
    for w in (5, 20, 120, 200):
        merged[f"sma{w}"] = merged["adj_close"].rolling(w).mean()

    # 익거래일(t+1) 진입 기준 미래 수익률 계산
    entry_px = merged["adj_close"].shift(-1)
    for h in HORIZONS:
        merged[f"fwd_{h}d"] = (merged["adj_close"].shift(-(1 + h)) / entry_px) - 1.0

    merged["ticker"] = sym
    return merged


def run_event_study(shares_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print(f"[2/4] yfinance 주가·분할 이력 다운로드 및 과거 시총 복원 중 ({len(shares_map)}종목)...")
    all_events = []
    date_fwd_sums = {h: {} for h in HORIZONS}
    date_fwd_cnts = {h: {} for h in HORIZONS}

    eval_start_dt = pd.Timestamp(EVAL_START)
    processed = 0

    for idx, (sym, s_df) in enumerate(shares_map.items(), start=1):
        panel = reconstruct_ticker_panel(sym, s_df)
        if panel is None:
            continue
        processed += 1

        # 동일 날짜 전체 유니버스 평균 수익률 누적 (Cross-Sectional Alpha 계산용)
        valid_base = panel[
            (panel["date"] >= eval_start_dt)
            & (panel["unadj_close"] >= MIN_PRICE_USD)
            & (panel["adv20"] >= MIN_ADV20_USD)
            & (panel["mcap_b"].notna())
        ]
        for h in HORIZONS:
            col = f"fwd_{h}d"
            sub = valid_base[["date", col]].dropna()
            for d, r in zip(sub["date"], sub[col]):
                date_fwd_sums[h][d] = date_fwd_sums[h].get(d, 0.0) + float(r)
                date_fwd_cnts[h][d] = date_fwd_cnts[h].get(d, 0) + 1

        # 6가지 이평선 상향 돌파 포착
        for fast, slow in CROSS_PAIRS:
            f_col, s_col = f"sma{fast}", f"sma{slow}"
            cross = (
                (panel[f_col].shift(1) <= panel[s_col].shift(1))
                & (panel[f_col] > panel[s_col])
                & (panel["date"] >= eval_start_dt)
                & (panel["unadj_close"] >= MIN_PRICE_USD)
                & (panel["adv20"] >= MIN_ADV20_USD)
                & (panel["mcap_b"] > 0.05)
                & (panel["mcap_b"] < 5000.0)  # 데이터 이상치 방어
            )
            hit_idxs = np.flatnonzero(cross.values)
            last_hit = -999
            for i in hit_idxs:
                if i - last_hit < COOLDOWN_DAYS:
                    continue
                last_hit = i
                row = panel.iloc[i]
                rec = {
                    "date": row["date"],
                    "ticker": sym,
                    "pair": f"{fast}x{slow}",
                    "mcap_b": float(row["mcap_b"]),
                    "above_sma200": bool(row["adj_close"] > row["sma200"]) if pd.notna(row["sma200"]) else False,
                    "cost": get_roundtrip_cost(float(row["mcap_b"])),
                }
                for h in HORIZONS:
                    rec[f"fwd_{h}d"] = float(row[f"fwd_{h}d"]) if pd.notna(row[f"fwd_{h}d"]) else np.nan
                all_events.append(rec)

        if idx % 100 == 0:
            print(f"    ... 주가·시총 처리 {idx}/{len(shares_map)} (유효 {processed}종목, 누적 이벤트 {len(all_events)}건)")

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise RuntimeError("포착된 돌파 이벤트가 없습니다.")

    # 동일 날짜 전체 유니버스 평균 수익률 대비 초과수익(Alpha) 계산
    for h in HORIZONS:
        univ_mean = {d: date_fwd_sums[h][d] / date_fwd_cnts[h][d] for d in date_fwd_sums[h] if date_fwd_cnts[h][d] >= 10}
        ev_df[f"alpha_{h}d"] = ev_df[f"fwd_{h}d"] - ev_df["date"].map(univ_mean)
        ev_df[f"net_{h}d"] = ev_df[f"fwd_{h}d"] - ev_df["cost"]

    ev_df["ym"] = ev_df["date"].dt.to_period("M").astype(str)
    ev_df["is_oos"] = ev_df["date"] >= pd.Timestamp(SPLIT_DATE)
    ev_df.to_csv(OUT_EVENTS_CSV, index=False, encoding="utf-8-sig")
    print(f"    -> 총 {len(ev_df):,}건 이벤트 추출 완료 ({OUT_EVENTS_CSV})")
    return ev_df


def calc_stats(sub: pd.DataFrame, h: int) -> dict:
    s = sub[[f"net_{h}d", f"alpha_{h}d", "ym", "is_oos"]].dropna()
    n = len(s)
    if n < 20:
        return {"n": n, "win": np.nan, "net_avg": np.nan, "alpha": np.nan, "t_stat": np.nan, "is_a": np.nan, "oos_a": np.nan}

    net_r = s[f"net_{h}d"]
    alp = s[f"alpha_{h}d"]
    # 월별 클러스터링 t-통계량
    m_alp = s.groupby("ym")[f"alpha_{h}d"].mean()
    t_stat = (m_alp.mean() / (m_alp.std(ddof=1) / np.sqrt(len(m_alp)))) if len(m_alp) >= 6 and m_alp.std(ddof=1) > 0 else np.nan

    is_a = s.loc[~s["is_oos"], f"alpha_{h}d"].mean() * 100.0
    oos_a = s.loc[s["is_oos"], f"alpha_{h}d"].mean() * 100.0
    return {
        "n": n,
        "win": round((net_r > 0).mean() * 100.0, 1),
        "net_avg": round(net_r.mean() * 100.0, 2),
        "alpha": round(alp.mean() * 100.0, 2),
        "t_stat": round(float(t_stat), 2) if pd.notna(t_stat) else np.nan,
        "is_a": round(float(is_a), 2) if pd.notna(is_a) else np.nan,
        "oos_a": round(float(oos_a), 2) if pd.notna(oos_a) else np.nan,
    }


def build_summary_and_html(ev_df: pd.DataFrame) -> None:
    print("[3/4] 6개 조합 × 시총 구간/컷오프 성과 매트릭스 집계 중...")
    rows = []
    # 각 조합의 대표 검증 보유기간 매핑
    primary_h = {"5x20": 20, "5x120": 60, "5x200": 60, "20x120": 60, "20x200": 120, "120x200": 120}

    for pair in [f"{f}x{s}" for f, s in CROSS_PAIRS]:
        h = primary_h[pair]
        p_df = ev_df[ev_df["pair"] == pair]
        for label, lo, hi in MCAP_BUCKETS:
            sub = p_df[(p_df["mcap_b"] >= lo) & (p_df["mcap_b"] < hi)]
            st = calc_stats(sub, h)
            rows.append({"type": "구간별", "pair": pair, "horizon": f"{h}D", "mcap_filter": label, **st})
        for cut in MCAP_CUTOFFS_B:
            sub = p_df[p_df["mcap_b"] >= cut]
            st = calc_stats(sub, h)
            rows.append({"type": "컷오프(이상)", "pair": pair, "horizon": f"{h}D", "mcap_filter": f">=${cut:g}B", **st})

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    # HTML 리포트 생성
    def render_table(df_part: pd.DataFrame) -> str:
        trs = []
        for r in df_part.itertuples():
            alp_cls = "pos" if (pd.notna(r.alpha) and r.alpha > 0) else "neg"
            t_cls = "pos" if (pd.notna(r.t_stat) and r.t_stat >= 2.0) else ""
            cons = "PASS" if (pd.notna(r.is_a) and pd.notna(r.oos_a) and r.is_a > 0 and r.oos_a > 0 and pd.notna(r.t_stat) and r.t_stat >= 1.8) else "-"
            trs.append(
                f"<tr><td><b>{r.pair}</b></td><td>{r.horizon}</td><td>{r.mcap_filter}</td>"
                f"<td>{r.n:,}</td><td>{r.win if pd.notna(r.win) else '-'}%</td>"
                f"<td>{r.net_avg:+.2f}%</td><td class='{alp_cls}'>{r.alpha:+.2f}%</td>"
                f"<td class='{t_cls}'>{r.t_stat if pd.notna(r.t_stat) else '-'}</td>"
                f"<td>{r.is_a:+.2f}% / {r.oos_a:+.2f}%</td><td class='pos'>{cons}</td></tr>"
                if pd.notna(r.net_avg)
                else f"<tr><td><b>{r.pair}</b></td><td>{r.horizon}</td><td>{r.mcap_filter}</td><td>{r.n}</td><td colspan='6'>표본 부족</td></tr>"
            )
        return "".join(trs)

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    html_str = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>미국주식 6종 이평선 돌파 × 과거 시총 백테스트</title>
<style>
body{{background:#191919;color:#e6e6e6;font-family:-apple-system,sans-serif;padding:14px;font-size:12px}}
h2{{font-size:15px;margin-bottom:4px}} .meta{{color:#8b949e;margin-bottom:12px;font-size:11px}}
h3{{font-size:13px;color:#ffa657;margin:16px 0 6px}}
table{{width:100%;border-collapse:collapse;background:#202020;border:1px solid #2e2e2e}}
th,td{{padding:6px 8px;border-bottom:1px solid #2b2b2b;text-align:right;font-variant-numeric:tabular-nums}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}} th{{background:#1a1a1a;color:#8b949e}}
.pos{{color:#3fb950;font-weight:700}} .neg{{color:#f85149}}
</style></head><body>
<h2>미국주식 6종 이평선 돌파 × SEC 정밀 시총 복원 백테스트 (2016~2026)</h2>
<div class="meta">Updated: {now_str} | 총 이벤트: {len(ev_df):,}건 | 익거래일(t+1) 진입 · 시총별 차등 비용(20~60bps) · 월별 클러스터링 t-값</div>
<h3>1. 시총 구간별(Bucket) 성과 — 어느 체급에서 돌파가 먹히는가?</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>시총 구간</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>초과수익(Alpha)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["type"] == "구간별"])}</tbody></table>
<h3>2. 시총 컷오프(이상) 성과 — 자동화 스캐너 기준점 탐색</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>시총 기준</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>초과수익(Alpha)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["type"] == "컷오프(이상)"])}</tbody></table>
</body></html>"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    print(f"[4/4] 완료! 리포트: {OUT_HTML.resolve()} | 요약 CSV: {OUT_SUMMARY_CSV.resolve()}")


if __name__ == "__main__":
    univ = fetch_stratified_universe()
    s_map = collect_all_shares(univ)
    events = run_event_study(s_map)
    build_summary_and_html(events)
