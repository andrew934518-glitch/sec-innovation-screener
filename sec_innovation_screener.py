import html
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
    raise RuntimeError(
        "SEC_USER_AGENT 환경변수가 비어 있습니다. .env 또는 GitHub Secrets에 등록해 주세요."
    )

MAX_UNIVERSE_SCAN = 2500    # SEC company_tickers.json 상위 스캔 종목 수 (2,500종목 확장)
YF_BATCH_SIZE = 300         # yfinance 분할 다운로드 배치 크기 (차단·타임아웃 방지)
MIN_PRICE = 5.0             # 최소 주가 ($)
MIN_ADV_USD = 20_000_000    # 최소 20일 평균 일거래대금 ($20M)
MAX_DD_FROM_HIGH = -20.0    # 52주 신고가 대비 최대 허용 낙폭 (%)

# 펀더멘털 모멘텀 하드 게이트
MIN_REV_YOY = 15.0          # 최근 분기 매출 YoY 성장률 최소치 (%)
MIN_REV_ACCEL = 0.0         # 매출 성장 가속도 (최근 YoY - 직전 YoY > 0%p)
MIN_RULE_OF_40 = 35.0       # Rule of 40 (매출 YoY + FCF마진 또는 OPM)
REQUIRE_OCF_POS = True      # 최근 4분기(TTM) 영업현금흐름 흑자 필수

CACHE_FILE = Path("sec_fundamentals_cache.json")
CACHE_TTL_DAYS = 7          # SEC 재무 캐시 유지 기간 (일)
OUT_CSV = Path("innovation_screener_top25.csv")
OUT_HTML = Path("docs/innovation_screener.html")

KST = timezone(timedelta(hours=9))
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}

# US-GAAP + IFRS(외국계 ADR) 회계 태그 폴백 우선순위
TAGS = {
    "rev": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("ifrs-full", "Revenue"),
        ("ifrs-full", "RevenueFromContractsWithCustomers"),
    ],
    "gp": [
        ("us-gaap", "GrossProfit"),
        ("ifrs-full", "GrossProfit"),
    ],
    "cogs": [
        ("us-gaap", "CostOfGoodsAndServicesSold"),
        ("us-gaap", "CostOfRevenue"),
        ("us-gaap", "CostOfGoodsSold"),
        ("ifrs-full", "CostOfSales"),
    ],
    "opinc": [
        ("us-gaap", "OperatingIncomeLoss"),
        ("ifrs-full", "ProfitLossFromOperatingActivities"),
    ],
    "rd": [
        ("us-gaap", "ResearchAndDevelopmentExpense"),
        ("us-gaap", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
        ("ifrs-full", "ResearchAndDevelopmentExpense"),
    ],
    "ocf": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ],
}

VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "6-K")


def fetch_sec_universe(limit: int = MAX_UNIVERSE_SCAN) -> dict[str, dict]:
    res = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=SEC_HEADERS,
        timeout=20,
    )
    res.raise_for_status()
    raw = res.json()

    universe: dict[str, dict] = {}
    for item in raw.values():
        ticker = str(item.get("ticker", "")).strip().upper()
        if not ticker or len(ticker) > 5:
            continue
        if any(ch in ticker for ch in (".", "/", "$")) and ticker != "BRK-B":
            continue
        if ticker in universe:
            continue
        universe[ticker] = {
            "cik": str(item["cik_str"]).zfill(10),
            "title": str(item.get("title", "")).strip(),
        }
        if len(universe) >= limit:
            break
    return universe


def prefilter_price_trend(tickers: list[str]) -> pd.DataFrame:
    """1단계: yfinance 300종목 배치 다운로드로 유동성 + 200일선 + 52주 신고가 근접 종목 필터."""
    print(f"[1/3] yfinance 가격·추세 배치 조회 중 (총 {len(tickers)}종목 · 배치 {YF_BATCH_SIZE})...")
    rows = []

    for start_i in range(0, len(tickers), YF_BATCH_SIZE):
        batch = tickers[start_i : start_i + YF_BATCH_SIZE]
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"    [WARN] 배치 {start_i}~{start_i + len(batch)} 실패: {e}")
            time.sleep(2.0)
            continue

        if raw is None or raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw["Close"]
            vol_df = raw["Volume"]
        else:
            sym0 = batch[0]
            close_df = pd.DataFrame({sym0: raw["Close"]})
            vol_df = pd.DataFrame({sym0: raw["Volume"]})

        for sym in batch:
            if sym not in close_df.columns or sym not in vol_df.columns:
                continue
            px = close_df[sym].dropna()
            vl = vol_df[sym].reindex(px.index).fillna(0.0)
            if len(px) < 210:
                continue

            last_px = float(px.iloc[-1])
            sma200 = float(px.iloc[-200:].mean())
            high52 = float(px.iloc[-252:].max()) if len(px) >= 252 else float(px.max())
            adv20 = float((px.iloc[-20:] * vl.iloc[-20:]).mean())

            if last_px < MIN_PRICE or adv20 < MIN_ADV_USD:
                continue

            dist_high = (last_px / high52 - 1.0) * 100.0 if high52 > 0 else -100.0
            vs_sma200 = (last_px / sma200 - 1.0) * 100.0 if sma200 > 0 else -100.0
            ret_6m = (last_px / float(px.iloc[-126]) - 1.0) * 100.0 if len(px) >= 126 else 0.0
            ret_12m = (last_px / float(px.iloc[-252]) - 1.0) * 100.0 if len(px) >= 252 else ret_6m

            if last_px > sma200 and dist_high >= MAX_DD_FROM_HIGH:
                rows.append(
                    {
                        "ticker": sym,
                        "price": round(last_px, 2),
                        "adv_m": round(adv20 / 1e6, 1),
                        "vs_sma200": round(vs_sma200, 1),
                        "dist_52w": round(dist_high, 1),
                        "ret_6m": round(ret_6m, 1),
                        "ret_12m": round(ret_12m, 1),
                    }
                )

        if start_i + YF_BATCH_SIZE < len(tickers):
            time.sleep(0.8)

    df = pd.DataFrame(rows)
    print(f"    -> 유동성+상승추세 통과: {len(df)}종목")
    return df


def _parse_date(s: str) -> date | None:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _pick_currency_units(units_dict: dict) -> list[dict] | None:
    """USD 우선 선택, 없으면(외국계 IFRS ADR) 가장 레코드가 많은 화폐 단위 선택."""
    if not units_dict:
        return None
    if "USD" in units_dict and units_dict["USD"]:
        return units_dict["USD"]
    best_unit = max(
        ((k, v) for k, v in units_dict.items() if isinstance(v, list) and k != "shares"),
        key=lambda kv: len(kv[1]),
        default=(None, None),
    )
    return best_unit[1]


def extract_quarterly_series(
    facts_root: dict, tag_candidates: list[tuple[str, str]]
) -> tuple[dict[date, float], str]:
    chosen_units = None
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if node:
            u = _pick_currency_units(node.get("units", {}))
            if u:
                chosen_units = u
                break
    if not chosen_units:
        return {}, ""

    period_map: dict[tuple[date, date], tuple[str, float]] = {}
    latest_filed = ""

    for rec in chosen_units:
        form = rec.get("form", "")
        if form not in VALID_FORMS:
            continue
        st = _parse_date(str(rec.get("start", "")))
        en = _parse_date(str(rec.get("end", "")))
        filed = str(rec.get("filed", ""))
        val = rec.get("val")
        if not st or not en or val is None:
            continue
        days = (en - st).days
        if days < 70 or days > 385:
            continue

        key = (st, en)
        if key not in period_map or filed > period_map[key][0]:
            period_map[key] = (filed, float(val))
        if filed > latest_filed:
            latest_filed = filed

    standalone: dict[date, tuple[str, float]] = {}
    cumulative: list[tuple[date, date, str, float]] = []

    for (st, en), (filed, val) in period_map.items():
        days = (en - st).days
        if 75 <= days <= 105:
            if en not in standalone or filed > standalone[en][0]:
                standalone[en] = (filed, val)
        elif 160 <= days <= 385:
            cumulative.append((st, en, filed, val))

    all_by_start: list[tuple[date, date, str, float]] = [
        (st, en, filed, val) for (st, en), (filed, val) in period_map.items()
    ]
    all_by_start.sort(key=lambda x: (x[0], x[1]))

    for st2, en2, f2, v2 in cumulative:
        if en2 in standalone:
            continue
        best_prev = None
        for st1, en1, f1, v1 in all_by_start:
            if abs((st2 - st1).days) <= 5 and 75 <= (en2 - en1).days <= 105:
                if best_prev is None or f1 > best_prev[0]:
                    best_prev = (f1, v1)
        if best_prev is not None:
            standalone[en2] = (f2, v2 - best_prev[1])

    return {en: val for en, (_, val) in standalone.items()}, latest_filed


def find_yoy_value(series: dict[date, float], target_end: date) -> float | None:
    best_diff = 999
    best_val = None
    for d, v in series.items():
        diff = (target_end - d).days
        if 350 <= diff <= 380 and abs(diff - 365) < best_diff:
            best_diff = abs(diff - 365)
            best_val = v
    return best_val


def parse_sec_fundamentals(cik: str) -> dict | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    res = requests.get(url, headers=SEC_HEADERS, timeout=20)
    if res.status_code != 200:
        return None

    data = res.json()
    facts_root = data.get("facts", {})
    if not facts_root:
        return None

    rev, latest_filed = extract_quarterly_series(facts_root, TAGS["rev"])
    if len(rev) < 6:
        return None

    dates = sorted(rev.keys())
    q0, q1 = dates[-1], dates[-2]
    if (date.today() - q0).days > 200:
        return None

    r0 = rev[q0]
    r0_prev_yr = find_yoy_value(rev, q0)
    r1 = rev[q1]
    r1_prev_yr = find_yoy_value(rev, q1)
    if not r0_prev_yr or not r1_prev_yr or r0_prev_yr <= 0 or r1_prev_yr <= 0:
        return None

    rev_yoy_now = (r0 / r0_prev_yr - 1.0) * 100.0
    rev_yoy_prev = (r1 / r1_prev_yr - 1.0) * 100.0
    rev_accel = rev_yoy_now - rev_yoy_prev

    gp, _ = extract_quarterly_series(facts_root, TAGS["gp"])
    if q0 not in gp:
        cogs, _ = extract_quarterly_series(facts_root, TAGS["cogs"])
        for d in dates[-8:]:
            if d in rev and d in cogs:
                gp[d] = rev[d] - cogs[d]

    gpm_now = (gp[q0] / r0 * 100.0) if (q0 in gp and r0 > 0) else None
    gp_yoy = find_yoy_value(gp, q0)
    gpm_delta = (
        gpm_now - (gp_yoy / r0_prev_yr * 100.0)
        if (gpm_now is not None and gp_yoy is not None)
        else None
    )

    opinc, _ = extract_quarterly_series(facts_root, TAGS["opinc"])
    opm_now = (opinc[q0] / r0 * 100.0) if (q0 in opinc and r0 > 0) else None
    op_yoy = find_yoy_value(opinc, q0)
    opm_delta = (
        opm_now - (op_yoy / r0_prev_yr * 100.0)
        if (opm_now is not None and op_yoy is not None)
        else None
    )

    last4 = dates[-4:]
    ttm_rev = sum(rev[d] for d in last4)
    ocf, _ = extract_quarterly_series(facts_root, TAGS["ocf"])
    capex, _ = extract_quarterly_series(facts_root, TAGS["capex"])
    rd, _ = extract_quarterly_series(facts_root, TAGS["rd"])

    ocf_vals = [ocf[d] for d in last4 if d in ocf]
    ttm_ocf = sum(ocf_vals) if len(ocf_vals) == 4 else None

    capex_vals = [abs(capex[d]) for d in last4 if d in capex]
    ttm_fcf = (ttm_ocf - sum(capex_vals)) if (ttm_ocf is not None and len(capex_vals) >= 3) else ttm_ocf
    fcf_margin = (ttm_fcf / ttm_rev * 100.0) if (ttm_fcf is not None and ttm_rev > 0) else None

    rd_vals = [rd[d] for d in last4 if d in rd]
    rd_ratio = (sum(rd_vals) / ttm_rev * 100.0) if (rd_vals and ttm_rev > 0) else 0.0

    profit_m = fcf_margin if fcf_margin is not None else (opm_now if opm_now is not None else 0.0)
    rule_of_40 = rev_yoy_now + profit_m

    return {
        "q_end": q0.isoformat(),
        "filed": latest_filed,
        "ttm_rev_b": round(ttm_rev / 1e9, 2),
        "rev_yoy": round(rev_yoy_now, 1),
        "rev_yoy_prev": round(rev_yoy_prev, 1),
        "rev_accel": round(rev_accel, 1),
        "gpm": round(gpm_now, 1) if gpm_now is not None else None,
        "gpm_delta": round(gpm_delta, 1) if gpm_delta is not None else None,
        "opm": round(opm_now, 1) if opm_now is not None else None,
        "opm_delta": round(opm_delta, 1) if opm_delta is not None else None,
        "ttm_ocf_m": round(ttm_ocf / 1e6, 1) if ttm_ocf is not None else None,
        "fcf_margin": round(fcf_margin, 1) if fcf_margin is not None else None,
        "rd_ratio": round(rd_ratio, 1),
        "rule_of_40": round(rule_of_40, 1),
    }


def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def zscore_clip(s: pd.Series, cap: float = 3.0) -> pd.Series:
    s_clean = s.astype(float).replace([np.inf, -np.inf], np.nan)
    mean_v = s_clean.mean()
    std_v = s_clean.std()
    if pd.isna(std_v) or std_v < 1e-9:
        return pd.Series(0.0, index=s.index)
    return ((s_clean.fillna(mean_v) - mean_v) / std_v).clip(-cap, cap)


def build_html_report(
    passed_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    stats: dict,
    now_str: str,
) -> str:
    def render_rows(df: pd.DataFrame, limit: int) -> str:
        if df.empty:
            return "<tr><td colspan='13' style='text-align:center;color:#8b949e;padding:12px;'>조건을 만족하는 종목이 없습니다.</td></tr>"
        out = []
        for idx, r in enumerate(df.head(limit).itertuples(), start=1):
            gpm_s = f"{r.gpm:.1f}%" if pd.notna(r.gpm) else "-"
            gd_s = f"{r.gpm_delta:+.1f}%p" if pd.notna(r.gpm_delta) else "-"
            opm_s = f"{r.opm:.1f}%" if pd.notna(r.opm) else "-"
            od_s = f"{r.opm_delta:+.1f}%p" if pd.notna(r.opm_delta) else "-"
            fcf_s = f"{r.fcf_margin:.1f}%" if pd.notna(r.fcf_margin) else "-"
            rd_s = f"{r.rd_ratio:.1f}%" if r.rd_ratio > 0 else "-"
            r40_cls = "pos" if r.rule_of_40 >= 40 else "ok"
            acc_cls = "pos" if r.rev_accel > 0 else "warn"
            out.append(
                f"<tr>"
                f"<td class='rank'>{idx}</td>"
                f"<td><b>{html.escape(str(r.ticker))}</b></td>"
                f"<td class='clip' title='{html.escape(str(r.title))}'>{html.escape(str(r.title))}</td>"
                f"<td class='org'>{r.score:+.2f}</td>"
                f"<td class='pos'>{r.rev_yoy:+.1f}%</td>"
                f"<td class='{acc_cls}'>{r.rev_accel:+.1f}%p</td>"
                f"<td>{gpm_s} <span class='sub'>({gd_s})</span></td>"
                f"<td>{opm_s} <span class='sub'>({od_s})</span></td>"
                f"<td class='{r40_cls}'>{r.rule_of_40:.1f}</td>"
                f"<td>{fcf_s}</td>"
                f"<td>{rd_s}</td>"
                f"<td>{r.ret_6m:+.1f}% <span class='sub'>({r.dist_52w:.1f}%)</span></td>"
                f"<td class='sub'>{r.filed}</td>"
                f"</tr>"
            )
        return "".join(out)

    template = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SEC EDGAR 펀더멘털 모멘텀 · 혁신 수혜주 스크리너</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 6px;
  }
  .card { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 10px 14px; }
  .header-row {
    display: flex; justify-content: space-between; align-items: flex-start;
    gap: 10px; flex-wrap: wrap; margin-bottom: 6px;
  }
  h2 { font-size: 13.5px; color: #f3f3f3; margin-bottom: 2px; }
  .meta { font-size: 10px; color: #8b949e; }
  .tabs { display: flex; gap: 5px; }
  .tab-btn {
    background: #191919; color: #8b949e; border: 1px solid #303030;
    border-radius: 6px; padding: 5px 10px; font-size: 10.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }
  .tab-btn:hover { color: #e6e6e6; border-color: #484f58; }
  .tab-btn.active {
    background: #16261d; color: #3fb950; border-color: #2ea043;
  }
  .tab-btn.watch.active {
    background: #2b2113; color: #ffa657; border-color: #d29922;
  }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
  .pill { font-size: 9.8px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 700; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 700; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .section-sub { font-size: 10.5px; font-weight: 700; color: #ffa657; margin-bottom: 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.2px; }
  th, td { padding: 3.8px 5px; border-bottom: 1px solid #282828; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.25; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 5px 5px; }
  tr:hover { background: #262626; }
  .rank { color: #8b949e; width: 28px; }
  .clip { max-width: 175px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.2px; }
  .note { margin-top: 7px; font-size: 9.5px; color: #8b949e; line-height: 1.45; }
</style>
</head>
<body>
<div class="card">
  <div class="header-row">
    <div>
      <h2>SEC EDGAR 펀더멘털 모멘텀 스크리너 — 구조적 성장·혁신 수혜주 발굴</h2>
      <div class="meta">데이터: 미국 SEC XBRL 공식 공시(US-GAAP + IFRS) + yfinance 추세 | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-strict', this)">핵심 통과 Top 25 (__GATE_CNT__)</button>
      <button class="tab-btn watch" onclick="switchTab('tab-watch', this)">차선 후보 Top 15 (__WATCH_CNT__)</button>
    </div>
  </div>

  <div class="pills">
    <span class="pill">스캔 풀: __SCANNED__종목</span>
    <span class="pill blue">추세+유동성 통과: __TREND__종목</span>
    <span class="pill">SEC 재무 추출: __PARSED__종목</span>
    <span class="pill ok">핵심 게이트 통과: __GATE_CNT__종목</span>
  </div>

  <div id="tab-strict" class="tab-panel active">
    <div class="section-sub">핵심 혁신 성장 게이트 (매출 YoY ≥ __MIN_REV__% · 성장 가속 · 마진 확장 · OCF 흑자 · Rule of 40 ≥ __MIN_R40__)</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>종합점수</th>
          <th>매출 YoY</th><th>가속도</th><th>GPM (YoY)</th><th>OPM (YoY)</th>
          <th>Rule40</th><th>FCF마진</th><th>R&amp;D비중</th><th>6M수익 (고점대비)</th><th>최근공시일</th>
        </tr>
      </thead>
      <tbody>__STRICT_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-watch" class="tab-panel">
    <div class="section-sub">차선 관찰 후보 (추세·매출 YoY ≥ 12%·OCF 흑자·Rule of 40 ≥ 25 충족 · 가속도/마진 일부 완화)</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>종합점수</th>
          <th>매출 YoY</th><th>가속도</th><th>GPM (YoY)</th><th>OPM (YoY)</th>
          <th>Rule40</th><th>FCF마진</th><th>R&amp;D비중</th><th>6M수익 (고점대비)</th><th>최근공시일</th>
        </tr>
      </thead>
      <tbody>__WATCH_ROWS__</tbody>
    </table>
  </div>

  <div class="note">
    * <b>종합점수:</b> 매출 가속도(30%) + 매출 성장률(20%) + 마진 확장폭(20%) + Rule of 40(15%) + 6개월 추세·52주 신고가 근접도(15%) Z-Score 합산.
    &nbsp;|&nbsp; <b>운용 원칙:</b> 초기 동일비중 진입 후 분기 매출 가속 둔화·마진 꺾임 또는 200일선 이탈/고점 대비 -20~25% 트레일링 스톱 전까지 보유(Let Winners Run).
  </div>
</div>
<script>
function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(function(p) { p.classList.remove('active'); });
  document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}
</script>
</body>
</html>
"""

    return (
        template.replace("__NOW__", now_str)
        .replace("__SCANNED__", str(stats["scanned"]))
        .replace("__TREND__", str(stats["trend_passed"]))
        .replace("__PARSED__", str(stats["sec_parsed"]))
        .replace("__GATE_CNT__", str(stats["gate_passed"]))
        .replace("__WATCH_CNT__", str(len(watchlist_df)))
        .replace("__MIN_REV__", f"{MIN_REV_YOY:.0f}")
        .replace("__MIN_R40__", f"{MIN_RULE_OF_40:.0f}")
        .replace("__STRICT_ROWS__", render_rows(passed_df, 25))
        .replace("__WATCH_ROWS__", render_rows(watchlist_df, 15))
    )


def main() -> None:
    print("[INFO] User-Agent 설정 확인 완료 (이메일 보호 모드)")
    universe = fetch_sec_universe(MAX_UNIVERSE_SCAN)
    trend_df = prefilter_price_trend(list(universe.keys()))
    if trend_df.empty:
        raise RuntimeError("1차 추세 필터를 통과한 종목이 없습니다.")

    cache = load_cache()
    today_iso = date.today().isoformat()
    cutoff_iso = (date.today() - timedelta(days=CACHE_TTL_DAYS)).isoformat()

    print(f"[2/3] SEC EDGAR XBRL 재무 조회 중 ({len(trend_df)}종목 · 캐시 TTL {CACHE_TTL_DAYS}일)...")
    records = []
    api_calls = 0

    for row in trend_df.itertuples():
        sym = row.ticker
        meta = universe[sym]
        cached = cache.get(sym)

        if cached and cached.get("cached_at", "") >= cutoff_iso:
            f_data = cached.get("data")
        else:
            try:
                f_data = parse_sec_fundamentals(meta["cik"])
                api_calls += 1
                cache[sym] = {"cached_at": today_iso, "data": f_data}
                time.sleep(0.12)
            except Exception as e:
                print(f"    [WARN] {sym} 조회 실패: {e}")
                f_data = None
                time.sleep(0.25)

        if not f_data:
            continue

        merged = {
            "ticker": sym,
            "title": meta["title"],
            "price": row.price,
            "adv_m": row.adv_m,
            "vs_sma200": row.vs_sma200,
            "dist_52w": row.dist_52w,
            "ret_6m": row.ret_6m,
            "ret_12m": row.ret_12m,
            **f_data,
        }
        records.append(merged)

    save_cache(cache)
    print(f"    -> 완료 (신규 SEC API 호출 {api_calls}건 · 재무 분석 성공 {len(records)}종목)")

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("SEC 재무 데이터를 파싱한 종목이 없습니다.")

    df["margin_exp"] = df[["gpm_delta", "opm_delta"]].mean(axis=1).fillna(0.0)
    df["trend_raw"] = 0.6 * df["ret_6m"] + 0.4 * (100.0 + df["dist_52w"])

    df["score"] = (
        0.30 * zscore_clip(df["rev_accel"])
        + 0.20 * zscore_clip(df["rev_yoy"])
        + 0.20 * zscore_clip(df["margin_exp"])
        + 0.15 * zscore_clip(df["rule_of_40"])
        + 0.15 * zscore_clip(df["trend_raw"])
    ).round(2)

    ocf_ok = (df["ttm_ocf_m"].fillna(-1) > 0) if REQUIRE_OCF_POS else True
    margin_ok = (df["gpm_delta"].fillna(-99) > 0) | (df["opm_delta"].fillna(-99) > 0)

    strict_mask = (
        (df["rev_yoy"] >= MIN_REV_YOY)
        & (df["rev_accel"] > MIN_REV_ACCEL)
        & margin_ok
        & ocf_ok
        & (df["rule_of_40"] >= MIN_RULE_OF_40)
    )
    watch_mask = (
        (~strict_mask)
        & (df["rev_yoy"] >= 12.0)
        & ocf_ok
        & (df["rule_of_40"] >= 25.0)
    )

    passed_df = df[strict_mask].sort_values("score", ascending=False).reset_index(drop=True)
    watchlist_df = df[watch_mask].sort_values("score", ascending=False).reset_index(drop=True)

    passed_df.head(25).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    stats = {
        "scanned": len(universe),
        "trend_passed": len(trend_df),
        "sec_parsed": len(df),
        "gate_passed": len(passed_df),
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html_report(passed_df, watchlist_df, stats, now_str), encoding="utf-8")

    print("\n[3/3] 생성 완료!")
    print(f" - CSV  : {OUT_CSV.resolve()}")
    print(f" - HTML : {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
