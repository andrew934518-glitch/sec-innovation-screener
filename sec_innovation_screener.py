import html
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

try:
    from edgar import Company as EdgarCompany
    from edgar import set_identity as edgar_set_identity

    HAS_EDGARTOOLS = True
except ImportError:
    HAS_EDGARTOOLS = False

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
load_dotenv()

# ======================== 설정값 ========================
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    raise RuntimeError(
        "SEC_USER_AGENT 환경변수가 비어 있습니다. .env 또는 GitHub Secrets에 등록해 주세요."
    )

if HAS_EDGARTOOLS:
    edgar_set_identity(SEC_USER_AGENT)

MAX_UNIVERSE_SCAN = 2500      # SEC 상위 스캔 종목 수
YF_BATCH_SIZE = 300           # yfinance 분할 다운로드 배치 크기
MIN_PRICE = 5.0               # 최소 주가 ($)
MIN_ADV_USD = 20_000_000      # 최소 20일 평균 일거래대금 ($20M)
MAX_DD_FROM_HIGH = -20.0      # 52주 신고가 대비 최대 허용 낙폭 (%)

# 핵심 혁신 성장 하드 게이트
MIN_REV_YOY = 15.0            # 최근 분기 매출 YoY 최소치 (%)
MIN_REV_ACCEL = 0.0           # 매출 성장 가속도 (> 0%p)
MIN_RULE_OF_40 = 35.0         # Rule of 40 최소치
REQUIRE_OCF_POS = True        # 최근 4분기(TTM) 영업현금흐름 흑자 필수

# 역발상(Inversion) 4중 폭락·부실 배제 기준
MAX_ASSET_YOY_ABS = 35.0      # 총자산 YoY > 35% 이면서
MAX_ASSET_OVER_REV = 15.0     # 총자산 YoY > 매출 YoY + 15%p 시 배제
MAX_SLOAN_ACCRUAL = 0.08      # (TTM 순이익 - TTM OCF) / 총자산 > 0.08 시 배제
MAX_SHARE_DILUTION = 5.0      # 희석주식수 YoY > 5.0% 시 배제 (분할 왜곡은 별도 방어)
MIN_INTEREST_COVERAGE = 3.0   # 이자보상배율 < 3.0x 시 배제 (이자비용이 매출 0.5% 이상일 때)

EXCLUDE_SECTORS = {"Financial Services", "Real Estate"}
MAX_PER_SECTOR = 4            # Top 25 / 차선 Top 15 동일 섹터 최대 편입 수
EDGAR_OVERLAY_TOP_N = 35      # edgartools(Form 4 + MD&A) 정밀 스캔 대상 상위 종목 수
FORM4_LOOKBACK_DAYS = 90      # Form 4 내부자 매매 조회 기간 (일)

SECTOR_KR = {
    "Technology": "테크",
    "Industrials": "산업재",
    "Basic Materials": "소재",
    "Healthcare": "헬스",
    "Energy": "에너지",
    "Consumer Cyclical": "경기소비",
    "Consumer Defensive": "필수소비",
    "Utilities": "유틸",
    "Communication Services": "통신",
}

CACHE_FILE = Path("sec_fundamentals_cache_v2.json")
OVERLAY_CACHE_FILE = Path("sec_edgartools_overlay_cache.json")
BOTTLENECK_CSV = Path("bottleneck_value_top25.csv")
BOTTLENECK_CACHE_FILE = Path("sec_bottleneck_cache.json")

CACHE_TTL_DAYS = 7
SECTOR_CACHE_TTL_DAYS = 30
OVERLAY_TTL_DAYS = 7

OUT_CSV = Path("innovation_screener_top25.csv")
OUT_HTML = Path("docs/innovation_screener.html")

KST = timezone(timedelta(hours=9))
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "6-K")

# 기간(Duration) 회계 태그 우선순위 (US-GAAP + IFRS)
DURATION_TAGS = {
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
    "netinc": [
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("ifrs-full", "ProfitLoss"),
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
    "int_exp": [
        ("us-gaap", "InterestExpense"),
        ("us-gaap", "InterestExpenseDebt"),
        ("us-gaap", "InterestAndDebtExpense"),
        ("ifrs-full", "FinanceCosts"),
    ],
}

INSTANT_TAGS = {
    "assets": [
        ("us-gaap", "Assets"),
        ("ifrs-full", "Assets"),
    ],
}

SHARES_TAGS = [
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ("ifrs-full", "AdjustedWeightedAverageShares"),
    ("ifrs-full", "WeightedAverageShares"),
]

# MD&A 선행 텍스트 키워드 (긍정 수요·병목 vs 부정 리스크)
MDA_BULL_PATTERNS = [
    r"\bbacklog\b",
    r"capacity constraint",
    r"pricing power",
    r"raised guidance",
    r"strong demand",
    r"accelerating demand",
    r"record (?:orders|revenue|backlog)",
    r"\bshortage\b",
    r"lead time",
    r"outperform(?:ed|ing)",
]

MDA_BEAR_PATTERNS = [
    r"softening demand",
    r"inventory write[-\s]?down",
    r"margin pressure",
    r"excess inventory",
    r"\bheadwind",
    r"restructuring",
    r"\bimpairment\b",
    r"lowered guidance",
    r"slower demand",
]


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
    """1단계: yfinance 배치 다운로드로 유동성 + 200일선 + 52주 신고가 근접 필터."""
    print(f"[1/4] yfinance 가격·추세 배치 조회 중 (총 {len(tickers)}종목 · 배치 {YF_BATCH_SIZE})...")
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
            px = close_df[sym]
            vl = vol_df[sym]
            if isinstance(px, pd.DataFrame):
                px = px.iloc[:, 0]
            if isinstance(vl, pd.DataFrame):
                vl = vl.iloc[:, 0]
            px = px.dropna()
            vl = vl.reindex(px.index).fillna(0.0)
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
            time.sleep(0.7)

    df = pd.DataFrame(rows)
    print(f"    -> 유동성+상승추세 통과: {len(df)}종목")
    return df


def _parse_date(s: str) -> date | None:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _pick_currency_units(units_dict: dict) -> list[dict] | None:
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


def find_nearest_date(series: dict[date, float], target: date, max_days: int = 20) -> date | None:
    best_d = None
    best_diff = max_days + 1
    for d in series.keys():
        diff = abs((d - target).days)
        if diff < best_diff:
            best_diff = diff
            best_d = d
    return best_d


def find_yoy_value(series: dict[date, float], target_end: date) -> float | None:
    best_diff = 999
    best_val = None
    for d, v in series.items():
        diff = (target_end - d).days
        if 345 <= diff <= 385 and abs(diff - 365) < best_diff:
            best_diff = abs(diff - 365)
            best_val = v
    return best_val


def extract_quarterly_series(
    facts_root: dict,
    tag_candidates: list[tuple[str, str]],
    unit_mode: str = "currency",
) -> tuple[dict[date, float], str]:
    """단일 태그 기준 단독 분기 시계열 복원 (화폐 또는 shares 단위)."""
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            continue
        units_dict = node.get("units", {})
        if unit_mode == "shares":
            chosen_units = units_dict.get("shares")
        else:
            chosen_units = _pick_currency_units(units_dict)
        if not chosen_units:
            continue

        period_map: dict[tuple[date, date], tuple[str, float]] = {}
        latest_filed = ""

        for rec in chosen_units:
            if rec.get("form", "") not in VALID_FORMS:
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

        if not period_map:
            continue

        standalone: dict[date, tuple[str, float]] = {}
        cumulative: list[tuple[date, date, str, float]] = []

        for (st, en), (filed, val) in period_map.items():
            days = (en - st).days
            if 75 <= days <= 105:
                if en not in standalone or filed > standalone[en][0]:
                    standalone[en] = (filed, val)
            elif 160 <= days <= 385 and unit_mode != "shares":
                cumulative.append((st, en, filed, val))

        if unit_mode != "shares":
            all_by_start = sorted(
                ((st, en, filed, val) for (st, en), (filed, val) in period_map.items()),
                key=lambda x: (x[0], x[1]),
            )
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

        if len(standalone) >= 2:
            return {en: val for en, (_, val) in standalone.items()}, latest_filed

    return {}, ""


def extract_instant_series(
    facts_root: dict,
    tag_candidates: list[tuple[str, str]],
    target_end: date,
) -> dict[date, float]:
    """시점 항목(총자산 등 대차대조표) 추출."""
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            continue
        chosen_units = _pick_currency_units(node.get("units", {}))
        if not chosen_units:
            continue

        by_end: dict[date, tuple[str, float]] = {}
        for rec in chosen_units:
            if rec.get("form", "") not in VALID_FORMS:
                continue
            if rec.get("start"):
                continue
            en = _parse_date(str(rec.get("end", "")))
            filed = str(rec.get("filed", ""))
            val = rec.get("val")
            if not en or val is None:
                continue
            if en not in by_end or filed > by_end[en][0]:
                by_end[en] = (filed, float(val))

        if len(by_end) < 2:
            continue
        series = {en: val for en, (_, val) in by_end.items()}
        if find_nearest_date(series, target_end, max_days=25) is not None:
            return series

    return {}


def parse_sec_fundamentals(cik: str) -> dict | None:
    """SEC XBRL에서 성장·마진·현금흐름 + 역발상 4중 배제 지표(자산/발생액/희석/이자보상) 추출."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    res = requests.get(url, headers=SEC_HEADERS, timeout=20)
    if res.status_code != 200:
        return None

    facts_root = res.json().get("facts", {})
    if not facts_root:
        return None

    rev, latest_filed = extract_quarterly_series(facts_root, DURATION_TAGS["rev"])
    if len(rev) < 6:
        return None

    dates = sorted(rev.keys())
    q0, q1 = dates[-1], dates[-2]
    if (date.today() - q0).days > 210:
        return None

    r0 = rev[q0]
    r0_prev_yr = find_yoy_value(rev, q0)
    r1 = rev[q1]
    r1_prev_yr = find_yoy_value(rev, q1)
    if not r0_prev_yr or not r1_prev_yr or r0_prev_yr <= 0 or r1_prev_yr <= 0 or r0 <= 0:
        return None

    rev_yoy_now = (r0 / r0_prev_yr - 1.0) * 100.0
    rev_yoy_prev = (r1 / r1_prev_yr - 1.0) * 100.0
    rev_accel = rev_yoy_now - rev_yoy_prev

    # GPM
    gp, _ = extract_quarterly_series(facts_root, DURATION_TAGS["gp"])
    if find_nearest_date(gp, q0, max_days=15) is None:
        cogs, _ = extract_quarterly_series(facts_root, DURATION_TAGS["cogs"])
        for d in dates[-8:]:
            cd = find_nearest_date(cogs, d, max_days=10)
            if cd is not None:
                gp[d] = rev[d] - cogs[cd]

    gp_d0 = find_nearest_date(gp, q0, max_days=15)
    gpm_now = (gp[gp_d0] / r0 * 100.0) if gp_d0 is not None else None
    gp_yoy = find_yoy_value(gp, q0)
    gpm_delta = (
        gpm_now - (gp_yoy / r0_prev_yr * 100.0)
        if (gpm_now is not None and gp_yoy is not None)
        else None
    )

    # OPM
    opinc, _ = extract_quarterly_series(facts_root, DURATION_TAGS["opinc"])
    op_d0 = find_nearest_date(opinc, q0, max_days=15)
    opm_now = (opinc[op_d0] / r0 * 100.0) if op_d0 is not None else None
    op_yoy = find_yoy_value(opinc, q0)
    opm_delta = (
        opm_now - (op_yoy / r0_prev_yr * 100.0)
        if (opm_now is not None and op_yoy is not None)
        else None
    )

    # TTM 매출·OCF·CapEx·R&D·영업이익·순이익·이자비용
    last4 = dates[-4:]
    ttm_rev = sum(rev[d] for d in last4)

    def _ttm_sum(series: dict[date, float], min_q: int = 4, take_abs: bool = False) -> float | None:
        vals = []
        for d in last4:
            nd = find_nearest_date(series, d, max_days=15)
            if nd is not None:
                vals.append(abs(series[nd]) if take_abs else series[nd])
        return sum(vals) if len(vals) >= min_q else None

    ocf, _ = extract_quarterly_series(facts_root, DURATION_TAGS["ocf"])
    capex, _ = extract_quarterly_series(facts_root, DURATION_TAGS["capex"])
    rd, _ = extract_quarterly_series(facts_root, DURATION_TAGS["rd"])
    netinc, _ = extract_quarterly_series(facts_root, DURATION_TAGS["netinc"])
    int_exp, _ = extract_quarterly_series(facts_root, DURATION_TAGS["int_exp"])

    ttm_ocf = _ttm_sum(ocf, min_q=4)
    ttm_capex = _ttm_sum(capex, min_q=3, take_abs=True)
    ttm_fcf = (ttm_ocf - ttm_capex) if (ttm_ocf is not None and ttm_capex is not None) else ttm_ocf
    fcf_margin = (ttm_fcf / ttm_rev * 100.0) if (ttm_fcf is not None and ttm_rev > 0) else None

    ttm_rd = _ttm_sum(rd, min_q=1, take_abs=True)
    rd_ratio = (ttm_rd / ttm_rev * 100.0) if (ttm_rd is not None and ttm_rev > 0) else 0.0

    profit_m = fcf_margin if fcf_margin is not None else (opm_now if opm_now is not None else 0.0)
    rule_of_40 = rev_yoy_now + profit_m

    # ---- 역발상(Inversion) 4중 배제 지표 ----
    # 1) 총자산 YoY
    assets_series = extract_instant_series(facts_root, INSTANT_TAGS["assets"], q0)
    assets_now = None
    assets_yoy = None
    a_d0 = find_nearest_date(assets_series, q0, max_days=25) if assets_series else None
    if a_d0 is not None:
        assets_now = assets_series[a_d0]
        a_prev = find_yoy_value(assets_series, a_d0)
        if a_prev is not None and a_prev > 0 and assets_now > 0:
            assets_yoy = (assets_now / a_prev - 1.0) * 100.0

    # 2) 슬론 발생액 (Sloan Accrual = (TTM NetIncome - TTM OCF) / Total Assets)
    ttm_ni = _ttm_sum(netinc, min_q=4)
    sloan_accrual = None
    if ttm_ni is not None and ttm_ocf is not None and assets_now is not None and assets_now > 0:
        sloan_accrual = (ttm_ni - ttm_ocf) / assets_now

    # 3) 희석주식수 YoY (분할 착시: > 80%는 비정상 분할 미소급 노이즈로 간주해 None 처리)
    shares_series, _ = extract_quarterly_series(facts_root, SHARES_TAGS, unit_mode="shares")
    shares_yoy = None
    sh_d0 = find_nearest_date(shares_series, q0, max_days=20) if shares_series else None
    if sh_d0 is not None:
        sh0 = shares_series[sh_d0]
        sh_prev = find_yoy_value(shares_series, sh_d0)
        if sh_prev is not None and sh_prev > 0 and sh0 > 0:
            sy = (sh0 / sh_prev - 1.0) * 100.0
            if -50.0 <= sy <= 80.0:
                shares_yoy = sy

    # 4) 이자보상배율 (TTM 영업이익 / TTM 이자비용; 이자비용이 매출의 0.5% 미만이면 무차입급 안전)
    ttm_opinc = _ttm_sum(opinc, min_q=4)
    ttm_int = _ttm_sum(int_exp, min_q=3, take_abs=True)
    int_cov = None
    if ttm_opinc is not None and ttm_int is not None and ttm_rev > 0:
        if ttm_int >= ttm_rev * 0.005:
            int_cov = ttm_opinc / ttm_int
        else:
            int_cov = 99.0  # 실질 무차입

    def _r(x, nd=1):
        return round(float(x), nd) if x is not None and np.isfinite(x) else None

    return {
        "q_end": q0.isoformat(),
        "filed": latest_filed,
        "ttm_rev_b": round(ttm_rev / 1e9, 2),
        "rev_yoy": _r(rev_yoy_now),
        "rev_yoy_prev": _r(rev_yoy_prev),
        "rev_accel": _r(rev_accel),
        "gpm": _r(gpm_now),
        "gpm_delta": _r(gpm_delta),
        "opm": _r(opm_now),
        "opm_delta": _r(opm_delta),
        "ttm_ocf_m": round(ttm_ocf / 1e6, 1) if ttm_ocf is not None else None,
        "fcf_margin": _r(fcf_margin),
        "rd_ratio": _r(rd_ratio),
        "rule_of_40": _r(rule_of_40),
        "assets_yoy": _r(assets_yoy),
        "sloan_accrual": _r(sloan_accrual, 3),
        "shares_yoy": _r(shares_yoy),
        "int_cov": _r(int_cov),
    }


def evaluate_inversion_gate(row: dict) -> tuple[bool, list[str]]:
    """역발상(Inversion) 4중 배제 게이트 판정."""
    reasons = []

    # 1. 비효율적 자산 팽창
    a_yoy = row.get("assets_yoy")
    r_yoy = row.get("rev_yoy")
    if a_yoy is not None and r_yoy is not None:
        if a_yoy > MAX_ASSET_YOY_ABS and a_yoy > (r_yoy + MAX_ASSET_OVER_REV):
            reasons.append("자산팽창")

    # 2. 슬론 발생액 과다 (장부 이익만 흑자)
    ocf = row.get("ttm_ocf_m")
    accrual = row.get("sloan_accrual")
    if (ocf is not None and ocf <= 0) or (accrual is not None and accrual > MAX_SLOAN_ACCRUAL):
        reasons.append("발생액과다")

    # 3. 주식 희석 남발
    sh_yoy = row.get("shares_yoy")
    if sh_yoy is not None and sh_yoy > MAX_SHARE_DILUTION:
        reasons.append("희석과다")

    # 4. 이자보상배율 취약 + 금융/리츠 제외
    int_cov = row.get("int_cov")
    if int_cov is not None and int_cov < MIN_INTEREST_COVERAGE:
        reasons.append("이자보상↓")

    sector = row.get("sector") or ""
    if sector in EXCLUDE_SECTORS:
        reasons.append("금융·리츠")

    return (len(reasons) == 0), reasons


def _extract_mda_text(filing) -> str:
    """edgartools Filing 객체에서 MD&A 텍스트 안전 추출."""
    try:
        obj = filing.obj()
    except Exception:
        obj = None

    if obj is not None:
        for attr in ("management_discussion", "mda"):
            txt = getattr(obj, attr, None)
            if isinstance(txt, str) and len(txt) >= 500:
                return txt[:180_000]

        form_str = str(getattr(filing, "form", "") or "").upper()
        item_keys = ["Item 2", "Item 7"] if form_str.startswith("10-Q") else ["Item 7", "Item 2"]
        for key in item_keys:
            try:
                txt = obj[key]
                if isinstance(txt, str) and len(txt) >= 500:
                    return txt[:180_000]
            except Exception:
                continue

    try:
        txt = filing.text()
        if isinstance(txt, str):
            return txt[:150_000]
    except Exception:
        pass
    return ""


def _count_keyword_hits(text: str, patterns: list[str]) -> int:
    if not text:
        return 0
    low = text.lower()
    return sum(len(re.findall(p, low)) for p in patterns)


def analyze_edgartools_overlay(ticker: str, cik: str) -> dict:
    """edgartools로 Form 4 장내 내부자 매수 + 10-Q/10-K MD&A 키워드 증감 분석."""
    default_out = {
        "insider_buyers": 0,
        "insider_buy_k": 0.0,
        "insider_sellers": 0,
        "mda_bull_now": None,
        "mda_bull_delta": None,
        "mda_bear_delta": None,
        "mda_form": "",
    }
    if not HAS_EDGARTOOLS:
        return default_out

    try:
        comp = EdgarCompany(ticker)
    except Exception:
        try:
            comp = EdgarCompany(int(cik))
        except Exception:
            return default_out

    # ---- 1) Form 4 최근 90일 장내 내부자 매매 ----
    since_iso = (date.today() - timedelta(days=FORM4_LOOKBACK_DAYS)).isoformat()
    buyers: set[str] = set()
    sellers: set[str] = set()
    total_buy_usd = 0.0

    try:
        f4_filings = comp.get_filings(form="4", filing_date=f"{since_iso}:")
        n_f4 = min(len(f4_filings), 25) if f4_filings is not None else 0
        for i in range(n_f4):
            try:
                f4 = f4_filings[i].obj()
                if f4 is None:
                    continue

                insider_name = f"insider_{i}"
                is_10b5_1 = False
                try:
                    summary = f4.get_ownership_summary()
                    if summary is not None:
                        insider_name = str(getattr(summary, "insider_name", insider_name) or insider_name).strip()
                        is_10b5_1 = bool(getattr(summary, "has_10b5_1_plan", False))
                except Exception:
                    summary = None

                # 장내 매수(Open-market purchase) 확인
                purchases = getattr(f4, "common_stock_purchases", None)
                if isinstance(purchases, pd.DataFrame) and not purchases.empty:
                    buyers.add(insider_name.lower())
                    cols = {c.lower(): c for c in purchases.columns}
                    if "value" in cols:
                        vals = pd.to_numeric(purchases[cols["value"]], errors="coerce").fillna(0.0)
                        total_buy_usd += float(vals.abs().sum())
                    elif "shares" in cols and "price" in cols:
                        sh = pd.to_numeric(purchases[cols["shares"]], errors="coerce").fillna(0.0)
                        pr = pd.to_numeric(purchases[cols["price"]], errors="coerce").fillna(0.0)
                        total_buy_usd += float((sh.abs() * pr.abs()).sum())
                elif summary is not None:
                    act = str(getattr(summary, "primary_activity", "") or "").lower()
                    net_chg = getattr(summary, "net_change", 0) or 0
                    if "purchase" in act and net_chg > 0:
                        buyers.add(insider_name.lower())

                # 비계획(10b5-1 제외) 장내 매도 참고 집계
                if not is_10b5_1:
                    sales = getattr(f4, "common_stock_sales", None)
                    if isinstance(sales, pd.DataFrame) and not sales.empty:
                        sellers.add(insider_name.lower())
            except Exception:
                continue
    except Exception:
        pass

    default_out["insider_buyers"] = len(buyers)
    default_out["insider_buy_k"] = round(total_buy_usd / 1000.0, 1)
    default_out["insider_sellers"] = len(sellers)

    # ---- 2) 최신 vs 직전 10-Q / 10-K MD&A 키워드 증감 ----
    try:
        q_filings = comp.get_filings(form=["10-Q", "10-K"])
        if q_filings is not None and len(q_filings) >= 1:
            f_now = q_filings[0]
            txt_now = _extract_mda_text(f_now)
            if txt_now:
                bull_now = _count_keyword_hits(txt_now, MDA_BULL_PATTERNS)
                bear_now = _count_keyword_hits(txt_now, MDA_BEAR_PATTERNS)
                default_out["mda_bull_now"] = bull_now
                default_out["mda_form"] = str(getattr(f_now, "form", ""))

                if len(q_filings) >= 2:
                    txt_prev = _extract_mda_text(q_filings[1])
                    if txt_prev:
                        bull_prev = _count_keyword_hits(txt_prev, MDA_BULL_PATTERNS)
                        bear_prev = _count_keyword_hits(txt_prev, MDA_BEAR_PATTERNS)
                        default_out["mda_bull_delta"] = bull_now - bull_prev
                        default_out["mda_bear_delta"] = bear_now - bear_prev
    except Exception:
        pass

    return default_out


def load_json_file(path: Path, default: dict) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return default


def save_json_file(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_bottleneck_tickers() -> set[str]:
    """같은 저장소의 1-2 저평가 병목 Top 25 티커를 읽어 교집합(S-Tier) 탐지."""
    if not BOTTLENECK_CSV.exists():
        return set()
    try:
        bdf = pd.read_csv(BOTTLENECK_CSV)
        if "ticker" in bdf.columns:
            return set(bdf["ticker"].dropna().astype(str).str.upper().str.strip())
    except Exception:
        pass
    return set()


def load_bottleneck_sectors() -> dict[str, str]:
    """1-2 병목 캐시에서 기존 yfinance 섹터 정보를 재활용해 API 호출 최소화."""
    raw = load_json_file(BOTTLENECK_CACHE_FILE, {})
    yf_part = raw.get("yf", {}) if isinstance(raw, dict) else {}
    out = {}
    for sym, entry in yf_part.items():
        if isinstance(entry, dict) and isinstance(entry.get("data"), dict):
            sec = entry["data"].get("sector")
            if sec:
                out[sym] = str(sec)
    return out


def fetch_sector_yf(sym: str) -> str:
    try:
        info = yf.Ticker(sym).info or {}
        return str(info.get("sector") or "").strip()
    except Exception:
        return ""


def pct_rank(s: pd.Series, ascending: bool = True) -> pd.Series:
    s_clean = s.astype(float).replace([np.inf, -np.inf], np.nan)
    if s_clean.notna().sum() <= 1:
        return pd.Series(50.0, index=s.index)
    return s_clean.rank(pct=True, ascending=ascending).fillna(0.5) * 100.0


def apply_sector_cap(src_df: pd.DataFrame, max_per_sec: int, limit: int) -> pd.DataFrame:
    if src_df.empty or "sector" not in src_df.columns:
        return src_df.head(limit).reset_index(drop=True)
    picked = []
    counts: dict[str, int] = {}
    for idx, r in src_df.iterrows():
        sec = str(r.get("sector") or "Unknown")
        if sec != "Unknown" and counts.get(sec, 0) >= max_per_sec:
            continue
        counts[sec] = counts.get(sec, 0) + 1
        picked.append(idx)
        if len(picked) >= limit:
            break
    return src_df.loc[picked].reset_index(drop=True)


def make_signal_badges(r) -> str:
    badges = []
    if getattr(r, "is_stier", False):
        badges.append("<span class='bd b-gold'>S-Tier</span>")
    if getattr(r, "in_bottleneck", False):
        badges.append("<span class='bd b-pur'>병목교집합</span>")

    buyers = int(getattr(r, "insider_buyers", 0) or 0)
    buy_k = float(getattr(r, "insider_buy_k", 0.0) or 0.0)
    if buyers >= 2 or buy_k >= 500.0:
        badges.append(f"<span class='bd b-grn'>내부자군집({buyers})</span>")
    elif buyers == 1:
        badges.append("<span class='bd b-grn'>내부자매수</span>")

    bd = getattr(r, "mda_bull_delta", None)
    rd = getattr(r, "mda_bear_delta", None)
    if pd.notna(bd) and bd >= 3 and (pd.isna(rd) or rd <= 1):
        badges.append(f"<span class='bd b-blue'>MD&amp;A+{int(bd)}</span>")
    elif pd.notna(rd) and rd >= 4:
        badges.append(f"<span class='bd b-red'>리스크+{int(rd)}</span>")

    return " ".join(badges) if badges else "<span class='sub'>-</span>"


def build_html_report(
    passed_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    stats: dict,
    now_str: str,
) -> str:
    def render_rows(df: pd.DataFrame, limit: int) -> str:
        if df.empty:
            return "<tr><td colspan='14' style='text-align:center;color:#8b949e;padding:12px;'>조건을 만족하는 종목이 없습니다.</td></tr>"
        out = []
        for idx, r in enumerate(df.head(limit).itertuples(), start=1):
            gpm_s = f"{r.gpm:.1f}%" if pd.notna(r.gpm) else "-"
            gd_s = f"{r.gpm_delta:+.1f}%p" if pd.notna(r.gpm_delta) else "-"
            opm_s = f"{r.opm:.1f}%" if pd.notna(r.opm) else "-"
            od_s = f"{r.opm_delta:+.1f}%p" if pd.notna(r.opm_delta) else "-"
            fcf_s = f"{r.fcf_margin:.1f}%" if pd.notna(r.fcf_margin) else "-"
            r40_cls = "pos" if r.rule_of_40 >= 40 else "ok"
            acc_cls = "pos" if r.rev_accel > 0 else "warn"
            sec_kr = html.escape(str(getattr(r, "sector_kr", "-")))
            filed_short = str(r.filed)[5:] if r.filed else "-"

            out.append(
                f"<tr>"
                f"<td class='rank'>{idx}</td>"
                f"<td><b>{html.escape(str(r.ticker))}</b></td>"
                f"<td class='clip' title='{html.escape(str(r.title))}'>{html.escape(str(r.title))}</td>"
                f"<td class='sec'>{sec_kr}</td>"
                f"<td class='org'>{r.score:.1f}</td>"
                f"<td class='pos'>{r.rev_yoy:+.1f}%</td>"
                f"<td class='{acc_cls}'>{r.rev_accel:+.1f}%p</td>"
                f"<td>{gpm_s} <span class='sub'>({gd_s})</span></td>"
                f"<td>{opm_s} <span class='sub'>({od_s})</span></td>"
                f"<td class='{r40_cls}'>{r.rule_of_40:.1f}</td>"
                f"<td>{fcf_s}</td>"
                f"<td class='badges'>{make_signal_badges(r)}</td>"
                f"<td>{r.ret_6m:+.1f}% <span class='sub'>({r.dist_52w:.0f}%)</span></td>"
                f"<td class='sub'>{filed_short}</td>"
                f"</tr>"
            )
        return "".join(out)

    edgar_pill = (
        f"<span class='pill blue'>edgartools Form4/MD&amp;A: 상위 {stats['overlay_scanned']}종목</span>"
        if HAS_EDGARTOOLS
        else "<span class='pill warn-pill'>edgartools 미설치(기본 모드)</span>"
    )

    template = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SEC EDGAR 혁신 수혜주 스크리너 v2.0 (Inversion + edgartools)</title>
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
  .tab-btn.active { background: #16261d; color: #3fb950; border-color: #2ea043; }
  .tab-btn.watch.active { background: #2b2113; color: #ffa657; border-color: #d29922; }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
  .pill { font-size: 9.6px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 700; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 700; }
  .pill.red { border-color: #5c2626; background: #2b1616; color: #f85149; font-weight: 700; }
  .pill.warn-pill { border-color: #6b4e16; background: #2b2113; color: #e3b341; font-weight: 700; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .section-sub { font-size: 10.2px; font-weight: 700; color: #ffa657; margin-bottom: 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.9px; }
  th, td { padding: 3.6px 4.5px; border-bottom: 1px solid #282828; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.25; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 4.5px 4.5px; white-space: nowrap; }
  tr:hover { background: #262626; }
  .rank { color: #8b949e; width: 22px; }
  .clip { max-width: 145px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sec { color: #8b949e; white-space: nowrap; font-size: 9.2px; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .sub { color: #8b949e; font-size: 8.9px; }
  .badges { white-space: nowrap; }
  .bd { display: inline-block; font-size: 8.5px; padding: 1px 4px; border-radius: 3px; margin-right: 2px; font-weight: 700; }
  .b-gold { background: #33270d; color: #f2cc60; border: 1px solid #9e6a03; }
  .b-grn { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .b-blue { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .b-pur { background: #231932; color: #bc8cff; border: 1px solid #49326b; }
  .b-red { background: #2b1616; color: #f85149; border: 1px solid #5c2626; }
  .note { margin-top: 7px; font-size: 9.3px; color: #8b949e; line-height: 1.45; }
</style>
</head>
<body>
<div class="card">
  <div class="header-row">
    <div>
      <h2>SEC EDGAR 펀더멘털 모멘텀 스크리너 v2.0 — Inversion 배제 · 백분위 · edgartools 선행신호</h2>
      <div class="meta">SEC XBRL + edgartools(Form 4 · 10-Q/K MD&amp;A) + 섹터 캡(최대 __MAX_SEC__종목) | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-strict', this)">핵심 통과 Top 25 (__GATE_CNT__)</button>
      <button class="tab-btn watch" onclick="switchTab('tab-watch', this)">차선 후보 Top 15 (__WATCH_CNT__)</button>
    </div>
  </div>

  <div class="pills">
    <span class="pill">스캔 풀: __SCANNED__</span>
    <span class="pill">추세통과: __TREND__</span>
    <span class="pill">SEC파싱: __PARSED__</span>
    <span class="pill red">Inversion 4중 배제: -__INV_CUT__종목</span>
    <span class="pill ok">핵심 게이트 통과: __GATE_CNT__종목</span>
    __EDGAR_PILL__
  </div>

  <div id="tab-strict" class="tab-panel active">
    <div class="section-sub">핵심 게이트: Inversion 4중 통과(비금융·비리츠) · 매출 YoY ≥ __MIN_REV__% · 가속 &gt; 0 · 마진 확장 · Rule40 ≥ __MIN_R40__</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>섹터</th><th>백분위</th>
          <th>매출 YoY</th><th>가속도</th><th>GPM (YoY)</th><th>OPM (YoY)</th>
          <th>Rule40</th><th>FCF마진</th><th>선행 신호 (Form4·MD&amp;A)</th><th>6M (고점비)</th><th>공시</th>
        </tr>
      </thead>
      <tbody>__STRICT_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-watch" class="tab-panel">
    <div class="section-sub">차선 후보: Inversion 4중 통과 · 매출 YoY ≥ 12% · OCF 흑자 · Rule of 40 ≥ 25 (가속도/마진 일부 완화)</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>섹터</th><th>백분위</th>
          <th>매출 YoY</th><th>가속도</th><th>GPM (YoY)</th><th>OPM (YoY)</th>
          <th>Rule40</th><th>FCF마진</th><th>선행 신호 (Form4·MD&amp;A)</th><th>6M (고점비)</th><th>공시</th>
        </tr>
      </thead>
      <tbody>__WATCH_ROWS__</tbody>
    </table>
  </div>

  <div class="note">
    * <b>백분위 점수(0~100):</b> 매출 가속도(25%) + 절대·섹터초과 매출성장(25%) + 절대·섹터초과 마진확장(25%) + Rule40(10%) + 추세·신고가(15%).
    &nbsp;|&nbsp; <b>Inversion 4중 배제:</b> 비효율 자산팽창 · 슬론 발생액(&gt;0.08) · 희석주식수(&gt;5%) · 이자보상(&lt;3x)/금융·리츠 차단.
    &nbsp;|&nbsp; <b>S-Tier:</b> 1-2 병목 교집합 또는 내부자 매수·MD&amp;A 강세 동시 포착 종목.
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
        .replace("__MAX_SEC__", str(MAX_PER_SECTOR))
        .replace("__SCANNED__", str(stats["scanned"]))
        .replace("__TREND__", str(stats["trend_passed"]))
        .replace("__PARSED__", str(stats["sec_parsed"]))
        .replace("__INV_CUT__", str(stats["inv_pruned"]))
        .replace("__GATE_CNT__", str(stats["gate_passed"]))
        .replace("__WATCH_CNT__", str(stats["watch_all_cnt"]))
        .replace("__MIN_REV__", f"{MIN_REV_YOY:.0f}")
        .replace("__MIN_R40__", f"{MIN_RULE_OF_40:.0f}")
        .replace("__EDGAR_PILL__", edgar_pill)
        .replace("__STRICT_ROWS__", render_rows(passed_df, 25))
        .replace("__WATCH_ROWS__", render_rows(watchlist_df, 15))
    )


def main() -> None:
    print("[INFO] SEC 혁신 수혜주 스크리너 v2.0 시작 (Inversion + 백분위 + edgartools)")
    universe = fetch_sec_universe(MAX_UNIVERSE_SCAN)
    trend_df = prefilter_price_trend(list(universe.keys()))
    if trend_df.empty:
        raise RuntimeError("1차 추세 필터를 통과한 종목이 없습니다.")

    cache = load_json_file(CACHE_FILE, {"sec": {}, "sector": {}})
    if "sec" not in cache:
        cache = {"sec": {}, "sector": {}}
    sec_cache = cache["sec"]
    sector_cache = cache["sector"]

    # 1-2 병목 캐시에서 섹터 정보 재활용
    bn_sectors = load_bottleneck_sectors()
    today_iso = date.today().isoformat()
    sec_cutoff = (date.today() - timedelta(days=CACHE_TTL_DAYS)).isoformat()
    sector_cutoff = (date.today() - timedelta(days=SECTOR_CACHE_TTL_DAYS)).isoformat()

    print(f"[2/4] SEC EDGAR XBRL 재무 + Inversion 지표 조회 중 ({len(trend_df)}종목 · 캐시 {CACHE_TTL_DAYS}일)...")
    records = []
    api_calls = 0

    for idx, row in enumerate(trend_df.itertuples(), start=1):
        sym = row.ticker
        meta = universe[sym]
        cached = sec_cache.get(sym)

        if cached and cached.get("cached_at", "") >= sec_cutoff:
            f_data = cached.get("data")
        else:
            t0 = time.monotonic()
            try:
                f_data = parse_sec_fundamentals(meta["cik"])
                api_calls += 1
                sec_cache[sym] = {"cached_at": today_iso, "data": f_data}
            except Exception as e:
                print(f"    [WARN] SEC {sym} 실패: {e}")
                f_data = None
            elapsed = time.monotonic() - t0
            if elapsed < 0.115:
                time.sleep(0.115 - elapsed)

            if api_calls > 0 and api_calls % 150 == 0:
                save_json_file(CACHE_FILE, cache)
                print(f"    ... 진행 {idx}/{len(trend_df)} (신규 SEC 호출 {api_calls}건)")

        if not f_data:
            continue

        records.append(
            {
                "ticker": sym,
                "cik": meta["cik"],
                "title": meta["title"],
                "price": row.price,
                "adv_m": row.adv_m,
                "vs_sma200": row.vs_sma200,
                "dist_52w": row.dist_52w,
                "ret_6m": row.ret_6m,
                "ret_12m": row.ret_12m,
                **f_data,
            }
        )

    save_json_file(CACHE_FILE, cache)
    print(f"    -> 완료 (신규 SEC 호출 {api_calls}건 · 재무 파싱 성공 {len(records)}종목)")

    if not records:
        raise RuntimeError("SEC 재무 데이터를 파싱한 종목이 없습니다.")

    # [3/4] 섹터 매칭 (성장 후보 rev_yoy >= 10% 한정으로 yfinance.info 호출 최소화) + Inversion 4중 배제
    print("[3/4] 섹터 매칭 & Inversion 4중 폭락 배제 필터 실행 중...")
    sector_calls = 0
    inv_pruned = 0
    clean_records = []

    for rec in records:
        sym = rec["ticker"]
        sec_val = ""
        if sym in bn_sectors:
            sec_val = bn_sectors[sym]
        else:
            sc = sector_cache.get(sym)
            if sc and sc.get("cached_at", "") >= sector_cutoff:
                sec_val = sc.get("sector", "")
            elif rec.get("rev_yoy") is not None and rec["rev_yoy"] >= 10.0:
                sec_val = fetch_sector_yf(sym)
                sector_cache[sym] = {"cached_at": today_iso, "sector": sec_val}
                sector_calls += 1
                time.sleep(0.05)

        rec["sector"] = sec_val
        rec["sector_kr"] = SECTOR_KR.get(sec_val, sec_val[:6] if sec_val else "-")

        passed_inv, inv_reasons = evaluate_inversion_gate(rec)
        rec["inv_pass"] = passed_inv
        rec["inv_reasons"] = ",".join(inv_reasons)
        if not passed_inv:
            inv_pruned += 1
            continue
        clean_records.append(rec)

    save_json_file(CACHE_FILE, cache)
    print(f"    -> 섹터 신규조회 {sector_calls}건 · Inversion 4중 배제 {inv_pruned}종목 · 생존 {len(clean_records)}종목")

    df = pd.DataFrame(clean_records)
    if df.empty:
        raise RuntimeError("Inversion 필터 통과 종목이 없습니다.")

    df["margin_exp"] = df[["gpm_delta", "opm_delta"]].mean(axis=1).fillna(0.0)
    df["trend_raw"] = 0.6 * df["ret_6m"] + 0.4 * (100.0 + df["dist_52w"])

    # 동종 섹터 중앙값 대비 상대 격차 (섹터 내 4종목 미만 시 전체 중앙값 사용)
    univ_rev_med = float(df["rev_yoy"].median())
    univ_mgn_med = float(df["margin_exp"].median())
    sec_cnt = df.groupby("sector")["rev_yoy"].transform("count")
    sec_rev_med = np.where((df["sector"] != "") & (sec_cnt >= 4), df.groupby("sector")["rev_yoy"].transform("median"), univ_rev_med)
    sec_mgn_med = np.where((df["sector"] != "") & (sec_cnt >= 4), df.groupby("sector")["margin_exp"].transform("median"), univ_mgn_med)

    df["rev_yoy_rel"] = (df["rev_yoy"] - sec_rev_med).round(1)
    df["margin_exp_rel"] = (df["margin_exp"] - sec_mgn_med).round(1)

    # 0~100 백분위 기반 종합점수 (회계 이상치 왜곡 원천 차단)
    df["score"] = (
        0.25 * pct_rank(df["rev_accel"])
        + 0.15 * pct_rank(df["rev_yoy"])
        + 0.10 * pct_rank(df["rev_yoy_rel"])
        + 0.15 * pct_rank(df["margin_exp"])
        + 0.10 * pct_rank(df["margin_exp_rel"])
        + 0.10 * pct_rank(df["rule_of_40"])
        + 0.15 * pct_rank(df["trend_raw"])
    ).round(1)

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

    passed_all = df[strict_mask].sort_values("score", ascending=False).reset_index(drop=True)
    watch_all = df[watch_mask].sort_values("score", ascending=False).reset_index(drop=True)

    # 섹터 캡 적용 후 최종 출력 풀 구성
    passed_df = apply_sector_cap(passed_all, MAX_PER_SECTOR, limit=EDGAR_OVERLAY_TOP_N)
    watchlist_df = apply_sector_cap(watch_all, MAX_PER_SECTOR, limit=15)

    # [4/4] edgartools 선행 오버레이 (Form 4 내부자 + MD&A 키워드 증감) + 1-2 병목 교집합
    bn_tickers = load_bottleneck_tickers()
    overlay_cache = load_json_file(OVERLAY_CACHE_FILE, {})
    overlay_cutoff = (date.today() - timedelta(days=OVERLAY_TTL_DAYS)).isoformat()
    overlay_calls = 0

    print(f"[4/4] edgartools Form 4 · MD&A 오버레이 스캔 중 (상위 {len(passed_df)}종목 · 캐시 {OVERLAY_TTL_DAYS}일)...")
    overlay_rows = {}

    for r in passed_df.itertuples():
        sym = r.ticker
        cache_key = f"{sym}:{r.filed}"
        cached_ov = overlay_cache.get(cache_key)

        if cached_ov and cached_ov.get("cached_at", "") >= overlay_cutoff:
            ov = cached_ov.get("data", {})
        elif HAS_EDGARTOOLS:
            ov = analyze_edgartools_overlay(sym, r.cik)
            overlay_cache[cache_key] = {"cached_at": today_iso, "data": ov}
            overlay_calls += 1
            time.sleep(0.15)
        else:
            ov = {}

        overlay_rows[sym] = ov

    save_json_file(OVERLAY_CACHE_FILE, overlay_cache)
    print(f"    -> edgartools 신규 조회 {overlay_calls}건 완료")

    def attach_overlays(target_df: pd.DataFrame) -> pd.DataFrame:
        out = target_df.copy()
        for col, default in [
            ("insider_buyers", 0),
            ("insider_buy_k", 0.0),
            ("insider_sellers", 0),
            ("mda_bull_now", np.nan),
            ("mda_bull_delta", np.nan),
            ("mda_bear_delta", np.nan),
        ]:
            out[col] = [overlay_rows.get(t, {}).get(col, default) for t in out["ticker"]]

        out["in_bottleneck"] = out["ticker"].isin(bn_tickers)
        out["is_stier"] = (
            out["in_bottleneck"]
            | ((out["insider_buyers"] >= 2) | (out["insider_buy_k"] >= 500.0))
            | (
                (out["insider_buyers"] >= 1)
                & (out["mda_bull_delta"].fillna(-99) >= 2)
                & (out["mda_bear_delta"].fillna(0) <= 1)
            )
        )
        return out

    passed_df = attach_overlays(passed_df).head(25).reset_index(drop=True)
    watchlist_df = attach_overlays(watchlist_df).head(15).reset_index(drop=True)

    passed_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    stats = {
        "scanned": len(universe),
        "trend_passed": len(trend_df),
        "sec_parsed": len(records),
        "inv_pruned": inv_pruned,
        "gate_passed": len(passed_all),
        "watch_all_cnt": len(watch_all),
        "overlay_scanned": len(overlay_rows),
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html_report(passed_df, watchlist_df, stats, now_str), encoding="utf-8")

    print("\n[완료] SEC 혁신 수혜주 스크리너 v2.0 생성 완료!")
    print(f" - CSV  : {OUT_CSV.resolve()}")
    print(f" - HTML : {OUT_HTML.resolve()}")
    print(f" - 핵심 게이트 통과: {len(passed_all)}종목 (섹터캡 Top {len(passed_df)} 출력) | Inversion 배제: {inv_pruned}종목")


if __name__ == "__main__":
    main()
