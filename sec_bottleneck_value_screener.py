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

MAX_UNIVERSE_SCAN = 2000    # SEC 상위 스캔 종목 수 (2500까지 확장 가능, 첫 실행 시간 증가)
YF_BATCH_SIZE = 300         # yfinance 분할 다운로드 배치 크기
MIN_PRICE = 5.0             # 최소 주가 ($)
MIN_ADV_USD = 20_000_000    # 최소 20일 평균 일거래대금 ($20M)

# 추세 강제 제거 -> 급락 나이프(부실·파산 위험)만 최소 차단
MIN_RET_6M = -35.0          # 최근 6개월 수익률 최소치 (%)
MIN_DIST_52W = -55.0        # 52주 고점 대비 최대 허용 낙폭 (%)

# 밸류에이션·안정성 게이트 (비금융/비리츠 대상)
MAX_EV_EBITDA_ABS = 35.0    # 절대 상한 (고평가 섹터 내 상대 저평가 착시 방지)
MAX_EV_REL_STRICT = 10.0    # 섹터 중앙값 대비 +10% 이내 (또는 FCF 수익률 3.5% 이상)
MIN_FCF_YIELD_STRICT = 3.5
MAX_NET_DEBT_EBITDA = 4.0

EXCLUDE_SECTORS = {"Financial Services", "Real Estate"}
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

CACHE_FILE = Path("sec_bottleneck_cache.json")
SEC_CACHE_TTL_DAYS = 7
YF_INFO_TTL_DAYS = 7
OUT_CSV = Path("bottleneck_value_top25.csv")
OUT_HTML = Path("docs/bottleneck_value.html")

KST = timezone(timedelta(hours=9))
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "6-K")

# 기간(Duration) 항목: 매출·이익·현금흐름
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

# 시점(Instant) 대차대조표 항목: 선수금·이연매출 / 재고 / 유형자산
INSTANT_TAGS = {
    "cl": [
        ("us-gaap", "ContractWithCustomerLiabilityCurrent"),
        ("us-gaap", "ContractWithCustomerLiability"),
        ("us-gaap", "DeferredRevenueCurrent"),
        ("us-gaap", "DeferredRevenueAndCreditsCurrent"),
        ("us-gaap", "CustomerDepositsCurrent"),
        ("us-gaap", "DeferredRevenue"),
        ("ifrs-full", "ContractLiabilities"),
        ("ifrs-full", "CurrentContractLiabilities"),
    ],
    "inv": [
        ("us-gaap", "InventoryNet"),
        ("us-gaap", "Inventories"),
        ("ifrs-full", "Inventories"),
    ],
    "ppe": [
        ("us-gaap", "PropertyPlantAndEquipmentNet"),
        ("ifrs-full", "PropertyPlantAndEquipment"),
    ],
}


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


def prefilter_liquidity(tickers: list[str]) -> pd.DataFrame:
    """1단계: 유동성 + 급락 나이프만 차단 (소외·횡보·초기회복 저평가주 보존)."""
    print(f"[1/4] yfinance 가격·유동성 배치 조회 중 (총 {len(tickers)}종목 · 배치 {YF_BATCH_SIZE})...")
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
            if len(px) < 140:
                continue

            last_px = float(px.iloc[-1])
            adv20 = float((px.iloc[-20:] * vl.iloc[-20:]).mean())
            if last_px < MIN_PRICE or adv20 < MIN_ADV_USD:
                continue

            high52 = float(px.iloc[-252:].max()) if len(px) >= 252 else float(px.max())
            sma200 = float(px.iloc[-200:].mean()) if len(px) >= 200 else float(px.mean())
            dist_high = (last_px / high52 - 1.0) * 100.0 if high52 > 0 else -100.0
            vs_sma200 = (last_px / sma200 - 1.0) * 100.0 if sma200 > 0 else 0.0
            ret_6m = (last_px / float(px.iloc[-126]) - 1.0) * 100.0 if len(px) >= 126 else 0.0

            if ret_6m >= MIN_RET_6M and dist_high >= MIN_DIST_52W:
                rows.append(
                    {
                        "ticker": sym,
                        "price": round(last_px, 4),
                        "adv_m": round(adv20 / 1e6, 1),
                        "vs_sma200": round(vs_sma200, 1),
                        "dist_52w": round(dist_high, 1),
                        "ret_6m": round(ret_6m, 1),
                    }
                )

        if start_i + YF_BATCH_SIZE < len(tickers):
            time.sleep(0.7)

    df = pd.DataFrame(rows)
    print(f"    -> 유동성+급락방지 통과: {len(df)}종목")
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


def extract_duration_series(
    facts_root: dict,
    tag_candidates: list[tuple[str, str]],
    min_points: int = 4,
    require_recent: bool = True,
) -> tuple[dict[date, float], str]:
    """기간 항목(손익/현금흐름)에서 단일 태그 기준 단독 분기 시계열 복원."""
    today = date.today()
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            continue
        chosen_units = _pick_currency_units(node.get("units", {}))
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
            elif 160 <= days <= 385:
                cumulative.append((st, en, filed, val))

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

        if len(standalone) < min_points:
            continue
        if require_recent and (today - max(standalone.keys())).days > 220:
            continue
        return {en: val for en, (_, val) in standalone.items()}, latest_filed

    return {}, ""


def extract_instant_series(
    facts_root: dict,
    tag_candidates: list[tuple[str, str]],
    target_end: date,
) -> dict[date, float]:
    """시점 항목(대차대조표: 선수금·재고·PP&E) 추출. 동일 태그로 YoY 일관성 보장."""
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
                continue  # 기간(duration) 레코드 제외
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
        # 최신 분기(target_end ±25일) 값이 존재하는 태그만 채택
        if find_nearest_date(series, target_end, max_days=25) is not None:
            return series

    return {}


def find_nearest_date(series: dict[date, float], target: date, max_days: int = 25) -> date | None:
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


def parse_sec_bottleneck(cik: str) -> dict | None:
    """단일 기업의 병목 선행지표·가격결정력·설비레버리지·현금흐름 추출."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    res = requests.get(url, headers=SEC_HEADERS, timeout=20)
    if res.status_code != 200:
        return None

    facts_root = res.json().get("facts", {})
    if not facts_root:
        return None

    rev, latest_filed = extract_duration_series(facts_root, DURATION_TAGS["rev"], min_points=6)
    if len(rev) < 6:
        return None

    dates = sorted(rev.keys())
    q0 = dates[-1]
    if (date.today() - q0).days > 210:
        return None

    r0 = rev[q0]
    r0_prev = find_yoy_value(rev, q0)
    if not r0_prev or r0_prev <= 0 or r0 <= 0:
        return None
    rev_yoy = (r0 / r0_prev - 1.0) * 100.0

    # 직전 분기 대비 매출 가속도 (참고용)
    rev_accel = None
    if len(dates) >= 2:
        q1 = dates[-2]
        r1_prev = find_yoy_value(rev, q1)
        if r1_prev and r1_prev > 0:
            rev_accel = rev_yoy - ((rev[q1] / r1_prev - 1.0) * 100.0)

    # 1) 매출총이익률(GPM) 확장 & 과거 평균 대비 변곡
    gp, _ = extract_duration_series(facts_root, DURATION_TAGS["gp"], min_points=4, require_recent=False)
    if find_nearest_date(gp, q0, max_days=15) is None:
        cogs, _ = extract_duration_series(facts_root, DURATION_TAGS["cogs"], min_points=4, require_recent=False)
        for d in dates[-14:]:
            cd = find_nearest_date(cogs, d, max_days=10)
            if cd is not None:
                gp[d] = rev[d] - cogs[cd]

    gp_d0 = find_nearest_date(gp, q0, max_days=15)
    gpm_now = (gp[gp_d0] / r0 * 100.0) if gp_d0 is not None else None
    gp_yoy = find_yoy_value(gp, q0)
    gpm_delta = (
        gpm_now - (gp_yoy / r0_prev * 100.0)
        if (gpm_now is not None and gp_yoy is not None)
        else None
    )

    hist_gpms = []
    for d in dates[-13:-1]:
        gd = find_nearest_date(gp, d, max_days=10)
        if gd is not None and rev[d] > 0:
            val_m = gp[gd] / rev[d] * 100.0
            if -50.0 <= val_m <= 100.0:
                hist_gpms.append(val_m)
    gpm_vs_hist = (
        gpm_now - float(np.mean(hist_gpms))
        if (gpm_now is not None and len(hist_gpms) >= 4)
        else None
    )

    # 2) 영업이익률(OPM) 확장
    opinc, _ = extract_duration_series(facts_root, DURATION_TAGS["opinc"], min_points=4, require_recent=False)
    op_d0 = find_nearest_date(opinc, q0, max_days=15)
    opm_now = (opinc[op_d0] / r0 * 100.0) if op_d0 is not None else None
    op_yoy = find_yoy_value(opinc, q0)
    opm_delta = (
        opm_now - (op_yoy / r0_prev * 100.0)
        if (opm_now is not None and op_yoy is not None)
        else None
    )

    # 3) TTM 매출 / 현금흐름 / CapEx 증설 과열 체크
    last4 = dates[-4:]
    ttm_rev = sum(rev[d] for d in last4)
    prev_ttm_vals = [find_yoy_value(rev, d) for d in last4]
    prev_ttm_rev = sum(prev_ttm_vals) if all(v is not None and v > 0 for v in prev_ttm_vals) else None

    ocf, _ = extract_duration_series(facts_root, DURATION_TAGS["ocf"], min_points=4, require_recent=False)
    ocf_vals = [ocf[find_nearest_date(ocf, d, max_days=15)] for d in last4 if find_nearest_date(ocf, d, max_days=15) is not None]
    ttm_ocf = sum(ocf_vals) if len(ocf_vals) == 4 else None

    capex, _ = extract_duration_series(facts_root, DURATION_TAGS["capex"], min_points=3, require_recent=False)
    capex_vals = [abs(capex[find_nearest_date(capex, d, max_days=15)]) for d in last4 if find_nearest_date(capex, d, max_days=15) is not None]
    ttm_capex = sum(capex_vals) if len(capex_vals) >= 3 else None

    ttm_fcf = (ttm_ocf - ttm_capex) if (ttm_ocf is not None and ttm_capex is not None) else ttm_ocf
    fcf_margin = (ttm_fcf / ttm_rev * 100.0) if (ttm_fcf is not None and ttm_rev > 0) else None

    # CapEx 비중 YoY 증가폭 (과잉증설 주의 플래그용)
    capex_ratio_delta = None
    if ttm_capex is not None and ttm_rev > 0 and prev_ttm_rev:
        prev_cx = [find_yoy_value(capex, d) for d in last4]
        if all(v is not None for v in prev_cx):
            prev_cx_sum = sum(abs(v) for v in prev_cx)
            capex_ratio_delta = (ttm_capex / ttm_rev - prev_cx_sum / prev_ttm_rev) * 100.0

    # 4) 병목 대차대조표 지문 3종 (동일 태그 YoY 비교)
    # 4-a) 선수금·이연매출 (Contract Liability)
    cl_yoy = None
    cl_vs_rev = None
    cl_series = extract_instant_series(facts_root, INSTANT_TAGS["cl"], q0)
    cl_d0 = find_nearest_date(cl_series, q0, max_days=25) if cl_series else None
    if cl_d0 is not None:
        cl0 = cl_series[cl_d0]
        cl_prev = find_yoy_value(cl_series, cl_d0)
        if cl_prev is not None and cl_prev > 0 and cl0 >= 0:
            # 매출 대비 최소 의미 있는 규모(1% 이상)만 채택해 소액 노이즈 차단
            if (cl0 / r0) >= 0.02 or (cl_prev / r0_prev) >= 0.02:
                cl_yoy = (cl0 / cl_prev - 1.0) * 100.0
                cl_vs_rev = cl_yoy - rev_yoy

    # 4-b) 재고자산 (Inventory)
    inv_yoy = None
    inv_spread = None
    inv_series = extract_instant_series(facts_root, INSTANT_TAGS["inv"], q0)
    inv_d0 = find_nearest_date(inv_series, q0, max_days=25) if inv_series else None
    if inv_d0 is not None:
        inv0 = inv_series[inv_d0]
        inv_prev = find_yoy_value(inv_series, inv_d0)
        if inv_prev is not None and inv_prev > 0 and inv0 >= 0:
            if (inv0 / r0) >= 0.03 or (inv_prev / r0_prev) >= 0.03:
                inv_yoy = (inv0 / inv_prev - 1.0) * 100.0
                inv_spread = rev_yoy - inv_yoy

    # 4-c) 유형자산(PP&E) 회전율 YoY 변화
    asset_turn_yoy = None
    ppe_series = extract_instant_series(facts_root, INSTANT_TAGS["ppe"], q0)
    ppe_d0 = find_nearest_date(ppe_series, q0, max_days=25) if ppe_series else None
    if ppe_d0 is not None and prev_ttm_rev:
        ppe0 = ppe_series[ppe_d0]
        ppe_prev = find_yoy_value(ppe_series, ppe_d0)
        if ppe0 > 0 and ppe_prev is not None and ppe_prev > 0:
            turn_now = ttm_rev / ppe0
            turn_prev = prev_ttm_rev / ppe_prev
            if turn_prev > 0:
                asset_turn_yoy = (turn_now / turn_prev - 1.0) * 100.0

    def _r(x):
        return round(float(x), 1) if x is not None and np.isfinite(x) else None

    return {
        "q_end": q0.isoformat(),
        "filed": latest_filed,
        "ttm_rev_b": round(ttm_rev / 1e9, 2),
        "rev_yoy": _r(rev_yoy),
        "rev_accel": _r(rev_accel),
        "gpm": _r(gpm_now),
        "gpm_delta": _r(gpm_delta),
        "gpm_vs_hist": _r(gpm_vs_hist),
        "opm": _r(opm_now),
        "opm_delta": _r(opm_delta),
        "ttm_ocf_m": round(ttm_ocf / 1e6, 1) if ttm_ocf is not None else None,
        "fcf_margin": _r(fcf_margin),
        "capex_ratio_delta": _r(capex_ratio_delta),
        "cl_yoy": _r(cl_yoy),
        "cl_vs_rev": _r(cl_vs_rev),
        "inv_yoy": _r(inv_yoy),
        "inv_spread": _r(inv_spread),
        "asset_turn_yoy": _r(asset_turn_yoy),
    }


def fetch_yf_valuation_info(sym: str, cur_price: float) -> dict | None:
    """yfinance.info에서 섹터·EV/EBITDA·시총·부채·현금·FCF 추출 (7일 캐시용 기준값)."""
    try:
        info = yf.Ticker(sym).info or {}
    except Exception:
        return None
    if not info:
        return None

    sector = str(info.get("sector") or "").strip()
    industry = str(info.get("industry") or "").strip()
    px_ccy = str(info.get("currency") or "").upper()
    fin_ccy = str(info.get("financialCurrency") or "").upper()
    same_ccy = bool(px_ccy and fin_ccy and px_ccy == fin_ccy)

    def _num(key):
        v = info.get(key)
        try:
            f = float(v)
            return f if np.isfinite(f) else None
        except Exception:
            return None

    return {
        "sector": sector,
        "industry": industry,
        "same_ccy": same_ccy,
        "ref_price": round(cur_price, 4),
        "market_cap": _num("marketCap"),
        "enterprise_value": _num("enterpriseValue"),
        "ev_ebitda_ref": _num("enterpriseToEbitda"),
        "ebitda": _num("ebitda"),
        "fcf": _num("freeCashflow"),
        "total_debt": _num("totalDebt"),
        "total_cash": _num("totalCash"),
    }


def compute_live_valuation(yf_info: dict, cur_price: float) -> dict:
    """캐시된 재무 기준값에 오늘 주가 변동 비율을 반영해 일일 밸류에이션 산출."""
    sector = yf_info.get("sector") or ""
    same_ccy = bool(yf_info.get("same_ccy"))
    ref_px = yf_info.get("ref_price") or cur_price
    ratio = (cur_price / ref_px) if (ref_px and ref_px > 0) else 1.0
    if not (0.5 <= ratio <= 2.0):
        ratio = 1.0  # 액면분할 등 극단 변동 시 왜곡 방지

    mcap = yf_info.get("market_cap")
    ev_ref = yf_info.get("enterprise_value")
    ebitda = yf_info.get("ebitda")
    fcf = yf_info.get("fcf")
    debt = yf_info.get("total_debt")
    cash = yf_info.get("total_cash")
    ev_ebitda_ref = yf_info.get("ev_ebitda_ref")

    scaled_mcap = mcap * ratio if (mcap and mcap > 0) else None
    if same_ccy and scaled_mcap and debt is not None and cash is not None:
        scaled_ev = scaled_mcap + debt - cash
    elif ev_ref and ev_ref > 0:
        scaled_ev = ev_ref * ratio
    else:
        scaled_ev = None

    ev_ebitda = None
    if same_ccy and scaled_ev and scaled_ev > 0 and ebitda and ebitda > 0:
        ev_ebitda = scaled_ev / ebitda
    elif ev_ebitda_ref and ev_ebitda_ref > 0:
        ev_ebitda = ev_ebitda_ref * ratio

    if ev_ebitda is not None and not (1.0 <= ev_ebitda <= 80.0):
        ev_ebitda = None

    fcf_yield = None
    if same_ccy and scaled_mcap and scaled_mcap > 0 and fcf is not None:
        fy = fcf / scaled_mcap * 100.0
        if -40.0 <= fy <= 40.0:
            fcf_yield = fy

    net_debt_ebitda = None
    if same_ccy and debt is not None and cash is not None and ebitda and ebitda > 0:
        nd = (debt - cash) / ebitda
        if -20.0 <= nd <= 30.0:
            net_debt_ebitda = nd

    return {
        "sector": sector,
        "sector_kr": SECTOR_KR.get(sector, sector[:6] if sector else "-"),
        "ev_ebitda": round(ev_ebitda, 1) if ev_ebitda is not None else None,
        "fcf_yield": round(fcf_yield, 1) if fcf_yield is not None else None,
        "net_debt_ebitda": round(net_debt_ebitda, 2) if net_debt_ebitda is not None else None,
    }


def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            d = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "sec" in d and "yf" in d:
                return d
        except Exception:
            pass
    return {"sec": {}, "yf": {}}


def save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def zscore_clip(s: pd.Series, cap: float = 3.0) -> pd.Series:
    s_clean = s.astype(float).replace([np.inf, -np.inf], np.nan)
    mean_v = s_clean.mean()
    std_v = s_clean.std()
    if pd.isna(std_v) or std_v < 1e-9:
        return pd.Series(0.0, index=s.index)
    return ((s_clean.fillna(mean_v) - mean_v) / std_v).clip(-cap, cap)


def make_badges(r) -> str:
    badges = []
    if pd.notna(r.cl_vs_rev) and r.cl_vs_rev > 0:
        badges.append("<span class='bd b-blue'>선결제</span>")
    if pd.notna(r.inv_spread) and r.inv_spread > 0 and pd.notna(r.rev_yoy) and r.rev_yoy > 0:
        badges.append("<span class='bd b-grn'>재고소진</span>")
    if pd.notna(r.asset_turn_yoy) and r.asset_turn_yoy > 0:
        badges.append("<span class='bd b-pur'>가동률↑</span>")
    if pd.notna(r.gpm_delta) and r.gpm_delta >= 2.0 and (pd.isna(r.gpm_vs_hist) or r.gpm_vs_hist > 0):
        badges.append("<span class='bd b-grn'>마진↑</span>")
    if pd.notna(r.capex_ratio_delta) and r.capex_ratio_delta >= 4.0:
        badges.append("<span class='bd b-amb'>증설주의</span>")
    return " ".join(badges) if badges else "<span class='sub'>-</span>"


def build_html_report(
    passed_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    stats: dict,
    now_str: str,
) -> str:
    def render_rows(df: pd.DataFrame, limit: int) -> str:
        if df.empty:
            return "<tr><td colspan='14' style='text-align:center;color:#8b949e;padding:14px;'>조건을 만족하는 종목이 없습니다.</td></tr>"
        out = []
        for idx, r in enumerate(df.head(limit).itertuples(), start=1):
            if pd.notna(r.ev_ebitda):
                rel_s = f"{r.ev_rel_pct:+.0f}%" if pd.notna(r.ev_rel_pct) else "-"
                rel_cls = "pos" if (pd.notna(r.ev_rel_pct) and r.ev_rel_pct <= 0) else "sub"
                ev_html = f"{r.ev_ebitda:.1f}x <span class='{rel_cls}'>({rel_s})</span>"
            else:
                ev_html = "-"

            fcf_cls = "pos" if (pd.notna(r.fcf_yield) and r.fcf_yield >= 4.0) else ""
            fcf_s = f"{r.fcf_yield:.1f}%" if pd.notna(r.fcf_yield) else "-"
            rev_cls = "pos" if (pd.notna(r.rev_yoy) and r.rev_yoy >= 10.0) else ("warn" if pd.notna(r.rev_yoy) and r.rev_yoy < 0 else "")
            rev_s = f"{r.rev_yoy:+.1f}%" if pd.notna(r.rev_yoy) else "-"

            gpm_s = f"{r.gpm:.1f}%" if pd.notna(r.gpm) else "-"
            gd_s = f"{r.gpm_delta:+.1f}" if pd.notna(r.gpm_delta) else "-"
            gh_s = f"{r.gpm_vs_hist:+.1f}" if pd.notna(r.gpm_vs_hist) else "-"

            cl_cls = "pos" if (pd.notna(r.cl_vs_rev) and r.cl_vs_rev > 0) else "sub"
            cl_s = f"{r.cl_vs_rev:+.1f}%p" if pd.notna(r.cl_vs_rev) else "-"
            inv_cls = "pos" if (pd.notna(r.inv_spread) and r.inv_spread > 0 and pd.notna(r.rev_yoy) and r.rev_yoy > 0) else "sub"
            inv_s = f"{r.inv_spread:+.1f}%p" if pd.notna(r.inv_spread) else "-"
            ppe_cls = "pos" if (pd.notna(r.asset_turn_yoy) and r.asset_turn_yoy > 0) else "sub"
            ppe_s = f"{r.asset_turn_yoy:+.1f}%" if pd.notna(r.asset_turn_yoy) else "-"

            filed_short = str(r.filed)[5:] if r.filed else "-"
            out.append(
                f"<tr>"
                f"<td class='rank'>{idx}</td>"
                f"<td><b>{html.escape(str(r.ticker))}</b></td>"
                f"<td class='clip' title='{html.escape(str(r.title))}'>{html.escape(str(r.title))}</td>"
                f"<td class='sec'>{html.escape(str(r.sector_kr))}</td>"
                f"<td class='org'>{r.score:+.2f}</td>"
                f"<td>{ev_html}</td>"
                f"<td class='{fcf_cls}'>{fcf_s}</td>"
                f"<td class='{rev_cls}'>{rev_s}</td>"
                f"<td>{gpm_s} <span class='sub'>({gd_s}/{gh_s})</span></td>"
                f"<td class='{cl_cls}'>{cl_s}</td>"
                f"<td class='{inv_cls}'>{inv_s}</td>"
                f"<td class='{ppe_cls}'>{ppe_s}</td>"
                f"<td class='badges'>{make_badges(r)}</td>"
                f"<td class='sub'>{r.ret_6m:+.0f}% ({filed_short})</td>"
                f"</tr>"
            )
        return "".join(out)

    template = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SEC EDGAR 저평가 산업 병목 수혜주 스크리너</title>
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
  .pill { font-size: 9.8px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 700; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 700; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .section-sub { font-size: 10.3px; font-weight: 700; color: #ffa657; margin-bottom: 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.9px; }
  th, td { padding: 3.6px 4.5px; border-bottom: 1px solid #282828; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.25; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 4.5px 4.5px; white-space: nowrap; }
  tr:hover { background: #262626; }
  .rank { color: #8b949e; width: 22px; }
  .clip { max-width: 140px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sec { color: #8b949e; white-space: nowrap; font-size: 9.3px; }
  .pos { color: #3fb950; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .warn { color: #f85149; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9px; }
  .badges { white-space: nowrap; }
  .bd { display: inline-block; font-size: 8.6px; padding: 1px 4px; border-radius: 3px; margin-right: 2px; font-weight: 700; }
  .b-blue { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .b-grn { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .b-pur { background: #231932; color: #bc8cff; border: 1px solid #49326b; }
  .b-amb { background: #2b2113; color: #e3b341; border: 1px solid #6b4e16; }
  .note { margin-top: 7px; font-size: 9.4px; color: #8b949e; line-height: 1.45; }
</style>
</head>
<body>
<div class="card">
  <div class="header-row">
    <div>
      <h2>SEC EDGAR 저평가 산업 병목 수혜주 스크리너 (Bottleneck Value)</h2>
      <div class="meta">비금융·비리츠 | SEC XBRL(선수금·재고·PP&amp;E·GPM) + yfinance 섹터 상대 밸류 | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-strict', this)">핵심 병목 저평가 Top 25 (__GATE_CNT__)</button>
      <button class="tab-btn watch" onclick="switchTab('tab-watch', this)">관찰 후보 Top 15 (__WATCH_CNT__)</button>
    </div>
  </div>

  <div class="pills">
    <span class="pill">스캔 풀: __SCANNED__종목</span>
    <span class="pill blue">유동성·급락방지 통과: __LIQ__종목</span>
    <span class="pill">SEC 재무 추출: __PARSED__종목</span>
    <span class="pill">비금융 밸류 매칭: __VAL_CNT__종목</span>
    <span class="pill ok">핵심 게이트 통과: __GATE_CNT__종목</span>
  </div>

  <div id="tab-strict" class="tab-panel active">
    <div class="section-sub">핵심 게이트: OCF 흑자 · 순차입금/EBITDA ≤ 4x · 섹터대비 저평가(EV/EBITDA ≤ 중앙값+10% 또는 FCF수익률 ≥ 3.5%) · 마진 확장 · 병목신호 ≥ 1</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>섹터</th><th>점수</th>
          <th>EV/EBITDA (섹터비)</th><th>FCF수익률</th><th>매출 YoY</th>
          <th>GPM (YoY/평균비)</th><th>선결제-매출</th><th>매출-재고</th>
          <th>PP&amp;E회전</th><th>병목 신호</th><th>6M (공시)</th>
        </tr>
      </thead>
      <tbody>__STRICT_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-watch" class="tab-panel">
    <div class="section-sub">관찰 후보: 비금융 · OCF 흑자 · 순차입금/EBITDA ≤ 4.5x · 매출 YoY &gt; 0 · 밸류 완화(섹터 중앙값+25% 또는 FCF ≥ 2%) · 마진 또는 병목신호 충족</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>섹터</th><th>점수</th>
          <th>EV/EBITDA (섹터비)</th><th>FCF수익률</th><th>매출 YoY</th>
          <th>GPM (YoY/평균비)</th><th>선결제-매출</th><th>매출-재고</th>
          <th>PP&amp;E회전</th><th>병목 신호</th><th>6M (공시)</th>
        </tr>
      </thead>
      <tbody>__WATCH_ROWS__</tbody>
    </table>
  </div>

  <div class="note">
    * <b>종합점수:</b> 저평가(35%: 섹터 대비 EV/EBITDA·FCF수익률) + 병목 선행(25%: 선수금−매출·매출−재고) + 가격결정력(25%: GPM YoY·과거평균비) + 설비 레버리지·퀄리티(15%: PP&amp;E회전·FCF마진).
    &nbsp;|&nbsp; <b>청산 점검:</b> 재고증가율이 매출증가율 추월 · 선수금 감소 · GPM 2분기 연속 하락 · 섹터 내 멀티플 재평가 완료 시 점검. <b>증설주의</b> 배지는 CapEx/매출 비중이 YoY +4%p 이상 급증한 종목(고점 과잉증설 확인용).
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
        .replace("__LIQ__", str(stats["liq_passed"]))
        .replace("__PARSED__", str(stats["sec_parsed"]))
        .replace("__VAL_CNT__", str(stats["val_matched"]))
        .replace("__GATE_CNT__", str(stats["gate_passed"]))
        .replace("__WATCH_CNT__", str(len(watchlist_df)))
        .replace("__STRICT_ROWS__", render_rows(passed_df, 25))
        .replace("__WATCH_ROWS__", render_rows(watchlist_df, 15))
    )


def main() -> None:
    print("[INFO] SEC 저평가 산업 병목 스크리너 시작")
    universe = fetch_sec_universe(MAX_UNIVERSE_SCAN)
    liq_df = prefilter_liquidity(list(universe.keys()))
    if liq_df.empty:
        raise RuntimeError("1차 유동성 필터 통과 종목이 없습니다.")

    cache = load_cache()
    sec_cache = cache["sec"]
    yf_cache = cache["yf"]
    today_iso = date.today().isoformat()
    sec_cutoff = (date.today() - timedelta(days=SEC_CACHE_TTL_DAYS)).isoformat()
    yf_cutoff = (date.today() - timedelta(days=YF_INFO_TTL_DAYS)).isoformat()

    print(f"[2/4] SEC EDGAR XBRL 병목 재무 조회 중 ({len(liq_df)}종목 · 캐시 TTL {SEC_CACHE_TTL_DAYS}일)...")
    sec_records = []
    sec_calls = 0

    for idx, row in enumerate(liq_df.itertuples(), start=1):
        sym = row.ticker
        meta = universe[sym]
        cached = sec_cache.get(sym)

        if cached and cached.get("cached_at", "") >= sec_cutoff:
            f_data = cached.get("data")
        else:
            t0 = time.monotonic()
            try:
                f_data = parse_sec_bottleneck(meta["cik"])
                sec_calls += 1
                sec_cache[sym] = {"cached_at": today_iso, "data": f_data}
            except Exception as e:
                print(f"    [WARN] SEC {sym} 실패: {e}")
                f_data = None
            elapsed = time.monotonic() - t0
            if elapsed < 0.115:
                time.sleep(0.115 - elapsed)

            if sec_calls > 0 and sec_calls % 150 == 0:
                save_cache(cache)
                print(f"    ... 진행 {idx}/{len(liq_df)} (신규 SEC 호출 {sec_calls}건, 캐시 중간저장)")

        if not f_data:
            continue

        # 1차 재무 사전 필터: TTM OCF 흑자 + 최소 매출 하락 방어 + 병목 지문 1개 이상 보유
        if f_data.get("ttm_ocf_m") is None or f_data["ttm_ocf_m"] <= 0:
            continue
        if f_data.get("rev_yoy") is None or f_data["rev_yoy"] < -5.0:
            continue
        has_bn_data = (
            f_data.get("cl_vs_rev") is not None
            or f_data.get("inv_spread") is not None
            or f_data.get("asset_turn_yoy") is not None
        )
        if not has_bn_data:
            continue

        sec_records.append(
            {
                "ticker": sym,
                "title": meta["title"],
                "price": row.price,
                "adv_m": row.adv_m,
                "ret_6m": row.ret_6m,
                "dist_52w": row.dist_52w,
                "vs_sma200": row.vs_sma200,
                **f_data,
            }
        )

    save_cache(cache)
    print(f"    -> 신규 SEC 호출 {sec_calls}건 · 병목·현금흐름 사전통과: {len(sec_records)}종목")

    print(f"[3/4] yfinance 섹터·밸류에이션 매칭 중 ({len(sec_records)}종목)...")
    final_records = []
    yf_calls = 0

    for rec in sec_records:
        sym = rec["ticker"]
        cur_px = rec["price"]
        cached_yf = yf_cache.get(sym)
        need_refresh = True
        if cached_yf and cached_yf.get("cached_at", "") >= yf_cutoff:
            y_data = cached_yf.get("data")
            if y_data is None:
                need_refresh = False
            else:
                ref_px = y_data.get("ref_price") or cur_px
                if ref_px > 0 and 0.5 <= (cur_px / ref_px) <= 2.0:
                    need_refresh = False
        else:
            y_data = None

        if need_refresh:
            y_data = fetch_yf_valuation_info(sym, cur_px)
            yf_calls += 1
            yf_cache[sym] = {"cached_at": today_iso, "data": y_data}
            time.sleep(0.06)
            if yf_calls % 100 == 0:
                save_cache(cache)

        if not y_data:
            continue
        if y_data.get("sector") in EXCLUDE_SECTORS:
            continue

        val = compute_live_valuation(y_data, cur_px)
        if val["ev_ebitda"] is None and val["fcf_yield"] is None:
            continue

        final_records.append({**rec, **val})

    save_cache(cache)
    print(f"    -> 신규 yfinance.info 호출 {yf_calls}건 · 비금융 밸류 매칭: {len(final_records)}종목")

    df = pd.DataFrame(final_records)
    if df.empty:
        raise RuntimeError("최종 병목·밸류 매칭 종목이 없습니다.")

    # 섹터 중앙값 대비 상대 EV/EBITDA 계산 (섹터당 4종목 미만 시 전체 중앙값 사용)
    valid_ev = df["ev_ebitda"].dropna()
    univ_ev_med = float(valid_ev.median()) if not valid_ev.empty else np.nan
    sec_counts = df.groupby("sector")["ev_ebitda"].transform("count")
    sec_meds = df.groupby("sector")["ev_ebitda"].transform("median")
    df["ev_sector_med"] = np.where(sec_counts >= 4, sec_meds, univ_ev_med)
    df["ev_rel_pct"] = np.where(
        df["ev_ebitda"].notna() & df["ev_sector_med"].notna() & (df["ev_sector_med"] > 0),
        (df["ev_ebitda"] / df["ev_sector_med"] - 1.0) * 100.0,
        np.nan,
    )

    # 4팩터 Z-Score 종합점수 (단순·경제적 인과관계 중심)
    val_part = (
        0.60 * zscore_clip(-df["ev_rel_pct"].clip(-80.0, 150.0))
        + 0.40 * zscore_clip(df["fcf_yield"].clip(-10.0, 25.0))
    )

    cl_clipped = df["cl_vs_rev"].clip(-50.0, 100.0)
    # 매출이 역성장할 때 재고가 더 줄어드는 현상은 병목 점수로 가산하지 않음
    inv_adj = np.where(df["rev_yoy"] > 0, df["inv_spread"], np.minimum(df["inv_spread"], 0.0))
    inv_clipped = pd.Series(inv_adj, index=df.index).clip(-40.0, 80.0)
    bn_raw = pd.concat([cl_clipped, inv_clipped], axis=1).mean(axis=1)

    gpm_d_fill = df["gpm_delta"].fillna(df["opm_delta"])
    pricing_raw = (
        0.60 * zscore_clip(gpm_d_fill.clip(-15.0, 20.0))
        + 0.40 * zscore_clip(df["gpm_vs_hist"].clip(-15.0, 20.0))
    )
    lev_qual_raw = (
        0.60 * zscore_clip(df["asset_turn_yoy"].clip(-30.0, 50.0))
        + 0.40 * zscore_clip(df["fcf_margin"].clip(-10.0, 40.0))
    )

    df["score"] = (
        0.35 * val_part
        + 0.25 * zscore_clip(bn_raw)
        + 0.25 * pricing_raw
        + 0.15 * lev_qual_raw
    ).round(2)

    # 핵심 하드 게이트 판정
    debt_ok_strict = df["net_debt_ebitda"].isna() | (df["net_debt_ebitda"] <= MAX_NET_DEBT_EBITDA)
    debt_ok_watch = df["net_debt_ebitda"].isna() | (df["net_debt_ebitda"] <= 4.5)

    ev_cap_ok = df["ev_ebitda"].isna() | (df["ev_ebitda"] <= MAX_EV_EBITDA_ABS)
    value_ok_strict = ev_cap_ok & (
        (df["ev_rel_pct"].fillna(999.0) <= MAX_EV_REL_STRICT)
        | (df["fcf_yield"].fillna(-99.0) >= MIN_FCF_YIELD_STRICT)
    )
    value_ok_watch = (
        (df["ev_rel_pct"].fillna(999.0) <= 25.0)
        | (df["fcf_yield"].fillna(-99.0) >= 2.0)
    )

    pricing_ok = (df["gpm_delta"].fillna(-99.0) > 0.0) | (df["opm_delta"].fillna(-99.0) > 1.0)
    bn_signal_ok = (
        (df["cl_vs_rev"].fillna(-99.0) > 0.0)
        | ((df["inv_spread"].fillna(-99.0) > 0.0) & (df["rev_yoy"] > 0.0))
        | (df["asset_turn_yoy"].fillna(-99.0) > 0.0)
    )
    strict_mask = debt_ok_strict & value_ok_strict & pricing_ok & bn_signal_ok & (df["rev_yoy"] > 0.0)
    watch_mask = (~strict_mask) & debt_ok_watch & value_ok_watch & (pricing_ok | bn_signal_ok) & (df["rev_yoy"] > 0.0)

    MAX_PER_SECTOR = 4

    def apply_sector_cap(src_df: pd.DataFrame, max_per_sec: int, limit: int) -> pd.DataFrame:
        if src_df.empty or "sector" not in src_df.columns:
            return src_df.head(limit).reset_index(drop=True)
        picked = []
        counts: dict[str, int] = {}
        for idx, r in src_df.iterrows():
            sec = str(r.get("sector") or "Unknown")
            if counts.get(sec, 0) >= max_per_sec:
                continue
            counts[sec] = counts.get(sec, 0) + 1
            picked.append(idx)
            if len(picked) >= limit:
                break
        return src_df.loc[picked].reset_index(drop=True)

    passed_all = df[strict_mask].sort_values("score", ascending=False).reset_index(drop=True)
    watch_all = df[watch_mask].sort_values("score", ascending=False).reset_index(drop=True)

    passed_df = apply_sector_cap(passed_all, MAX_PER_SECTOR, limit=25)
    watchlist_df = apply_sector_cap(watch_all, MAX_PER_SECTOR, limit=15)

    passed_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    stats = {
        "scanned": len(universe),
        "liq_passed": len(liq_df),
        "sec_parsed": len(sec_records),
        "val_matched": len(df),
        "gate_passed": len(passed_all),
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html_report(passed_df, watchlist_df, stats, now_str), encoding="utf-8")

    print("\n[4/4] 생성 완료!")
    print(f" - CSV  : {OUT_CSV.resolve()}")
    print(f" - HTML : {OUT_HTML.resolve()}")
    print(f" - 핵심 게이트 통과: {len(passed_all)}종목 (Top {len(passed_df)} 출력) | 관찰 후보: {len(watch_all)}종목")


if __name__ == "__main__":
    main()
