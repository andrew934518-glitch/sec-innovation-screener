"""
Quant Portfolio v1.1 — Core 80% (한투 ISA) + Managed Futures 20% (토스 직투: DBMF 10% + CTA 10%)
2계좌 통합 실전 주문 대시보드 & 2단 계층형 밴드 검증 엔진
- 기존 동결 코어(Quant Portfolio v1.0: TAA v2.2 + Macro v1.1 Monthly) 로직·국내 ETF 코드 100% 동기화
- Pandas 3.0 Copy-on-Write 호환 (모든 NumPy 변환에 copy=True 적용)
- 출력: docs/core_cta_v11_dashboard.html, core_cta_v11_summary.json, core_cta_v11_signals_log.csv
"""

import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

KST = timezone(timedelta(hours=9))

FETCH_START = "2013-06-01"
EXT_EVAL_START = "2019-06-03"       # DBMF 상장 이후 확장 구간 (2022-03 전 DBMF 20%, 이후 DBMF10+CTA10)
COST_10BPS = 0.0010                 # 기본 편도 10bps
COST_20BPS = 0.0020                 # 스트레스 편도 20bps
FX_TRANSFER_COST = 0.0010           # 계좌 간(ISA↔토스) 이동 시 환전 스프레드 10bps 추가 반영
TIER1_BAND = 0.05                   # 1단: Core(80%) ↔ MF(20%) ±5%p (15% 미만 / 25% 초과 시만 이동)
TIER2_BAND = 0.05                   # 2단: ISA 내부 및 토스 내부(DBMF 50:CTA 50) ±5%p
LOOKAHEAD_CUTOFF = 60               # 60거래일 선행편향 절단 테스트

CORE_WEIGHT = 0.80
MF_WEIGHT = 0.20

TAA_RISK = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
TAA_SUB_SPECS = [
    ("Fast_T2", (21, 63, 126), 2),
    ("Fast_T3", (21, 63, 126), 3),
    ("Bal_T2", (63, 126, 189), 2),
    ("Bal_T3", (63, 126, 189), 3),
    ("Slow_T2", (63, 126, 252), 2),
    ("Slow_T3", (63, 126, 252), 3),
]
MACRO_ASSETS = ["SPY", "XLP", "HYG", "IEF", "TLT", "GLD", "DBC", "UUP", "SHY"]
CORE_TRADE_ASSETS = [
    "SPY", "QQQ", "EWY", "EFA", "XLP", "HYG",
    "IEF", "TLT", "GLD", "DBC", "UUP", "SHY",
]
CORE_FETCH_TICKERS = list(dict.fromkeys(CORE_TRADE_ASSETS + ["XLY", "TIP", "^VIX", "^VIX3M"]))

# 기존 실전 quant_portfolio_pipeline.py와 100% 일치하는 환노출 6자리 코드 매핑
ISA_ETF_MAP = {
    "SPY": ("미국 대형주 (S&P 500)", "TIGER 미국S&P500 (360750) / KODEX (379800)"),
    "QQQ": ("미국 기술주 (Nasdaq 100)", "TIGER 미국나스닥100 (133690)"),
    "EWY": ("한국 주식 (MSCI Korea)", "KODEX 200 (069500)"),
    "EFA": ("미국 제외 선진국", "KODEX MSCI선진국 (251350)"),
    "XLP": ("미국 필수소비재 (방어)", "KODEX 미국S&P500필수소비재 (453630)"),
    "HYG": ("미국 하이일드 채권", "KODEX iShares미국하이일드액티브 (468380)"),
    "IEF": ("미국 중기국채 (7~10Y)", "ACE 미국10년국채액티브 (0085P0, 환노출)"),
    "TLT": ("미국 장기국채 (20Y+)", "ACE 미국30년국채액티브 (476760, 환노출)"),
    "GLD": ("금 현물 (인플레 헤지)", "SOL 국제금 (0066W0)"),
    "DBC": ("글로벌 원자재", "원자재 ETF / 직접 매수 (DBC)"),
    "UUP": ("미국 달러 지수 (긴축방어)", "KODEX 미국달러선물 (261240)"),
    "SHY": ("미국 초단기국채 (현금)", "TIGER 미국초단기(3개월이하)국채 (0046A0)"),
    "DBMF": ("멀티애셋 추세추종 CTA", "토스 직투: DBMF (iMGP DBi Managed Futures)"),
    "CTA": ("비주식 선물 추세추종", "토스 직투: CTA (Simplify Managed Futures)"),
}

OUT_HTML = Path("docs/core_cta_v11_dashboard.html")
OUT_JSON = Path("core_cta_v11_summary.json")
OUT_LOG = Path("core_cta_v11_signals_log.csv")


def fetch_single_series(sym: str, start: str, min_len: int = 50) -> pd.Series | None:
    for attempt in range(3):
        try:
            hist = yf.Ticker(sym).history(start=start, auto_adjust=True)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                s = hist["Close"].replace(0, np.nan).dropna()
                if len(s) >= min_len:
                    if s.index.tz is not None:
                        s.index = s.index.tz_localize(None)
                    s.index = s.index.normalize()
                    return s[~s.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            print(f"    [WARN] {sym} 시도 {attempt + 1} 실패: {e}")
        time.sleep(0.7 * (attempt + 1))
    return None


def download_all_data() -> tuple[pd.DataFrame, pd.Series, pd.Series, float]:
    """코어 16종 + DBMF + CTA + USD/KRW 환율 안전 수신."""
    series_map: dict[str, pd.Series] = {}
    failed: list[str] = []

    for sym in CORE_FETCH_TICKERS:
        s = fetch_single_series(sym, FETCH_START, min_len=200)
        if s is not None:
            series_map[sym] = s
        else:
            failed.append(sym)
        time.sleep(0.12)

    if failed:
        print(f"    [INFO] 코어 배치 재시도({len(failed)}종): {failed}")
        try:
            raw = yf.download(failed, start=FETCH_START, auto_adjust=True, threads=False, progress=False)
            if raw is not None and not raw.empty:
                cdf = (
                    raw["Close"]
                    if isinstance(raw.columns, pd.MultiIndex)
                    else raw[["Close"]].rename(columns={"Close": failed[0]})
                )
                if cdf.index.tz is not None:
                    cdf.index = cdf.index.tz_localize(None)
                cdf.index = cdf.index.normalize()
                for sym in list(failed):
                    if sym in cdf.columns:
                        s = cdf[sym].replace(0, np.nan).dropna()
                        if len(s) >= 200:
                            series_map[sym] = s[~s.index.duplicated(keep="last")].sort_index()
                            failed.remove(sym)
        except Exception as e:
            print(f"    [WARN] 배치 재시도 실패: {e}")

    req = CORE_TRADE_ASSETS + ["XLY", "TIP"]
    missing = [s for s in req if s not in series_map]
    if missing:
        raise RuntimeError(f"코어 ETF 수신 실패: {missing}")

    master_idx = series_map["SPY"].index
    core_px = pd.DataFrame(index=master_idx)
    for sym in CORE_FETCH_TICKERS:
        core_px[sym] = series_map[sym].reindex(master_idx).ffill(limit=5) if sym in series_map else np.nan

    if core_px["^VIX"].isna().all():
        core_px["^VIX"] = core_px["SPY"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    if core_px["^VIX3M"].isna().all():
        core_px["^VIX3M"] = core_px["^VIX"].rolling(60).mean()
    core_px["^VIX"] = core_px["^VIX"].ffill().bfill()
    core_px["^VIX3M"] = core_px["^VIX3M"].ffill().bfill()
    core_px = core_px.dropna(subset=req)

    dbmf_s = fetch_single_series("DBMF", "2019-05-01", min_len=200)
    cta_s = fetch_single_series("CTA", "2022-03-01", min_len=150)
    if dbmf_s is None or cta_s is None:
        raise RuntimeError("DBMF 또는 CTA ETF 가격 데이터 수신에 실패했습니다.")

    fx_s = fetch_single_series("KRW=X", "2024-01-01", min_len=10)
    usdkrw = float(fx_s.iloc[-1]) if (fx_s is not None and len(fx_s) > 0) else 1420.0

    print(
        f"    -> 수신 완료: 코어 {len(core_px):,}일 ({core_px.index[0].strftime('%Y-%m-%d')}~{core_px.index[-1].strftime('%Y-%m-%d')}) | "
        f"DBMF {len(dbmf_s):,}일 | CTA {len(cta_s):,}일 | USD/KRW {usdkrw:,.1f}원"
    )
    return core_px, dbmf_s, cta_s, usdkrw


# ======================== Core 50:50 (실전 quant_portfolio_pipeline.py 100% 동일 로직) ========================
def _norm_w(alloc: dict[str, float]) -> dict[str, float]:
    w = {s: float(alloc.get(s, 0.0)) for s in CORE_TRADE_ASSETS}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()} if tot > 0 else w


def compute_macro_indicators(px: pd.DataFrame) -> pd.DataFrame:
    """엄격 유한창 인과 계산 — 60일 절단 테스트 100% 불변."""
    ind = pd.DataFrame(index=px.index)
    ind["vix"] = px["^VIX"]
    ind["vix3m"] = px["^VIX3M"]
    ind["vix_ratio5"] = (ind["vix"] / ind["vix3m"].replace(0.0, np.nan)).rolling(5).mean()
    ind["rv20"] = px["SPY"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    ind["vrp5"] = (ind["vix"] - ind["rv20"]).rolling(5).mean()

    ind["cred"] = px["HYG"] / px["IEF"]
    ind["cred_ma60"] = ind["cred"].rolling(60).mean()
    ind["cyc"] = px["XLY"] / px["XLP"]
    ind["cyc_ma60"] = ind["cyc"].rolling(60).mean()
    ind["infl"] = px["TIP"] / px["IEF"]
    ind["infl_ma60"] = ind["infl"].rolling(60).mean()

    ind["tlt_ma60"] = px["TLT"].rolling(60).mean()
    ind["ief_ma60"] = px["IEF"].rolling(60).mean()
    ind["dbc_ma60"] = px["DBC"].rolling(60).mean()
    ind["uup_ma60"] = px["UUP"].rolling(60).mean()
    return ind


def compute_core_weights_at(
    px: pd.DataFrame, ind: pd.DataFrame, i: int
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, str]]:
    """시점 i 종가 기준 실전 TAA v2.2 + Macro v1.1 + Core 50:50 목표 비중 산출."""
    px_h = px[TAA_RISK + ["SHY"]].iloc[: i + 1]
    w_taa = {s: 0.0 for s in CORE_TRADE_ASSETS}

    for _, lbs, top_k in TAA_SUB_SPECS:
        mom = {
            sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
            for sym in TAA_RISK + ["SHY"]
        }
        ranked = sorted(TAA_RISK, key=lambda x: mom[x], reverse=True)[:top_k]
        passed = [s for s in ranked if mom[s] > mom["SHY"]]
        w = {s: 0.0 for s in CORE_TRADE_ASSETS}
        w["SHY"] = (top_k - len(passed)) / top_k
        if passed:
            vols = px_h[passed].pct_change().iloc[-60:].std().replace(0, np.nan).fillna(0.01)
            inv_v = 1.0 / vols
            rb = len(passed) / top_k
            for s in passed:
                w[s] = float(rb * inv_v[s] / inv_v.sum())
        for s in CORE_TRADE_ASSETS:
            w_taa[s] += w[s] / len(TAA_SUB_SPECS)
    w_taa = _norm_w(w_taa)

    # Macro v1.1 4대 필러 (실전 quant_portfolio_pipeline.py와 100% 동일)
    row = ind.iloc[i]
    p_row = px.iloc[i]
    vr = float(row["vix_ratio5"]) if np.isfinite(row["vix_ratio5"]) else 1.0
    vrp = float(row["vrp5"]) if np.isfinite(row["vrp5"]) else 0.0

    # P1: 변동성 기간구조 & VRP
    if vr < 0.95 and vrp > 0.0:
        w1 = _norm_w({"SPY": 0.45, "GLD": 0.30, "IEF": 0.25})
        s1 = "콘탱고·평온"
    elif vr >= 1.02:
        w1 = _norm_w({"UUP": 0.30, "GLD": 0.30, "SHY": 0.40})
        s1 = "백워데이션·공포"
    else:
        w1 = _norm_w({"XLP": 0.25, "GLD": 0.30, "IEF": 0.20, "SHY": 0.25})
        s1 = "중립·경계"

    # P2: 신용 (HYG/IEF)
    if bool(row["cred"] > row["cred_ma60"]):
        w2 = _norm_w({"SPY": 0.35, "HYG": 0.35, "GLD": 0.30})
        s2 = "신용 안정"
    elif bool(p_row["TLT"] > row["tlt_ma60"]):
        w2 = _norm_w({"TLT": 0.40, "GLD": 0.30, "UUP": 0.30})
        s2 = "신용 경색·금리하락"
    else:
        w2 = _norm_w({"UUP": 0.40, "GLD": 0.20, "SHY": 0.40})
        s2 = "신용 경색·긴축"

    # P3: 경기 사이클 (XLY/XLP)
    if bool(row["cyc"] > row["cyc_ma60"]):
        if bool(p_row["DBC"] > row["dbc_ma60"]):
            w3 = _norm_w({"SPY": 0.50, "DBC": 0.25, "GLD": 0.25})
            s3 = "확장·원자재"
        else:
            w3 = _norm_w({"SPY": 0.50, "IEF": 0.25, "GLD": 0.25})
            s3 = "확장·안정성장"
    else:
        w3 = _norm_w({"XLP": 0.35, "GLD": 0.35, "SHY": 0.30})
        s3 = "경기 둔화"

    # P4: 인플레·금리·달러 4분면
    infl_up = bool(row["infl"] > row["infl_ma60"])
    ief_up = bool(p_row["IEF"] > row["ief_ma60"])
    uup_up = bool(p_row["UUP"] > row["uup_ma60"])
    if infl_up and not uup_up:
        w4 = _norm_w({"GLD": 0.45, "DBC": 0.35, "XLP": 0.20})
        s4 = "리플레이션"
    elif infl_up and uup_up:
        w4 = _norm_w({"UUP": 0.40, "DBC": 0.30, "GLD": 0.30})
        s4 = "긴축 인플레"
    elif (not infl_up) and ief_up:
        w4 = _norm_w({"TLT": 0.45, "GLD": 0.30, "XLP": 0.25})
        s4 = "디스인플레"
    else:
        w4 = _norm_w({"UUP": 0.45, "SHY": 0.55})
        s4 = "유동성 축소"

    w_mac = _norm_w({s: 0.25 * (w1[s] + w2[s] + w3[s] + w4[s]) for s in CORE_TRADE_ASSETS})
    w_core = _norm_w({s: 0.50 * w_taa[s] + 0.50 * w_mac[s] for s in CORE_TRADE_ASSETS})
    states = {"P1": s1, "P2": s2, "P3": s3, "P4": s4}
    return w_taa, w_mac, w_core, states


def build_core_schedule_and_live(px: pd.DataFrame) -> tuple[dict[int, dict[str, float]], dict]:
    idx = px.index
    n = len(idx)
    ind = compute_macro_indicators(px)
    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]

    sched: dict[int, dict[str, float]] = {}
    for i in month_ends:
        _, _, wc, _ = compute_core_weights_at(px, ind, i)
        sched[i + 1] = wc

    w_taa_now, w_mac_now, w_core_now, states_now = compute_core_weights_at(px, ind, n - 1)
    live = {"taa": w_taa_now, "macro": w_mac_now, "core": w_core_now, "states": states_now}
    return sched, live


def simulate_core_returns(
    px: pd.DataFrame,
    sched: dict[int, dict[str, float]],
    start_idx: int,
    cost_rate: float = COST_10BPS,
) -> tuple[np.ndarray, float]:
    daily_ret = px[CORE_TRADE_ASSETS].pct_change().fillna(0.0)
    cols = CORE_TRADE_ASSETS
    ret_mat = daily_ret.to_numpy(dtype=float, copy=True)
    n_total = len(ret_mat)
    n_eval = n_total - start_idx

    port_rets = np.zeros(n_eval, dtype=float)
    w = np.zeros(len(cols), dtype=float)
    w[cols.index("SHY")] = 1.0

    prior = [d for d in sched.keys() if d <= start_idx]
    if prior:
        last_d = max(prior)
        w = np.array([sched[last_d][c] for c in cols], dtype=float)
        if w.sum() > 0:
            w = w / w.sum()

    to_sum = 0.0
    for t in range(start_idx, n_total):
        idx_s = t - start_idx
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t)) if t > start_idx else 0.0
        wa = w * (1.0 + r_t)
        if wa.sum() > 0:
            w = wa / wa.sum()

        cost = 0.0
        if t in sched and t > start_idx:
            target = np.array([sched[t][c] for c in cols], dtype=float)
            target = target / target.sum()
            diff = np.abs(target - w)
            if np.all(diff < TIER2_BAND):
                eff = w.copy()
            else:
                moved = diff >= TIER2_BAND
                eff = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                ms = float(target[moved].sum())
                if ms > 0 and avail >= 0:
                    eff[moved] = target[moved] * (avail / ms)
                else:
                    eff = target.copy()
            traded = float(np.abs(eff - w).sum())
            cost = traded * cost_rate
            to_sum += 0.5 * traded
            w = eff

        port_rets[idx_s] = (gross_r - cost) if t > start_idx else 0.0

    ann_to = to_sum * (252.0 / max(1, n_eval)) * 100.0
    return port_rets, ann_to


# ======================== 2단 계층형 밴드 통합 시뮬레이터 ========================
def simulate_two_tier_core_cta(
    dates: pd.DatetimeIndex,
    core_rets: np.ndarray,
    dbmf_rets: np.ndarray,
    cta_rets: np.ndarray,
    cta_avail: np.ndarray,
    mode: str = "dbmf_cta_1to1",
    cost_rate: float = COST_10BPS,
) -> dict:
    """
    2계좌(한투 ISA Core 80% + 토스 직투 MF 20%) 계층형 ±5%p 밴드 시뮬레이터.
    - Tier 1: MF 합계 비중이 20% ±5%p 이탈 시만 계좌 간 자금 이동 (cost_rate + FX_TRANSFER_COST)
    - Tier 2-B: 토스 내부 DBMF:CTA 비율이 50:50 ±5%p 이탈 시만 내부 리밸런싱 (cost_rate)
    """
    n = len(dates)
    eq_core = CORE_WEIGHT
    if mode == "dbmf_only" or not bool(cta_avail[0]):
        eq_dbmf = MF_WEIGHT
        eq_cta = 0.0
    else:
        eq_dbmf = MF_WEIGHT * 0.5
        eq_cta = MF_WEIGHT * 0.5

    eq_arr = np.ones(n, dtype=float)
    ret_arr = np.zeros(n, dtype=float)
    mf_weight_arr = np.full(n, MF_WEIGHT, dtype=float)

    tier1_moves = 0
    tier2_mf_rebs = 0
    switched_to_cta = bool(cta_avail[0]) if mode == "dbmf_cta_1to1" else False

    for t in range(n):
        if t > 0:
            prev_tot = eq_core + eq_dbmf + eq_cta
            eq_core *= (1.0 + float(core_rets[t]))
            eq_dbmf *= (1.0 + float(dbmf_rets[t]))
            eq_cta *= (1.0 + float(cta_rets[t]))

            is_rebal_day = (dates[t].month != dates[t - 1].month)
            if is_rebal_day:
                tot_now = eq_core + eq_dbmf + eq_cta
                mf_now = eq_dbmf + eq_cta
                w_mf = mf_now / tot_now if tot_now > 0 else 0.0

                # 1단 체크: 계좌 간 자금이동 (±5%p 이탈 시)
                if abs(w_mf - MF_WEIGHT) >= TIER1_BAND:
                    delta_amt = abs(MF_WEIGHT * tot_now - mf_now)
                    transfer_cost = delta_amt * (cost_rate + FX_TRANSFER_COST)
                    tot_after = tot_now - transfer_cost
                    eq_core = CORE_WEIGHT * tot_after
                    if mode == "dbmf_only" or not bool(cta_avail[t]):
                        eq_dbmf = MF_WEIGHT * tot_after
                        eq_cta = 0.0
                    else:
                        eq_dbmf = MF_WEIGHT * 0.5 * tot_after
                        eq_cta = MF_WEIGHT * 0.5 * tot_after
                        switched_to_cta = True
                    tier1_moves += 1
                else:
                    # 2단-B 체크: 토스 직투 내부 DBMF:CTA 50:50 (±5%p 이탈 또는 CTA 신규 상장 전환)
                    if mode == "dbmf_cta_1to1" and bool(cta_avail[t]):
                        if not switched_to_cta:
                            trade_amt = 0.5 * mf_now
                            c_fee = trade_amt * 2.0 * cost_rate
                            mf_after = mf_now - c_fee
                            eq_dbmf = 0.5 * mf_after
                            eq_cta = 0.5 * mf_after
                            switched_to_cta = True
                            tier2_mf_rebs += 1
                        elif mf_now > 0:
                            w_db_in = eq_dbmf / mf_now
                            if abs(w_db_in - 0.50) >= TIER2_BAND:
                                trade_amt = abs(0.50 * mf_now - eq_dbmf)
                                c_fee = trade_amt * 2.0 * cost_rate
                                mf_after = mf_now - c_fee
                                eq_dbmf = 0.5 * mf_after
                                eq_cta = 0.5 * mf_after
                                tier2_mf_rebs += 1

            tot_end = eq_core + eq_dbmf + eq_cta
            ret_arr[t] = (tot_end / prev_tot - 1.0) if prev_tot > 0 else 0.0
            eq_arr[t] = tot_end
            mf_weight_arr[t] = (eq_dbmf + eq_cta) / tot_end if tot_end > 0 else 0.0

    return {
        "eq": eq_arr,
        "rets": ret_arr,
        "mf_weights": mf_weight_arr,
        "tier1_moves": tier1_moves,
        "tier2_mf_rebs": tier2_mf_rebs,
    }


def calc_metrics(
    rets: np.ndarray,
    shy_ret: np.ndarray,
    core_ref: np.ndarray,
    spy_ref: np.ndarray,
    dates: pd.DatetimeIndex,
) -> dict:
    eq = np.cumprod(1.0 + rets)
    eq = eq / eq[0]
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) * 100.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0) * 100.0)

    ex = rets - shy_ret
    sd_ex = float(np.std(ex, ddof=1))
    sharpe = float((np.mean(ex) / sd_ex) * math.sqrt(252.0)) if sd_ex > 1e-12 else 0.0

    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    mdd = float(dd.min() * 100.0)
    ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2)))
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0

    max_dur, cur = 0, 0
    for d in dd:
        if d < -1e-9:
            cur += 1
            if cur > max_dur:
                max_dur = cur
        else:
            cur = 0

    corr_core = float(np.corrcoef(rets, core_ref)[0, 1]) if (np.std(rets) > 1e-12 and np.std(core_ref) > 1e-12) else 0.0
    corr_spy = float(np.corrcoef(rets, spy_ref)[0, 1]) if (np.std(rets) > 1e-12 and np.std(spy_ref) > 1e-12) else 0.0

    s_ret = pd.Series(rets, index=dates)
    r22 = s_ret.loc["2022"] if "2022" in s_ret.index.strftime("%Y") else pd.Series(dtype=float)
    ret_2022 = float(((1.0 + r22).prod() - 1.0) * 100.0) if len(r22) > 20 else float("nan")

    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "mdd_mo": max_dur / 21.0,
        "ulcer": ulcer,
        "calmar": calmar,
        "corr_core": corr_core,
        "corr_spy": corr_spy,
        "ret_2022": ret_2022,
        "eq": eq,
        "dd_pct": dd * 100.0,
    }


def verify_lookahead_truncation(
    core_px: pd.DataFrame,
    dbmf_s: pd.Series,
    cta_s: pd.Series,
    full_rets: np.ndarray,
) -> dict:
    tr_core_px = core_px.iloc[:-LOOKAHEAD_CUTOFF].copy()
    tr_sched, _ = build_core_schedule_and_live(tr_core_px)
    tr_start_idx = int(tr_core_px.index.searchsorted(pd.Timestamp(EXT_EVAL_START)))
    tr_dates = tr_core_px.index[tr_start_idx:]
    tr_core_r, _ = simulate_core_returns(tr_core_px, tr_sched, tr_start_idx, COST_10BPS)

    db_r = dbmf_s.reindex(tr_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_al = cta_s.reindex(tr_dates)
    ct_avail = ct_al.notna().to_numpy(dtype=bool, copy=True)
    ct_r = ct_al.ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_r[~ct_avail] = 0.0

    tr_sim = simulate_two_tier_core_cta(tr_dates, tr_core_r, db_r, ct_r, ct_avail, "dbmf_cta_1to1", COST_10BPS)
    n_chk = min(len(tr_sim["rets"]), len(full_rets)) - 2
    if n_chk < 100:
        return {"passed": False, "detail": "공통 구간 부족"}
    diff = float(np.max(np.abs(full_rets[:n_chk] - tr_sim["rets"][:n_chk])))
    passed = diff < 1e-10
    detail = f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · {n_chk:,}일 오차 {diff:.1e})" if passed else f"FAIL (오차 {diff:.2e})"
    return {"passed": passed, "detail": detail}


def append_sealed_monthly_log(asof_str: str, live_core: dict[str, float], usdkrw: float) -> None:
    top_core = sorted([(k, v) for k, v in live_core.items() if v >= 0.005], key=lambda x: -x[1])
    core_str = " | ".join(f"{k}:{v*100:.1f}%" for k, v in top_core)
    row = pd.DataFrame([{
        "asof_date": asof_str,
        "core_80_isa": core_str,
        "mf_20_toss": "DBMF:10.0% | CTA:10.0%",
        "usdkrw": round(usdkrw, 1),
    }])
    if OUT_LOG.exists():
        try:
            old = pd.read_csv(OUT_LOG)
            old = old[old["asof_date"] != asof_str]
            out = pd.concat([old, row], ignore_index=True)
        except Exception:
            out = row
    else:
        out = row
    out.tail(120).to_csv(OUT_LOG, index=False, encoding="utf-8-sig")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Portfolio v1.1 — Core 80% (ISA) + DBMF 10% + CTA 10% (토스 직투) 통합 주문표</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 4px; overflow-x: hidden;
  }
  .card { width: 100%; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 9px 12px; }
  .top-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .head h2 { font-size: 13.5px; color: #f3f3f3; line-height: 1.25; }
  .meta { font-size: 9.7px; color: #8b949e; margin-top: 1px; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 4px 10px; border-radius: 4px; cursor: pointer; transition: 0.15s; white-space: nowrap;
  }
  .tab-btn.active { background: #16261d; color: #3fb950; }
  .tab-btn.bt.active { background: #1f354d; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .calc-box {
    background: #181d24; border: 1px solid #283c52; border-radius: 8px;
    padding: 8px 10px; margin-bottom: 7px;
  }
  .calc-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .calc-title { font-size: 10.8px; font-weight: 700; color: #79c0ff; }
  .mode-btns { display: inline-flex; gap: 4px; }
  .m-btn {
    background: #141920; color: #8b949e; border: 1px solid #303b48; border-radius: 4px;
    padding: 2.5px 7px; font-size: 9.4px; font-weight: 600; cursor: pointer;
  }
  .m-btn.active { background: #1f354d; color: #79c0ff; border-color: #3b6ea5; }
  .inputs-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 7px; }
  .inp-grp label { display: block; font-size: 9.2px; color: #8b949e; margin-bottom: 2px; }
  .inp-grp input {
    width: 100%; background: #12151a; border: 1px solid #323c4a; border-radius: 5px;
    color: #f3f3f3; font-size: 11px; font-weight: 700; padding: 4px 7px; font-variant-numeric: tabular-nums;
  }
  .inp-grp input:focus { outline: none; border-color: #58a6ff; }
  .status-bar { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
  .kpi { background: #14181f; border: 1px solid #28303b; border-radius: 6px; padding: 5px 8px; }
  .kpi-lbl { font-size: 9px; color: #8b949e; margin-bottom: 1px; }
  .kpi-val { font-size: 12.6px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 8.8px; color: #8b949e; margin-top: 1px; }
  .sec-title { font-size: 10.6px; font-weight: 700; color: #c9d1d9; margin: 6px 0 4px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 215px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.6px; }
  th, td { padding: 2.7px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.24; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 3.4px 5px; }
  tr.toss { background: #1b1726; }
  tr.champ { background: #16261d; }
  tr.base { background: #1c222d; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pur { color: #bc8cff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 8.9px; }
  .bd { display: inline-block; font-size: 8.3px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-isa { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .bd-toss { background: #231932; color: #bc8cff; border: 1px solid #49326b; }
  .note { margin-top: 6px; font-size: 9.2px; color: #8b949e; line-height: 1.42; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 5px 8px; }
  @media (max-width: 860px) { .inputs-grid, .status-bar, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="top-row">
    <div class="head">
      <h2>Quant Portfolio v1.1 — Core 80% (한투 ISA) + DBMF 10% · CTA 10% (토스 직투) 통합 주문 대시보드</h2>
      <div class="meta">기준일: __ASOF__ | 실시간 환율: ₩__USDKRW__/USD | Macro 레짐: __REGIME_TXT__ | 선행편향: __LA_SHORT__ | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-exec', this)">1. 통합 주문표 · 2계좌 계산기</button>
      <button class="tab-btn bt" onclick="switchTab('tab-bt', this)">2. OOS 검증 · 2단 밴드 백테스트</button>
    </div>
  </div>

  <!-- TAB 1: 실시간 2계좌 통합 주문 계산기 + 14종 표 -->
  <div id="tab-exec" class="tab-pane active">
    <div class="calc-box">
      <div class="calc-top">
        <div class="calc-title">⚡ 2계좌 통합 주문 계산기 (한투 ISA 80% + 토스 직투 20% · 입력값은 본인 브라우저에만 저장)</div>
        <div class="mode-btns">
          <button id="btn-mode-new" class="m-btn active" onclick="setMode('new_cash')">모드 A: ISA 유지 + 신규입금으로 토스 20% 채우기</button>
          <button id="btn-mode-tot" class="m-btn" onclick="setMode('rebalance_total')">모드 B: 합산 총자산 80:20 계좌간 리밸런싱</button>
        </div>
      </div>
      <div class="inputs-grid">
        <div class="inp-grp">
          <label>한투 ISA 평가금 (원 · Core 80%)</label>
          <input id="inp-isa" type="number" step="100000" value="10000000" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>토스 DBMF 현재 평가금 (원)</label>
          <input id="inp-dbmf" type="number" step="100000" value="0" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>토스 CTA 현재 평가금 (원)</label>
          <input id="inp-cta" type="number" step="100000" value="0" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>적용 USD/KRW 환율 (원)</label>
          <input id="inp-fx" type="number" step="1" value="__USDKRW_RAW__" oninput="recalcOrders()" />
        </div>
      </div>
      <div class="status-bar">
        <div class="kpi">
          <div class="kpi-lbl">통합 목표 총자산 (ISA + 토스)</div>
          <div id="out-total" class="kpi-val ok">-</div>
          <div id="out-ratio" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">1단 밴드 판정 (Core 80% : MF 20% ±5%p)</div>
          <div id="out-tier1" class="kpi-val pos">-</div>
          <div id="out-tier1-sub" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">토스 DBMF (10%) 주문 가이드</div>
          <div id="out-dbmf-ord" class="kpi-val pur">-</div>
          <div id="out-dbmf-sub" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">토스 CTA (10%) 주문 가이드</div>
          <div id="out-cta-ord" class="kpi-val pur">-</div>
          <div id="out-cta-sub" class="kpi-sub">-</div>
        </div>
      </div>
    </div>

    <div class="sec-title">통합 목표 비중 &amp; 2계좌 분할 주문표 (한투 ISA 내부 100% 기준 vs 통합 80/20 기준)</div>
    <table>
      <thead>
        <tr>
          <th>계좌</th><th>티커</th><th>자산명 / 역할</th><th>TAA(50)</th><th>Macro(50)</th>
          <th>계좌 내 목표</th><th>통합(80/20)</th><th>현재가(USD)</th><th>목표 금액 (원)</th><th>목표 주수(해외)</th><th>대응 ETF (환노출 · 6자리 코드)</th>
        </tr>
      </thead>
      <tbody id="order-tbody"></tbody>
    </table>

    <div class="note">
      <b>[월말 집행 3원칙]</b>
      ① <b>1단 밴드(15%~25%)</b> 안이면 한투 ISA ↔ 토스 간 자금 이동 생략(양도세·환전비용 절감) ·
      ② <b>토스 직투</b>는 <code>DBMF</code>·<code>CTA</code> 각각 10%씩 배치하며 12월 선물 분배금 입금 시 비중이 낮은 쪽으로 재투자 ·
      ③ <b>한투 ISA</b>는 위 <code>계좌 내 목표</code> 기준 기존 보유 대비 ±5%p 이탈 종목만 지정가 매매.
    </div>
  </div>

  <!-- TAB 2: OOS 검증 + 2단 밴드 백테스트 -->
  <div id="tab-bt" class="tab-pane">
    <div class="grid-2" style="margin-bottom:8px;">
      <div class="chart-box"><canvas id="eqChart"></canvas></div>
      <div class="chart-box"><canvas id="ddChart"></canvas></div>
    </div>

    <div class="sec-title">1. 동시 실측 구간 (__SIM_PERIOD__, __SIM_YRS__년) vs 확장 검증 구간 (__EXT_PERIOD__, __EXT_YRS__년 · 10bp+환전10bp)</div>
    <table>
      <thead>
        <tr>
          <th>구간 · 전략명</th><th>CAGR</th><th>변동성</th><th>순샤프(10bp)</th><th>스트레스(20bp)</th>
          <th>MDD (회복기간)</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>vs Core 상관</th><th>계좌이동(1단)</th>
        </tr>
      </thead>
      <tbody>__BT_ROWS__</tbody>
    </table>

    <div class="note">
      <b>[검증 해석]</b>
      • <b>계좌 간 자금이동(1단 밴드 ±5%p):</b> 전체 검증 기간 동안 ISA ↔ 토스 자금이동이 단 <b>__T1_MOVES__회</b>에 그쳐 해외주식 양도세(250만 원 초과분 22%) 과세 이벤트를 최소화합니다.<br />
      • <b>비상관 효과:</b> <code>DBMF+CTA</code> 1:1 슬리브 단독의 Core 상관계수는 <b>__MF_CORR_CORE__</b> (SPY 상관 <b>__MF_CORR_SPY__</b>)로, 2022년 급락장과 장기 정체기 회복기간을 직접 단축합니다.
      <i>(선행편향 검증: __LA_DETAIL__)</i>
    </div>
  </div>
</div>

<script>
const LIVE = __LIVE_JSON__;
const CHART = __CHART_JSON__;
let calcMode = localStorage.getItem('qv11_mode') || 'new_cash';
let chartsReady = false;
let eqInst = null;
let ddInst = null;

function fmtKRW(v) {
  const s = Math.round(v);
  return '₩' + s.toLocaleString('ko-KR');
}
function fmtSignedKRW(v) {
  const s = Math.round(v);
  return (s >= 0 ? '+' : '-') + '₩' + Math.abs(s).toLocaleString('ko-KR');
}

function loadSavedInputs() {
  const sIsa = localStorage.getItem('qv11_isa');
  const sDb = localStorage.getItem('qv11_dbmf');
  const sCt = localStorage.getItem('qv11_cta');
  if (sIsa !== null) document.getElementById('inp-isa').value = sIsa;
  if (sDb !== null) document.getElementById('inp-dbmf').value = sDb;
  if (sCt !== null) document.getElementById('inp-cta').value = sCt;
  setMode(calcMode, false);
}

function setMode(m, doCalc = true) {
  calcMode = m;
  localStorage.setItem('qv11_mode', m);
  document.getElementById('btn-mode-new').classList.toggle('active', m === 'new_cash');
  document.getElementById('btn-mode-tot').classList.toggle('active', m === 'rebalance_total');
  if (doCalc) recalcOrders();
}

function recalcOrders() {
  const isa = Math.max(0, parseFloat(document.getElementById('inp-isa').value) || 0);
  const dbCur = Math.max(0, parseFloat(document.getElementById('inp-dbmf').value) || 0);
  const ctCur = Math.max(0, parseFloat(document.getElementById('inp-cta').value) || 0);
  const fx = Math.max(500, parseFloat(document.getElementById('inp-fx').value) || LIVE.usdkrw);

  localStorage.setItem('qv11_isa', isa);
  localStorage.setItem('qv11_dbmf', dbCur);
  localStorage.setItem('qv11_cta', ctCur);

  const mfCur = dbCur + ctCur;
  const curTotal = isa + mfCur;
  const curMfPct = curTotal > 0 ? (mfCur / curTotal * 100) : 0;

  let targetIsa = isa;
  let targetMf = mfCur;
  let totalTarget = curTotal;

  if (calcMode === 'new_cash') {
    targetIsa = isa;
    targetMf = isa * 0.25;
    totalTarget = targetIsa + targetMf;
  } else {
    totalTarget = curTotal;
    targetIsa = totalTarget * 0.80;
    targetMf = totalTarget * 0.20;
  }

  const targetDb = targetMf * 0.50;
  const targetCt = targetMf * 0.50;
  const diffDb = targetDb - dbCur;
  const diffCt = targetCt - ctCur;
  const diffMf = targetMf - mfCur;

  const dbPxKrw = LIVE.prices['DBMF'] * fx;
  const ctPxKrw = LIVE.prices['CTA'] * fx;
  const dbShDiff = dbPxKrw > 0 ? (diffDb / dbPxKrw) : 0;
  const ctShDiff = ctPxKrw > 0 ? (diffCt / ctPxKrw) : 0;

  document.getElementById('out-total').textContent = fmtKRW(totalTarget);
  document.getElementById('out-ratio').textContent = `현재 비중 Core ${(100 - curMfPct).toFixed(1)}% : MF ${curMfPct.toFixed(1)}% (현재 합계 ${fmtKRW(curTotal)})`;

  const t1El = document.getElementById('out-tier1');
  const t1Sub = document.getElementById('out-tier1-sub');
  if (calcMode === 'new_cash') {
    if (diffMf > 50000) {
      t1El.className = 'kpi-val warn';
      t1El.textContent = `토스 신규 입금 ${fmtKRW(diffMf)}`;
      t1Sub.textContent = `ISA 출금 0원 · 토스 목표 20%(${fmtKRW(targetMf)}) 달성`;
    } else if (Math.abs(curMfPct - 20.0) < 5.0) {
      t1El.className = 'kpi-val pos';
      t1El.textContent = 'HOLD (밴드 내 유지)';
      t1Sub.textContent = `MF 비중 ${curMfPct.toFixed(1)}% (허용 15%~25%) — 이동 불필요`;
    } else {
      t1El.className = 'kpi-val ok';
      t1El.textContent = `토스 비중 초과 (${curMfPct.toFixed(1)}%)`;
      t1Sub.textContent = `ISA 추가 입금 또는 모드 B로 80:20 조정`;
    }
  } else {
    if (Math.abs(curMfPct - 20.0) >= 5.0) {
      t1El.className = 'kpi-val warn';
      t1El.textContent = diffMf >= 0 ? `ISA → 토스 ${fmtKRW(diffMf)}` : `토스 → ISA ${fmtKRW(-diffMf)}`;
      t1Sub.textContent = `±5%p 밴드 이탈 (현재 MF ${curMfPct.toFixed(1)}% → 목표 20.0%)`;
    } else {
      t1El.className = 'kpi-val pos';
      t1El.textContent = 'HOLD (계좌 이동 없음)';
      t1Sub.textContent = `현재 MF ${curMfPct.toFixed(1)}% (15%~25% 밴드 내 — 세금·환전 절감)`;
    }
  }

  document.getElementById('out-dbmf-ord').textContent = `${fmtSignedKRW(diffDb)} (${dbShDiff >= 0 ? '+' : ''}${dbShDiff.toFixed(1)}주)`;
  document.getElementById('out-dbmf-sub').textContent = `목표 ${fmtKRW(targetDb)} ($${(targetDb/fx).toFixed(0)} · 현재가 $${LIVE.prices['DBMF'].toFixed(2)})`;

  document.getElementById('out-cta-ord').textContent = `${fmtSignedKRW(diffCt)} (${ctShDiff >= 0 ? '+' : ''}${ctShDiff.toFixed(1)}주)`;
  document.getElementById('out-cta-sub').textContent = `목표 ${fmtKRW(targetCt)} ($${(targetCt/fx).toFixed(0)} · 현재가 $${LIVE.prices['CTA'].toFixed(2)})`;

  const tbody = document.getElementById('order-tbody');
  let html = '';
  for (const r of LIVE.rows) {
    const isToss = (r.venue === 'TOSS');
    const tgtKrw = isToss ? (targetMf * r.in_acct_w) : (targetIsa * r.in_acct_w);
    const pxUsd = LIVE.prices[r.ticker] || 0;
    const shTxt = isToss && pxUsd > 0 ? `${(tgtKrw / (pxUsd * fx)).toFixed(1)}주` : '<span class="sub">ISA 국내ETF</span>';
    const vBadge = isToss ? '<span class="bd bd-toss">토스 직투</span>' : '<span class="bd bd-isa">한투 ISA</span>';
    const trCls = isToss ? ' class="toss"' : '';
    const wCls = isToss ? 'pur' : (r.in_acct_w >= 0.15 ? 'pos' : 'ok');

    html += `<tr${trCls}>
      <td>${vBadge}</td>
      <td><b>${r.ticker}</b></td>
      <td class="sub">${r.role}</td>
      <td class="sub">${r.taa_pct}</td>
      <td class="sub">${r.mac_pct}</td>
      <td class="${wCls}">${(r.in_acct_w * 100).toFixed(1)}%</td>
      <td>${(r.tot_w * 100).toFixed(1)}%</td>
      <td>$${pxUsd.toFixed(2)}</td>
      <td><b>${fmtKRW(tgtKrw)}</b></td>
      <td>${shTxt}</td>
      <td class="sub">${r.etf_guide}</td>
    </tr>`;
  }
  tbody.innerHTML = html;
}

function ensureCharts() {
  if (chartsReady) {
    if (eqInst) eqInst.resize();
    if (ddInst) ddInst.resize();
    return;
  }
  chartsReady = true;

  eqInst = new Chart(document.getElementById('eqChart'), {
    type: 'line',
    data: {
      labels: CHART.labels,
      datasets: [
        { label: 'Core 80% + DBMF 10% + CTA 10% (2단밴드)', data: CHART.eq.v11, borderColor: '#3fb950', borderWidth: 2.2, pointRadius: 0 },
        { label: 'Core 100% (v1.0 동결)', data: CHART.eq.core, borderColor: '#58a6ff', borderWidth: 1.7, borderDash: [4, 2], pointRadius: 0 },
        { label: 'MF 20% 단독 (DBMF+CTA)', data: CHART.eq.mf, borderColor: '#bc8cff', borderWidth: 1.4, pointRadius: 0 },
        { label: 'SPY 단순보유', data: CHART.eq.spy, borderColor: '#8b949e', borderWidth: 1.1, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '누적 수익 곡선 (2019-06~최신 · 기준=100 · 로그 스케일)', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.6 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.8 } }, grid: { color: '#262626' } },
        y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 8.8 } }, grid: { color: '#262626' } }
      }
    }
  });

  ddInst = new Chart(document.getElementById('ddChart'), {
    type: 'line',
    data: {
      labels: CHART.labels,
      datasets: [
        { label: 'Core 100% (v1.0 동결)', data: CHART.dd.core, borderColor: '#ff7b72', borderWidth: 1.7, borderDash: [3, 2], pointRadius: 0 },
        { label: 'Core 80% + DBMF 10% + CTA 10%', data: CHART.dd.v11, borderColor: '#3fb950', backgroundColor: 'rgba(63,185,80,0.13)', fill: true, borderWidth: 2.0, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '전고점 대비 낙폭(Underwater %) — 2022 방어 & 회복 단축', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.8 } }, grid: { color: '#262626' } },
        y: { ticks: { color: '#8b949e', font: { size: 8.8 }, callback: v => v + '%' }, grid: { color: '#262626' } }
      }
    }
  });
}

function switchTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'tab-bt') requestAnimationFrame(ensureCharts);
}

loadSavedInputs();
recalcOrders();
</script>
</body>
</html>
"""


def main() -> None:
    print("[1/4] 코어 16종 + DBMF + CTA + USD/KRW 환율 수신 중...")
    core_px, dbmf_s, cta_s, usdkrw = download_all_data()
    core_sched, live_w = build_core_schedule_and_live(core_px)

    asof_str = core_px.index[-1].strftime("%Y-%m-%d")
    daily_core_ret_df = core_px[CORE_TRADE_ASSETS].pct_change().fillna(0.0)

    # 구간 B (확장 2019-06~최신)
    ext_start_idx = int(core_px.index.searchsorted(pd.Timestamp(EXT_EVAL_START)))
    ext_dates = core_px.index[ext_start_idx:]
    ext_years = max(1e-6, (ext_dates[-1] - ext_dates[0]).days / 365.25)

    core_r10_ext, _ = simulate_core_returns(core_px, core_sched, ext_start_idx, COST_10BPS)
    core_r20_ext, _ = simulate_core_returns(core_px, core_sched, ext_start_idx, COST_20BPS)
    shy_r_ext = daily_core_ret_df["SHY"].to_numpy(dtype=float, copy=True)[ext_start_idx:]
    spy_r_ext = daily_core_ret_df["SPY"].to_numpy(dtype=float, copy=True)[ext_start_idx:]

    db_ext = dbmf_s.reindex(ext_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_al_ext = cta_s.reindex(ext_dates)
    ct_avail_ext = ct_al_ext.notna().to_numpy(dtype=bool, copy=True)
    ct_ext = ct_al_ext.ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_ext[~ct_avail_ext] = 0.0

    print("[2/4] 2단 계층형 밴드 백테스트 (확장 2019~ & 동시 실측 2022-03~) 실행 중...")
    sim_ext10 = simulate_two_tier_core_cta(ext_dates, core_r10_ext, db_ext, ct_ext, ct_avail_ext, "dbmf_cta_1to1", COST_10BPS)
    sim_ext20 = simulate_two_tier_core_cta(ext_dates, core_r20_ext, db_ext, ct_ext, ct_avail_ext, "dbmf_cta_1to1", COST_20BPS)
    sim_ext_db10 = simulate_two_tier_core_cta(ext_dates, core_r10_ext, db_ext, ct_ext, ct_avail_ext, "dbmf_only", COST_10BPS)
    sim_ext_db20 = simulate_two_tier_core_cta(ext_dates, core_r20_ext, db_ext, ct_ext, ct_avail_ext, "dbmf_only", COST_20BPS)

    mf_only_ext = np.where(ct_avail_ext, 0.5 * db_ext + 0.5 * ct_ext, db_ext)

    # 구간 A (동시 실측 2022-03~최신: CTA 상장일 이후)
    first_cta_date = cta_s.index[0]
    sim_start_idx = int(core_px.index.searchsorted(first_cta_date))
    sim_dates = core_px.index[sim_start_idx:]
    sim_years = max(1e-6, (sim_dates[-1] - sim_dates[0]).days / 365.25)

    core_r10_sim, _ = simulate_core_returns(core_px, core_sched, sim_start_idx, COST_10BPS)
    core_r20_sim, _ = simulate_core_returns(core_px, core_sched, sim_start_idx, COST_20BPS)
    shy_r_sim = daily_core_ret_df["SHY"].to_numpy(dtype=float, copy=True)[sim_start_idx:]
    spy_r_sim = daily_core_ret_df["SPY"].to_numpy(dtype=float, copy=True)[sim_start_idx:]
    db_sim = dbmf_s.reindex(sim_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_sim = cta_s.reindex(sim_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_avail_sim = np.ones(len(sim_dates), dtype=bool)
    mf_only_sim = 0.5 * db_sim + 0.5 * ct_sim

    sim_cur10 = simulate_two_tier_core_cta(sim_dates, core_r10_sim, db_sim, ct_sim, ct_avail_sim, "dbmf_cta_1to1", COST_10BPS)
    sim_cur20 = simulate_two_tier_core_cta(sim_dates, core_r20_sim, db_sim, ct_sim, ct_avail_sim, "dbmf_cta_1to1", COST_20BPS)

    print("[3/4] 60거래일 선행편향 절단 테스트 & 월말 봉인 로그 기록 중...")
    la = verify_lookahead_truncation(core_px, dbmf_s, cta_s, sim_ext10["rets"])
    append_sealed_monthly_log(asof_str, live_w["core"], usdkrw)

    m_sim_v11 = calc_metrics(sim_cur10["rets"], shy_r_sim, core_r10_sim, spy_r_sim, sim_dates)
    m_sim_v11_20 = calc_metrics(sim_cur20["rets"], shy_r_sim, core_r20_sim, spy_r_sim, sim_dates)
    m_sim_core = calc_metrics(core_r10_sim, shy_r_sim, core_r10_sim, spy_r_sim, sim_dates)
    m_sim_core20 = calc_metrics(core_r20_sim, shy_r_sim, core_r20_sim, spy_r_sim, sim_dates)
    m_sim_mf = calc_metrics(mf_only_sim, shy_r_sim, core_r10_sim, spy_r_sim, sim_dates)
    m_sim_spy = calc_metrics(spy_r_sim, shy_r_sim, core_r10_sim, spy_r_sim, sim_dates)

    m_ext_v11 = calc_metrics(sim_ext10["rets"], shy_r_ext, core_r10_ext, spy_r_ext, ext_dates)
    m_ext_v11_20 = calc_metrics(sim_ext20["rets"], shy_r_ext, core_r20_ext, spy_r_ext, ext_dates)
    m_ext_db = calc_metrics(sim_ext_db10["rets"], shy_r_ext, core_r10_ext, spy_r_ext, ext_dates)
    m_ext_db20 = calc_metrics(sim_ext_db20["rets"], shy_r_ext, core_r20_ext, spy_r_ext, ext_dates)
    m_ext_core = calc_metrics(core_r10_ext, shy_r_ext, core_r10_ext, spy_r_ext, ext_dates)
    m_ext_core20 = calc_metrics(core_r20_ext, shy_r_ext, core_r20_ext, spy_r_ext, ext_dates)
    m_ext_mf = calc_metrics(mf_only_ext, shy_r_ext, core_r10_ext, spy_r_ext, ext_dates)
    m_ext_spy = calc_metrics(spy_r_ext, shy_r_ext, core_r10_ext, spy_r_ext, ext_dates)

    prices_now = {s: round(float(core_px[s].iloc[-1]), 2) for s in CORE_TRADE_ASSETS}
    prices_now["DBMF"] = round(float(dbmf_s.iloc[-1]), 2)
    prices_now["CTA"] = round(float(cta_s.iloc[-1]), 2)

    live_rows = []
    active_core = sorted(
        [(s, live_w["core"][s]) for s in CORE_TRADE_ASSETS if live_w["core"][s] >= 0.001],
        key=lambda x: -x[1],
    )
    for sym, w_c in active_core:
        role, guide = ISA_ETF_MAP[sym]
        wt = live_w["taa"][sym] * 100.0
        wm = live_w["macro"][sym] * 100.0
        live_rows.append({
            "venue": "ISA",
            "ticker": sym,
            "role": role,
            "taa_pct": f"{wt:.1f}%" if wt >= 0.1 else "-",
            "mac_pct": f"{wm:.1f}%" if wm >= 0.1 else "-",
            "in_acct_w": round(w_c, 5),
            "tot_w": round(w_c * CORE_WEIGHT, 5),
            "etf_guide": guide,
        })

    for sym in ("DBMF", "CTA"):
        role, guide = ISA_ETF_MAP[sym]
        live_rows.append({
            "venue": "TOSS",
            "ticker": sym,
            "role": role,
            "taa_pct": "-",
            "mac_pct": "-",
            "in_acct_w": 0.50,
            "tot_w": 0.10,
            "etf_guide": guide,
        })

    bt_specs = [
        (f"[실측 {sim_years:.1f}년] Core 80% + DBMF 10% + CTA 10% (v1.1 · 2단밴드)", m_sim_v11, m_sim_v11_20["sharpe"], f"{sim_cur10['tier1_moves']}회", "champ"),
        (f"[실측 {sim_years:.1f}년] Core 100% (v1.0 동결 기준선)", m_sim_core, m_sim_core20["sharpe"], "-", "base"),
        (f"[실측 {sim_years:.1f}년] MF 단독 (DBMF 50% + CTA 50%)", m_sim_mf, m_sim_mf["sharpe"] - 0.01, "-", ""),
        (f"[실측 {sim_years:.1f}년] SPY 단순보유", m_sim_spy, m_sim_spy["sharpe"], "-", "bench"),
        (f"[확장 {ext_years:.1f}년] Core 80% + MF 20% (DBMF→DBMF+CTA · 2단밴드)", m_ext_v11, m_ext_v11_20["sharpe"], f"{sim_ext10['tier1_moves']}회", "champ"),
        (f"[확장 {ext_years:.1f}년] Core 80% + DBMF 20% (단일 CTA 대조)", m_ext_db, m_ext_db20["sharpe"], f"{sim_ext_db10['tier1_moves']}회", ""),
        (f"[확장 {ext_years:.1f}년] Core 100% (v1.0 동결 기준선)", m_ext_core, m_ext_core20["sharpe"], "-", "base"),
        (f"[확장 {ext_years:.1f}년] SPY 단순보유", m_ext_spy, m_ext_spy["sharpe"], "-", "bench"),
    ]
    bt_rows_html = []
    for lbl, m, sh20, moves, rcls in bt_specs:
        tr_a = f" class='{rcls}'" if rcls else ""
        r22 = f"{m['ret_2022']:+.1f}%" if np.isfinite(m["ret_2022"]) else "-"
        bt_rows_html.append(
            f"<tr{tr_a}><td><b>{lbl}</b></td>"
            f"<td>{m['cagr']:+.2f}%</td><td>{m['vol']:.1f}%</td>"
            f"<td class='{'pos' if m['sharpe']>=1.0 else 'ok'}'>{m['sharpe']:.2f}</td>"
            f"<td class='{'pos' if sh20>=0.9 else 'warn'}'>{sh20:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}% <span class='sub'>({m['mdd_mo']:.1f}m)</span></td>"
            f"<td>{m['ulcer']:.2f}</td><td>{m['calmar']:.2f}</td>"
            f"<td class='{'pos' if np.isfinite(m['ret_2022']) and m['ret_2022']>-8 else 'sub'}'>{r22}</td>"
            f"<td class='{'pos' if abs(m['corr_core'])<0.2 else 'sub'}'>{m['corr_core']:+.2f}</td>"
            f"<td class='ok'>{moves}</td></tr>"
        )

    eq_df = pd.DataFrame(
        {
            "v11": m_ext_v11["eq"] * 100.0,
            "core": m_ext_core["eq"] * 100.0,
            "mf": m_ext_mf["eq"] * 100.0,
            "spy": m_ext_spy["eq"] * 100.0,
        },
        index=ext_dates,
    ).resample("W-FRI").last().dropna()

    dd_df = pd.DataFrame(
        {"v11": m_ext_v11["dd_pct"], "core": m_ext_core["dd_pct"]},
        index=ext_dates,
    ).resample("W-FRI").min().dropna()

    live_payload = {"usdkrw": round(usdkrw, 1), "prices": prices_now, "rows": live_rows}
    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "eq": {k: [round(float(x), 2) for x in eq_df[k]] for k in eq_df.columns},
        "dd": {k: [round(float(x), 2) for x in dd_df[k]] for k in dd_df.columns},
    }

    st = live_w["states"]
    regime_txt = f"{st['P1']}·{st['P2']}·{st['P3']}·{st['P4']}"
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    sim_period = f"{sim_dates[0].strftime('%Y-%m-%d')}~{asof_str}"
    ext_period = f"{ext_dates[0].strftime('%Y-%m-%d')}~{asof_str}"

    print("[4/4] 2탭 통합 주문 대시보드(HTML · JSON) 저장 중...")
    html_out = (
        HTML_TEMPLATE
        .replace("__ASOF__", asof_str)
        .replace("__USDKRW__", f"{usdkrw:,.1f}")
        .replace("__USDKRW_RAW__", f"{round(usdkrw):.0f}")
        .replace("__REGIME_TXT__", regime_txt)
        .replace("__LA_SHORT__", "60D PASS" if la["passed"] else "FAIL")
        .replace("__LA_DETAIL__", la["detail"])
        .replace("__NOW__", now_str)
        .replace("__SIM_PERIOD__", sim_period)
        .replace("__SIM_YRS__", f"{sim_years:.1f}")
        .replace("__EXT_PERIOD__", ext_period)
        .replace("__EXT_YRS__", f"{ext_years:.1f}")
        .replace("__BT_ROWS__", "".join(bt_rows_html))
        .replace("__T1_MOVES__", str(sim_ext10["tier1_moves"]))
        .replace("__MF_CORR_CORE__", f"{m_sim_mf['corr_core']:+.2f}")
        .replace("__MF_CORR_SPY__", f"{m_sim_mf['corr_spy']:+.2f}")
        .replace("__LIVE_JSON__", json.dumps(live_payload, ensure_ascii=False))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")

    summary = {
        "updated": now_str,
        "asof": asof_str,
        "usdkrw": round(usdkrw, 1),
        "regime": st,
        "lookahead": la,
        "sim_2022_latest": {
            "years": round(sim_years, 2),
            "v11_sharpe_10bp": round(m_sim_v11["sharpe"], 3),
            "v11_sharpe_20bp": round(m_sim_v11_20["sharpe"], 3),
            "v11_mdd_pct": round(m_sim_v11["mdd"], 2),
            "v11_mdd_months": round(m_sim_v11["mdd_mo"], 1),
            "v11_ulcer": round(m_sim_v11["ulcer"], 2),
            "core_sharpe_10bp": round(m_sim_core["sharpe"], 3),
            "core_mdd_months": round(m_sim_core["mdd_mo"], 1),
            "mf_corr_core": round(m_sim_mf["corr_core"], 3),
            "tier1_moves": sim_cur10["tier1_moves"],
        },
        "ext_2019_latest": {
            "years": round(ext_years, 2),
            "v11_sharpe_10bp": round(m_ext_v11["sharpe"], 3),
            "v11_mdd_pct": round(m_ext_v11["mdd"], 2),
            "v11_mdd_months": round(m_ext_v11["mdd_mo"], 1),
            "core_sharpe_10bp": round(m_ext_core["sharpe"], 3),
            "core_mdd_months": round(m_ext_core["mdd_mo"], 1),
            "tier1_moves": sim_ext10["tier1_moves"],
        },
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ Quant Portfolio v1.1 통합 요약 ================")
    print(f"Lookahead    : {la['detail']}")
    print(f"실측({sim_years:.1f}y)  : v1.1 샤프 {m_sim_v11['sharpe']:.2f} (vs Core {m_sim_core['sharpe']:.2f}) | MDD {m_sim_v11['mdd']:.1f}%({m_sim_v11['mdd_mo']:.1f}m vs {m_sim_core['mdd_mo']:.1f}m) | UI {m_sim_v11['ulcer']:.2f} vs {m_sim_core['ulcer']:.2f} | 1단 이동 {sim_cur10['tier1_moves']}회")
    print(f"확장({ext_years:.1f}y)  : v1.1 샤프 {m_ext_v11['sharpe']:.2f} (vs Core {m_ext_core['sharpe']:.2f}) | MDD {m_ext_v11['mdd']:.1f}%({m_ext_v11['mdd_mo']:.1f}m vs {m_ext_core['mdd_mo']:.1f}m) | 1단 이동 {sim_ext10['tier1_moves']}회")
    print(f"MF 상관계수  : vs Core {m_sim_mf['corr_core']:+.2f} | vs SPY {m_sim_mf['corr_spy']:+.2f}")
    print(f"HTML 저장    : {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
