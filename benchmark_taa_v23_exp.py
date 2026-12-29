"""
Quant TAA v2.3-exp Research Benchmark (Track 3)
- 목표: 동결된 Live TAA v2.2 (Ensemble_All6 + 60d InvVol) vs
        [A] skfolio HRP(LedoitWolf) / HRP-Tilt / HERC(CDaR)
        [B] Keller PAA 시장 폭 방어 / DAA 카나리아(VWO·BND) 방어
        [C] 결합형(Canary+HRP, PAA+HERC)
        12년 외표본 정면 비교 + Core 50:50 합산 시너지 + 20bps 스트레스 + DSR(N=42) + 60일 절단 검증
- 출력: docs/taa_v23_benchmark.html (노션 2탭 컴팩트), taa_v23_benchmark_summary.csv/json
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
from scipy.stats import kurtosis, norm, skew

try:
    from skfolio import RiskMeasure
    from skfolio.moments import LedoitWolf
    from skfolio.optimization import (
        HierarchicalEqualRiskContribution,
        HierarchicalRiskParity,
    )
    from skfolio.prior import EmpiricalPrior

    HAS_SKFOLIO = True
except ImportError:
    HAS_SKFOLIO = False

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

KST = timezone(timedelta(hours=9))

FETCH_START = "2013-01-01"      # 252일 모멘텀 + 189일 HERC 공분산 워밍업 확보
EVAL_START = "2015-01-02"       # Track 2(certify_backtest.py)와 동일 12년 공통 OOS 구간
COST_10BPS = 0.0010             # 기본 비용: 편도 10bps
COST_20BPS = 0.0020             # 스트레스 비용: 편도 20bps
BAND_THRESHOLD = 0.05           # 기존 코어 동일 ±5%p 비중 밴드
LOOKAHEAD_CUTOFF = 60           # 60거래일 선행편향 절단 테스트
HISTORY_TOTAL_TRIALS = 42       # 기존 35회 + 이번 Track 3 실험 7종 누적 반영

OUT_HTML = Path("docs/taa_v23_benchmark.html")
OUT_CSV = Path("taa_v23_benchmark_summary.csv")
OUT_JSON = Path("taa_v23_benchmark_summary.json")

TAA_RISK = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
CANARY_ASSETS = ["VWO", "BND"]
TAA_SUB_SPECS = [
    ("Fast_T2", (21, 63, 126), 2),
    ("Fast_T3", (21, 63, 126), 3),
    ("Bal_T2", (63, 126, 189), 2),
    ("Bal_T3", (63, 126, 189), 3),
    ("Slow_T2", (63, 126, 252), 2),
    ("Slow_T3", (63, 126, 252), 3),
]
MACRO_ASSETS = ["SPY", "XLP", "GLD", "TLT", "IEF", "UUP", "HYG", "DBC", "SHY"]
ALL_TRADE_ASSETS = list(dict.fromkeys(TAA_RISK + MACRO_ASSETS))
ALL_FETCH_TICKERS = list(
    dict.fromkeys(ALL_TRADE_ASSETS + CANARY_ASSETS + ["XLY", "TIP", "^VIX", "^VIX3M"])
)


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """GitHub Actions 환경 무결성 확보: 개별 순차 조회 + 재시도 + 배치 폴백."""
    series_map: dict[str, pd.Series] = {}
    failed: list[str] = []

    for sym in tickers:
        got = None
        for attempt in range(3):
            try:
                hist = yf.Ticker(sym).history(start=start, auto_adjust=True)
                if hist is not None and not hist.empty and "Close" in hist.columns:
                    s = hist["Close"].replace(0, np.nan).dropna()
                    if len(s) >= 200:
                        if s.index.tz is not None:
                            s.index = s.index.tz_localize(None)
                        s.index = s.index.normalize()
                        s = s[~s.index.duplicated(keep="last")].sort_index()
                        got = s
                        break
            except Exception as e:
                print(f"    [WARN] {sym} 시도 {attempt + 1} 실패: {e}")
            time.sleep(0.7 * (attempt + 1))

        if got is not None:
            series_map[sym] = got
        else:
            failed.append(sym)
        time.sleep(0.12)

    if failed:
        print(f"    [INFO] 배치 재시도 대상({len(failed)}종): {failed}")
        try:
            raw = yf.download(failed, start=start, auto_adjust=True, threads=False, progress=False)
            if raw is not None and not raw.empty:
                close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": failed[0]})
                if close_df.index.tz is not None:
                    close_df.index = close_df.index.tz_localize(None)
                close_df.index = close_df.index.normalize()
                for sym in list(failed):
                    if sym in close_df.columns:
                        s = close_df[sym].replace(0, np.nan).dropna()
                        if len(s) >= 200:
                            series_map[sym] = s[~s.index.duplicated(keep="last")].sort_index()
                            failed.remove(sym)
        except Exception as e:
            print(f"    [WARN] 배치 재시도 실패: {e}")

    required = ALL_TRADE_ASSETS + CANARY_ASSETS + ["XLY", "TIP"]
    missing = [s for s in required if s not in series_map]
    if missing:
        raise RuntimeError(f"핵심 ETF 데이터 수신 실패: {missing}")

    master_idx = series_map["SPY"].index
    px = pd.DataFrame(index=master_idx)
    for sym in tickers:
        if sym in series_map:
            px[sym] = series_map[sym].reindex(master_idx).ffill(limit=5)
        else:
            px[sym] = np.nan

    if px["^VIX"].isna().all():
        px["^VIX"] = 18.0
    if px["^VIX3M"].isna().all():
        px["^VIX3M"] = 19.0
    px["^VIX"] = px["^VIX"].ffill().bfill()
    px["^VIX3M"] = px["^VIX3M"].ffill().bfill()

    px = px.dropna(subset=required)
    if len(px) < 500 or px.index[-1] <= pd.Timestamp(EVAL_START):
        raise RuntimeError(f"유효 가격 구간 부족: {len(px)}행")

    print(
        f"    -> 수신 완료: {len(series_map)}/{len(tickers)}종목 · "
        f"{len(px):,}거래일 ({px.index[0].strftime('%Y-%m-%d')} ~ {px.index[-1].strftime('%Y-%m-%d')})"
    )
    return px


# ======================== skfolio 배분 엔진 ========================
def _empirical_cdar_95(r: np.ndarray) -> float:
    eq = np.cumprod(1.0 + r)
    dd = 1.0 - eq / np.maximum.accumulate(eq)
    q = float(np.percentile(dd, 95))
    tail = dd[dd >= q]
    val = float(np.mean(tail)) if len(tail) > 0 else float(np.max(dd))
    return max(val, 1e-4)


def _inv_vol_weights(ret_win: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    vols = ret_win[cols].std(ddof=1).replace(0, np.nan).fillna(0.01).clip(lower=0.003)
    inv = 1.0 / vols
    tot = float(inv.sum())
    return {c: float(inv[c] / tot) for c in cols}


def allocate_skfolio_hrp(ret_win: pd.DataFrame, active_cols: list[str]) -> dict[str, float]:
    """skfolio HierarchicalRiskParity + LedoitWolf 공분산 수축 배분."""
    if not active_cols:
        return {}
    if len(active_cols) == 1:
        return {active_cols[0]: 1.0}

    X = ret_win[active_cols].dropna()
    if len(X) < 30:
        return _inv_vol_weights(ret_win, active_cols)

    # 2개 자산일 때는 Ledoit-Wolf 역분산이 HRP와 수학적으로 동일
    if len(active_cols) == 2 or not HAS_SKFOLIO:
        cov = np.cov(X.values, rowvar=False)
        inv_var = 1.0 / np.maximum(np.diag(cov), 1e-8)
        w = inv_var / inv_var.sum()
        return {c: float(w[k]) for k, c in enumerate(active_cols)}

    try:
        model = HierarchicalRiskParity(
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
        )
        model.fit(X)
        w = np.asarray(model.weights_, dtype=float)
        if np.all(np.isfinite(w)) and w.sum() > 0:
            w = np.maximum(w, 0.0)
            w = w / w.sum()
            return {c: float(w[k]) for k, c in enumerate(active_cols)}
    except Exception:
        pass

    return _inv_vol_weights(ret_win, active_cols)


def allocate_skfolio_herc_cdar(ret_win: pd.DataFrame, active_cols: list[str]) -> dict[str, float]:
    """skfolio HierarchicalEqualRiskContribution (CDaR · LedoitWolf) 배분."""
    if not active_cols:
        return {}
    if len(active_cols) == 1:
        return {active_cols[0]: 1.0}

    X = ret_win[active_cols].dropna()
    if len(X) < 40:
        return _inv_vol_weights(ret_win, active_cols)

    # 2개 자산일 때는 실루엣 군집화 불가 -> 해석적 역-CDaR 배분
    if len(active_cols) == 2 or not HAS_SKFOLIO:
        cdars = np.array([_empirical_cdar_95(X[c].values) for c in active_cols], dtype=float)
        inv = 1.0 / cdars
        w = inv / inv.sum()
        return {c: float(w[k]) for k, c in enumerate(active_cols)}

    try:
        model = HierarchicalEqualRiskContribution(
            risk_measure=RiskMeasure.CDAR,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
        )
        model.fit(X)
        w = np.asarray(model.weights_, dtype=float)
        if np.all(np.isfinite(w)) and w.sum() > 0:
            w = np.maximum(w, 0.0)
            w = w / w.sum()
            return {c: float(w[k]) for k, c in enumerate(active_cols)}
    except Exception:
        return allocate_skfolio_hrp(ret_win, active_cols)

    return allocate_skfolio_hrp(ret_win, active_cols)


# ======================== 방어 로직 (PAA · DAA 카나리아) ========================
def calc_daa_canary_scale(px: pd.DataFrame, i: int) -> float:
    """
    Keller DAA 카나리아(VWO · BND) 13612W 모멘텀 스코어:
    0개 음수 -> 위험노출 1.00 / 1개 음수 -> 0.50 / 2개 음수 -> 0.00 (전액 SHY)
    """
    bad = 0
    for sym in CANARY_ASSETS:
        p0 = float(px[sym].iloc[i])
        r1 = p0 / float(px[sym].iloc[i - 21]) - 1.0
        r3 = p0 / float(px[sym].iloc[i - 63]) - 1.0
        r6 = p0 / float(px[sym].iloc[i - 126]) - 1.0
        r12 = p0 / float(px[sym].iloc[i - 252]) - 1.0
        score_13612w = 12.0 * r1 + 4.0 * r3 + 2.0 * r6 + 1.0 * r12
        if score_13612w <= 0.0:
            bad += 1
    if bad == 0:
        return 1.0
    if bad == 1:
        return 0.5
    return 0.0


def calc_paa_breadth_cash_floor(px: pd.DataFrame, i: int) -> float:
    """
    Keller PAA 시장 폭(Breadth) 보호 현금 하한선:
    위험자산 6종 중 252일 SMA 상회(또는 SHY 대비 우위) 종목 수 n_good 산출.
    n1 = 2 적용 -> CP = min(1.0, (6 - n_good) / 4.0)
    (6개 통과 0%, 5개 25%, 4개 50%, 3개 75%, ≤2개 100% 현금)
    """
    n_good = 0
    shy_mom = float(
        np.mean([float(px["SHY"].iloc[i]) / float(px["SHY"].iloc[i - lb]) - 1.0 for lb in (63, 126, 252)])
    )
    for sym in TAA_RISK:
        p0 = float(px[sym].iloc[i])
        sma12 = float(px[sym].iloc[i - 251 : i + 1].mean())
        mom = float(np.mean([p0 / float(px[sym].iloc[i - lb]) - 1.0 for lb in (63, 126, 252)]))
        if (p0 > sma12) and (mom > shy_mom):
            n_good += 1

    n_tot = len(TAA_RISK)
    n1 = 2
    cp = min(1.0, max(0.0, (n_tot - n_good) / float(n_tot - n1)))
    return float(cp)


def rescale_risk_with_cash(base_w: dict[str, float], target_cash: float) -> dict[str, float]:
    """위험자산 상대비율을 유지하면서 총 현금(SHY) 비중을 target_cash로 스케일링."""
    target_cash = min(1.0, max(0.0, float(target_cash)))
    out = {s: 0.0 for s in ALL_TRADE_ASSETS}
    risk_sum = sum(base_w.get(s, 0.0) for s in TAA_RISK)
    if risk_sum <= 1e-12 or target_cash >= 0.9999:
        out["SHY"] = 1.0
        return out

    risk_budget = 1.0 - target_cash
    for s in TAA_RISK:
        out[s] = base_w.get(s, 0.0) / risk_sum * risk_budget
    out["SHY"] = target_cash
    return out


# ======================== 전략 스케줄 생성기 ========================
def build_all_taa_candidates(px: pd.DataFrame) -> dict[str, dict[int, dict[str, float]]]:
    idx = px.index
    n = len(idx)
    daily_ret = px[ALL_TRADE_ASSETS].pct_change(fill_method=None).fillna(0.0)
    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]

    scheds: dict[str, dict[int, dict[str, float]]] = {
        "TAA_v2.2_Frozen": {},
        "A1_HRP_LW": {},
        "A2_HRP_Tilt": {},
        "A3_HERC_CDaR": {},
        "B1_PAA_Breadth": {},
        "B2_DAA_Canary": {},
        "C1_Canary_HRP": {},
        "C2_PAA_HERC": {},
    }

    for i in month_ends:
        px_h = px.iloc[: i + 1]
        vols60 = daily_ret[TAA_RISK].iloc[max(0, i - 59) : i + 1].std(ddof=1).replace(0, np.nan).fillna(0.01).clip(lower=0.003)

        # 1) 동결 기준선 TAA v2.2 (Ensemble_All6 + 60d InvVol)
        ens_w = {s: 0.0 for s in ALL_TRADE_ASSETS}
        for _, lbs, top_k in TAA_SUB_SPECS:
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
                for sym in TAA_RISK + ["SHY"]
            }
            ranked = sorted(TAA_RISK, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom["SHY"]]
            w = {s: 0.0 for s in ALL_TRADE_ASSETS}
            w["SHY"] = (top_k - len(passed)) / top_k
            if passed:
                inv_v = 1.0 / vols60[passed]
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            for s in ALL_TRADE_ASSETS:
                ens_w[s] += w[s] / len(TAA_SUB_SPECS)

        scheds["TAA_v2.2_Frozen"][i + 1] = ens_w

        # 활성 위험자산 풀 & 기본 위험예산
        active_risk = [s for s in TAA_RISK if ens_w[s] > 1e-6]
        base_cash = ens_w["SHY"]
        base_risk_budget = 1.0 - base_cash

        # 2) [A1] skfolio HRP (Ledoit-Wolf 126d)
        ret_126 = daily_ret[TAA_RISK].iloc[max(0, i - 125) : i + 1]
        hrp_sub = allocate_skfolio_hrp(ret_126, active_risk)
        w_hrp = {s: 0.0 for s in ALL_TRADE_ASSETS}
        w_hrp["SHY"] = base_cash
        for s, val in hrp_sub.items():
            w_hrp[s] = base_risk_budget * val
        scheds["A1_HRP_LW"][i + 1] = w_hrp

        # 3) [A2] HRP-Tilt (50% TAA v2.2 모멘텀 빈도 + 50% skfolio HRP-LW)
        w_tilt = {s: 0.5 * ens_w[s] + 0.5 * w_hrp[s] for s in ALL_TRADE_ASSETS}
        scheds["A2_HRP_Tilt"][i + 1] = w_tilt

        # 4) [A3] skfolio HERC (CDaR · 189d)
        ret_189 = daily_ret[TAA_RISK].iloc[max(0, i - 188) : i + 1]
        herc_sub = allocate_skfolio_herc_cdar(ret_189, active_risk)
        w_herc = {s: 0.0 for s in ALL_TRADE_ASSETS}
        w_herc["SHY"] = base_cash
        for s, val in herc_sub.items():
            w_herc[s] = base_risk_budget * val
        scheds["A3_HERC_CDaR"][i + 1] = w_herc

        # 5) [B1] Keller PAA 시장 폭 방어 (현금 하한선 적용)
        paa_floor = calc_paa_breadth_cash_floor(px, i)
        eff_cash_paa = max(base_cash, paa_floor)
        scheds["B1_PAA_Breadth"][i + 1] = rescale_risk_with_cash(ens_w, eff_cash_paa)

        # 6) [B2] Keller DAA 카나리아(VWO·BND) 방어
        canary_scale = calc_daa_canary_scale(px, i)
        eff_cash_can = 1.0 - (base_risk_budget * canary_scale)
        scheds["B2_DAA_Canary"][i + 1] = rescale_risk_with_cash(ens_w, eff_cash_can)

        # 7) [C1] 결합: DAA 카나리아 + skfolio HRP-LW
        scheds["C1_Canary_HRP"][i + 1] = rescale_risk_with_cash(w_hrp, eff_cash_can)

        # 8) [C2] 결합: PAA 시장 폭 + skfolio HERC-CDaR
        scheds["C2_PAA_HERC"][i + 1] = rescale_risk_with_cash(w_herc, eff_cash_paa)

    return scheds


def build_macro_v11_schedule(px: pd.DataFrame) -> dict[int, dict[str, float]]:
    """Core 50:50 시너지 검증용 Macro v1.1 Monthly (Track 2와 100% 동일)."""
    idx = px.index
    n = len(idx)
    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]
    out: dict[int, dict[str, float]] = {}

    for i in month_ends:
        def _ratio_above_ma60(num: str, den: str) -> bool:
            r = px[num].iloc[max(0, i - 59) : i + 1] / px[den].iloc[max(0, i - 59) : i + 1]
            return bool(r.iloc[-1] > r.mean())

        def _above_ma60(sym: str) -> bool:
            s = px[sym].iloc[max(0, i - 59) : i + 1]
            return bool(s.iloc[-1] > s.mean())

        vix_ratio = (px["^VIX"].iloc[max(0, i - 4) : i + 1] / px["^VIX3M"].iloc[max(0, i - 4) : i + 1]).mean()
        spy_r20 = px["SPY"].pct_change().iloc[max(1, i - 19) : i + 1].std() * math.sqrt(252) * 100.0
        vix_5d = px["^VIX"].iloc[max(0, i - 4) : i + 1].mean()
        vrp_pos = (vix_5d - spy_r20) > 0.0

        if vix_ratio < 0.95 and vrp_pos:
            p1 = {"SPY": 0.50, "HYG": 0.25, "GLD": 0.25}
        elif vix_ratio >= 1.02:
            p1 = {"SHY": 0.45, "TLT": 0.30, "GLD": 0.25}
        else:
            p1 = {"SPY": 0.25, "IEF": 0.25, "GLD": 0.25, "SHY": 0.25}

        if _ratio_above_ma60("HYG", "IEF"):
            p2 = {"SPY": 0.45, "HYG": 0.35, "GLD": 0.20}
        elif _above_ma60("TLT"):
            p2 = {"TLT": 0.45, "IEF": 0.30, "GLD": 0.25}
        else:
            p2 = {"UUP": 0.35, "SHY": 0.40, "GLD": 0.25}

        if _ratio_above_ma60("XLY", "XLP"):
            p3 = {"SPY": 0.45, "DBC": 0.30, "GLD": 0.25} if _above_ma60("DBC") else {"SPY": 0.45, "IEF": 0.30, "GLD": 0.25}
        else:
            p3 = {"XLP": 0.40, "GLD": 0.35, "SHY": 0.25}

        tip_up = _ratio_above_ma60("TIP", "IEF")
        ief_up = _above_ma60("IEF")
        uup_up = _above_ma60("UUP")
        if tip_up and not ief_up:
            p4 = {"GLD": 0.40, "DBC": 0.30, "UUP": 0.30}
        elif tip_up and ief_up:
            p4 = {"GLD": 0.45, "DBC": 0.25, "IEF": 0.30}
        elif not tip_up and ief_up:
            p4 = {"TLT": 0.45, "IEF": 0.35, "GLD": 0.20}
        else:
            p4 = {"UUP": 0.45, "SHY": 0.35, "GLD": 0.20} if uup_up else {"SHY": 0.50, "GLD": 0.30, "IEF": 0.20}

        agg = {s: 0.0 for s in ALL_TRADE_ASSETS}
        for p in (p1, p2, p3, p4):
            for sym, val in p.items():
                agg[sym] += 0.25 * val
        out[i + 1] = agg

    return out


# ======================== 시뮬레이터 · 지표 · 통계 검증 ========================
def simulate_schedule(
    daily_ret: pd.DataFrame,
    exec_weights: dict[int, dict[str, float]],
    eval_start_idx: int,
    band: float = BAND_THRESHOLD,
    cost_rate: float = COST_10BPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    cols = list(daily_ret.columns)
    col_idx = {c: k for k, c in enumerate(cols)}
    ret_mat = daily_ret.values.astype(float)
    n_total = len(ret_mat)
    n_eval = n_total - eval_start_idx

    eq = np.ones(n_eval, dtype=float)
    port_rets = np.zeros(n_eval, dtype=float)
    w = np.zeros(len(cols), dtype=float)
    w[col_idx["SHY"]] = 1.0

    prior_days = [d for d in exec_weights.keys() if d <= eval_start_idx]
    if prior_days:
        last_d = max(prior_days)
        w = np.array([exec_weights[last_d].get(c, 0.0) for c in cols], dtype=float)
        if w.sum() > 0:
            w = w / w.sum()

    cur_eq = 1.0
    to_sum = 0.0

    for t in range(eval_start_idx, n_total):
        idx_s = t - eval_start_idx
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t)) if t > eval_start_idx else 0.0
        w_after = w * (1.0 + r_t)
        if w_after.sum() > 0:
            w = w_after / w_after.sum()

        cost = 0.0
        if t in exec_weights and t > eval_start_idx:
            target = np.array([exec_weights[t].get(c, 0.0) for c in cols], dtype=float)
            if target.sum() > 0:
                target = target / target.sum()
            diff = np.abs(target - w)
            if band > 0 and np.all(diff < band):
                eff = w.copy()
            elif band > 0:
                moved = diff >= band
                eff = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                m_sum = float(target[moved].sum())
                if m_sum > 0.0 and avail >= 0.0:
                    eff[moved] = target[moved] * (avail / m_sum)
                else:
                    eff = target.copy()
            else:
                eff = target.copy()

            traded = float(np.abs(eff - w).sum())
            cost = traded * cost_rate
            to_sum += 0.5 * traded
            w = eff

        net_r = (gross_r - cost) if t > eval_start_idx else 0.0
        if t > eval_start_idx:
            cur_eq *= (1.0 + net_r)
        eq[idx_s] = cur_eq
        port_rets[idx_s] = net_r

    ann_to = to_sum * (252.0 / max(1, n_eval)) * 100.0
    return eq, port_rets, ann_to


def calc_metrics(eq: np.ndarray, rets: np.ndarray, shy_ret: np.ndarray, dates: pd.DatetimeIndex, to_ann: float) -> dict:
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) * 100.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0) * 100.0)
    ex = rets - shy_ret
    sd_ex = float(np.std(ex, ddof=1))
    sr_d = float(np.mean(ex) / sd_ex) if sd_ex > 1e-12 else 0.0
    sharpe = sr_d * math.sqrt(252.0)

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

    s_ret = pd.Series(rets, index=dates)
    r2022_s = s_ret.loc["2022"] if "2022" in s_ret.index.strftime("%Y") else pd.Series(dtype=float)
    ret_2022 = float(((1.0 + r2022_s).prod() - 1.0) * 100.0) if len(r2022_s) > 20 else float("nan")

    g3 = float(skew(ex, bias=False))
    g4 = float(kurtosis(ex, fisher=False, bias=False))
    vf = max(1e-12, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2))
    psr = float(norm.cdf(sr_d * math.sqrt(len(ex) - 1.0) / math.sqrt(vf))) * 100.0

    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sr_daily": sr_d,
        "skew": g3,
        "kurt": g4,
        "psr": psr,
        "mdd": mdd,
        "mdd_days": max_dur,
        "mdd_mo": max_dur / 21.0,
        "ulcer": ulcer,
        "calmar": calmar,
        "ret_2022": ret_2022,
        "turnover": to_ann,
        "eq": eq,
        "dd_pct": dd * 100.0,
    }


def calc_dsr_pct(sr_d: float, T: int, g3: float, g4: float, var_sr_d: float, n_trials: float) -> float:
    if n_trials <= 1.0001 or var_sr_d <= 1e-14:
        sr0_d = 0.0
    else:
        emc = 0.5772156649015329
        sr0_d = math.sqrt(var_sr_d) * (
            (1.0 - emc) * float(norm.ppf(1.0 - 1.0 / n_trials))
            + emc * float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        )
    vf = max(1e-12, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2))
    z = (sr_d - sr0_d) * math.sqrt(max(1, T - 1)) / math.sqrt(vf)
    return float(norm.cdf(z) * 100.0)


def verify_lookahead_truncation(px: pd.DataFrame, full_rets_c1: np.ndarray, eval_start_idx: int) -> dict:
    """60거래일 절단 테스트: C1_Canary_HRP (카나리아 + skfolio HRP 동시 검증)."""
    trunc_px = px.iloc[:-LOOKAHEAD_CUTOFF].copy()
    trunc_ret = trunc_px[ALL_TRADE_ASSETS].pct_change(fill_method=None).fillna(0.0)
    trunc_scheds = build_all_taa_candidates(trunc_px)
    _, trunc_r, _ = simulate_schedule(
        trunc_ret, trunc_scheds["C1_Canary_HRP"], eval_start_idx, band=BAND_THRESHOLD, cost_rate=COST_10BPS
    )
    check_len = len(trunc_r) - 2
    if check_len < 100:
        return {"passed": False, "detail": "공통 구간 부족"}
    diff = float(np.max(np.abs(full_rets_c1[:check_len] - trunc_r[:check_len])))
    passed = diff < 1e-10
    detail = f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · {check_len:,}일 오차 {diff:.1e})" if passed else f"FAIL (오차 {diff:.2e})"
    return {"passed": passed, "detail": detail}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TAA v2.3-exp 연구 벤치마크 (skfolio HRP/HERC · 카나리아 · PAA)</title>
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
  .meta { font-size: 9.8px; color: #8b949e; margin-top: 1px; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 4px 10px; border-radius: 4px; cursor: pointer; transition: 0.15s; white-space: nowrap;
  }
  .tab-btn.active { background: #16261d; color: #3fb950; }
  .tab-btn.ch.active { background: #1f354d; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .verdict {
    background: #16241c; border: 1px solid #245036; border-radius: 7px;
    padding: 7px 10px; margin-bottom: 7px; font-size: 10.4px; line-height: 1.45;
  }
  .verdict.keep { background: #1c222d; border-color: #2f4b6e; }
  .verdict.warn { background: #272013; border-color: #6b4e16; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 7px; }
  .kpi { background: #191919; border: 1px solid #2d2d2d; border-radius: 7px; padding: 6px 9px; }
  .kpi-lbl { font-size: 9.4px; color: #8b949e; margin-bottom: 2px; }
  .kpi-val { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.2; }
  .kpi-sub { font-size: 9.1px; color: #8b949e; margin-top: 2px; }
  .sec-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 4px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 225px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.8px; }
  th, td { padding: 3.3px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.28; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 4px 5px; }
  tr.base { background: #1c222d; }
  tr.win { background: #16261d; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9px; }
  .bd { display: inline-block; font-size: 8.4px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-pass { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .bd-base { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .bd-warn { background: #2b2113; color: #e3b341; border: 1px solid #6b4e16; }
  .bd-fail { background: #2b1616; color: #ff7b72; border: 1px solid #5c2626; }
  .note { margin-top: 7px; font-size: 9.5px; color: #8b949e; line-height: 1.45; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 6px 9px; }
  @media (max-width: 860px) { .kpi-grid, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="top-row">
    <div class="head">
      <h2>TAA v2.3-exp 연구 벤치마크 — skfolio HRP/HERC · 카나리아 · PAA 시장폭 vs 동결 TAA v2.2</h2>
      <div class="meta">검증 구간: __PERIOD__ (__YEARS__년) | ±5%p 밴드 · 편도 10bps &amp; 20bps 스트레스 | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-main', this)">1. 정면 승부표 &amp; 승격 판정</button>
      <button class="tab-btn ch" onclick="switchTab('tab-charts', this)">2. 수익·낙폭 차트 &amp; Core 50:50 시너지</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-main" class="tab-pane active">
    <div class="verdict __VERDICT_CLS__">__VERDICT_HTML__</div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl">동결 기준선: TAA v2.2 (Live)</div>
        <div class="kpi-val ok">샤프 __V22_SH__ <span class="sub">(20bp: __V22_SH20__)</span></div>
        <div class="kpi-sub">MDD __V22_MDD__% · 최장 회복 __V22_DUR__개월</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">최고 도전자: __BEST_NAME__</div>
        <div class="kpi-val __BEST_CLS__">샤프 __BEST_SH__ <span class="sub">(20bp: __BEST_SH20__)</span></div>
        <div class="kpi-sub">MDD __BEST_MDD__% · 최장 회복 __BEST_DUR__개월</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Core 50:50 합산 시너지 (vs 기존 코어)</div>
        <div class="kpi-val pos">__CORE_DELTA__</div>
        <div class="kpi-sub">__CORE_SUB__</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">무결성 · 엔진 상태</div>
        <div class="kpi-val __LA_CLS__">__LA_TXT__</div>
        <div class="kpi-sub">__SKFOLIO_STATUS__ | 누적 다중검정 N=__NHIST__</div>
      </div>
    </div>

    <div class="sec-title">1. TAA 단독 정면 승부표 (월말 종가 시그널 → t+1 체결 · ±5%p 밴드 동일 적용)</div>
    <table>
      <thead>
        <tr>
          <th>전략명</th><th>CAGR</th><th>연변동성</th><th>순샤프(10bp)</th><th>스트레스(20bp)</th>
          <th>MDD (회복기간)</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>회전율</th><th>DSR(N=__NHIST__)</th><th>승격판정</th>
        </tr>
      </thead>
      <tbody>__TAA_ROWS__</tbody>
    </table>

    <div class="note">
      <b>[승격 4중 관문 기준]</b>
      ① 60거래일 선행편향 절단 PASS · ② <b>20bps 스트레스 샤프 ≥ TAA v2.2</b> · ③ <b>MDD 회복기간 단축 또는 고통지수(UI) 개선</b> · ④ 이번 7종 실험을 추가한 누적 다중검정 <b>DSR(N=__NHIST__) ≥ 90%</b>.
      우측 상단 <b>[2. 수익·낙폭 차트 &amp; Core 50:50 시너지]</b> 탭에서 2022~2024 회복 구간 단축 여부와 <code>Macro v1.1</code> 합산 효과를 확인하세요.
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab-charts" class="tab-pane">
    <div class="grid-2" style="margin-bottom:8px;">
      <div class="chart-box"><canvas id="eqChart"></canvas></div>
      <div class="chart-box"><canvas id="ddChart"></canvas></div>
    </div>

    <div class="sec-title">2. Core 50:50 합산 시너지 비교 (TAA 후보 50% + Macro v1.1 Monthly 50% · 내부상쇄 · ±5%p 밴드)</div>
    <table>
      <thead>
        <tr>
          <th>Core 50:50 구성</th><th>CAGR</th><th>순샤프(10bp)</th><th>스트레스(20bp)</th>
          <th>MDD (회복기간)</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>회전율</th><th>vs 기존 Core</th>
        </tr>
      </thead>
      <tbody>__CORE_ROWS__</tbody>
    </table>

    <div class="note">
      <b>[방법론 요약]</b>
      • <b>skfolio HRP-LW:</b> 126일 수익률에 Ledoit-Wolf 수축 공분산을 적용해 상관관계 높은 클러스터에 자동 패널티 부여.<br />
      • <b>skfolio HERC-CDaR:</b> 189일 수익률의 95% 조건부 낙폭(CDaR) 기준으로 클러스터별 꼬리위험 균등화.<br />
      • <b>PAA 시장폭 / DAA 카나리아:</b> 종목별 0/1 대피 대신 유니버스 통과 비중(PAA) 또는 신흥국·채권 카나리아(<code>VWO</code>·<code>BND</code> 13612W)로 위험노출을 선제 축소.
    </div>
  </div>
</div>

<script>
const C = __CHART_JSON__;
let chartsReady = false;
let eqInst = null;
let ddInst = null;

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
      labels: C.labels,
      datasets: [
        { label: 'TAA v2.2 Frozen (Live)', data: C.eq.v22, borderColor: '#58a6ff', borderWidth: 2.1, borderDash: [4, 2], pointRadius: 0 },
        { label: 'A1 skfolio HRP-LW', data: C.eq.hrp, borderColor: '#3fb950', borderWidth: 1.8, pointRadius: 0 },
        { label: 'A3 skfolio HERC-CDaR', data: C.eq.herc, borderColor: '#bc8cff', borderWidth: 1.5, pointRadius: 0 },
        { label: 'C1 Canary + HRP', data: C.eq.c1, borderColor: '#ffa657', borderWidth: 2.1, pointRadius: 0 },
        { label: 'C2 PAA + HERC', data: C.eq.c2, borderColor: '#f2cc60', borderWidth: 1.5, pointRadius: 0 },
        { label: 'SPY 단순보유', data: C.eq.spy, borderColor: '#8b949e', borderWidth: 1.0, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '누적 수익 곡선 (기준=100, 로그 스케일 · 10bps)', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 8.8 } }, grid: { color: '#262626' } },
        y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 8.8 } }, grid: { color: '#262626' } }
      }
    }
  });

  ddInst = new Chart(document.getElementById('ddChart'), {
    type: 'line',
    data: {
      labels: C.labels,
      datasets: [
        { label: 'TAA v2.2 Frozen (Live)', data: C.dd.v22, borderColor: '#ff7b72', borderWidth: 1.8, borderDash: [3, 2], pointRadius: 0 },
        { label: 'A1 skfolio HRP-LW', data: C.dd.hrp, borderColor: '#3fb950', borderWidth: 1.6, pointRadius: 0 },
        { label: 'C1 Canary + HRP', data: C.dd.c1, borderColor: '#ffa657', backgroundColor: 'rgba(255,166,87,0.12)', fill: true, borderWidth: 2.0, pointRadius: 0 },
        { label: 'C2 PAA + HERC', data: C.dd.c2, borderColor: '#f2cc60', borderWidth: 1.5, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '전고점 대비 낙폭(Underwater %) — 회복기간 단축 비교', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 8.8 } }, grid: { color: '#262626' } },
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
  if (id === 'tab-charts') {
    requestAnimationFrame(ensureCharts);
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    print(f"[1/5] ETF 가격 데이터 다운로드 중 (skfolio={'ON' if HAS_SKFOLIO else 'FALLBACK'})...")
    px = download_prices(ALL_FETCH_TICKERS, FETCH_START)
    daily_ret = px[ALL_TRADE_ASSETS].pct_change(fill_method=None).fillna(0.0)
    eval_start_idx = int(px.index.searchsorted(pd.Timestamp(EVAL_START)))
    eval_dates = px.index[eval_start_idx:]
    years = max(1e-6, (eval_dates[-1] - eval_dates[0]).days / 365.25)
    shy_ret = daily_ret["SHY"].values[eval_start_idx:]
    spy_ret = daily_ret["SPY"].values[eval_start_idx:]

    print("[2/5] TAA v2.2 기준선 + 7종 도전자 (skfolio HRP/HERC · PAA · DAA 카나리아) 시뮬레이션 중...")
    taa_scheds = build_all_taa_candidates(px)
    macro_sched = build_macro_v11_schedule(px)

    order_meta = [
        ("TAA_v2.2_Frozen", "TAA v2.2 Frozen (Live 기준선 · 60d InvVol)"),
        ("A1_HRP_LW", "A1. skfolio HRP-LW (Ledoit-Wolf 126d)"),
        ("A2_HRP_Tilt", "A2. HRP-Tilt (50% v2.2 + 50% HRP-LW)"),
        ("A3_HERC_CDaR", "A3. skfolio HERC-CDaR (꼬리낙폭 균등 · 189d)"),
        ("B1_PAA_Breadth", "B1. Keller PAA 시장 폭 방어 (연속 현금하한)"),
        ("B2_DAA_Canary", "B2. Keller DAA 카나리아 (VWO·BND 13612W)"),
        ("C1_Canary_HRP", "C1. 결합: DAA 카나리아 + skfolio HRP-LW"),
        ("C2_PAA_HERC", "C2. 결합: PAA 시장 폭 + skfolio HERC-CDaR"),
    ]

    taa_res = {}
    for key, label in order_meta:
        eq10, r10, to10 = simulate_schedule(daily_ret, taa_scheds[key], eval_start_idx, BAND_THRESHOLD, COST_10BPS)
        eq20, r20, _ = simulate_schedule(daily_ret, taa_scheds[key], eval_start_idx, BAND_THRESHOLD, COST_20BPS)
        m10 = calc_metrics(eq10, r10, shy_ret, eval_dates, to10)
        m20 = calc_metrics(eq20, r20, shy_ret, eval_dates, to10)
        taa_res[key] = {"label": label, "m10": m10, "m20": m20, "r10": r10}

    # 벤치마크 SPY
    spy_eq = np.cumprod(1.0 + spy_ret)
    spy_eq = spy_eq / spy_eq[0]
    spy_m = calc_metrics(spy_eq, spy_ret, shy_ret, eval_dates, 0.0)

    # DSR(N=42) 계산
    var_sr_d = float(np.var([taa_res[k]["m10"]["sr_daily"] for k, _ in order_meta], ddof=1))
    T_eval = len(eval_dates)
    for key, _ in order_meta:
        m = taa_res[key]["m10"]
        taa_res[key]["dsr_hist"] = calc_dsr_pct(
            m["sr_daily"], T_eval, m["skew"], m["kurt"], var_sr_d, float(HISTORY_TOTAL_TRIALS)
        )
    spy_dsr = calc_dsr_pct(
        spy_m["sr_daily"], T_eval, spy_m["skew"], spy_m["kurt"], var_sr_d, float(HISTORY_TOTAL_TRIALS)
    )

    print("[3/5] 60거래일 선행편향 절단 테스트 실행 중 (C1_Canary_HRP)...")
    la = verify_lookahead_truncation(px, taa_res["C1_Canary_HRP"]["r10"], eval_start_idx)

    print("[4/5] Core 50:50 합산 시너지 (TAA 후보 50% + Macro v1.1 50%) 계산 중...")
    core_keys = ["TAA_v2.2_Frozen", "A1_HRP_LW", "A2_HRP_Tilt", "A3_HERC_CDaR", "B1_PAA_Breadth", "B2_DAA_Canary", "C1_Canary_HRP", "C2_PAA_HERC"]
    core_res = {}
    for key in core_keys:
        c_sched = {}
        for d, wt in taa_scheds[key].items():
            wm = macro_sched.get(d)
            if wm is None:
                prior = [k for k in macro_sched.keys() if k <= d]
                wm = macro_sched[max(prior)] if prior else wt
            c_sched[d] = {s: 0.50 * wt[s] + 0.50 * wm[s] for s in ALL_TRADE_ASSETS}
        eq10, r10, to10 = simulate_schedule(daily_ret, c_sched, eval_start_idx, BAND_THRESHOLD, COST_10BPS)
        eq20, r20, _ = simulate_schedule(daily_ret, c_sched, eval_start_idx, BAND_THRESHOLD, COST_20BPS)
        core_res[key] = {
            "m10": calc_metrics(eq10, r10, shy_ret, eval_dates, to10),
            "m20": calc_metrics(eq20, r20, shy_ret, eval_dates, to10),
        }

    # 승격 판정 평가
    base_m10 = taa_res["TAA_v2.2_Frozen"]["m10"]
    base_m20 = taa_res["TAA_v2.2_Frozen"]["m20"]
    challengers = [k for k, _ in order_meta if k != "TAA_v2.2_Frozen"]

    promoted = []
    for k in challengers:
        m10 = taa_res[k]["m10"]
        m20 = taa_res[k]["m20"]
        dsr = taa_res[k]["dsr_hist"]
        pass_sh20 = m20["sharpe"] >= base_m20["sharpe"]
        pass_dd = (m10["mdd_mo"] < base_m10["mdd_mo"] - 1.0) or (m10["ulcer"] < base_m10["ulcer"] - 0.3)
        pass_dsr = dsr >= 90.0
        ok_all = la["passed"] and pass_sh20 and pass_dd and pass_dsr
        taa_res[k]["pass_all"] = ok_all
        taa_res[k]["score_rank"] = m20["sharpe"] - 0.01 * m10["ulcer"]
        if ok_all:
            promoted.append(k)

    best_k = max(challengers, key=lambda k: (1 if taa_res[k]["pass_all"] else 0, taa_res[k]["m20"]["sharpe"], -taa_res[k]["m10"]["ulcer"]))
    best_m10 = taa_res[best_k]["m10"]
    best_m20 = taa_res[best_k]["m20"]

    core_base = core_res["TAA_v2.2_Frozen"]["m10"]
    core_best = core_res[best_k]["m10"]
    d_core_sh = core_best["sharpe"] - core_base["sharpe"]
    d_core_dur = core_best["mdd_mo"] - core_base["mdd_mo"]
    d_core_ui = core_best["ulcer"] - core_base["ulcer"]

    if promoted:
        v_cls = ""
        v_html = (
            f"<span class='pos'>[승격 후보 통과 ({len(promoted)}종)] <b>{best_k}</b>가 4중 관문을 통과하며 동결 TAA v2.2를 상회했습니다.</span><br />"
            f"• <b>단독 개선:</b> 20bps 스트레스 샤프 <b>{base_m20['sharpe']:.2f} → {best_m20['sharpe']:.2f}</b> ({best_m20['sharpe']-base_m20['sharpe']:+.2f}), "
            f"MDD <b>{base_m10['mdd']:.1f}%({base_m10['mdd_mo']:.0f}m) → {best_m10['mdd']:.1f}%({best_m10['mdd_mo']:.0f}m)</b>, "
            f"고통지수(UI) <b>{base_m10['ulcer']:.2f} → {best_m10['ulcer']:.2f}</b>, DSR(N={HISTORY_TOTAL_TRIALS}) <b>{taa_res[best_k]['dsr_hist']:.1f}%</b>.<br />"
            f"• <b>Core 50:50 시너지:</b> 샤프 {core_base['sharpe']:.2f} → <b>{core_best['sharpe']:.2f}</b> ({d_core_sh:+.2f}), "
            f"최장 회복 {core_base['mdd_mo']:.0f}m → <b>{core_best['mdd_mo']:.0f}m</b> ({d_core_dur:+.1f}m) — <i>실전 승격 전 1개월 병행 모의추적 권장</i>."
        )
    else:
        v_cls = "keep"
        v_html = (
            f"<span class='ok'>[코어 동결 유지 (승격 0종)] 기존 <b>TAA v2.2 (Ensemble_All6 + 60d InvVol)</b>의 강건성 우위 확인.</span><br />"
            f"• <b>최상위 도전자({best_k}):</b> 20bps 샤프 <b>{best_m20['sharpe']:.2f}</b> (vs v2.2 {base_m20['sharpe']:.2f}), "
            f"MDD <b>{best_m10['mdd']:.1f}%({best_m10['mdd_mo']:.0f}m)</b> (vs v2.2 {base_m10['mdd']:.1f}%·{base_m10['mdd_mo']:.0f}m), "
            f"고통지수 {best_m10['ulcer']:.2f} (vs {base_m10['ulcer']:.2f}) — 4중 관문 중 일부 미달로 라이브 교체 보류.<br />"
            f"• <b>의사결정:</b> 불필요한 복잡성 추가를 막고 기존 <b>Quant Portfolio v1.0 동결 원칙</b>을 유지합니다."
        )

    print("[5/5] 2탭 벤치마크 대시보드(HTML · CSV · JSON) 생성 중...")
    taa_rows = []
    csv_rows = []
    for key, label in order_meta:
        m10 = taa_res[key]["m10"]
        m20 = taa_res[key]["m20"]
        dsr = taa_res[key]["dsr_hist"]
        r22 = f"{m10['ret_2022']:+.1f}%" if np.isfinite(m10["ret_2022"]) else "-"

        if key == "TAA_v2.2_Frozen":
            rcls = " class='base'"
            bd = "<span class='bd bd-base'>LIVE 기준</span>"
        elif taa_res[key]["pass_all"]:
            rcls = " class='win'"
            bd = "<span class='bd bd-pass'>PROMOTE</span>"
        elif m20["sharpe"] >= base_m20["sharpe"] - 0.03 and m10["ulcer"] < base_m10["ulcer"]:
            rcls = ""
            bd = "<span class='bd bd-warn'>PARTIAL</span>"
        else:
            rcls = ""
            bd = "<span class='bd bd-fail'>KEEP v2.2</span>"

        taa_rows.append(
            f"<tr{rcls}><td><b>{label}</b></td>"
            f"<td class='{'pos' if m10['cagr']>=base_m10['cagr'] else 'ok'}'>{m10['cagr']:+.2f}%</td>"
            f"<td>{m10['vol']:.1f}%</td>"
            f"<td class='{'pos' if m10['sharpe']>=base_m10['sharpe'] else 'ok'}'>{m10['sharpe']:.2f}</td>"
            f"<td class='{'pos' if m20['sharpe']>=base_m20['sharpe'] else 'warn'}'>{m20['sharpe']:.2f}</td>"
            f"<td class='{'pos' if m10['mdd_mo']<base_m10['mdd_mo'] else 'danger'}'>{m10['mdd']:.1f}% <span class='sub'>({m10['mdd_mo']:.0f}m)</span></td>"
            f"<td class='{'pos' if m10['ulcer']<base_m10['ulcer'] else ''}'>{m10['ulcer']:.2f}</td>"
            f"<td>{m10['calmar']:.2f}</td>"
            f"<td class='{'pos' if m10['ret_2022']>base_m10['ret_2022'] else 'sub'}'>{r22}</td>"
            f"<td>{m10['turnover']:.0f}%</td>"
            f"<td class='{'pos' if dsr>=90 else 'warn'}'>{dsr:.1f}%</td>"
            f"<td>{bd}</td></tr>"
        )
        csv_rows.append({
            "strategy": key,
            "cagr_pct": round(m10["cagr"], 2),
            "vol_pct": round(m10["vol"], 2),
            "sharpe_10bps": round(m10["sharpe"], 3),
            "sharpe_20bps": round(m20["sharpe"], 3),
            "mdd_pct": round(m10["mdd"], 2),
            "mdd_months": round(m10["mdd_mo"], 1),
            "ulcer_index": round(m10["ulcer"], 2),
            "calmar": round(m10["calmar"], 2),
            "ret_2022_pct": round(m10["ret_2022"], 2) if np.isfinite(m10["ret_2022"]) else None,
            "turnover_pct": round(m10["turnover"], 1),
            "dsr_n42_pct": round(dsr, 2),
            "promoted": bool(taa_res[key].get("pass_all", False)),
        })

    # SPY 행 추가
    r22_spy = f"{spy_m['ret_2022']:+.1f}%" if np.isfinite(spy_m["ret_2022"]) else "-"
    taa_rows.append(
        f"<tr class='bench'><td><b>벤치마크: SPY 단순보유</b></td>"
        f"<td>{spy_m['cagr']:+.2f}%</td><td>{spy_m['vol']:.1f}%</td>"
        f"<td>{spy_m['sharpe']:.2f}</td><td>{spy_m['sharpe']:.2f}</td>"
        f"<td class='danger'>{spy_m['mdd']:.1f}% <span class='sub'>({spy_m['mdd_mo']:.0f}m)</span></td>"
        f"<td>{spy_m['ulcer']:.2f}</td><td>{spy_m['calmar']:.2f}</td>"
        f"<td class='sub'>{r22_spy}</td><td>0%</td><td>{spy_dsr:.1f}%</td><td><span class='sub'>BENCH</span></td></tr>"
    )

    # Core 50:50 시너지 표
    core_rows = []
    for key in core_keys:
        cm10 = core_res[key]["m10"]
        cm20 = core_res[key]["m20"]
        r22 = f"{cm10['ret_2022']:+.1f}%" if np.isfinite(cm10["ret_2022"]) else "-"
        if key == "TAA_v2.2_Frozen":
            rcls = " class='base'"
            delta_txt = "<span class='ok'>기준 코어</span>"
        else:
            d_sh = cm10["sharpe"] - core_base["sharpe"]
            d_du = cm10["mdd_mo"] - core_base["mdd_mo"]
            rcls = " class='win'" if (d_sh >= 0 and d_du <= 0) else ""
            c_sh = "pos" if d_sh >= 0 else "danger"
            delta_txt = f"<span class='{c_sh}'>샤프 {d_sh:+.2f}</span> · <span class='sub'>회복 {d_du:+.0f}m</span>"

        core_rows.append(
            f"<tr{rcls}><td><b>Core 50:50 ({key} + Macro v1.1)</b></td>"
            f"<td>{cm10['cagr']:+.2f}%</td>"
            f"<td class='{'pos' if cm10['sharpe']>=core_base['sharpe'] else 'ok'}'>{cm10['sharpe']:.2f}</td>"
            f"<td>{cm20['sharpe']:.2f}</td>"
            f"<td class='danger'>{cm10['mdd']:.1f}% <span class='sub'>({cm10['mdd_mo']:.0f}m)</span></td>"
            f"<td>{cm10['ulcer']:.2f}</td><td>{cm10['calmar']:.2f}</td>"
            f"<td>{r22}</td><td>{cm10['turnover']:.0f}%</td><td>{delta_txt}</td></tr>"
        )

    # 주간 리샘플링 차트 JSON
    eq_df = pd.DataFrame(
        {
            "v22": taa_res["TAA_v2.2_Frozen"]["m10"]["eq"] * 100.0,
            "hrp": taa_res["A1_HRP_LW"]["m10"]["eq"] * 100.0,
            "herc": taa_res["A3_HERC_CDaR"]["m10"]["eq"] * 100.0,
            "c1": taa_res["C1_Canary_HRP"]["m10"]["eq"] * 100.0,
            "c2": taa_res["C2_PAA_HERC"]["m10"]["eq"] * 100.0,
            "spy": spy_m["eq"] * 100.0,
        },
        index=eval_dates,
    ).resample("W-FRI").last().dropna()

    dd_df = pd.DataFrame(
        {
            "v22": taa_res["TAA_v2.2_Frozen"]["m10"]["dd_pct"],
            "hrp": taa_res["A1_HRP_LW"]["m10"]["dd_pct"],
            "c1": taa_res["C1_Canary_HRP"]["m10"]["dd_pct"],
            "c2": taa_res["C2_PAA_HERC"]["m10"]["dd_pct"],
        },
        index=eval_dates,
    ).resample("W-FRI").min().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "eq": {k: [round(float(x), 2) for x in eq_df[k]] for k in eq_df.columns},
        "dd": {k: [round(float(x), 2) for x in dd_df[k]] for k in dd_df.columns},
    }

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    period_str = f"{eval_dates[0].strftime('%Y-%m-%d')} ~ {eval_dates[-1].strftime('%Y-%m-%d')}"

    html_out = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__YEARS__", f"{years:.1f}")
        .replace("__NOW__", now_str)
        .replace("__VERDICT_CLS__", v_cls)
        .replace("__VERDICT_HTML__", v_html)
        .replace("__V22_SH__", f"{base_m10['sharpe']:.2f}")
        .replace("__V22_SH20__", f"{base_m20['sharpe']:.2f}")
        .replace("__V22_MDD__", f"{base_m10['mdd']:.1f}")
        .replace("__V22_DUR__", f"{base_m10['mdd_mo']:.0f}")
        .replace("__BEST_NAME__", best_k)
        .replace("__BEST_CLS__", "pos" if promoted else "warn")
        .replace("__BEST_SH__", f"{best_m10['sharpe']:.2f}")
        .replace("__BEST_SH20__", f"{best_m20['sharpe']:.2f}")
        .replace("__BEST_MDD__", f"{best_m10['mdd']:.1f}")
        .replace("__BEST_DUR__", f"{best_m10['mdd_mo']:.0f}")
        .replace("__CORE_DELTA__", f"샤프 {d_core_sh:+.2f} · UI {d_core_ui:+.2f}")
        .replace("__CORE_SUB__", f"Core 회복기간 {core_base['mdd_mo']:.0f}m → {core_best['mdd_mo']:.0f}m ({best_k})")
        .replace("__LA_CLS__", "pos" if la["passed"] else "danger")
        .replace("__LA_TXT__", "60D 절단 PASS" if la["passed"] else "60D 절단 FAIL")
        .replace("__SKFOLIO_STATUS__", "skfolio HRP/HERC 활성" if HAS_SKFOLIO else "skfolio 미설치(폴백)")
        .replace("__NHIST__", str(HISTORY_TOTAL_TRIALS))
        .replace("__TAA_ROWS__", "".join(taa_rows))
        .replace("__CORE_ROWS__", "".join(core_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    summary_json = {
        "updated": now_str,
        "period": period_str,
        "years": round(float(years), 2),
        "has_skfolio": HAS_SKFOLIO,
        "lookahead": la,
        "promoted_candidates": promoted,
        "best_challenger": best_k,
        "baseline_v22": {
            "sharpe_10bps": round(base_m10["sharpe"], 3),
            "sharpe_20bps": round(base_m20["sharpe"], 3),
            "mdd_pct": round(base_m10["mdd"], 2),
            "mdd_months": round(base_m10["mdd_mo"], 1),
            "ulcer": round(base_m10["ulcer"], 2),
        },
        "best_challenger_metrics": {
            "sharpe_10bps": round(best_m10["sharpe"], 3),
            "sharpe_20bps": round(best_m20["sharpe"], 3),
            "mdd_pct": round(best_m10["mdd"], 2),
            "mdd_months": round(best_m10["mdd_mo"], 1),
            "ulcer": round(best_m10["ulcer"], 2),
            "dsr_n42_pct": round(taa_res[best_k]["dsr_hist"], 2),
        },
    }
    OUT_JSON.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ TAA v2.3-exp 정면 비교 요약 ================")
    print(f"Lookahead   : {la['detail']} | skfolio={HAS_SKFOLIO}")
    print(f"TAA v2.2    : CAGR {base_m10['cagr']:+.2f}% | 샤프 {base_m10['sharpe']:.2f} (20bp {base_m20['sharpe']:.2f}) | MDD {base_m10['mdd']:.1f}% ({base_m10['mdd_mo']:.0f}m) | UI {base_m10['ulcer']:.2f}")
    print(f"Best ({best_k}): CAGR {best_m10['cagr']:+.2f}% | 샤프 {best_m10['sharpe']:.2f} (20bp {best_m20['sharpe']:.2f}) | MDD {best_m10['mdd']:.1f}% ({best_m10['mdd_mo']:.0f}m) | UI {best_m10['ulcer']:.2f} | DSR {taa_res[best_k]['dsr_hist']:.1f}%")
    print(f"승격 통과   : {promoted if promoted else '없음 (기존 TAA v2.2 동결 유지)'}")
    print(f"HTML 저장   : {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
