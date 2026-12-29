"""
Quant Core Overfitting Certification Gate (v1.1 - Notion 2-Tab Compact Layout)
- 대상: Quant Core (TAA v2.2 + Macro + Core 50:50) 독립 과최적화 공식 검증 모듈
- 검증 엔진:
    1) TAA 패밀리 (6개 하위 모델 + Adaptive 3Y + Fixed Bal_Top3 + Live Champion TAA v2.2 Ensemble_All6)
    2) Macro 패밀리 (4대 필러 단독 + Macro Weekly v1.0 + Macro Monthly v1.1)
    3) Core 합산 (Core 50:50, Core 70:30, Benchmark SPY/QQQ) + 부록(DBMF 확장 구간)
- 통계 인증 (Bailey & López de Prado, 2014/2015):
    - PSR(0), MinTRL (95% 신뢰 최소 운용연수)
    - DSR 3단계 (유효 독립 실험수 N_eff / 패밀리 N / 전체 누적 실험 이력 N=35)
    - CSCV 기반 PBO (16블록 -> C(16,8) = 12,870회 전수 조합) & Logit 분포
    - 21거래일 원형 블록 부트스트랩 (2,000회)
"""

import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import kurtosis, norm, skew

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

KST = timezone(timedelta(hours=9))

FETCH_START = "2011-01-01"      # 3Y Adaptive 워밍업 포함 2015-01-02 완전 정렬
EVAL_START = "2015-01-02"       # 공식 11년+ 공통 외표본 검증 구간
ETF_COST_BPS = 10.0             # 기존 코어 동일 편도 10bps
ETF_COST = ETF_COST_BPS / 10000.0
BAND_THRESHOLD = 0.05           # 기존 코어 동일 ±5%p 비중 밴드
CSCV_BLOCKS = 16                # 16블록 -> C(16,8) = 12,870회 정밀 조합
HISTORY_TOTAL_TRIALS = 35       # ChangeLog 누적 실험 횟수 (TAA·MR·Macro·Sector·Factor·SMA20·P1 포함)
BOOTSTRAP_ITERS = 2000
BOOTSTRAP_BLOCK = 21

OUT_HTML = Path("docs/quant_certification_report.html")
OUT_JSON = Path("quant_certification_summary.json")
OUT_CSV = Path("quant_certification_table.csv")

TAA_RISK = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
TAA_SUB_SPECS = [
    ("TAA_Fast_T2", (21, 63, 126), 2),
    ("TAA_Fast_T3", (21, 63, 126), 3),
    ("TAA_Bal_T2", (63, 126, 189), 2),
    ("TAA_Bal_T3_Fixed", (63, 126, 189), 3),
    ("TAA_Slow_T2", (63, 126, 252), 2),
    ("TAA_Slow_T3", (63, 126, 252), 3),
]
MACRO_ASSETS = ["SPY", "XLP", "GLD", "TLT", "IEF", "UUP", "HYG", "DBC", "SHY"]
ALL_TRADE_ASSETS = list(dict.fromkeys(TAA_RISK + MACRO_ASSETS))
ALL_FETCH_TICKERS = list(dict.fromkeys(ALL_TRADE_ASSETS + ["XLY", "TIP", "^VIX", "^VIX3M"]))


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """GitHub Actions 환경에서도 누락 없이 수신하도록 개별 순차 조회 + 재시도 + 배치 폴백 적용."""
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
            time.sleep(0.8 * (attempt + 1))

        if got is not None:
            series_map[sym] = got
        else:
            failed.append(sym)
        time.sleep(0.15)

    if failed:
        print(f"    [INFO] 배치 재시도 대상({len(failed)}종): {failed}")
        try:
            raw = yf.download(
                failed, start=start, auto_adjust=True, threads=False, progress=False
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    close_df = raw["Close"]
                else:
                    close_df = raw[["Close"]].rename(columns={"Close": failed[0]})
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

    required = ALL_TRADE_ASSETS + ["XLY", "TIP"]
    missing_core = [s for s in required if s not in series_map]
    if missing_core:
        raise RuntimeError(f"핵심 ETF 데이터 수신 실패: {missing_core}")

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


def simulate_weight_schedule(
    daily_ret: pd.DataFrame,
    exec_weights: dict[int, dict[str, float]],
    eval_start_idx: int,
    band: float = BAND_THRESHOLD,
    cost_rate: float = ETF_COST,
) -> tuple[np.ndarray, np.ndarray, float]:
    """t일 종가 시그널 -> t+1일 종가 체결 · ±5%p 비중 밴드 · 편도 10bps 비용 시뮬레이터."""
    cols = list(daily_ret.columns)
    col_idx = {c: k for k, c in enumerate(cols)}
    ret_mat = daily_ret.values.astype(float)
    n_total = len(ret_mat)
    n_eval = n_total - eval_start_idx

    eq = np.ones(n_eval, dtype=float)
    port_rets = np.zeros(n_eval, dtype=float)
    w = np.zeros(len(cols), dtype=float)
    w[col_idx["SHY"]] = 1.0

    cur_eq = 1.0
    to_sum = 0.0

    prior_days = [d for d in exec_weights.keys() if d <= eval_start_idx]
    if prior_days:
        last_d = max(prior_days)
        w = np.array([exec_weights[last_d].get(c, 0.0) for c in cols], dtype=float)
        if w.sum() > 0:
            w = w / w.sum()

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

    ann_turnover = to_sum * (252.0 / max(1, n_eval)) * 100.0
    return eq, port_rets, ann_turnover


def build_taa_schedules(px: pd.DataFrame, eval_start_idx: int) -> dict[str, dict[int, dict[str, float]]]:
    """TAA 6개 하위 모델 + Ensemble_All6 (v2.2) + Adaptive (3Y 승자독식) 월말 시그널 생성."""
    idx = px.index
    n = len(idx)
    daily_ret = px[ALL_TRADE_ASSETS].pct_change(fill_method=None).fillna(0.0)

    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]

    sub_schedules: dict[str, dict[int, dict[str, float]]] = {name: {} for name, _, _ in TAA_SUB_SPECS}
    ens_schedule: dict[int, dict[str, float]] = {}

    for i in month_ends:
        px_h = px.iloc[: i + 1]
        vols = daily_ret[TAA_RISK].iloc[max(0, i - 59) : i + 1].std().replace(0, np.nan).fillna(0.01)

        ens_w = {s: 0.0 for s in ALL_TRADE_ASSETS}
        for name, lbs, top_k in TAA_SUB_SPECS:
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
                for sym in TAA_RISK + ["SHY"]
            }
            ranked = sorted(TAA_RISK, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom["SHY"]]
            w = {s: 0.0 for s in ALL_TRADE_ASSETS}
            w["SHY"] = (top_k - len(passed)) / top_k
            if passed:
                inv_v = 1.0 / vols[passed]
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            sub_schedules[name][i + 1] = w
            for s in ALL_TRADE_ASSETS:
                ens_w[s] += w[s] / len(TAA_SUB_SPECS)

        ens_schedule[i + 1] = ens_w

    warm_start = month_ends[0] + 1
    sub_full_rets = {}
    shy_full = daily_ret["SHY"].values[warm_start:]
    for name, _, _ in TAA_SUB_SPECS:
        _, r_arr, _ = simulate_weight_schedule(
            daily_ret, sub_schedules[name], warm_start, band=0.0, cost_rate=ETF_COST
        )
        sub_full_rets[name] = r_arr

    adaptive_schedule: dict[int, dict[str, float]] = {}
    for i in month_ends:
        rel_i = i - warm_start
        if rel_i < 252:
            adaptive_schedule[i + 1] = sub_schedules["TAA_Bal_T3_Fixed"][i + 1]
            continue
        win_start = max(0, rel_i - 755)
        best_name = "TAA_Bal_T3_Fixed"
        best_sr = -1e9
        for name, _, _ in TAA_SUB_SPECS:
            ex = sub_full_rets[name][win_start : rel_i + 1] - shy_full[win_start : rel_i + 1]
            sd = float(np.std(ex, ddof=1))
            sr = (float(np.mean(ex)) / sd) if sd > 1e-12 else -1e9
            if sr > best_sr:
                best_sr = sr
                best_name = name
        adaptive_schedule[i + 1] = sub_schedules[best_name][i + 1]

    out = dict(sub_schedules)
    out["TAA_Adaptive_3Y"] = adaptive_schedule
    out["TAA_v2.2_Ensemble6"] = ens_schedule
    return out


def compute_macro_pillars_at(px: pd.DataFrame, i: int) -> dict[str, dict[str, float]]:
    """Quant Macro 4대 필러(P1 변동성 · P2 신용 · P3 경기 · P4 인플레/달러) 인과적 비중."""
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
    else:
        if _above_ma60("TLT"):
            p2 = {"TLT": 0.45, "IEF": 0.30, "GLD": 0.25}
        else:
            p2 = {"UUP": 0.35, "SHY": 0.40, "GLD": 0.25}

    if _ratio_above_ma60("XLY", "XLP"):
        if _above_ma60("DBC"):
            p3 = {"SPY": 0.45, "DBC": 0.30, "GLD": 0.25}
        else:
            p3 = {"SPY": 0.45, "IEF": 0.30, "GLD": 0.25}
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

    full = {}
    for k, d in [("Macro_P1_Vol", p1), ("Macro_P2_Credit", p2), ("Macro_P3_Growth", p3), ("Macro_P4_Infl", p4)]:
        w = {s: 0.0 for s in ALL_TRADE_ASSETS}
        for sym, val in d.items():
            w[sym] = val
        full[k] = w

    agg = {s: 0.25 * sum(full[k][s] for k in full) for s in ALL_TRADE_ASSETS}
    full["Macro_Agg"] = agg
    return full


def build_macro_schedules(px: pd.DataFrame) -> dict[str, dict[int, dict[str, float]]]:
    idx = px.index
    n = len(idx)
    week_ends = [i for i in range(260, n - 1) if idx[i].isocalendar().week != idx[i + 1].isocalendar().week]
    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]

    out = {
        "Macro_P1_Vol": {},
        "Macro_P2_Credit": {},
        "Macro_P3_Growth": {},
        "Macro_P4_Infl": {},
        "Macro_v1.0_Weekly": {},
        "Macro_v1.1_Monthly": {},
    }

    for i in week_ends:
        ps = compute_macro_pillars_at(px, i)
        out["Macro_P1_Vol"][i + 1] = ps["Macro_P1_Vol"]
        out["Macro_P2_Credit"][i + 1] = ps["Macro_P2_Credit"]
        out["Macro_P3_Growth"][i + 1] = ps["Macro_P3_Growth"]
        out["Macro_P4_Infl"][i + 1] = ps["Macro_P4_Infl"]
        out["Macro_v1.0_Weekly"][i + 1] = ps["Macro_Agg"]

    for i in month_ends:
        ps = compute_macro_pillars_at(px, i)
        out["Macro_v1.1_Monthly"][i + 1] = ps["Macro_Agg"]

    return out


# ======================== 통계 인증 수학 엔진 ========================
def calc_psr_mintrl(ex_rets: np.ndarray, sr_bench_ann: float = 0.0, alpha: float = 0.95) -> dict:
    """Probabilistic Sharpe Ratio (PSR) & Minimum Track Record Length (MinTRL, 년)."""
    r = np.asarray(ex_rets, dtype=float)
    T = len(r)
    sd = float(np.std(r, ddof=1))
    if T < 30 or sd <= 1e-12:
        return {"sr_ann": 0.0, "sr_daily": 0.0, "skew": 0.0, "kurt": 3.0, "psr": 0.5, "mintrl_yr": float("inf")}

    sr_d = float(np.mean(r) / sd)
    sr_ann = sr_d * math.sqrt(252.0)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))

    sr_star_d = sr_bench_ann / math.sqrt(252.0)
    var_factor = max(1e-12, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2))
    z = (sr_d - sr_star_d) * math.sqrt(T - 1.0) / math.sqrt(var_factor)
    psr = float(norm.cdf(z))

    z_a = float(norm.ppf(alpha))
    if sr_d > sr_star_d:
        mintrl_days = 1.0 + var_factor * ((z_a / (sr_d - sr_star_d)) ** 2)
        mintrl_yr = float(mintrl_days / 252.0)
    else:
        mintrl_yr = float("inf")

    return {
        "sr_ann": sr_ann,
        "sr_daily": sr_d,
        "skew": g3,
        "kurt": g4,
        "psr": psr,
        "mintrl_yr": mintrl_yr,
    }


def calc_dsr(sr_d: float, T: int, g3: float, g4: float, var_sr_d: float, n_trials: float) -> tuple[float, float]:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014). 반환: (dsr_prob, sr0_ann)."""
    if n_trials <= 1.0001 or var_sr_d <= 1e-14:
        sr0_d = 0.0
    else:
        emc = 0.5772156649015329
        sr0_d = math.sqrt(var_sr_d) * (
            (1.0 - emc) * float(norm.ppf(1.0 - 1.0 / n_trials))
            + emc * float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        )
    var_factor = max(1e-12, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2))
    z = (sr_d - sr0_d) * math.sqrt(max(1, T - 1)) / math.sqrt(var_factor)
    return float(norm.cdf(z)), float(sr0_d * math.sqrt(252.0))


def calc_effective_trials(ex_mat: np.ndarray) -> tuple[float, float]:
    """상관행렬 고유값 기반 유효 독립 실험수(N_eff = Participation Ratio) & 평균 상관계수."""
    m = ex_mat.shape[1]
    if m <= 1:
        return 1.0, 0.0
    corr = np.corrcoef(ex_mat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    n_eff = float((eigvals.sum() ** 2) / max(1e-12, np.sum(eigvals ** 2)))
    off_diag = corr[~np.eye(m, dtype=bool)]
    avg_corr = float(np.mean(off_diag)) if len(off_diag) else 0.0
    return max(2.0, min(float(m), n_eff)), avg_corr


def run_cscv_pbo(ex_mat: np.ndarray, col_names: list[str], n_blocks: int = CSCV_BLOCKS) -> dict:
    """Combinatorial Symmetric Cross-Validation (CSCV) 기반 PBO 정밀 산출."""
    T, M = ex_mat.shape
    usable_T = (T // n_blocks) * n_blocks
    mat = ex_mat[-usable_T:, :]
    b_len = usable_T // n_blocks

    blocks = mat.reshape(n_blocks, b_len, M)
    b_sum = blocks.sum(axis=1)
    b_sq = (blocks ** 2).sum(axis=1)

    half = n_blocks // 2
    comb_list = list(combinations(range(n_blocks), half))
    n_comb = len(comb_list)

    is_mask = np.zeros((n_comb, n_blocks), dtype=float)
    for row_i, c in enumerate(comb_list):
        is_mask[row_i, list(c)] = 1.0
    oos_mask = 1.0 - is_mask

    n_is = float(half * b_len)
    n_oos = float(half * b_len)

    is_sum = is_mask @ b_sum
    is_sq = is_mask @ b_sq
    is_mean = is_sum / n_is
    is_var = np.maximum((is_sq - n_is * (is_mean ** 2)) / (n_is - 1.0), 1e-16)
    is_sr = (is_mean / np.sqrt(is_var)) * math.sqrt(252.0)

    oos_sum = oos_mask @ b_sum
    oos_sq = oos_mask @ b_sq
    oos_mean = oos_sum / n_oos
    oos_var = np.maximum((oos_sq - n_oos * (oos_mean ** 2)) / (n_oos - 1.0), 1e-16)
    oos_sr = (oos_mean / np.sqrt(oos_var)) * math.sqrt(252.0)

    n_star = np.argmax(is_sr, axis=1)
    row_idx = np.arange(n_comb)
    win_is_sr = is_sr[row_idx, n_star]
    win_oos_sr = oos_sr[row_idx, n_star]

    less = np.sum(oos_sr < win_oos_sr[:, None], axis=1)
    equal = np.sum(oos_sr == win_oos_sr[:, None], axis=1)
    mid_rank = less + 0.5 * (equal + 1.0)
    w_bar = mid_rank / float(M + 1)
    logits = np.log(w_bar / (1.0 - w_bar))

    pbo = float(np.mean(logits <= 0.0))
    prob_oos_loss = float(np.mean(win_oos_sr <= 0.0))
    slope, intercept = np.polyfit(win_is_sr, win_oos_sr, 1)

    per_strat = {}
    for j, name in enumerate(col_names):
        s_oos = oos_sr[:, j]
        s_less = np.sum(oos_sr < s_oos[:, None], axis=1)
        s_eq = np.sum(oos_sr == s_oos[:, None], axis=1)
        s_pct = (s_less + 0.5 * (s_eq + 1.0)) / float(M + 1) * 100.0
        per_strat[name] = {
            "is_win_rate": float(np.mean(n_star == j) * 100.0),
            "oos_mean_sr": float(np.mean(s_oos)),
            "oos_p10_sr": float(np.percentile(s_oos, 10)),
            "oos_rank_pct": float(np.mean(s_pct)),
            "oos_loss_prob": float(np.mean(s_oos <= 0.0) * 100.0),
        }

    hist_counts, hist_edges = np.histogram(logits, bins=24, range=(-3.0, 3.0))
    hist_centers = [round(float(0.5 * (hist_edges[k] + hist_edges[k + 1])), 2) for k in range(len(hist_counts))]

    rng = np.random.default_rng(42)
    samp_idx = rng.choice(n_comb, size=min(450, n_comb), replace=False)
    scatter_pts = [
        {"x": round(float(win_is_sr[k]), 3), "y": round(float(win_oos_sr[k]), 3)}
        for k in samp_idx
    ]

    return {
        "n_blocks": n_blocks,
        "n_comb": n_comb,
        "n_strats": M,
        "pbo": pbo,
        "prob_oos_loss": prob_oos_loss,
        "mean_is_sr": float(np.mean(win_is_sr)),
        "mean_oos_sr": float(np.mean(win_oos_sr)),
        "degradation_slope": float(slope),
        "degradation_intercept": float(intercept),
        "median_logit": float(np.median(logits)),
        "per_strat": per_strat,
        "hist_centers": hist_centers,
        "hist_counts": [int(c) for c in hist_counts],
        "scatter_pts": scatter_pts,
    }


def run_block_bootstrap(
    ex_core: np.ndarray,
    ex_spy: np.ndarray,
    ret_core: np.ndarray,
    ret_spy: np.ndarray,
    n_iter: int = BOOTSTRAP_ITERS,
    block_len: int = BOOTSTRAP_BLOCK,
) -> dict:
    """21거래일 원형 블록 부트스트랩으로 Core 50:50 신뢰구간 & SPY 우위 확률 산출."""
    T = len(ex_core)
    rng = np.random.default_rng(2026)
    n_blocks_draw = math.ceil(T / block_len)

    sr_core_list = np.empty(n_iter, dtype=float)
    sr_spy_list = np.empty(n_iter, dtype=float)
    cal_core_list = np.empty(n_iter, dtype=float)
    cal_spy_list = np.empty(n_iter, dtype=float)

    for b in range(n_iter):
        starts = rng.integers(0, T, size=n_blocks_draw)
        idx = np.concatenate([(s + np.arange(block_len)) % T for s in starts])[:T]

        ec = ex_core[idx]
        es = ex_spy[idx]
        rc = ret_core[idx]
        rs = ret_spy[idx]

        sr_core_list[b] = (np.mean(ec) / max(1e-12, np.std(ec, ddof=1))) * math.sqrt(252.0)
        sr_spy_list[b] = (np.mean(es) / max(1e-12, np.std(es, ddof=1))) * math.sqrt(252.0)

        eq_c = np.cumprod(1.0 + rc)
        eq_s = np.cumprod(1.0 + rs)
        yrs = T / 252.0
        cagr_c = eq_c[-1] ** (1.0 / yrs) - 1.0
        cagr_s = eq_s[-1] ** (1.0 / yrs) - 1.0
        mdd_c = float(np.min(eq_c / np.maximum.accumulate(eq_c) - 1.0))
        mdd_s = float(np.min(eq_s / np.maximum.accumulate(eq_s) - 1.0))
        cal_core_list[b] = cagr_c / max(1e-6, abs(mdd_c))
        cal_spy_list[b] = cagr_s / max(1e-6, abs(mdd_s))

    return {
        "core_sr_ci_low": float(np.percentile(sr_core_list, 2.5)),
        "core_sr_med": float(np.median(sr_core_list)),
        "core_sr_ci_high": float(np.percentile(sr_core_list, 97.5)),
        "beat_spy_sr_prob": float(np.mean(sr_core_list > sr_spy_list) * 100.0),
        "beat_spy_calmar_prob": float(np.mean(cal_core_list > cal_spy_list) * 100.0),
    }


def basic_perf(eq: np.ndarray, rets: np.ndarray, years: float) -> dict:
    cagr = ((eq[-1] / eq[0]) ** (1.0 / max(1e-6, years)) - 1.0) * 100.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0) * 100.0)
    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    mdd = float(dd.min() * 100.0)
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    max_dur, cur = 0, 0
    for d in dd:
        if d < -1e-9:
            cur += 1
            if cur > max_dur:
                max_dur = cur
        else:
            cur = 0
    return {"cagr": cagr, "vol": vol, "mdd": mdd, "calmar": calmar, "mdd_months": max_dur / 21.0}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Core 과최적화 공식 검증 게이트 (DSR · PSR · CSCV PBO)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 4px;
    overflow-x: hidden;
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
  .tab-btn.cscv.active { background: #1f354d; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .verdict {
    background: #16241c; border: 1px solid #245036; border-radius: 7px;
    padding: 7px 10px; margin-bottom: 7px; font-size: 10.4px; line-height: 1.42;
  }
  .verdict.warn { background: #272013; border-color: #6b4e16; }
  .verdict.fail { background: #2b1616; border-color: #6b2424; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 7px; }
  .kpi { background: #191919; border: 1px solid #2d2d2d; border-radius: 7px; padding: 6px 9px; }
  .kpi-lbl { font-size: 9.4px; color: #8b949e; margin-bottom: 2px; }
  .kpi-val { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.2; }
  .kpi-sub { font-size: 9.1px; color: #8b949e; margin-top: 2px; }
  .sec-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 4px 0 4px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 220px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.8px; }
  th, td { padding: 2.8px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.28; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 3.5px 5px; }
  tr.champ { background: #16261d; }
  tr.ctrl { background: #1c222d; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9px; }
  .bd { display: inline-block; font-size: 8.4px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-pass { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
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
      <h2>Quant Core 과최적화 공식 검증 게이트 — DSR · PSR · CSCV PBO (12,870 조합)</h2>
      <div class="meta">검증 기간: __PERIOD__ (__YEARS__년) | 비용: 편도 10bps · ±5%p 밴드 | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-cert', this)">1. 핵심 인증표 (DSR·PSR)</button>
      <button class="tab-btn cscv" onclick="switchTab('tab-cscv', this)">2. CSCV 차트 · 앙상블 해부</button>
    </div>
  </div>

  <!-- TAB 1: 요약 + 18개 전략 공식 인증표 -->
  <div id="tab-cert" class="tab-pane active">
    <div class="verdict __VERDICT_CLS__">__VERDICT_HTML__</div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl">전체 유니버스 PBO (CSCV 12,870회)</div>
        <div class="kpi-val __PBO_CLS__">__PBO_ALL__%</div>
        <div class="kpi-sub">IS 1등이 OOS 중앙값 하회 확률 (기준 &lt; 30%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Core 50:50 DSR (유효 N=__NEFF__ / N=__NHIST__)</div>
        <div class="kpi-val __DSR_CLS__">__DSR_CORE_NEFF__% <span class="sub">/ __DSR_CORE_HIST__%</span></div>
        <div class="kpi-sub">다중검정 보정 후 진짜 알파 확률 (PSR=__PSR_CORE__%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Core 50:50 최소 검증기간 (MinTRL)</div>
        <div class="kpi-val __TRL_CLS__">__MINTRL_CORE__년</div>
        <div class="kpi-sub">실제 백테스트 __YEARS__년 대비 95% 확신 소요기간</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">21D 블록 부트스트랩 (2,000회)</div>
        <div class="kpi-val ok">__BOOT_BEAT_SR__% <span class="sub">(칼마 __BOOT_BEAT_CAL__%)</span></div>
        <div class="kpi-sub">Core 50:50 95% 샤프 CI: [__BOOT_CI_LO__, __BOOT_CI_HI__]</div>
      </div>
    </div>

    <div class="sec-title">1. 전략별 공식 통계 인증표 — PSR · MinTRL · 3단계 DSR (유효 N_eff / 패밀리 N / 전체 이력 N=__NHIST__)</div>
    <table>
      <thead>
        <tr>
          <th>전략명</th><th>CAGR</th><th>MDD (기간)</th><th>순샤프</th><th>회전율</th>
          <th>왜도/첨도</th><th>PSR(0)</th><th>MinTRL</th>
          <th>DSR (N_eff)</th><th>DSR (패밀리)</th><th>DSR (N=__NHIST__)</th><th>판정</th>
        </tr>
      </thead>
      <tbody>__DSR_ROWS__</tbody>
    </table>
    <div class="sub" style="margin-top:5px;">
      * 우측 상단 <b>[2. CSCV 차트 · 앙상블 해부]</b> 탭에서 12,870회 Logit 분포·성능 저하 산점도·TAA 앙상블 vs 승자독식 생존력 및 DBMF 부록을 확인할 수 있습니다.
    </div>
  </div>

  <!-- TAB 2: CSCV 차트 2종 + 앙상블 해부 + 요약/DBMF + 해석 가이드 -->
  <div id="tab-cscv" class="tab-pane">
    <div class="grid-2" style="margin-bottom:8px;">
      <div class="chart-box"><canvas id="logitChart"></canvas></div>
      <div class="chart-box"><canvas id="scatterChart"></canvas></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="sec-title" style="margin-top:0;">2. CSCV 12,870회 — TAA 앙상블(v2.2) vs 승자독식(Adaptive) OOS 생존력 해부</div>
        <table>
          <thead>
            <tr><th>TAA 후보</th><th>IS 1등 빈도</th><th>OOS 평균샤프</th><th>OOS 하위10%</th><th>OOS 평균순위</th><th>OOS 손실확률</th></tr>
          </thead>
          <tbody>__TAA_CSCV_ROWS__</tbody>
        </table>
        <div class="sub" style="margin-top:5px;">
          * TAA 패밀리 단독 PBO: <b>__PBO_TAA__%</b> | Macro 패밀리 단독 PBO: <b>__PBO_MACRO__%</b> (평균 상관계수 __AVG_CORR__ · 유효 N_eff=__NEFF__)
        </div>
      </div>
      <div class="panel">
        <div class="sec-title" style="margin-top:0;">3. CSCV 성능 저하(Degradation) 요약 &amp; 부록(DBMF 확장)</div>
        <table>
          <thead><tr><th>검증 항목</th><th>측정값</th><th>해석</th></tr></thead>
          <tbody>__SUMMARY_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="note">
      <b>[통계 해석]</b>
      <b>PBO</b>는 16블록 12,870조합에서 과거(IS) 1등이 미래(OOS) 중앙값 아래로 밀릴 확률입니다(유사 파라미터 간 1등 추격 과최적화 측정).
      <b>DSR</b>은 다중 탐색 횟수(N)와 왜도·첨도를 보정한 진짜 알파 확률이며, <b>N=__NHIST__</b>는 폐기 전략까지 모두 포함한 초보수 스트레스 기준입니다.
      <i>(기존 라이브 코어 비침투 독립 감사 모듈)</i>
    </div>
  </div>
</div>

<script>
const C = __CHART_JSON__;
let chartsRendered = false;
let logitChartInst = null;
let scatterChartInst = null;

function ensureCharts() {
  if (chartsRendered) {
    if (logitChartInst) logitChartInst.resize();
    if (scatterChartInst) scatterChartInst.resize();
    return;
  }
  chartsRendered = true;

  logitChartInst = new Chart(document.getElementById('logitChart'), {
    type: 'bar',
    data: {
      labels: C.hist_centers,
      datasets: [{
        label: 'CSCV OOS 순위 Logit 분포 (λ ≤ 0 빨간색 = 과최적화 구간)',
        data: C.hist_counts,
        backgroundColor: C.hist_centers.map(v => v <= 0 ? 'rgba(255, 123, 114, 0.72)' : 'rgba(63, 185, 80, 0.72)'),
        borderWidth: 0
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        title: { display: true, text: 'CSCV OOS 순위 Logit(λ) 분포 — 빨간 면적 = PBO (' + C.pbo_pct + '%)', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { display: false }
      },
      scales: {
        x: { ticks: { color: '#8b949e', font: { size: 9 }, maxTicksLimit: 9 }, grid: { color: '#262626' } },
        y: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } }
      }
    }
  });

  scatterChartInst = new Chart(document.getElementById('scatterChart'), {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'IS 1등의 IS vs OOS 샤프 (450 샘플)',
          data: C.scatter_pts,
          backgroundColor: 'rgba(88, 166, 255, 0.45)',
          pointRadius: 2.2
        },
        {
          label: '회귀 추세선 (기울기 ' + C.slope + ')',
          type: 'line',
          data: C.reg_line,
          borderColor: '#ffa657',
          borderWidth: 2,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        title: { display: true, text: 'IS 샤프 vs OOS 샤프 성능 저하 (Degradation)', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
      },
      scales: {
        x: { title: { display: true, text: 'In-Sample Sharpe', color: '#8b949e', font: { size: 9 } }, ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } },
        y: { title: { display: true, text: 'Out-of-Sample Sharpe', color: '#8b949e', font: { size: 9 } }, ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } }
      }
    }
  });
}

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-cscv') {
    requestAnimationFrame(ensureCharts);
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    print("[1/5] ETF 가격 데이터 다운로드 중 (2011~최신)...")
    px = download_prices(ALL_FETCH_TICKERS, FETCH_START)
    daily_ret = px[ALL_TRADE_ASSETS].pct_change(fill_method=None).fillna(0.0)
    eval_start_idx = int(px.index.searchsorted(pd.Timestamp(EVAL_START)))
    eval_dates = px.index[eval_start_idx:]
    years = max(1e-6, (eval_dates[-1] - eval_dates[0]).days / 365.25)
    shy_ret = daily_ret["SHY"].values[eval_start_idx:]
    spy_ret = daily_ret["SPY"].values[eval_start_idx:]
    qqq_ret = daily_ret["QQQ"].values[eval_start_idx:]

    print("[2/5] TAA 패밀리(8종) · Macro 패밀리(6종) · Core 합산 시뮬레이션 중...")
    taa_scheds = build_taa_schedules(px, eval_start_idx)
    macro_scheds = build_macro_schedules(px)

    core50_sched = {}
    core70_sched = {}
    for d in sorted(taa_scheds["TAA_v2.2_Ensemble6"].keys()):
        wt = taa_scheds["TAA_v2.2_Ensemble6"][d]
        wm = macro_scheds["Macro_v1.1_Monthly"].get(d)
        if wm is None:
            prior_m = [k for k in macro_scheds["Macro_v1.1_Monthly"].keys() if k <= d]
            wm = macro_scheds["Macro_v1.1_Monthly"][max(prior_m)] if prior_m else wt
        core50_sched[d] = {s: 0.50 * wt[s] + 0.50 * wm[s] for s in ALL_TRADE_ASSETS}
        core70_sched[d] = {s: 0.70 * wt[s] + 0.30 * wm[s] for s in ALL_TRADE_ASSETS}

    all_scheds: dict[str, tuple[str, dict[int, dict[str, float]], float]] = {}
    for k, sc in taa_scheds.items():
        b = BAND_THRESHOLD if k == "TAA_v2.2_Ensemble6" else 0.0
        all_scheds[k] = ("TAA", sc, b)
    for k, sc in macro_scheds.items():
        b = BAND_THRESHOLD if k in ("Macro_v1.0_Weekly", "Macro_v1.1_Monthly") else 0.0
        all_scheds[k] = ("Macro", sc, b)
    all_scheds["Core_50_50_Live"] = ("Core", core50_sched, BAND_THRESHOLD)
    all_scheds["Core_70_30"] = ("Core", core70_sched, BAND_THRESHOLD)

    results = {}
    for name, (fam, sc, band) in all_scheds.items():
        eq, rets, to_ann = simulate_weight_schedule(
            daily_ret, sc, eval_start_idx, band=band, cost_rate=ETF_COST
        )
        ex = rets - shy_ret
        results[name] = {
            "family": fam,
            "eq": eq,
            "rets": rets,
            "ex": ex,
            "turnover": to_ann,
            "perf": basic_perf(eq, rets, years),
            "psr_info": calc_psr_mintrl(ex, sr_bench_ann=0.0),
        }

    for bname, bret in [("Benchmark_SPY", spy_ret), ("Benchmark_QQQ", qqq_ret)]:
        beq = np.cumprod(1.0 + bret)
        beq = beq / beq[0]
        bex = bret - shy_ret
        results[bname] = {
            "family": "Bench",
            "eq": beq,
            "rets": bret,
            "ex": bex,
            "turnover": 0.0,
            "perf": basic_perf(beq, bret, years),
            "psr_info": calc_psr_mintrl(bex, sr_bench_ann=0.0),
        }

    print("[3/5] CSCV PBO (12,870회 조합) & 다중검정 DSR 산출 중...")
    strat_names = list(all_scheds.keys())
    taa_names = [k for k in strat_names if results[k]["family"] == "TAA"]
    macro_names = [k for k in strat_names if results[k]["family"] == "Macro"]

    ex_all = np.column_stack([results[k]["ex"] for k in strat_names])
    ex_taa = np.column_stack([results[k]["ex"] for k in taa_names])
    ex_macro = np.column_stack([results[k]["ex"] for k in macro_names])

    n_eff_all, avg_corr_all = calc_effective_trials(ex_all)
    var_sr_all = float(np.var([results[k]["psr_info"]["sr_daily"] for k in strat_names], ddof=1))
    var_sr_taa = float(np.var([results[k]["psr_info"]["sr_daily"] for k in taa_names], ddof=1))
    var_sr_macro = float(np.var([results[k]["psr_info"]["sr_daily"] for k in macro_names], ddof=1))

    cscv_all = run_cscv_pbo(ex_all, strat_names, n_blocks=CSCV_BLOCKS)
    cscv_taa = run_cscv_pbo(ex_taa, taa_names, n_blocks=CSCV_BLOCKS)
    cscv_macro = run_cscv_pbo(ex_macro, macro_names, n_blocks=CSCV_BLOCKS)

    T_eval = len(eval_dates)
    for name, info in results.items():
        pi = info["psr_info"]
        fam = info["family"]
        if fam == "TAA":
            v_fam, n_fam = var_sr_taa, len(taa_names)
        elif fam == "Macro":
            v_fam, n_fam = var_sr_macro, len(macro_names)
        else:
            v_fam, n_fam = var_sr_all, len(strat_names)

        dsr_neff, _ = calc_dsr(pi["sr_daily"], T_eval, pi["skew"], pi["kurt"], var_sr_all, n_eff_all)
        dsr_fam, _ = calc_dsr(pi["sr_daily"], T_eval, pi["skew"], pi["kurt"], v_fam, float(n_fam))
        dsr_hist, sr0_hist = calc_dsr(
            pi["sr_daily"], T_eval, pi["skew"], pi["kurt"], var_sr_all, float(HISTORY_TOTAL_TRIALS)
        )

        info["dsr_neff"] = dsr_neff * 100.0
        info["dsr_fam"] = dsr_fam * 100.0
        info["dsr_hist"] = dsr_hist * 100.0
        info["sr0_hist"] = sr0_hist

    print("[4/5] 21거래일 블록 부트스트랩 (2,000회) 실행 중...")
    boot = run_block_bootstrap(
        results["Core_50_50_Live"]["ex"],
        results["Benchmark_SPY"]["ex"],
        results["Core_50_50_Live"]["rets"],
        results["Benchmark_SPY"]["rets"],
    )

    dbmf_note = "조회 불가"
    try:
        dbmf_hist = yf.Ticker("DBMF").history(start="2019-05-01", auto_adjust=True)
        if dbmf_hist is not None and not dbmf_hist.empty and "Close" in dbmf_hist.columns:
            ds = dbmf_hist["Close"].replace(0, np.nan).dropna()
            if ds.index.tz is not None:
                ds.index = ds.index.tz_localize(None)
            ds.index = ds.index.normalize()
            ds = ds[~ds.index.duplicated(keep="last")].sort_index()
            common = eval_dates.intersection(ds.index)
            if len(common) >= 500:
                c_pos = eval_dates.get_indexer(common)
                r_core_sub = results["Core_50_50_Live"]["rets"][c_pos]
                r_dbmf_sub = ds.reindex(common).pct_change().fillna(0.0).values
                r_shy_sub = shy_ret[c_pos]
                r_blend = 0.80 * r_core_sub + 0.20 * r_dbmf_sub
                pi_b = calc_psr_mintrl(r_blend - r_shy_sub, 0.0)
                dsr_b, _ = calc_dsr(
                    pi_b["sr_daily"], len(common), pi_b["skew"], pi_b["kurt"], var_sr_all, float(HISTORY_TOTAL_TRIALS)
                )
                dbmf_note = (
                    f"샤프 {pi_b['sr_ann']:.2f} · PSR {pi_b['psr']*100:.1f}% · "
                    f"DSR(N={HISTORY_TOTAL_TRIALS}) {dsr_b*100:.1f}% ({common[0].strftime('%Y-%m')}~)"
                )
    except Exception:
        pass

    print("[5/5] 2탭 공식 인증 대시보드(HTML · CSV · JSON) 생성 중...")
    core_info = results["Core_50_50_Live"]
    taa_info = results["TAA_v2.2_Ensemble6"]
    pbo_all_pct = cscv_all["pbo"] * 100.0
    pbo_taa_pct = cscv_taa["pbo"] * 100.0
    pbo_mac_pct = cscv_macro["pbo"] * 100.0

    pass_pbo = pbo_all_pct < 30.0
    pass_dsr = (core_info["dsr_fam"] >= 90.0) and (core_info["dsr_hist"] >= 80.0)
    pass_trl = core_info["psr_info"]["mintrl_yr"] < years
    gates_passed = int(pass_pbo) + int(pass_dsr) + int(pass_trl)

    if gates_passed == 3:
        v_cls = ""
        v_title = "<span class='pos'>[공식 인증: PASS (3/3)] 실전 코어(Core 50:50 · TAA v2.2)의 통계적 견고성 입증 완료</span>"
    elif gates_passed == 2:
        v_cls = "warn"
        v_title = "<span class='warn'>[공식 인증: CONDITIONAL PASS (2/3)] 핵심 코어 유효 — 일부 다중검정·표본 경계 유의</span>"
    else:
        v_cls = "fail"
        v_title = "<span class='danger'>[공식 인증: CAUTION (과최적화 경계)] 추가 단순화 또는 실시간 전진검증 비중 확대 권장</span>"

    v_detail = (
        f"{v_title}<br />"
        f"• <b>Core 50:50</b>: 순샤프 <b>{core_info['psr_info']['sr_ann']:.2f}</b> · PSR(0) <b>{core_info['psr_info']['psr']*100:.1f}%</b> · "
        f"DSR(유효 N={n_eff_all:.1f}) <b>{core_info['dsr_neff']:.1f}%</b> · 초보수 DSR(N={HISTORY_TOTAL_TRIALS}) <b>{core_info['dsr_hist']:.1f}%</b> "
        f"(요구 SR₀={core_info['sr0_hist']:.2f}) &nbsp;|&nbsp; "
        f"<b>CSCV PBO</b>: 전체 <b>{pbo_all_pct:.1f}%</b> (IS {cscv_all['mean_is_sr']:.2f} → OOS <b>{cscv_all['mean_oos_sr']:.2f}</b> · 손실확률 {cscv_all['prob_oos_loss']*100:.1f}%)"
    )

    display_order = [
        ("Core_50_50_Live", "Core 50:50 (TAA v2.2 + Macro · Live)", "champ"),
        ("Core_70_30", "Core 70:30 (TAA 70 + Macro 30)", ""),
        ("TAA_v2.2_Ensemble6", "TAA v2.2 Ensemble_All6 (Live 1호)", "champ"),
        ("TAA_Adaptive_3Y", "TAA Adaptive (3Y 승자독식 · 폐기 대조)", "ctrl"),
        ("TAA_Bal_T3_Fixed", "TAA Fixed (Bal_Top3 기준선)", ""),
        ("Macro_v1.1_Monthly", "Macro v1.1 Monthly (월간 4대 필러)", "champ"),
        ("Macro_v1.0_Weekly", "Macro v1.0 Weekly (주간 4대 필러)", ""),
        ("TAA_Fast_T2", "TAA 하위: Fast_Top2", ""),
        ("TAA_Fast_T3", "TAA 하위: Fast_Top3", ""),
        ("TAA_Bal_T2", "TAA 하위: Bal_Top2", ""),
        ("TAA_Slow_T2", "TAA 하위: Slow_Top2", ""),
        ("TAA_Slow_T3", "TAA 하위: Slow_Top3", ""),
        ("Macro_P1_Vol", "Macro 필러: P1 변동성", ""),
        ("Macro_P2_Credit", "Macro 필러: P2 신용", ""),
        ("Macro_P3_Growth", "Macro 필러: P3 경기", ""),
        ("Macro_P4_Infl", "Macro 필러: P4 인플레·달러", ""),
        ("Benchmark_SPY", "벤치마크: SPY 단순보유", "bench"),
        ("Benchmark_QQQ", "벤치마크: QQQ 단순보유", "bench"),
    ]

    dsr_rows_html = []
    csv_records = []
    for key, label, rcls in display_order:
        inf = results[key]
        pf = inf["perf"]
        pi = inf["psr_info"]
        trl_str = f"{pi['mintrl_yr']:.1f}년" if math.isfinite(pi["mintrl_yr"]) else "∞"

        if inf["dsr_hist"] >= 80.0 and pi["psr"] >= 0.95:
            badge = "<span class='bd bd-pass'>CERTIFIED</span>"
        elif inf["dsr_neff"] >= 85.0 and pi["psr"] >= 0.90:
            badge = "<span class='bd bd-warn'>MODERATE</span>"
        else:
            badge = "<span class='bd bd-fail'>WEAK</span>"

        tr_attr = f" class='{rcls}'" if rcls else ""
        dsr_rows_html.append(
            f"<tr{tr_attr}><td><b>{label}</b></td>"
            f"<td class='{'pos' if pf['cagr'] >= 10 else 'ok'}'>{pf['cagr']:+.2f}%</td>"
            f"<td class='danger'>{pf['mdd']:.1f}% <span class='sub'>({pf['mdd_months']:.0f}m)</span></td>"
            f"<td class='{'pos' if pi['sr_ann'] >= 0.9 else 'ok'}'>{pi['sr_ann']:.2f}</td>"
            f"<td>{inf['turnover']:.0f}%</td>"
            f"<td class='sub'>{pi['skew']:+.2f} / {pi['kurt']:.1f}</td>"
            f"<td class='{'pos' if pi['psr']>=0.95 else 'warn'}'>{pi['psr']*100:.1f}%</td>"
            f"<td class='{'pos' if pi['mintrl_yr']<years else 'warn'}'>{trl_str}</td>"
            f"<td class='{'pos' if inf['dsr_neff']>=90 else 'warn'}'>{inf['dsr_neff']:.1f}%</td>"
            f"<td class='{'pos' if inf['dsr_fam']>=90 else 'warn'}'>{inf['dsr_fam']:.1f}%</td>"
            f"<td class='{'pos' if inf['dsr_hist']>=80 else 'danger'}'>{inf['dsr_hist']:.1f}%</td>"
            f"<td>{badge}</td></tr>"
        )
        csv_records.append({
            "strategy": key,
            "label": label,
            "cagr_pct": round(pf["cagr"], 2),
            "mdd_pct": round(pf["mdd"], 2),
            "sharpe": round(pi["sr_ann"], 3),
            "turnover_pct": round(inf["turnover"], 1),
            "skew": round(pi["skew"], 3),
            "kurtosis": round(pi["kurt"], 2),
            "psr_pct": round(pi["psr"] * 100.0, 2),
            "mintrl_yr": round(pi["mintrl_yr"], 2) if math.isfinite(pi["mintrl_yr"]) else None,
            "dsr_neff_pct": round(inf["dsr_neff"], 2),
            "dsr_family_pct": round(inf["dsr_fam"], 2),
            "dsr_hist35_pct": round(inf["dsr_hist"], 2),
        })

    taa_cscv_rows = []
    for k in [
        "TAA_v2.2_Ensemble6",
        "TAA_Adaptive_3Y",
        "TAA_Bal_T3_Fixed",
        "TAA_Fast_T2",
        "TAA_Fast_T3",
        "TAA_Bal_T2",
        "TAA_Slow_T2",
        "TAA_Slow_T3",
    ]:
        st = cscv_taa["per_strat"][k]
        rcls = " class='champ'" if k == "TAA_v2.2_Ensemble6" else (" class='ctrl'" if k == "TAA_Adaptive_3Y" else "")
        taa_cscv_rows.append(
            f"<tr{rcls}><td><b>{k}</b></td>"
            f"<td>{st['is_win_rate']:.1f}%</td>"
            f"<td class='pos'>{st['oos_mean_sr']:.2f}</td>"
            f"<td class='{'pos' if st['oos_p10_sr']>=0.5 else 'warn'}'>{st['oos_p10_sr']:.2f}</td>"
            f"<td class='ok'>{st['oos_rank_pct']:.1f}%</td>"
            f"<td>{st['oos_loss_prob']:.1f}%</td></tr>"
        )

    summary_rows = [
        ("CSCV 전체 풀 PBO", f"{pbo_all_pct:.1f}%", "30% 미만 안전 / 50% 이상 과최적화"),
        (
            "CSCV 성능 저하 (IS → OOS)",
            f"{cscv_all['mean_is_sr']:.2f} → {cscv_all['mean_oos_sr']:.2f}",
            f"회귀 기울기 {cscv_all['degradation_slope']:+.2f} (양수일수록 견고)",
        ),
        ("CSCV OOS 손실 확률", f"{cscv_all['prob_oos_loss']*100:.2f}%", "IS 1등 전략이 OOS 마이너스 샤프 확률"),
        ("유효 독립 실험수 (N_eff)", f"{n_eff_all:.2f} / {len(strat_names)}개", f"전략 간 평균 상관계수 {avg_corr_all:+.2f}"),
        (
            "Core 50:50 vs SPY 부트스트랩",
            f"샤프 {boot['beat_spy_sr_prob']:.1f}%",
            f"칼마 승률 {boot['beat_spy_calmar_prob']:.1f}% (2,000회)",
        ),
        ("부록: Core 80% + DBMF 20%", dbmf_note, "DBMF 상장 이후 구간 별도 점검"),
    ]
    summary_rows_html = "".join(
        f"<tr><td><b>{a}</b></td><td class='ok'>{b}</td><td class='sub'>{c}</td></tr>"
        for a, b, c in summary_rows
    )

    xs = [p["x"] for p in cscv_all["scatter_pts"]]
    x_min, x_max = (min(xs), max(xs)) if xs else (0.5, 1.5)
    reg_line = [
        {"x": round(x_min, 3), "y": round(cscv_all["degradation_slope"] * x_min + cscv_all["degradation_intercept"], 3)},
        {"x": round(x_max, 3), "y": round(cscv_all["degradation_slope"] * x_max + cscv_all["degradation_intercept"], 3)},
    ]

    chart_payload = {
        "hist_centers": cscv_all["hist_centers"],
        "hist_counts": cscv_all["hist_counts"],
        "pbo_pct": round(pbo_all_pct, 1),
        "scatter_pts": cscv_all["scatter_pts"],
        "reg_line": reg_line,
        "slope": round(cscv_all["degradation_slope"], 2),
    }

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    period_str = f"{eval_dates[0].strftime('%Y-%m-%d')} ~ {eval_dates[-1].strftime('%Y-%m-%d')}"

    html_out = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__YEARS__", f"{years:.1f}")
        .replace("__NOW__", now_str)
        .replace("__VERDICT_CLS__", v_cls)
        .replace("__VERDICT_HTML__", v_detail)
        .replace("__PBO_CLS__", "pos" if pbo_all_pct < 30 else ("warn" if pbo_all_pct < 50 else "danger"))
        .replace("__PBO_ALL__", f"{pbo_all_pct:.1f}")
        .replace("__PBO_TAA__", f"{pbo_taa_pct:.1f}")
        .replace("__PBO_MACRO__", f"{pbo_mac_pct:.1f}")
        .replace("__DSR_CLS__", "pos" if pass_dsr else "warn")
        .replace("__DSR_CORE_NEFF__", f"{core_info['dsr_neff']:.1f}")
        .replace("__DSR_CORE_HIST__", f"{core_info['dsr_hist']:.1f}")
        .replace("__PSR_CORE__", f"{core_info['psr_info']['psr']*100:.1f}")
        .replace("__TRL_CLS__", "pos" if pass_trl else "warn")
        .replace("__MINTRL_CORE__", f"{core_info['psr_info']['mintrl_yr']:.1f}")
        .replace("__BOOT_BEAT_SR__", f"{boot['beat_spy_sr_prob']:.1f}")
        .replace("__BOOT_BEAT_CAL__", f"{boot['beat_spy_calmar_prob']:.1f}")
        .replace("__BOOT_CI_LO__", f"{boot['core_sr_ci_low']:.2f}")
        .replace("__BOOT_CI_HI__", f"{boot['core_sr_ci_high']:.2f}")
        .replace("__NEFF__", f"{n_eff_all:.1f}")
        .replace("__NHIST__", str(HISTORY_TOTAL_TRIALS))
        .replace("__AVG_CORR__", f"{avg_corr_all:+.2f}")
        .replace("__DSR_ROWS__", "".join(dsr_rows_html))
        .replace("__TAA_CSCV_ROWS__", "".join(taa_cscv_rows))
        .replace("__SUMMARY_ROWS__", summary_rows_html)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")
    pd.DataFrame(csv_records).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    summary_json = {
        "updated": now_str,
        "period": period_str,
        "years": round(float(years), 2),
        "gates_passed": int(gates_passed),
        "gates": {
            "pbo_under_30pct": bool(pass_pbo),
            "dsr_certified": bool(pass_dsr),
            "mintrl_under_track": bool(pass_trl),
        },
        "pbo_all_pct": round(float(pbo_all_pct), 2),
        "pbo_taa_pct": round(float(pbo_taa_pct), 2),
        "pbo_macro_pct": round(float(pbo_mac_pct), 2),
        "n_eff": round(float(n_eff_all), 2),
        "core_50_50": {
            "sharpe": round(float(core_info["psr_info"]["sr_ann"]), 3),
            "psr_pct": round(float(core_info["psr_info"]["psr"] * 100.0), 2),
            "dsr_neff_pct": round(float(core_info["dsr_neff"]), 2),
            "dsr_hist35_pct": round(float(core_info["dsr_hist"]), 2),
            "mintrl_yr": round(float(core_info["psr_info"]["mintrl_yr"]), 2),
        },
        "taa_v2_2": {
            "sharpe": round(float(taa_info["psr_info"]["sr_ann"]), 3),
            "dsr_hist35_pct": round(float(taa_info["dsr_hist"]), 2),
        },
        "bootstrap": {k: round(float(v), 3) for k, v in boot.items()},
    }
    OUT_JSON.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ Quant Core 공식 인증 요약 ================")
    print(f"검증 기간   : {period_str} ({years:.1f}년)")
    print(f"CSCV PBO    : 전체 {pbo_all_pct:.1f}% | TAA {pbo_taa_pct:.1f}% | Macro {pbo_mac_pct:.1f}%")
    print(
        f"Core 50:50  : 샤프 {core_info['psr_info']['sr_ann']:.2f} | "
        f"PSR {core_info['psr_info']['psr']*100:.1f}% | "
        f"DSR(N_eff={n_eff_all:.1f}) {core_info['dsr_neff']:.1f}% | "
        f"DSR(N={HISTORY_TOTAL_TRIALS}) {core_info['dsr_hist']:.1f}% | "
        f"MinTRL {core_info['psr_info']['mintrl_yr']:.1f}년"
    )
    print(f"HTML 저장   : {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
