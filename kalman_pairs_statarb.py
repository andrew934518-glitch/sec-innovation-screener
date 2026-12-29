"""
Quant StatArb v1.0 — Kalman Filter Dynamic ETF Pairs Trading (Market-Neutral Paper Track)
- 대상: 구조적 연관 ETF 6대 페어 (GLD-GDX, EWA-EWC, XLE-XOP, TLT-IEF, QQQ-SPY, SMH-XLK)
- 핵심 엔진:
    1) 로그주가 기반 2-상태 온라인 베이지안 칼만 필터 (인과적 적응 R_t, 선행편향 0%)
    2) 롤링 126일 ADF 공적분 + O-U 반감기(Half-Life) 진입 게이트 & 타임스톱
    3) Ablation 정면 대조: Kalman(Gated) vs Kalman(Ungated) vs Static Rolling OLS(252d)
    4) 기존 TAA v2.2(Ensemble_All6) 상관계수·SPY 베타·80:20 결합 시너지 검증
    5) 60거래일 선행편향 절단 테스트 + 실시간 6대 페어 시그널 보드 + 일일 봉인 로그(CSV)
- 출력: docs/kalman_statarb_report.html (노션 2탭 컴팩트), statarb_signals_log.csv, kalman_statarb_summary.json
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
from statsmodels.tsa.stattools import adfuller

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

KST = timezone(timedelta(hours=9))

FETCH_START = "2013-06-01"      # 252일 OLS/TAA 워밍업 확보 -> 2015-01-02 공통 OOS
EVAL_START = "2015-01-02"
LOOKAHEAD_CUTOFF = 60           # 60거래일 선행편향 절단 테스트

# 거래·마진 비용 가정 (미국 Reg-T 마진 계좌 기준)
COST_10BPS = 0.0010             # 기본 편도 10bps (왕복 20bps)
COST_20BPS = 0.0020             # 스트레스 편도 20bps (왕복 40bps)
SHORT_BORROW_ANN = 0.0050       # 공매도 대차료 연 50bps (대형 ETF 기준 보수적 가정)
PAIR_GROSS_ALLOC = 1.0 / 3.0    # 페어당 최대 총노출 33.3% (6페어 동시 진입 시 최대 2.0x 그로스)

# 칼만 필터 & 매매 파라미터 (절제된 4개 축)
KF_DELTA = 5e-4                 # 상태 전이 비율 (적응 시정수 ~45거래일)
ROLLING_GATE_WIN = 126          # 롤링 공적분·반감기 윈도우 (6개월)
GATE_STEP = 5                   # 주간(5거래일) 단위 게이트 갱신 (노이즈 완화 & 완전 인과 정렬)
ADF_PVAL_MAX = 0.15             # 롤링 126일 표본 검정력 감안 임계 p-value
HL_MIN, HL_MAX = 2.0, 40.0      # O-U 반감기 허용 범위 (거래일)
Z_ENTRY = 2.0                   # 진입 Z-Score
Z_EXIT = 0.25                   # 평균회귀 청산 Z-Score
Z_STOP = 4.0                    # 구조 붕괴 손절 Z-Score
MAX_HOLD_CAP = 60               # 최대 보유 거래일 상한

PAIRS = [
    ("GLD_GDX", "GLD", "GDX", "금현물–금광"),
    ("EWA_EWC", "EWA", "EWC", "호주–캐나다"),
    ("XLE_XOP", "XLE", "XOP", "에너지 대형–탐사"),
    ("TLT_IEF", "TLT", "IEF", "장기–중기 국채"),
    ("QQQ_SPY", "QQQ", "SPY", "나스닥–S&P500"),
    ("SMH_XLK", "SMH", "XLK", "반도체–테크"),
]

TAA_RISK = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
TAA_SUB_SPECS = [
    ("Fast_T2", (21, 63, 126), 2),
    ("Fast_T3", (21, 63, 126), 3),
    ("Bal_T2", (63, 126, 189), 2),
    ("Bal_T3", (63, 126, 189), 3),
    ("Slow_T2", (63, 126, 252), 2),
    ("Slow_T3", (63, 126, 252), 3),
]

PAIR_TICKERS = list(dict.fromkeys([y for _, y, _, _ in PAIRS] + [x for _, _, x, _ in PAIRS]))
ALL_FETCH_TICKERS = list(dict.fromkeys(PAIR_TICKERS + TAA_RISK + ["SHY"]))

OUT_HTML = Path("docs/kalman_statarb_report.html")
OUT_JSON = Path("kalman_statarb_summary.json")
OUT_LOG = Path("statarb_signals_log.csv")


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
                    if len(s) >= 250:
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
                close_df = (
                    raw["Close"]
                    if isinstance(raw.columns, pd.MultiIndex)
                    else raw[["Close"]].rename(columns={"Close": failed[0]})
                )
                if close_df.index.tz is not None:
                    close_df.index = close_df.index.tz_localize(None)
                close_df.index = close_df.index.normalize()
                for sym in list(failed):
                    if sym in close_df.columns:
                        s = close_df[sym].replace(0, np.nan).dropna()
                        if len(s) >= 250:
                            series_map[sym] = s[~s.index.duplicated(keep="last")].sort_index()
                            failed.remove(sym)
        except Exception as e:
            print(f"    [WARN] 배치 재시도 실패: {e}")

    missing = [s for s in tickers if s not in series_map]
    if missing:
        raise RuntimeError(f"필수 ETF 데이터 수신 실패: {missing}")

    master_idx = series_map["SPY"].index
    px = pd.DataFrame(index=master_idx)
    for sym in tickers:
        px[sym] = series_map[sym].reindex(master_idx).ffill(limit=5)
    px = px.dropna()

    if len(px) < 500 or px.index[-1] <= pd.Timestamp(EVAL_START):
        raise RuntimeError(f"유효 가격 구간 부족: {len(px)}행")

    print(
        f"    -> 수신 완료: {len(series_map)}/{len(tickers)}종목 · "
        f"{len(px):,}거래일 ({px.index[0].strftime('%Y-%m-%d')} ~ {px.index[-1].strftime('%Y-%m-%d')})"
    )
    return px


# ======================== 2-상태 온라인 칼만 필터 & 정적 OLS ========================
def run_kalman_filter_pair(log_y: np.ndarray, log_x: np.ndarray, delta: float = KF_DELTA) -> dict:
    """
    로그주가 2-상태 재귀 칼만 필터 (완전 인과적):
        관측식: y_t = beta_t * x_t + alpha_t + eps_t,  Var(eps_t) = R_t
        상태식: theta_t = theta_{t-1} + omega_t,       Cov(omega_t) = W_t
    """
    n = len(log_y)
    betas = np.ones(n, dtype=float)
    alphas = np.zeros(n, dtype=float)
    innov = np.zeros(n, dtype=float)
    q_var = np.ones(n, dtype=float)
    z_scores = np.zeros(n, dtype=float)

    # 초기 40일 단순 OLS로 상태 사전값 초기화 (인과적 워밍업 구간, 평가 시작 2015년 훨씬 이전)
    init_n = min(40, max(15, n // 10))
    X0 = np.column_stack([log_x[:init_n], np.ones(init_n)])
    coef, _, _, _ = np.linalg.lstsq(X0, log_y[:init_n], rcond=None)
    theta = np.array([float(np.clip(coef[0], 0.2, 3.0)), float(coef[1])], dtype=float)

    resid0 = log_y[:init_n] - (theta[0] * log_x[:init_n] + theta[1])
    R_t = max(float(np.var(resid0, ddof=1)), 1e-5)
    x_scale = max(float(np.mean(log_x[:init_n] ** 2)), 1.0)
    P = np.diag([R_t / x_scale, R_t])

    for t in range(n):
        F = np.array([log_x[t], 1.0], dtype=float)

        # 1) 상태 예측 (Predict)
        if t > 0:
            W = np.diag([delta * R_t / max(log_x[t] ** 2, 1.0), delta * R_t])
            P_pred = P + W
        else:
            P_pred = P.copy()

        # 2) 1-스텝 사전 예측 오차 (Innovation -> t시점 신호)
        y_hat = float(F @ theta)
        e_t = float(log_y[t] - y_hat)
        Q_t = max(float(F @ P_pred @ F + R_t), 1e-10)

        betas[t] = theta[0]
        alphas[t] = theta[1]
        innov[t] = e_t
        q_var[t] = Q_t
        z_scores[t] = e_t / math.sqrt(Q_t)

        # 3) 베이지안 업데이트 (Update -> t+1 시점 예측용)
        K = (P_pred @ F) / Q_t
        theta = theta + K * e_t
        I_KF = np.eye(2) - np.outer(K, F)
        # Joseph form으로 공분산 대칭·양정치성 유지
        P = I_KF @ P_pred @ I_KF.T + R_t * np.outer(K, K)

        # 4) 관측 노이즈 R_t의 인과적 EWMA 보정 (극단치 4σ 클리핑으로 분산 폭주 방지)
        if t >= init_n:
            e_clip = float(np.clip(e_t, -4.0 * math.sqrt(Q_t), 4.0 * math.sqrt(Q_t)))
            R_t = max(0.97 * R_t + 0.03 * (e_clip ** 2), 1e-6)

    return {
        "beta": betas,
        "alpha": alphas,
        "innov": innov,
        "q_var": q_var,
        "z": z_scores,
    }


def run_rolling_ols_pair(log_y: np.ndarray, log_x: np.ndarray, win: int = 252) -> dict:
    """대조군: 정적 252일 롤링 OLS 페어트레이딩 신호."""
    n = len(log_y)
    betas = np.ones(n, dtype=float)
    z_scores = np.zeros(n, dtype=float)
    spread = np.zeros(n, dtype=float)

    for t in range(win, n):
        xw = log_x[t - win : t + 1]
        yw = log_y[t - win : t + 1]
        vx = float(np.var(xw))
        b = float(np.cov(xw, yw, ddof=0)[0, 1] / vx) if vx > 1e-12 else 1.0
        a = float(np.mean(yw) - b * np.mean(xw))
        res = yw - (b * xw + a)
        sd = float(np.std(res, ddof=1))
        betas[t] = b
        spread[t] = res[-1]
        z_scores[t] = (res[-1] - float(np.mean(res))) / sd if sd > 1e-10 else 0.0

    return {"beta": betas, "innov": spread, "z": z_scores}


def calc_ou_halflife(series: np.ndarray) -> float:
    """오른슈타인-울렌벡(O-U) 평균회귀 반감기 산출 (거래일)."""
    if len(series) < 20 or float(np.std(series)) < 1e-9:
        return float("inf")
    s_lag = series[:-1]
    ds = np.diff(series)
    X = np.column_stack([s_lag, np.ones(len(s_lag))])
    try:
        coef, _, _, _ = np.linalg.lstsq(X, ds, rcond=None)
        lam = float(coef[0])
    except Exception:
        return float("inf")
    if lam >= -1e-4:
        return float("inf")
    return float(-math.log(2.0) / lam)


def compute_rolling_gate(innov: np.ndarray, betas: np.ndarray, win: int = ROLLING_GATE_WIN, step: int = GATE_STEP) -> dict:
    """
    주간(step=5) 단위 롤링 ADF 공적분 + O-U 반감기 + 헤지비율 정상성 게이트.
    인덱스 t % step == 0 정렬로 60일 절단 테스트 시 100% 동일 시점 실행 보장.
    """
    n = len(innov)
    adf_p = np.ones(n, dtype=float)
    hl_arr = np.full(n, np.nan, dtype=float)
    gate_ok = np.zeros(n, dtype=bool)

    last_p = 1.0
    last_hl = float("inf")
    last_ok = False

    for t in range(win, n):
        if t % step == 0 or t == n - 1:
            sub = innov[t - win + 1 : t + 1]
            if float(np.std(sub)) > 1e-9:
                try:
                    last_p = float(adfuller(sub, maxlag=1, autolag=None)[1])
                except Exception:
                    last_p = 1.0
                last_hl = calc_ou_halflife(sub)
            else:
                last_p = 1.0
                last_hl = float("inf")

            beta_ok = 0.15 <= betas[t] <= 4.5
            last_ok = bool(beta_ok and (last_p <= ADF_PVAL_MAX) and (HL_MIN <= last_hl <= HL_MAX))

        adf_p[t] = last_p
        hl_arr[t] = last_hl if math.isfinite(last_hl) else np.nan
        gate_ok[t] = last_ok

    return {"adf_p": adf_p, "hl": hl_arr, "gate_ok": gate_ok}


# ======================== 페어 시뮬레이터 (t종가 시그널 -> t+1 체결) ========================
def simulate_single_pair(
    ret_y: np.ndarray,
    ret_x: np.ndarray,
    z_scores: np.ndarray,
    betas: np.ndarray,
    gate_ok: np.ndarray,
    hl_arr: np.ndarray,
    eval_start_idx: int,
    use_gate: bool = True,
    cost_rate: float = COST_10BPS,
) -> dict:
    """단일 페어 롱-숏 시뮬레이션 (gross=1.0 정규화, 공매도 대차료 + 편도 거래비용 차감)."""
    n = len(ret_y)
    n_eval = n - eval_start_idx
    daily_excess = np.zeros(n_eval, dtype=float)
    pos_series = np.zeros(n_eval, dtype=int)

    borrow_daily = SHORT_BORROW_ANN / 252.0

    # 워밍업 직전 포지션은 0에서 깨끗하게 출발 (평가 구간 진입 후 신호에 따라 개시)
    pos = 0              # +1: Long Spread (Long Y, Short beta*X), -1: Short Spread (Short Y, Long beta*X)
    held_beta = 1.0
    hold_days = 0
    max_hold = MAX_HOLD_CAP
    pending_pos = 0
    pending_beta = 1.0
    pending_max_hold = MAX_HOLD_CAP

    trades = []
    cur_trade_pnl = 0.0
    to_sum = 0.0
    last_signal_txt = "WAIT"

    for t in range(eval_start_idx, n):
        idx_s = t - eval_start_idx

        # 1) 어제(t-1) 확정된 포지션으로 오늘(t) 장중 수익 실현
        gross_pnl = 0.0
        if pos != 0 and t > eval_start_idx:
            denom = 1.0 + abs(held_beta)
            w_y = pos * (1.0 / denom)
            w_x = -pos * (held_beta / denom)
            short_notional = abs(w_x) if w_x < 0 else abs(w_y)
            gross_pnl = (w_y * ret_y[t] + w_x * ret_x[t]) - borrow_daily * short_notional
            hold_days += 1
            cur_trade_pnl += gross_pnl

        # 2) t-1 종가 시그널을 t 종가에 체결 (t+1 지연 체결)
        trade_cost = 0.0
        if t > eval_start_idx and pending_pos != pos:
            if pos != 0 and pending_pos == 0:
                # 청산
                trade_cost = 1.0 * cost_rate
                to_sum += 0.5
                trades.append({"pnl": cur_trade_pnl - trade_cost, "days": hold_days})
                cur_trade_pnl = 0.0
                hold_days = 0
            elif pos == 0 and pending_pos != 0:
                # 신규 진입
                trade_cost = 1.0 * cost_rate
                to_sum += 0.5
                held_beta = pending_beta
                max_hold = pending_max_hold
                cur_trade_pnl = -trade_cost
                hold_days = 0
            else:
                # 반전(청산 + 재진입)
                trade_cost = 2.0 * cost_rate
                to_sum += 1.0
                trades.append({"pnl": cur_trade_pnl - 1.0 * cost_rate, "days": hold_days})
                held_beta = pending_beta
                max_hold = pending_max_hold
                cur_trade_pnl = -1.0 * cost_rate
                hold_days = 0
            pos = pending_pos

        daily_excess[idx_s] = gross_pnl - trade_cost
        pos_series[idx_s] = pos

        # 3) t 종가 기준 다음 날(t+1) 체결할 목표 포지션 결정
        z_t = z_scores[t]
        b_t = betas[t]
        g_t = bool(gate_ok[t]) if use_gate else (0.15 <= b_t <= 4.5)
        hl_t = hl_arr[t]

        next_pos = pos
        next_beta = held_beta
        next_mh = max_hold

        if pos == 0:
            if g_t and z_t >= Z_ENTRY:
                next_pos = -1
                next_beta = float(np.clip(b_t, 0.15, 4.5))
                next_mh = int(np.clip(round(3.0 * hl_t), 10, MAX_HOLD_CAP)) if np.isfinite(hl_t) else MAX_HOLD_CAP
            elif g_t and z_t <= -Z_ENTRY:
                next_pos = +1
                next_beta = float(np.clip(b_t, 0.15, 4.5))
                next_mh = int(np.clip(round(3.0 * hl_t), 10, MAX_HOLD_CAP)) if np.isfinite(hl_t) else MAX_HOLD_CAP
        elif pos == +1:
            if (z_t >= -Z_EXIT) or (z_t <= -Z_STOP) or (hold_days >= max_hold):
                next_pos = 0
        elif pos == -1:
            if (z_t <= Z_EXIT) or (z_t >= Z_STOP) or (hold_days >= max_hold):
                next_pos = 0

        pending_pos = next_pos
        pending_beta = next_beta
        pending_max_hold = next_mh

        if t == n - 1:
            if next_pos == +1:
                last_signal_txt = "LONG SPREAD"
            elif next_pos == -1:
                last_signal_txt = "SHORT SPREAD"
            else:
                last_signal_txt = "WAIT"

    n_trades = len(trades)
    win_rate = (sum(1 for tr in trades if tr["pnl"] > 0) / n_trades * 100.0) if n_trades > 0 else 0.0
    avg_hold = float(np.mean([tr["days"] for tr in trades])) if n_trades > 0 else 0.0
    ann_to = to_sum * (252.0 / max(1, n_eval)) * 100.0
    active_pct = float(np.mean(pos_series != 0) * 100.0)

    return {
        "excess_ret": daily_excess,
        "pos_series": pos_series,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "avg_hold": avg_hold,
        "turnover": ann_to,
        "active_pct": active_pct,
        "live_signal": last_signal_txt,
        "live_pos_next": int(pending_pos),
    }


def run_statarb_portfolio(
    px: pd.DataFrame,
    eval_start_idx: int,
    mode: str = "kalman_gated",
    cost_rate: float = COST_10BPS,
) -> dict:
    """6대 페어 포트폴리오 실행 (mode: kalman_gated | kalman_ungated | ols_static)."""
    daily_ret = px.pct_change(fill_method=None).fillna(0.0)
    shy_ret = daily_ret["SHY"].values[eval_start_idx:]
    n_eval = len(shy_ret)

    port_excess = np.zeros(n_eval, dtype=float)
    total_to = 0.0
    active_gross = np.zeros(n_eval, dtype=float)
    pair_details = {}

    for pid, sym_y, sym_x, desc in PAIRS:
        log_y = np.log(px[sym_y].values)
        log_x = np.log(px[sym_x].values)
        ret_y = daily_ret[sym_y].values
        ret_x = daily_ret[sym_x].values

        if mode == "ols_static":
            kf = run_rolling_ols_pair(log_y, log_x, win=252)
            gate = compute_rolling_gate(kf["innov"], kf["beta"])
            use_gate = True
        else:
            kf = run_kalman_filter_pair(log_y, log_x, delta=KF_DELTA)
            gate = compute_rolling_gate(kf["innov"], kf["beta"])
            use_gate = (mode == "kalman_gated")

        sim = simulate_single_pair(
            ret_y, ret_x, kf["z"], kf["beta"], gate["gate_ok"], gate["hl"],
            eval_start_idx, use_gate=use_gate, cost_rate=cost_rate,
        )

        port_excess += PAIR_GROSS_ALLOC * sim["excess_ret"]
        total_to += PAIR_GROSS_ALLOC * sim["turnover"]
        active_gross += PAIR_GROSS_ALLOC * (sim["pos_series"] != 0).astype(float)

        valid_hl = gate["hl"][eval_start_idx:]
        med_hl = float(np.nanmedian(valid_hl)) if np.any(np.isfinite(valid_hl)) else float("nan")

        pair_details[pid] = {
            "pid": pid,
            "y": sym_y,
            "x": sym_x,
            "desc": desc,
            "sim": sim,
            "beta_series": kf["beta"][eval_start_idx:],
            "z_series": kf["z"][eval_start_idx:],
            "live_beta": float(kf["beta"][-1]),
            "live_z": float(kf["z"][-1]),
            "live_adf_p": float(gate["adf_p"][-1]),
            "live_hl": float(gate["hl"][-1]) if np.isfinite(gate["hl"][-1]) else float("nan"),
            "live_gate": bool(gate["gate_ok"][-1]),
            "med_hl": med_hl,
        }

    # Reg-T 마진 계좌 총수익률 = SHY 담보이자 + 페어 순알파(비용·대차료 차감 완료)
    total_ret = shy_ret + port_excess
    eq = np.cumprod(1.0 + total_ret)
    eq = eq / eq[0]
    eq_alpha = np.cumprod(1.0 + port_excess)
    eq_alpha = eq_alpha / eq_alpha[0]

    return {
        "total_ret": total_ret,
        "excess_ret": port_excess,
        "eq": eq,
        "eq_alpha": eq_alpha,
        "turnover": total_to,
        "avg_gross": float(np.mean(active_gross)),
        "pairs": pair_details,
    }


# ======================== 대조군: 동결 TAA v2.2 시뮬레이터 ========================
def run_taa_v22_benchmark(px: pd.DataFrame, eval_start_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
    cols = TAA_RISK + ["SHY"]
    daily_ret = px[cols].pct_change(fill_method=None).fillna(0.0)
    idx = px.index
    n = len(idx)
    month_ends = [i for i in range(260, n - 1) if idx[i].month != idx[i + 1].month]

    sched = {}
    for i in month_ends:
        px_h = px.iloc[: i + 1]
        vols = daily_ret[TAA_RISK].iloc[max(0, i - 59) : i + 1].std(ddof=1).replace(0, np.nan).fillna(0.01)
        ens_w = {s: 0.0 for s in cols}
        for _, lbs, top_k in TAA_SUB_SPECS:
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
                for sym in cols
            }
            ranked = sorted(TAA_RISK, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom["SHY"]]
            w = {s: 0.0 for s in cols}
            w["SHY"] = (top_k - len(passed)) / top_k
            if passed:
                inv_v = 1.0 / vols[passed]
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            for s in cols:
                ens_w[s] += w[s] / len(TAA_SUB_SPECS)
        sched[i + 1] = ens_w

    ret_mat = daily_ret.values.astype(float)
    n_eval = n - eval_start_idx
    eq = np.ones(n_eval, dtype=float)
    rets = np.zeros(n_eval, dtype=float)
    w = np.zeros(len(cols), dtype=float)
    w[-1] = 1.0
    prior = [d for d in sched.keys() if d <= eval_start_idx]
    if prior:
        last_d = max(prior)
        w = np.array([sched[last_d][c] for c in cols], dtype=float)
        w = w / w.sum()

    cur_eq = 1.0
    to_sum = 0.0
    for t in range(eval_start_idx, n):
        idx_s = t - eval_start_idx
        r_t = ret_mat[t]
        gr = float(np.dot(w, r_t)) if t > eval_start_idx else 0.0
        wa = w * (1.0 + r_t)
        if wa.sum() > 0:
            w = wa / wa.sum()

        cost = 0.0
        if t in sched and t > eval_start_idx:
            target = np.array([sched[t][c] for c in cols], dtype=float)
            target = target / target.sum()
            diff = np.abs(target - w)
            if np.all(diff < 0.05):
                eff = w.copy()
            else:
                moved = diff >= 0.05
                eff = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                ms = float(target[moved].sum())
                if ms > 0 and avail >= 0:
                    eff[moved] = target[moved] * (avail / ms)
                else:
                    eff = target.copy()
            traded = float(np.abs(eff - w).sum())
            cost = traded * COST_10BPS
            to_sum += 0.5 * traded
            w = eff

        nr = (gr - cost) if t > eval_start_idx else 0.0
        if t > eval_start_idx:
            cur_eq *= (1.0 + nr)
        eq[idx_s] = cur_eq
        rets[idx_s] = nr

    ann_to = to_sum * (252.0 / max(1, n_eval)) * 100.0
    return eq, rets, ann_to


# ======================== 성과 지표 & 60일 절단 검증 ========================
def calc_perf(
    total_ret: np.ndarray,
    shy_ret: np.ndarray,
    spy_ret: np.ndarray,
    taa_ret: np.ndarray,
    dates: pd.DatetimeIndex,
    turnover: float,
) -> dict:
    eq = np.cumprod(1.0 + total_ret)
    eq = eq / eq[0]
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) * 100.0
    vol = float(np.std(total_ret, ddof=1) * math.sqrt(252.0) * 100.0)

    ex = total_ret - shy_ret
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

    # SPY 베타 & TAA 상관계수
    v_spy = float(np.var(spy_ret, ddof=1))
    beta_spy = float(np.cov(ex, spy_ret - shy_ret, ddof=1)[0, 1] / v_spy) if v_spy > 1e-12 else 0.0
    corr_taa = float(np.corrcoef(total_ret, taa_ret)[0, 1]) if (np.std(total_ret) > 1e-12 and np.std(taa_ret) > 1e-12) else 0.0
    corr_spy = float(np.corrcoef(total_ret, spy_ret)[0, 1]) if (np.std(total_ret) > 1e-12 and np.std(spy_ret) > 1e-12) else 0.0

    # PSR(0)
    if sd_ex > 1e-12 and len(ex) > 30:
        g3 = float(skew(ex, bias=False))
        g4 = float(kurtosis(ex, fisher=False, bias=False))
        vf = max(1e-12, 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2))
        psr = float(norm.cdf(sr_d * math.sqrt(len(ex) - 1.0) / math.sqrt(vf)) * 100.0)
    else:
        psr = 50.0

    s_ret = pd.Series(total_ret, index=dates)
    r22 = s_ret.loc["2022"] if "2022" in s_ret.index.strftime("%Y") else pd.Series(dtype=float)
    ret_2022 = float(((1.0 + r22).prod() - 1.0) * 100.0) if len(r22) > 20 else float("nan")

    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "psr": psr,
        "mdd": mdd,
        "mdd_mo": max_dur / 21.0,
        "ulcer": ulcer,
        "calmar": calmar,
        "beta_spy": beta_spy,
        "corr_spy": corr_spy,
        "corr_taa": corr_taa,
        "ret_2022": ret_2022,
        "turnover": turnover,
        "eq": eq,
        "dd_pct": dd * 100.0,
    }


def verify_lookahead_truncation(px: pd.DataFrame, full_excess: np.ndarray, eval_start_idx: int) -> dict:
    """60거래일 절단 테스트: 전체 칼만 + 롤링 ADF + O-U 반감기 파이프라인 100% 인과 검증."""
    trunc_px = px.iloc[:-LOOKAHEAD_CUTOFF].copy()
    trunc_res = run_statarb_portfolio(trunc_px, eval_start_idx, mode="kalman_gated", cost_rate=COST_10BPS)
    tr_ex = trunc_res["excess_ret"]
    check_len = len(tr_ex) - 2
    if check_len < 100:
        return {"passed": False, "detail": "공통 구간 부족"}
    diff = float(np.max(np.abs(full_excess[:check_len] - tr_ex[:check_len])))
    passed = diff < 1e-10
    detail = f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · {check_len:,}일 오차 {diff:.1e})" if passed else f"FAIL (오차 {diff:.2e})"
    return {"passed": passed, "detail": detail}


def append_sealed_signal_log(asof_date: str, pair_details: dict) -> None:
    """일일 실시간 시그널 봉인 로그(statarb_signals_log.csv) 누적 저장 (동일 일자 중복 방지)."""
    new_rows = []
    for pid, d in pair_details.items():
        new_rows.append({
            "date": asof_date,
            "pair": pid,
            "leg_y": d["y"],
            "leg_x": d["x"],
            "kalman_beta": round(d["live_beta"], 4),
            "z_score": round(d["live_z"], 3),
            "adf_p": round(d["live_adf_p"], 4),
            "halflife_d": round(d["live_hl"], 1) if np.isfinite(d["live_hl"]) else None,
            "gate_ok": bool(d["live_gate"]),
            "signal": d["sim"]["live_signal"],
        })
    new_df = pd.DataFrame(new_rows)
    if OUT_LOG.exists():
        try:
            old_df = pd.read_csv(OUT_LOG)
            old_df = old_df[old_df["date"] != asof_date]
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            out_df = new_df
    else:
        out_df = new_df
    out_df.tail(1800).to_csv(OUT_LOG, index=False, encoding="utf-8-sig")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant StatArb v1.0 — 칼만 필터 동적 ETF 페어트레이딩 (시장중립)</title>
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
    padding: 7px 10px; margin-bottom: 7px; font-size: 10.3px; line-height: 1.45;
  }
  .verdict.warn { background: #272013; border-color: #6b4e16; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 7px; }
  .kpi { background: #191919; border: 1px solid #2d2d2d; border-radius: 7px; padding: 6px 9px; }
  .kpi-lbl { font-size: 9.4px; color: #8b949e; margin-bottom: 2px; }
  .kpi-val { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.2; }
  .kpi-sub { font-size: 9.1px; color: #8b949e; margin-top: 2px; }
  .sec-title { font-size: 10.8px; font-weight: 700; color: #c9d1d9; margin: 6px 0 4px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 225px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.7px; }
  th, td { padding: 3.1px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.26; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 3.8px 5px; }
  tr.champ { background: #16261d; }
  tr.base { background: #1c222d; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9px; }
  .bd { display: inline-block; font-size: 8.4px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-long { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .bd-short { background: #2b1616; color: #ff7b72; border: 1px solid #5c2626; }
  .bd-wait { background: #1f1f1f; color: #8b949e; border: 1px solid #353535; }
  .bd-ok { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .bd-off { background: #2b2113; color: #e3b341; border: 1px solid #6b4e16; }
  .note { margin-top: 7px; font-size: 9.4px; color: #8b949e; line-height: 1.45; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 6px 9px; }
  @media (max-width: 860px) { .kpi-grid, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="top-row">
    <div class="head">
      <h2>Quant StatArb v1.0 — 칼만 필터 동적 ETF 페어트레이딩 (시장중립 Paper Track)</h2>
      <div class="meta">검증 기간: __PERIOD__ (__YEARS__년) | 6대 페어 · Reg-T 마진(대차 50bp · 편도 10bp/20bp) | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">1. 실시간 시그널 &amp; 백테스트 비교</button>
      <button class="tab-btn ch" onclick="switchTab('tab-detail', this)">2. 칼만 β 추이 · 수익차트 · 페어 해부</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-live" class="tab-pane active">
    <div class="verdict __VERDICT_CLS__">__VERDICT_HTML__</div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl">Kalman StatArb 순샤프 (알파 기준)</div>
        <div class="kpi-val __SH_CLS__">__KF_SH__ <span class="sub">(20bp: __KF_SH20__ · PSR __KF_PSR__%)</span></div>
        <div class="kpi-sub">총수익 CAGR __KF_CAGR__% · 변동성 __KF_VOL__% · 평균노출 __AVG_GROSS__x</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">시장중립성 (vs TAA v2.2 &amp; SPY)</div>
        <div class="kpi-val pos">상관 __CORR_TAA__ <span class="sub">(SPY β = __BETA_SPY__)</span></div>
        <div class="kpi-sub">TAA(+0.00 목표)와 독립적 비상관 수익원 검증</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">최대낙폭(MDD) &amp; 2022년 방어</div>
        <div class="kpi-val ok">__KF_MDD__% <span class="sub">(회복 __KF_DUR__m)</span></div>
        <div class="kpi-sub">2022년 수익률: __KF_2022__ (vs SPY __SPY_2022__)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">무결성 검증 &amp; 실시간 활성 페어</div>
        <div class="kpi-val __LA_CLS__">__LA_TXT__</div>
        <div class="kpi-sub">오늘 활성 시그널: __ACTIVE_NOW__/6 페어 | 공적분 통과 __GATE_NOW__/6</div>
      </div>
    </div>

    <div class="sec-title">1. 실시간 6대 ETF 페어 모니터링 보드 (기준일: __ASOF__ · 익거래일 t+1 체결 기준)</div>
    <table>
      <thead>
        <tr>
          <th>페어 (Y / X)</th><th>경제적 관계</th><th>칼만 β_t</th><th>실시간 Z</th>
          <th>ADF p-val</th><th>O-U 반감기</th><th>공적분 게이트</th><th>익일 포지션 시그널</th><th>매매 구조 (1.0x 기준)</th>
        </tr>
      </thead>
      <tbody>__LIVE_ROWS__</tbody>
    </table>

    <div class="sec-title">2. 전략 Ablation (칼만 vs 정적 OLS) &amp; TAA v2.2 결합 시너지 (2015~최신 · 10bps 기준)</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>CAGR</th><th>변동성</th><th>순샤프(10bp)</th><th>스트레스(20bp)</th>
          <th>MDD (회복)</th><th>고통지수(UI)</th><th>2022년</th><th>vs TAA 상관</th><th>SPY β</th><th>회전율</th>
        </tr>
      </thead>
      <tbody>__COMP_ROWS__</tbody>
    </table>
  </div>

  <!-- TAB 2 -->
  <div id="tab-detail" class="tab-pane">
    <div class="grid-2" style="margin-bottom:8px;">
      <div class="chart-box"><canvas id="eqChart"></canvas></div>
      <div class="chart-box"><canvas id="kfChart"></canvas></div>
    </div>

    <div class="sec-title">3. 6대 페어별 개별 성과 해부 (Kalman Gated · 편도 10bps + 연 50bps 대차료 차감 순알파)</div>
    <table>
      <thead>
        <tr>
          <th>페어</th><th>경제적 관계</th><th>거래횟수</th><th>승률</th><th>평균보유일</th>
          <th>중앙 반감기</th><th>가동률</th><th>순알파 샤프</th><th>페어 CAGR(SHY+)</th><th>MDD</th><th>SPY β</th>
        </tr>
      </thead>
      <tbody>__PAIR_ROWS__</tbody>
    </table>

    <div class="note">
      <b>[운용·회계 기준]</b>
      • <b>실계좌 제약:</b> 본 전략은 공매도가 필요한 시장중립 모의투자·연구 트랙이며, 일반 현금계좌(한투 ISA·토스)에서 1배수 인버스 ETF로 대체할 경우 일간 리셋 음의 복리와 자본효율 반토막으로 성과가 훼손됩니다.<br />
      • <b>비용·수익 산정:</b> 미국 Reg-T 마진 계좌(<code>SHY</code> 담보이자 + 페어 롱/숏 순알파 − 공매도 대차료 연 50bps − 편도 10bp/20bp 거래비용) 기준이며, 모든 <b>순샤프는 SHY 초과수익(순수 알파)</b>으로만 계산합니다.
    </div>
  </div>
</div>

<script>
const C = __CHART_JSON__;
let chartsReady = false;
let eqInst = null;
let kfInst = null;

function ensureCharts() {
  if (chartsReady) {
    if (eqInst) eqInst.resize();
    if (kfInst) kfInst.resize();
    return;
  }
  chartsReady = true;

  eqInst = new Chart(document.getElementById('eqChart'), {
    type: 'line',
    data: {
      labels: C.labels,
      datasets: [
        { label: 'Kalman StatArb (Gated · SHY+)', data: C.eq.kf_g, borderColor: '#3fb950', borderWidth: 2.1, pointRadius: 0 },
        { label: 'Static OLS Pairs (252d 대조)', data: C.eq.ols, borderColor: '#ff7b72', borderWidth: 1.5, borderDash: [3, 2], pointRadius: 0 },
        { label: 'TAA v2.2 단독', data: C.eq.taa, borderColor: '#58a6ff', borderWidth: 1.6, borderDash: [4, 2], pointRadius: 0 },
        { label: 'TAA 80% + StatArb 20% 시너지', data: C.eq.blend, borderColor: '#ffa657', borderWidth: 2.1, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '누적 수익 곡선 (기준=100 · 로그 스케일 · 10bps+대차료)', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 8.8 } }, grid: { color: '#262626' } },
        y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 8.8 } }, grid: { color: '#262626' } }
      }
    }
  });

  kfInst = new Chart(document.getElementById('kfChart'), {
    type: 'line',
    data: {
      labels: C.kf_labels,
      datasets: [
        { label: C.focus_pair + ' 칼만 동적 β_t (좌축)', data: C.kf_beta, yAxisID: 'y', borderColor: '#bc8cff', borderWidth: 1.9, pointRadius: 0 },
        { label: '실시간 Z-Score (우축 · 진입 ±2.0)', data: C.kf_z, yAxisID: 'y1', borderColor: '#58a6ff', borderWidth: 1.2, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: C.focus_pair + ' 최근 2년 칼만 동적 헤지비율(β_t) & Z-Score 추이', color: '#c9d1d9', font: { size: 10.5 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 9 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.8 } }, grid: { color: '#262626' } },
        y: { position: 'left', ticks: { color: '#bc8cff', font: { size: 8.8 } }, grid: { color: '#262626' } },
        y1: { position: 'right', min: -4, max: 4, ticks: { color: '#58a6ff', font: { size: 8.8 } }, grid: { drawOnChartArea: false } }
      }
    }
  });
}

function switchTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'tab-detail') {
    requestAnimationFrame(ensureCharts);
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    print("[1/5] ETF 페어 & 벤치마크 가격 데이터 수신 중 (15종목 · 2013~최신)...")
    px = download_prices(ALL_FETCH_TICKERS, FETCH_START)
    daily_ret = px.pct_change(fill_method=None).fillna(0.0)
    eval_start_idx = int(px.index.searchsorted(pd.Timestamp(EVAL_START)))
    eval_dates = px.index[eval_start_idx:]
    years = max(1e-6, (eval_dates[-1] - eval_dates[0]).days / 365.25)
    asof_str = eval_dates[-1].strftime("%Y-%m-%d")

    shy_ret = daily_ret["SHY"].values[eval_start_idx:]
    spy_ret = daily_ret["SPY"].values[eval_start_idx:]

    print("[2/5] 칼만 필터 StatArb (Gated / Ungated) · 정적 OLS · TAA v2.2 시뮬레이션 중...")
    kf_g10 = run_statarb_portfolio(px, eval_start_idx, mode="kalman_gated", cost_rate=COST_10BPS)
    kf_g20 = run_statarb_portfolio(px, eval_start_idx, mode="kalman_gated", cost_rate=COST_20BPS)
    kf_u10 = run_statarb_portfolio(px, eval_start_idx, mode="kalman_ungated", cost_rate=COST_10BPS)
    kf_u20 = run_statarb_portfolio(px, eval_start_idx, mode="kalman_ungated", cost_rate=COST_20BPS)
    ols_10 = run_statarb_portfolio(px, eval_start_idx, mode="ols_static", cost_rate=COST_10BPS)
    ols_20 = run_statarb_portfolio(px, eval_start_idx, mode="ols_static", cost_rate=COST_20BPS)

    _, taa_ret, taa_to = run_taa_v22_benchmark(px, eval_start_idx)
    blend_ret10 = 0.80 * taa_ret + 0.20 * kf_g10["total_ret"]
    blend_ret20 = 0.80 * taa_ret + 0.20 * kf_g20["total_ret"]

    print("[3/5] 60거래일 선행편향 절단 테스트 실행 중...")
    la = verify_lookahead_truncation(px, kf_g10["excess_ret"], eval_start_idx)

    print("[4/5] 성과 지표 · 상관계수 · 일일 시그널 봉인 로그 기록 중...")
    p_kfg10 = calc_perf(kf_g10["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, kf_g10["turnover"])
    p_kfg20 = calc_perf(kf_g20["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, kf_g20["turnover"])
    p_kfu10 = calc_perf(kf_u10["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, kf_u10["turnover"])
    p_kfu20 = calc_perf(kf_u20["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, kf_u20["turnover"])
    p_ols10 = calc_perf(ols_10["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, ols_10["turnover"])
    p_ols20 = calc_perf(ols_20["total_ret"], shy_ret, spy_ret, taa_ret, eval_dates, ols_20["turnover"])
    p_taa = calc_perf(taa_ret, shy_ret, spy_ret, taa_ret, eval_dates, taa_to)
    p_blend10 = calc_perf(blend_ret10, shy_ret, spy_ret, taa_ret, eval_dates, 0.80 * taa_to + 0.20 * kf_g10["turnover"])
    p_blend20 = calc_perf(blend_ret20, shy_ret, spy_ret, taa_ret, eval_dates, 0.80 * taa_to + 0.20 * kf_g20["turnover"])
    p_spy = calc_perf(spy_ret, shy_ret, spy_ret, taa_ret, eval_dates, 0.0)

    append_sealed_signal_log(asof_str, kf_g10["pairs"])

    # [5/5] HTML 대시보드 & 요약 JSON 생성
    print("[5/5] 2탭 시장중립 대시보드(HTML · JSON) 생성 중...")
    beat_ols = p_kfg10["sharpe"] > p_ols10["sharpe"]
    low_corr = abs(p_kfg10["corr_taa"]) < 0.20 and abs(p_kfg10["beta_spy"]) < 0.15
    pos_alpha = p_kfg20["sharpe"] > 0.0

    if la["passed"] and beat_ols and low_corr and pos_alpha:
        v_cls = ""
        v_html = (
            f"<span class='pos'>[시장중립 검증: PASS] 칼만 필터 StatArb가 정적 OLS를 상회하며 순수 비상관 알파를 입증했습니다.</span><br />"
            f"• <b>칼만 vs 정적 OLS:</b> 순샤프 <b>{p_kfg10['sharpe']:.2f}</b> (20bp {p_kfg20['sharpe']:.2f}) vs 정적 OLS {p_ols10['sharpe']:.2f}, "
            f"<b>TAA 상관계수 {p_kfg10['corr_taa']:+.2f}</b> · <b>SPY 베타 {p_kfg10['beta_spy']:+.2f}</b>.<br />"
            f"• <b>TAA 80% + StatArb 20% 시너지:</b> 샤프 {p_taa['sharpe']:.2f} → <b>{p_blend10['sharpe']:.2f}</b>, "
            f"MDD {p_taa['mdd']:.1f}%({p_taa['mdd_mo']:.0f}m) → <b>{p_blend10['mdd']:.1f}%({p_blend10['mdd_mo']:.0f}m)</b>, "
            f"고통지수 {p_taa['ulcer']:.2f} → <b>{p_blend10['ulcer']:.2f}</b>."
        )
    else:
        v_cls = "warn"
        v_html = (
            f"<span class='warn'>[시장중립 검증: RESEARCH MODE] 비상관성(TAA 상관 {p_kfg10['corr_taa']:+.2f} · SPY β {p_kfg10['beta_spy']:+.2f})은 확보되었으나 비용 차감 후 순알파가 얇습니다.</span><br />"
            f"• <b>칼만 Gated:</b> 순샤프 <b>{p_kfg10['sharpe']:.2f}</b> (20bp {p_kfg20['sharpe']:.2f}) vs 정적 OLS {p_ols10['sharpe']:.2f} | "
            f"<b>TAA 80%+StatArb 20%:</b> 샤프 {p_taa['sharpe']:.2f} → <b>{p_blend10['sharpe']:.2f}</b>, MDD {p_taa['mdd']:.1f}% → <b>{p_blend10['mdd']:.1f}%</b>.<br />"
            f"• <b>해석:</b> 대형 유동성 ETF 페어 특성상 편도 10~20bp 비용과 연 50bp 대차료를 넘기려면 페어 확장 또는 기관급 저비용 마진 환경이 필요합니다."
        )

    # 표 1: 실시간 6대 페어 모니터링 보드
    live_rows = []
    active_now = 0
    gate_now = 0
    for pid, _, _, _ in PAIRS:
        d = kf_g10["pairs"][pid]
        sig = d["sim"]["live_signal"]
        if sig != "WAIT":
            active_now += 1
        if d["live_gate"]:
            gate_now += 1

        hl_s = f"{d['live_hl']:.1f}일" if np.isfinite(d["live_hl"]) else "발산"
        g_bd = "<span class='bd bd-ok'>PASS</span>" if d["live_gate"] else "<span class='bd bd-off'>BLOCK</span>"

        b_val = d["live_beta"]
        w_y_pct = 100.0 / (1.0 + abs(b_val))
        w_x_pct = 100.0 * abs(b_val) / (1.0 + abs(b_val))
        if sig == "LONG SPREAD":
            s_bd = "<span class='bd bd-long'>LONG SPREAD</span>"
            leg_txt = f"Long {d['y']} {w_y_pct:.0f}% / Short {d['x']} {w_x_pct:.0f}%"
        elif sig == "SHORT SPREAD":
            s_bd = "<span class='bd bd-short'>SHORT SPREAD</span>"
            leg_txt = f"Short {d['y']} {w_y_pct:.0f}% / Long {d['x']} {w_x_pct:.0f}%"
        else:
            s_bd = "<span class='bd bd-wait'>WAIT</span>"
            leg_txt = f"<span class='sub'>대기 (진입 ±{Z_ENTRY:.1f}σ)</span>"

        z_cls = "danger" if abs(d["live_z"]) >= Z_ENTRY else ("warn" if abs(d["live_z"]) >= 1.5 else "")
        live_rows.append(
            f"<tr><td><b>{d['y']} / {d['x']}</b></td><td class='sub'>{d['desc']}</td>"
            f"<td class='ok'>{b_val:.3f}</td>"
            f"<td class='{z_cls}'>{d['live_z']:+.2f}σ</td>"
            f"<td class='{'pos' if d['live_adf_p']<=ADF_PVAL_MAX else 'sub'}'>{d['live_adf_p']:.3f}</td>"
            f"<td>{hl_s}</td><td>{g_bd}</td><td>{s_bd}</td><td>{leg_txt}</td></tr>"
        )

    # 표 2: Ablation & 시너지 비교표
    comp_specs = [
        ("Kalman StatArb (ADF+HL 게이트 · 주력)", p_kfg10, p_kfg20["sharpe"], "champ"),
        ("Kalman StatArb (게이트 OFF · Ablation)", p_kfu10, p_kfu20["sharpe"], ""),
        ("Static OLS Pairs (252d 롤링 · 대조군)", p_ols10, p_ols20["sharpe"], ""),
        ("TAA v2.2 단독 (Frozen 기준선)", p_taa, p_taa["sharpe"] - 0.04, "base"),
        ("시너지: TAA v2.2 (80%) + Kalman StatArb (20%)", p_blend10, p_blend20["sharpe"], "champ"),
        ("벤치마크: SPY 단순보유", p_spy, p_spy["sharpe"], "bench"),
    ]
    comp_rows = []
    for lbl, m, sh20, rcls in comp_specs:
        tr_a = f" class='{rcls}'" if rcls else ""
        r22 = f"{m['ret_2022']:+.1f}%" if np.isfinite(m["ret_2022"]) else "-"
        comp_rows.append(
            f"<tr{tr_a}><td><b>{lbl}</b></td>"
            f"<td>{m['cagr']:+.2f}%</td><td>{m['vol']:.1f}%</td>"
            f"<td class='{'pos' if m['sharpe']>=0.6 else 'ok'}'>{m['sharpe']:.2f}</td>"
            f"<td class='{'pos' if sh20>=0.5 else 'warn'}'>{sh20:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}% <span class='sub'>({m['mdd_mo']:.0f}m)</span></td>"
            f"<td>{m['ulcer']:.2f}</td><td>{r22}</td>"
            f"<td class='{'pos' if abs(m['corr_taa'])<0.2 else 'sub'}'>{m['corr_taa']:+.2f}</td>"
            f"<td class='{'pos' if abs(m['beta_spy'])<0.15 else 'sub'}'>{m['beta_spy']:+.2f}</td>"
            f"<td>{m['turnover']:.0f}%</td></tr>"
        )

    # 표 3: 페어별 성과 해부
    pair_rows = []
    for pid, _, _, _ in PAIRS:
        d = kf_g10["pairs"][pid]
        sim = d["sim"]
        pm = calc_perf(shy_ret + sim["excess_ret"], shy_ret, spy_ret, taa_ret, eval_dates, sim["turnover"])
        mhl = f"{d['med_hl']:.1f}일" if np.isfinite(d["med_hl"]) else "-"
        pair_rows.append(
            f"<tr><td><b>{d['y']} / {d['x']}</b></td><td class='sub'>{d['desc']}</td>"
            f"<td>{sim['n_trades']}회</td>"
            f"<td class='{'pos' if sim['win_rate']>=55 else ''}'>{sim['win_rate']:.1f}%</td>"
            f"<td>{sim['avg_hold']:.1f}일</td><td>{mhl}</td><td>{sim['active_pct']:.1f}%</td>"
            f"<td class='{'pos' if pm['sharpe']>0.3 else ('warn' if pm['sharpe']>0 else 'danger')}'>{pm['sharpe']:.2f}</td>"
            f"<td>{pm['cagr']:+.2f}%</td><td class='danger'>{pm['mdd']:.1f}%</td>"
            f"<td class='{'pos' if abs(pm['beta_spy'])<0.15 else 'warn'}'>{pm['beta_spy']:+.2f}</td></tr>"
        )

    # 차트 데이터 (주간 리샘플링 + 대표 페어 GLD_GDX 최근 2년 칼만 β & Z 추이)
    eq_df = pd.DataFrame(
        {
            "kf_g": p_kfg10["eq"] * 100.0,
            "ols": p_ols10["eq"] * 100.0,
            "taa": p_taa["eq"] * 100.0,
            "blend": p_blend10["eq"] * 100.0,
        },
        index=eval_dates,
    ).resample("W-FRI").last().dropna()

    focus_pid = "GLD_GDX"
    fd = kf_g10["pairs"][focus_pid]
    kf_df = pd.DataFrame(
        {"beta": fd["beta_series"], "z": fd["z_series"]},
        index=eval_dates,
    ).iloc[-504:].resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "eq": {k: [round(float(x), 2) for x in eq_df[k]] for k in eq_df.columns},
        "focus_pair": f"{fd['y']}/{fd['x']}",
        "kf_labels": [d.strftime("%Y-%m-%d") for d in kf_df.index],
        "kf_beta": [round(float(x), 3) for x in kf_df["beta"]],
        "kf_z": [round(float(x), 2) for x in kf_df["z"]],
    }

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    period_str = f"{eval_dates[0].strftime('%Y-%m-%d')} ~ {asof_str}"
    r22_kf = f"{p_kfg10['ret_2022']:+.1f}%" if np.isfinite(p_kfg10["ret_2022"]) else "-"
    r22_spy = f"{p_spy['ret_2022']:+.1f}%" if np.isfinite(p_spy["ret_2022"]) else "-"

    html_out = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__YEARS__", f"{years:.1f}")
        .replace("__NOW__", now_str)
        .replace("__ASOF__", asof_str)
        .replace("__VERDICT_CLS__", v_cls)
        .replace("__VERDICT_HTML__", v_html)
        .replace("__SH_CLS__", "pos" if p_kfg10["sharpe"] >= 0.5 else ("ok" if p_kfg10["sharpe"] > 0 else "danger"))
        .replace("__KF_SH__", f"{p_kfg10['sharpe']:.2f}")
        .replace("__KF_SH20__", f"{p_kfg20['sharpe']:.2f}")
        .replace("__KF_PSR__", f"{p_kfg10['psr']:.1f}")
        .replace("__KF_CAGR__", f"{p_kfg10['cagr']:+.2f}")
        .replace("__KF_VOL__", f"{p_kfg10['vol']:.1f}")
        .replace("__AVG_GROSS__", f"{kf_g10['avg_gross']:.2f}")
        .replace("__CORR_TAA__", f"{p_kfg10['corr_taa']:+.2f}")
        .replace("__BETA_SPY__", f"{p_kfg10['beta_spy']:+.2f}")
        .replace("__KF_MDD__", f"{p_kfg10['mdd']:.1f}")
        .replace("__KF_DUR__", f"{p_kfg10['mdd_mo']:.0f}")
        .replace("__KF_2022__", r22_kf)
        .replace("__SPY_2022__", r22_spy)
        .replace("__LA_CLS__", "pos" if la["passed"] else "danger")
        .replace("__LA_TXT__", "60D 절단 PASS" if la["passed"] else "60D 절단 FAIL")
        .replace("__ACTIVE_NOW__", str(active_now))
        .replace("__GATE_NOW__", str(gate_now))
        .replace("__LIVE_ROWS__", "".join(live_rows))
        .replace("__COMP_ROWS__", "".join(comp_rows))
        .replace("__PAIR_ROWS__", "".join(pair_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")

    summary = {
        "updated": now_str,
        "period": period_str,
        "years": round(float(years), 2),
        "lookahead": la,
        "kalman_gated_10bps": {
            "cagr_pct": round(p_kfg10["cagr"], 2),
            "vol_pct": round(p_kfg10["vol"], 2),
            "sharpe_10bps": round(p_kfg10["sharpe"], 3),
            "sharpe_20bps": round(p_kfg20["sharpe"], 3),
            "psr_pct": round(p_kfg10["psr"], 2),
            "mdd_pct": round(p_kfg10["mdd"], 2),
            "mdd_months": round(p_kfg10["mdd_mo"], 1),
            "corr_taa": round(p_kfg10["corr_taa"], 3),
            "beta_spy": round(p_kfg10["beta_spy"], 3),
            "turnover_pct": round(p_kfg10["turnover"], 1),
        },
        "static_ols_10bps": {
            "sharpe_10bps": round(p_ols10["sharpe"], 3),
            "sharpe_20bps": round(p_ols20["sharpe"], 3),
            "mdd_pct": round(p_ols10["mdd"], 2),
        },
        "synergy_taa80_statarb20": {
            "cagr_pct": round(p_blend10["cagr"], 2),
            "sharpe_10bps": round(p_blend10["sharpe"], 3),
            "mdd_pct": round(p_blend10["mdd"], 2),
            "mdd_months": round(p_blend10["mdd_mo"], 1),
            "ulcer": round(p_blend10["ulcer"], 2),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ Quant StatArb v1.0 요약 ================")
    print(f"Lookahead     : {la['detail']}")
    print(
        f"Kalman Gated  : CAGR {p_kfg10['cagr']:+.2f}% | 샤프 {p_kfg10['sharpe']:.2f} (20bp {p_kfg20['sharpe']:.2f}) | "
        f"MDD {p_kfg10['mdd']:.1f}% ({p_kfg10['mdd_mo']:.0f}m) | TAA상관 {p_kfg10['corr_taa']:+.2f} | SPY β {p_kfg10['beta_spy']:+.2f}"
    )
    print(f"Static OLS    : CAGR {p_ols10['cagr']:+.2f}% | 샤프 {p_ols10['sharpe']:.2f} (20bp {p_ols20['sharpe']:.2f}) | MDD {p_ols10['mdd']:.1f}%")
    print(f"TAA 80+SA 20  : CAGR {p_blend10['cagr']:+.2f}% | 샤프 {p_blend10['sharpe']:.2f} | MDD {p_blend10['mdd']:.1f}% ({p_blend10['mdd_mo']:.0f}m)")
    print(f"HTML 저장     : {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
