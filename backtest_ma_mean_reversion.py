import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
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

START_DATE = "2015-01-01"
EVAL_START = "2016-01-01"
SPLIT_DATE = "2021-01-01"

TOP_LARGE_N = 300
MID_SMALL_START = 300
MID_SMALL_END = 1800
MID_SMALL_STEP = 5

HORIZONS = [5, 10, 20]
COOLDOWN_DAYS = 5                  # 동일 종목·동일 신호 5거래일 쿨다운 (연속 급락 중복 방지)
MIN_PRICE_USD = 5.0                # 저가 급락주 노이즈 차단
MIN_ADV20_USD = 5_000_000          # 단기 매매 유동성 최소 $5M
OUTLIER_RET_LIMIT = 0.35           # 어니스트 챈 이상치 틱 정제 (±35% 초과 급변 제외)
MIN_PEER_CNT = 4
YF_MAX_WORKERS = 4

# 생존자 편향 0% 대조군: 미국 대표 지수 + 11개 섹터 ETF
LIQUID_ETFS = [
    "SPY", "QQQ", "IWM",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
]

FINE_EDGES = [0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e9]
MCAP_BUCKETS = [
    ("<$1B", (0,)),
    ("$1B-$5B", (1,)),
    ("$5B-$20B", (2, 3)),
    ("$20B-$100B", (4, 5)),
    (">=$100B", (6,)),
]
SIGNALS = [
    ("MR1", "5x20 데드크로스 (단순)", 20),
    ("MR2", "5x20 데드 + 200일선↑", 20),
    ("MR3", "SMA20 -5% 이탈 + 200일선↑", 10),
    ("MR4", "RSI(2)<10 급락 + 200일선↑", 5),
]

CACHE_DIR = Path("cache_mcap_bt")
SHARES_CACHE_FILE = CACHE_DIR / "sec_shares_cache.json"
OUT_SUMMARY_CSV = Path("ma_mean_reversion_summary.csv")
OUT_HTML = Path("docs/ma_mean_reversion_backtest.html")

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
SHARES_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
]
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A")
KST = timezone(timedelta(hours=9))


def get_fine_bin(mcap_b: float) -> int:
    for i in range(len(FINE_EDGES) - 1):
        if FINE_EDGES[i] <= mcap_b < FINE_EDGES[i + 1]:
            return i
    return len(FINE_EDGES) - 2


def get_bucket_label(fine_bin: int) -> str:
    for label, bins in MCAP_BUCKETS:
        if fine_bin in bins:
            return label
    return ">=$100B"


def get_roundtrip_cost(mcap_b: float) -> float:
    if mcap_b < 1.0:
        return 0.0060
    if mcap_b < 5.0:
        return 0.0040
    if mcap_b < 20.0:
        return 0.0030
    return 0.0020


def fmt_pct(v) -> str:
    return f"{v:+.2f}%" if pd.notna(v) else "-"


def fmt_t(v) -> str:
    return f"{v:+.2f}" if pd.notna(v) else "-"


def fetch_stratified_universe() -> dict[str, dict]:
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
    df = pd.DataFrame(records).sort_values("filed").drop_duplicates(subset=["filed"], keep="last")
    return df.to_dict(orient="records")


def collect_all_shares(universe: dict[str, dict]) -> dict[str, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = {}
    if SHARES_CACHE_FILE.exists():
        try:
            cache = json.loads(SHARES_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    calls = 0
    out = {}
    print(f"[1/4] SEC EDGAR 발행주식수 로드 중 ({len(universe)}종목)...")
    for sym, meta in universe.items():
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
        if recs:
            df = pd.DataFrame(recs)
            df["filed"] = pd.to_datetime(df["filed"]).astype("datetime64[ns]")
            out[sym] = df.sort_values("filed").reset_index(drop=True)

    if calls > 0:
        SHARES_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    print(f"    -> SEC 주식수 확보: {len(out)}종목 (신규 SEC 호출 {calls}건)")
    return out


def load_price_df(sym: str) -> pd.DataFrame | None:
    try:
        hist = yf.Ticker(sym).history(start=START_DATE, auto_adjust=False, actions=True)
    except Exception:
        return None
    if hist is None or hist.empty or len(hist) < 260:
        return None
    if not {"Open", "Close", "Adj Close", "Volume"}.issubset(hist.columns):
        return None

    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    hist.index = idx

    splits_col = hist["Stock Splits"] if "Stock Splits" in hist.columns else pd.Series(0.0, index=hist.index)
    hist = pd.DataFrame(
        {
            "Open": hist["Open"],
            "Close": hist["Close"],
            "Adj Close": hist["Adj Close"],
            "Volume": hist["Volume"],
            "Stock Splits": splits_col,
        }
    ).dropna(subset=["Open", "Close", "Adj Close"])
    hist = hist[(hist["Close"] > 0) & (hist["Open"] > 0)]
    if len(hist) < 260:
        return None

    adj_ratio = hist["Adj Close"] / hist["Close"]
    adj_open = hist["Open"] * adj_ratio

    splits = hist["Stock Splits"].replace(0.0, 1.0).fillna(1.0)
    future_split_mult = splits.shift(-1).fillna(1.0).iloc[::-1].cumprod().iloc[::-1]
    unadj_close = hist["Close"] * future_split_mult

    df = pd.DataFrame(
        {
            "date": hist.index.astype("datetime64[ns]"),
            "adj_open": adj_open.values,
            "adj_close": hist["Adj Close"].values,
            "unadj_close": unadj_close.values,
            "volume": hist["Volume"].values,
        }
    ).sort_values("date").reset_index(drop=True)

    df["ret1"] = df["adj_close"].pct_change()
    df["clean_tick"] = (
        (df["ret1"].abs() <= OUTLIER_RET_LIMIT)
        & (df["ret1"].shift(1).abs() <= OUTLIER_RET_LIMIT)
    )
    df["adv20"] = (df["adj_close"] * df["volume"]).rolling(20).mean()

    for w in (5, 20, 200):
        df[f"sma{w}"] = df["adj_close"].rolling(w).mean()

    df["trend_up"] = (df["adj_close"] > df["sma200"]) & (df["sma200"] > df["sma200"].shift(20))

    # Wilder RSI(2)
    delta = df["adj_close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    avg_loss = loss.ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    rs = np.where(avg_loss > 0, avg_gain / avg_loss, np.inf)
    df["rsi2"] = 100.0 - (100.0 / (1.0 + rs))

    # 체결 시점 2종: (1) 익일 시가 진입 -> h일 종가 청산 / (2) 익일 종가 진입 -> h+1일 종가 청산
    entry_open = df["adj_open"].shift(-1)
    entry_close = df["adj_close"].shift(-1)
    for h in HORIZONS:
        r_open = (df["adj_close"].shift(-h) / entry_open) - 1.0
        r_close = (df["adj_close"].shift(-(1 + h)) / entry_close) - 1.0
        # 데이터 오류 극단치 절단
        df[f"fwd_o_{h}d"] = r_open.where((r_open > -0.8) & (r_open < 1.5))
        df[f"fwd_c_{h}d"] = r_close.where((r_close > -0.8) & (r_close < 1.5))

    return df


def compute_dynamic_exit(panel: pd.DataFrame, i: int, spy_open_map: dict) -> tuple[float, float, int]:
    """t일 신호 확정 -> t+1 시가 진입 -> (종가 > SMA5 확인 다음 날 시가 청산, 최대 20거래일)."""
    n = len(panel)
    if i + 21 >= n:
        return np.nan, np.nan, 0

    entry_idx = i + 1
    entry_px = float(panel["adj_open"].iloc[entry_idx])
    entry_dt = panel["date"].iloc[entry_idx]
    if entry_px <= 0 or pd.isna(entry_px):
        return np.nan, np.nan, 0

    exit_idx = i + 21
    for k in range(1, 21):
        chk = i + k
        c_px = panel["adj_close"].iloc[chk]
        s5 = panel["sma5"].iloc[chk]
        if pd.notna(c_px) and pd.notna(s5) and c_px > s5:
            exit_idx = chk + 1
            break

    exit_px = float(panel["adj_open"].iloc[exit_idx])
    exit_dt = panel["date"].iloc[exit_idx]
    if exit_px <= 0 or pd.isna(exit_px):
        return np.nan, np.nan, 0

    ret = (exit_px / entry_px) - 1.0
    if ret <= -0.8 or ret >= 1.5:
        return np.nan, np.nan, 0

    spy_in = spy_open_map.get(entry_dt)
    spy_out = spy_open_map.get(exit_dt)
    spy_ret = ((spy_out / spy_in) - 1.0) if (spy_in and spy_out and spy_in > 0) else np.nan
    hold_days = exit_idx - entry_idx
    return ret, spy_ret, hold_days


def extract_signal_masks(panel: pd.DataFrame, base_mask: pd.Series) -> dict[str, pd.Series]:
    dead_5_20 = (panel["sma5"].shift(1) >= panel["sma20"].shift(1)) & (panel["sma5"] < panel["sma20"])
    dist_sma20 = (panel["adj_close"] / panel["sma20"]) - 1.0
    return {
        "MR1": dead_5_20 & base_mask,
        "MR2": dead_5_20 & panel["trend_up"] & base_mask,
        "MR3": (dist_sma20 <= -0.05) & panel["trend_up"] & base_mask,
        "MR4": (panel["rsi2"] < 10.0) & panel["trend_up"] & base_mask,
    }


def run_etf_benchmark(spy_open_map: dict) -> pd.DataFrame:
    print(f"[2/4] 생존자 편향 0% 미국 대표·섹터 ETF {len(LIQUID_ETFS)}종 대조군 검증 중...")
    eval_start_dt = pd.Timestamp(EVAL_START)
    rows = []
    spy_df = load_price_df("SPY")
    if spy_df is None:
        raise RuntimeError("SPY 가격 데이터를 불러오지 못했습니다.")

    spy_fwd_o = {h: dict(zip(spy_df["date"].values, spy_df[f"fwd_o_{h}d"].values)) for h in HORIZONS}
    spy_fwd_c = {h: dict(zip(spy_df["date"].values, spy_df[f"fwd_c_{h}d"].values)) for h in HORIZONS}

    for sym in LIQUID_ETFS:
        panel = load_price_df(sym)
        if panel is None:
            continue
        base_mask = (panel["date"] >= eval_start_dt) & panel["clean_tick"]
        masks = extract_signal_masks(panel, base_mask)
        cost = 0.0020  # 왕복 20bps (초고유동성 ETF)

        for sig_id, mask in masks.items():
            hit_idxs = np.flatnonzero(mask.values)
            last_hit = -999
            for i in hit_idxs:
                if i - last_hit < COOLDOWN_DAYS:
                    continue
                last_hit = i
                row = panel.iloc[i]
                dt = row["date"]
                dyn_ret, dyn_spy, hold_d = compute_dynamic_exit(panel, i, spy_open_map)
                rec = {
                    "date": dt,
                    "ticker": sym,
                    "sig": sig_id,
                    "cost": cost,
                    "dyn_net": dyn_ret - cost if pd.notna(dyn_ret) else np.nan,
                    "dyn_alpha": (dyn_ret - cost) - dyn_spy if (pd.notna(dyn_ret) and pd.notna(dyn_spy)) else np.nan,
                    "dyn_hold": hold_d,
                }
                for h in HORIZONS:
                    ro = float(row[f"fwd_o_{h}d"]) if pd.notna(row[f"fwd_o_{h}d"]) else np.nan
                    rc = float(row[f"fwd_c_{h}d"]) if pd.notna(row[f"fwd_c_{h}d"]) else np.nan
                    so = spy_fwd_o[h].get(dt, np.nan)
                    sc = spy_fwd_c[h].get(dt, np.nan)
                    rec[f"net_o_{h}d"] = ro - cost
                    rec[f"alpha_o_{h}d"] = (ro - so) - cost
                    rec[f"alpha_o2x_{h}d"] = (ro - so) - (2.0 * cost)
                    rec[f"alpha_c_{h}d"] = (rc - sc) - cost
                rows.append(rec)

    etf_df = pd.DataFrame(rows)
    if not etf_df.empty:
        etf_df["ym"] = etf_df["date"].dt.to_period("M").astype(str)
        etf_df["is_oos"] = etf_df["date"] >= pd.Timestamp(SPLIT_DATE)
    print(f"    -> ETF 대조군 이벤트 {len(etf_df):,}건 추출 완료")
    return etf_df


def process_single_stock(sym: str, shares_df: pd.DataFrame, spy_open_map: dict):
    panel = load_price_df(sym)
    if panel is None:
        return None

    s_df = shares_df.rename(columns={"filed": "date"}).copy()
    s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[ns]")
    merged = pd.merge_asof(panel, s_df, on="date", direction="backward")
    merged["mcap_b"] = (merged["unadj_close"] * merged["shares"]) / 1e9

    eval_start_dt = pd.Timestamp(EVAL_START)
    valid_mask = (
        (merged["date"] >= eval_start_dt)
        & merged["clean_tick"]
        & (merged["unadj_close"] >= MIN_PRICE_USD)
        & (merged["adv20"] >= MIN_ADV20_USD)
        & (merged["mcap_b"] > 0.1)
        & (merged["mcap_b"] < 5000.0)
    )
    valid_base = merged.loc[valid_mask]
    if valid_base.empty:
        return None

    fine_bins = np.searchsorted(FINE_EDGES[1:-1], valid_base["mcap_b"].values, side="right")
    peer_payload = {
        "dates": valid_base["date"].values,
        "bins": fine_bins,
        "fwd_o": {h: valid_base[f"fwd_o_{h}d"].values for h in HORIZONS},
        "fwd_c": {h: valid_base[f"fwd_c_{h}d"].values for h in HORIZONS},
    }

    events = []
    masks = extract_signal_masks(merged, valid_mask)
    for sig_id, mask in masks.items():
        hit_idxs = np.flatnonzero(mask.values)
        last_hit = -999
        for i in hit_idxs:
            if i - last_hit < COOLDOWN_DAYS:
                continue
            last_hit = i
            row = merged.iloc[i]
            mcap_b = float(row["mcap_b"])
            fb = get_fine_bin(mcap_b)
            cost = get_roundtrip_cost(mcap_b)
            dyn_ret, dyn_spy, hold_d = compute_dynamic_exit(merged, i, spy_open_map)
            rec = {
                "date": row["date"],
                "ticker": sym,
                "sig": sig_id,
                "mcap_b": mcap_b,
                "bucket": get_bucket_label(fb),
                "cost": cost,
                "dyn_net": dyn_ret - cost if pd.notna(dyn_ret) else np.nan,
                "dyn_alpha": (dyn_ret - cost) - dyn_spy if (pd.notna(dyn_ret) and pd.notna(dyn_spy)) else np.nan,
                "dyn_hold": hold_d,
            }
            for h in HORIZONS:
                rec[f"fwd_o_{h}d"] = float(row[f"fwd_o_{h}d"]) if pd.notna(row[f"fwd_o_{h}d"]) else np.nan
                rec[f"fwd_c_{h}d"] = float(row[f"fwd_c_{h}d"]) if pd.notna(row[f"fwd_c_{h}d"]) else np.nan
            events.append(rec)

    return peer_payload, events


def run_stock_study(shares_map: dict[str, pd.DataFrame], spy_open_map: dict) -> tuple[pd.DataFrame, int]:
    print(f"[3/4] 개별주 {len(shares_map)}종목 평균회귀 시그널 및 동일체급 Peer Alpha 집계 중...")
    all_events = []
    bin_sums_o = {h: {} for h in HORIZONS}
    bin_cnts_o = {h: {} for h in HORIZONS}
    bin_sums_c = {h: {} for h in HORIZONS}
    bin_cnts_c = {h: {} for h in HORIZONS}

    processed = 0
    done = 0
    total = len(shares_map)

    with ThreadPoolExecutor(max_workers=YF_MAX_WORKERS) as ex:
        futs = {ex.submit(process_single_stock, sym, s_df, spy_open_map): sym for sym, s_df in shares_map.items()}
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception:
                res = None

            if res is not None:
                processed += 1
                payload, evs = res
                all_events.extend(evs)
                d_arr = payload["dates"]
                b_arr = payload["bins"]
                for h in HORIZONS:
                    for d, b, ro, rc in zip(d_arr, b_arr, payload["fwd_o"][h], payload["fwd_c"][h]):
                        k = (d, int(b))
                        if not np.isnan(ro):
                            bin_sums_o[h][k] = bin_sums_o[h].get(k, 0.0) + float(ro)
                            bin_cnts_o[h][k] = bin_cnts_o[h].get(k, 0) + 1
                        if not np.isnan(rc):
                            bin_sums_c[h][k] = bin_sums_c[h].get(k, 0.0) + float(rc)
                            bin_cnts_c[h][k] = bin_cnts_c[h].get(k, 0) + 1

            if done % 150 == 0 or done == total:
                print(f"    ... 주가 처리 {done}/{total} (유효 {processed}종목, 누적 이벤트 {len(all_events):,}건)")

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise RuntimeError("개별주 평균회귀 이벤트가 없습니다.")

    bucket_bins_map = {label: bins for label, bins in MCAP_BUCKETS}
    for h in HORIZONS:
        for mode, s_dict, c_dict in [("o", bin_sums_o[h], bin_cnts_o[h]), ("c", bin_sums_c[h], bin_cnts_c[h])]:
            peer_alphas = []
            for d, b_lbl, r in zip(ev_df["date"].values, ev_df["bucket"].values, ev_df[f"fwd_{mode}_{h}d"].values):
                if np.isnan(r):
                    peer_alphas.append(np.nan)
                    continue
                bins = bucket_bins_map[b_lbl]
                tot_s = sum(s_dict.get((d, b), 0.0) for b in bins)
                tot_c = sum(c_dict.get((d, b), 0) for b in bins)
                if tot_c >= MIN_PEER_CNT:
                    peer_mean = (tot_s - r) / (tot_c - 1)
                    peer_alphas.append(r - peer_mean)
                else:
                    peer_alphas.append(np.nan)
            ev_df[f"net_{mode}_{h}d"] = ev_df[f"fwd_{mode}_{h}d"] - ev_df["cost"]
            ev_df[f"alpha_{mode}_{h}d"] = np.array(peer_alphas) - ev_df["cost"].values
            if mode == "o":
                ev_df[f"alpha_o2x_{h}d"] = np.array(peer_alphas) - (2.0 * ev_df["cost"].values)

    ev_df["ym"] = ev_df["date"].dt.to_period("M").astype(str)
    ev_df["is_oos"] = ev_df["date"] >= pd.Timestamp(SPLIT_DATE)
    print(f"    -> 개별주 유효 {processed}종목 · 총 {len(ev_df):,}건 이벤트 추출 완료")
    return ev_df, processed


def summarize_block(sub: pd.DataFrame, net_col: str, alpha_col: str, alpha2x_col: str | None = None, close_col: str | None = None) -> dict:
    cols = [net_col, alpha_col, "ym", "is_oos"]
    if alpha2x_col:
        cols.append(alpha2x_col)
    if close_col:
        cols.append(close_col)
    tmp = sub[cols].dropna(subset=[net_col, alpha_col])
    n = len(tmp)
    if n < 20:
        return {
            "n": n, "win": np.nan, "net": np.nan, "alpha": np.nan, "alpha2x": np.nan,
            "alpha_c": np.nan, "t_stat": np.nan, "is_a": np.nan, "oos_a": np.nan, "passed": False,
        }

    m_alp = tmp.groupby("ym")[alpha_col].mean()
    t_stat = (
        m_alp.mean() / (m_alp.std(ddof=1) / np.sqrt(len(m_alp)))
        if len(m_alp) >= 6 and m_alp.std(ddof=1) > 0
        else np.nan
    )
    is_s = tmp.loc[~tmp["is_oos"], alpha_col]
    oos_s = tmp.loc[tmp["is_oos"], alpha_col]
    is_a = is_s.mean() * 100.0 if len(is_s) >= 5 else np.nan
    oos_a = oos_s.mean() * 100.0 if len(oos_s) >= 5 else np.nan
    alp = float(tmp[alpha_col].mean() * 100.0)
    alp2x = float(tmp[alpha2x_col].mean() * 100.0) if (alpha2x_col and tmp[alpha2x_col].notna().any()) else np.nan
    alp_c = float(tmp[close_col].mean() * 100.0) if (close_col and tmp[close_col].notna().any()) else np.nan

    passed = bool(
        alp > 0
        and pd.notna(t_stat) and t_stat >= 1.8
        and pd.notna(is_a) and is_a > 0
        and pd.notna(oos_a) and oos_a > 0
    )
    return {
        "n": n,
        "win": round(float((tmp[net_col] > 0).mean() * 100.0), 1),
        "net": round(float(tmp[net_col].mean() * 100.0), 2),
        "alpha": round(alp, 2),
        "alpha2x": round(alp2x, 2) if pd.notna(alp2x) else np.nan,
        "alpha_c": round(alp_c, 2) if pd.notna(alp_c) else np.nan,
        "t_stat": round(float(t_stat), 2) if pd.notna(t_stat) else np.nan,
        "is_a": round(float(is_a), 2) if pd.notna(is_a) else np.nan,
        "oos_a": round(float(oos_a), 2) if pd.notna(oos_a) else np.nan,
        "passed": passed,
    }


def render_rows(records: list[dict], show_extra: bool = True) -> str:
    trs = []
    for r in records:
        badge = "<span class='pass'>PASS</span>" if r["passed"] else "-"
        if pd.isna(r["net"]):
            span = 8 if show_extra else 6
            trs.append(
                f"<tr><td><b>{r['sig']}</b></td><td>{r['scope']}</td><td>{r['hold']}</td>"
                f"<td>{r['n']}</td><td colspan='{span}' class='sub'>표본 부족 (&lt;20)</td></tr>"
            )
            continue
        alp_cls = "pos" if r["alpha"] > 0 else "neg"
        t_cls = (
            "pos"
            if (pd.notna(r["t_stat"]) and r["t_stat"] >= 1.8)
            else ("neg" if (pd.notna(r["t_stat"]) and r["t_stat"] <= -1.8) else "")
        )
        if show_extra:
            trs.append(
                f"<tr><td><b>{r['sig']}</b></td><td>{r['scope']}</td><td>{r['hold']}</td>"
                f"<td>{r['n']:,}</td><td>{r['win']:.1f}%</td><td>{fmt_pct(r['net'])}</td>"
                f"<td class='{alp_cls}'>{fmt_pct(r['alpha'])}</td>"
                f"<td>{fmt_pct(r['alpha2x'])}</td><td>{fmt_pct(r['alpha_c'])}</td>"
                f"<td class='{t_cls}'>{fmt_t(r['t_stat'])}</td>"
                f"<td>{fmt_pct(r['is_a'])} / {fmt_pct(r['oos_a'])}</td><td>{badge}</td></tr>"
            )
        else:
            trs.append(
                f"<tr><td><b>{r['sig']}</b></td><td>{r['scope']}</td><td>{r['hold']}</td>"
                f"<td>{r['n']:,}</td><td>{r['win']:.1f}%</td><td>{fmt_pct(r['net'])}</td>"
                f"<td class='{alp_cls}'>{fmt_pct(r['alpha'])}</td>"
                f"<td class='{t_cls}'>{fmt_t(r['t_stat'])}</td>"
                f"<td>{fmt_pct(r['is_a'])} / {fmt_pct(r['oos_a'])}</td><td>{badge}</td></tr>"
            )
    return "".join(trs)


def build_report(etf_df: pd.DataFrame, st_df: pd.DataFrame, valid_stocks: int) -> None:
    print("[4/4] 역발상 평균회귀 통합 리포트 생성 중...")
    all_rows = []

    # 표 1: 생존자 편향 0% 미국 대표·섹터 ETF 13종 (5D / 10D / 20D)
    t1_rows = []
    for sig_id, sig_lbl, _ in SIGNALS:
        sub = etf_df[etf_df["sig"] == sig_id]
        for h in HORIZONS:
            st = summarize_block(sub, f"net_o_{h}d", f"alpha_o_{h}d", f"alpha_o2x_{h}d", f"alpha_c_{h}d")
            rec = {"section": "etf", "sig": f"{sig_id}: {sig_lbl}", "scope": "미국 ETF 13종 (편향0%)", "hold": f"{h}D", **st}
            t1_rows.append(rec)
            all_rows.append(rec)

    # 표 2: 개별주 우량 대형주 컷오프 (>= $10B, >= $50B) × 보유기간(5D·10D·20D)
    t2_rows = []
    for sig_id, sig_lbl, _ in SIGNALS:
        for sc_lbl, min_cap in [("시총 ≥ $10B (대형)", 10.0), ("시총 ≥ $50B (초대형)", 50.0)]:
            sub = st_df[(st_df["sig"] == sig_id) & (st_df["mcap_b"] >= min_cap)]
            for h in HORIZONS:
                st = summarize_block(sub, f"net_o_{h}d", f"alpha_o_{h}d", f"alpha_o2x_{h}d", f"alpha_c_{h}d")
                rec = {"section": "largecap", "sig": f"{sig_id}: {sig_lbl}", "scope": sc_lbl, "hold": f"{h}D", **st}
                t2_rows.append(rec)
                all_rows.append(rec)

    # 표 3: 개별주 시총 구간별(Bucket) — 대표 보유기간 기준 (동일체급 Peer Alpha)
    t3_rows = []
    for sig_id, sig_lbl, prim_h in SIGNALS:
        s_sub = st_df[st_df["sig"] == sig_id]
        for b_lbl, _ in MCAP_BUCKETS:
            sub = s_sub[s_sub["bucket"] == b_lbl]
            st = summarize_block(sub, f"net_o_{prim_h}d", f"alpha_o_{prim_h}d", f"alpha_o2x_{prim_h}d", f"alpha_c_{prim_h}d")
            rec = {"section": "bucket", "sig": f"{sig_id}: {sig_lbl}", "scope": b_lbl, "hold": f"{prim_h}D", **st}
            t3_rows.append(rec)
            all_rows.append(rec)

    # 표 4: 평균 복귀 동적 청산 (종가 > SMA5 확인 후 익일 시가 청산 · 최대 20D · SPY 초과수익)
    t4_rows = []
    for src_lbl, df_src in [
        ("미국 ETF 13종 (편향0%)", etf_df),
        ("개별주 시총 ≥ $10B", st_df[st_df["mcap_b"] >= 10.0]),
        ("개별주 시총 ≥ $50B", st_df[st_df["mcap_b"] >= 50.0]),
    ]:
        for sig_id, sig_lbl, _ in SIGNALS:
            sub = df_src[df_src["sig"] == sig_id]
            avg_h = sub["dyn_hold"].mean() if len(sub) > 0 else np.nan
            h_str = f"평균 {avg_h:.1f}D" if pd.notna(avg_h) else "-"
            st = summarize_block(sub, "dyn_net", "dyn_alpha")
            rec = {"section": "dynamic", "sig": f"{sig_id}: {sig_lbl}", "scope": src_lbl, "hold": h_str, **st}
            t4_rows.append(rec)
            all_rows.append(rec)

    pd.DataFrame(all_rows).to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    etf_pass = sum(1 for r in t1_rows if r["passed"])
    lc_pass = sum(1 for r in t2_rows if r["passed"])
    dyn_pass = sum(1 for r in t4_rows if r["passed"])
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    html_str = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>미국주식 역발상 단기 평균회귀 정밀 백테스트 (2016~2026)</title>
<style>
body{{background:#191919;color:#e6e6e6;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:14px;font-size:12px}}
h2{{font-size:15px;margin:0 0 6px}}
.badges{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.pill{{background:#202020;border:1px solid #30363d;padding:3px 9px;border-radius:5px;font-size:11px;color:#c9d1d9}}
.pill.warn{{background:#2b2314;border-color:#9e6a03;color:#f2cc60}}
.meta{{color:#8b949e;margin-bottom:12px;font-size:11px;line-height:1.55}}
h3{{font-size:13px;color:#ffa657;margin:18px 0 6px}}
table{{width:100%;border-collapse:collapse;background:#202020;border:1px solid #2e2e2e}}
th,td{{padding:5.5px 7px;border-bottom:1px solid #2b2b2b;text-align:right;font-variant-numeric:tabular-nums}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}}
th{{background:#1a1a1a;color:#8b949e}}
tr:hover{{background:#262626}}
.pos{{color:#3fb950;font-weight:700}} .neg{{color:#f85149}} .sub{{color:#8b949e;text-align:center}}
.pass{{background:#16261d;color:#3fb950;border:1px solid #2ea043;padding:1px 6px;border-radius:4px;font-weight:700;font-size:10.5px}}
</style></head><body>
<h2>미국주식 역발상 단기 평균회귀 정밀 백테스트 (2016~2026)</h2>
<div class="badges">
  <span class="pill">ETF 대조군(편향0%) PASS: <b>{etf_pass}건</b></span>
  <span class="pill">우량 대형주(≥$10B/$50B) PASS: <b>{lc_pass}건</b></span>
  <span class="pill">동적 복귀청산(SMA5↑) PASS: <b>{dyn_pass}건</b></span>
  <span class="pill warn">주의: 개별주 무료 yfinance는 상폐주 누락 → ETF 대조군 &amp; ≥$10B 우선 판독</span>
</div>
<div class="meta">
  Updated: {now_str} | 개별주 유효: {valid_stocks}종목 ({len(st_df):,}건) · ETF 13종 ({len(etf_df):,}건) | ±35% 이상치 틱 정제 적용<br>
  * <b>기본 체결</b>: t일 종가 확정 → <b>t+1일 시가 진입</b> (비용 20~60bps 차감) | <b>비용2x Alpha</b>: 슬리피지 2배 스트레스 | <b>익일종가 Alpha</b>: t+1 종가 지연 진입 비교<br>
  * <b>PASS 기준</b>: 비용후 Alpha &gt; 0 · 월별 t-값 ≥ 1.8 · 전반기(2016~2020) &amp; 후반기(2021~2026) 모두 플러스
</div>

<h3>1. 생존자 편향 0% 대조군 — 미국 대표·섹터 ETF 13종 (SPY 대비 비용후 Alpha)</h3>
<table><thead><tr><th>신호</th><th>대상</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t1_rows, show_extra=True)}</tbody></table>

<h3>2. 개별주 우량 대형주 (≥ $10B · ≥ $50B) — 동일체급 Peer 대비 비용후 Alpha</h3>
<table><thead><tr><th>신호</th><th>시총 기준</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t2_rows, show_extra=True)}</tbody></table>

<h3>3. 개별주 시총 구간별(Bucket) 비교 — 대표 보유기간 기준 (체급별 반등력 확인)</h3>
<table><thead><tr><th>신호</th><th>시총 구간</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t3_rows, show_extra=True)}</tbody></table>

<h3>4. 평균 복귀 동적 청산 (종가 &gt; SMA5 확인 → 익일 시가 청산 · 최대 20D · SPY 대비 비용후 Alpha)</h3>
<table><thead><tr><th>신호</th><th>대상</th><th>평균보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동적청산 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t4_rows, show_extra=False)}</tbody></table>

</body></html>"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    print(f"    -> 완료! ETF PASS {etf_pass} | 대형주 PASS {lc_pass} | 동적청산 PASS {dyn_pass} | {OUT_HTML.resolve()}")


if __name__ == "__main__":
    spy_df = load_price_df("SPY")
    if spy_df is None:
        raise RuntimeError("SPY 데이터를 불러오지 못했습니다.")
    spy_open_map = dict(zip(spy_df["date"].values, spy_df["adj_open"].values))

    univ = fetch_stratified_universe()
    s_map = collect_all_shares(univ)
    etf_events = run_etf_benchmark(spy_open_map)
    stock_events, valid_n = run_stock_study(s_map, spy_open_map)
    build_report(etf_events, stock_events, valid_n)
