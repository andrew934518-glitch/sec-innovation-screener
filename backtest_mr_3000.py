import json
import logging
import os
import time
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

MAX_UNIVERSE = 3000                # SEC 상위 3,000종목 전수 테스트
START_DATE = "2015-01-01"          # 200일선 워밍업 포함
EVAL_START = "2016-01-01"
SPLIT_DATE = "2021-01-01"

# 기존 In-Sample(600종목) 정의 — 순수 미개봉(Hold-Out ~2,400종목) 분리 마킹용
OLD_TOP_N = 300
OLD_MID_START = 300
OLD_MID_END = 1800
OLD_MID_STEP = 5

HORIZONS = [5, 10, 20]
COOLDOWN_DAYS = 5
MIN_PRICE_USD = 5.0
MIN_ADV20_USD = 5_000_000
OUTLIER_RET_LIMIT = 0.35
MIN_PEER_CNT = 4
YF_CHUNK_SIZE = 100                # 배치 다운로드 단위 (속도·메모리 최적화)

FINE_EDGES = [0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e9]
MCAP_BUCKETS = [
    ("<$1B", (0,)),
    ("$1B-$5B", (1,)),
    ("$5B-$20B", (2, 3)),
    ("$20B-$100B", (4, 5)),
    (">=$100B", (6,)),
]

SIGNALS = [
    ("MR3_5", "SMA20 -5% 이탈 + 200일선↑ (핵심)"),
    ("MR3_7", "SMA20 -7% 이탈 + 200일선↑"),
    ("MR3_10", "SMA20 -10% 이탈 + 200일선↑"),
    ("MR2", "5x20 데드 + 200일선↑ (대조)"),
    ("MR4", "RSI(2)<10 + 200일선↑ (대조)"),
]

# 기존 캐시 2종 + 신규 3,000종목 통합 캐시 경로
LEGACY_CACHE_FILES = [
    Path("cache_mcap_bt/sec_shares_cache.json"),
    Path("cache_mcap_holdout/sec_shares_holdout.json"),
]
CACHE_DIR = Path("cache_mcap_3000")
SHARES_CACHE_FILE = CACHE_DIR / "sec_shares_3000.json"
OUT_SUMMARY_CSV = Path("ma_mr_3000_summary.csv")
OUT_HTML = Path("docs/ma_mr_3000_backtest.html")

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


def fetch_large_universe() -> tuple[dict[str, dict], set[str]]:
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

    old_in_sample = clean_list[:OLD_TOP_N] + clean_list[OLD_MID_START:OLD_MID_END:OLD_MID_STEP]
    old_set = {t for t, _, _ in old_in_sample}

    selected = clean_list[:MAX_UNIVERSE]
    univ = {t: {"cik": cik, "title": title} for t, cik, title in selected}
    holdout_cnt = sum(1 for t in univ if t not in old_set)
    print(f"[UNIVERSE] 총 {len(univ):,}종목 로드 (기존 In-Sample {len(univ) - holdout_cnt} + 순수 미개봉 Hold-Out {holdout_cnt:,})", flush=True)
    return univ, old_set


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

    # 기존 600 + 1,200 캐시와 신규 3,000 캐시 통합 병합
    for path in [*LEGACY_CACHE_FILES, SHARES_CACHE_FILE]:
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                cache.update(loaded)
            except Exception:
                pass

    already_cached = sum(1 for sym in universe if sym in cache)
    print(f"[1/4] SEC 발행주식수 수집 중 (대상 {len(universe):,}종목 | 기존 캐시 재사용 {already_cached:,}종목)...", flush=True)

    calls = 0
    out = {}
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
            if calls % 200 == 0:
                SHARES_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
                print(f"    ... SEC 진행 {idx:,}/{len(universe):,} (신규 SEC 호출 {calls:,}건)", flush=True)

        if recs:
            df = pd.DataFrame(recs)
            df["filed"] = pd.to_datetime(df["filed"]).astype("datetime64[ns]")
            out[sym] = df.sort_values("filed").reset_index(drop=True)

    SHARES_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    print(f"    -> SEC 주식수 확보 완료: {len(out):,}종목 (신규 SEC 호출 {calls:,}건)", flush=True)
    return out


def extract_ticker_df(raw: pd.DataFrame, sym: str) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        if sym not in lvl0:
            return None
        return raw[sym].copy()
    return raw.copy()


def prepare_panel_from_hist(hist: pd.DataFrame) -> pd.DataFrame | None:
    if hist is None or hist.empty or len(hist) < 260:
        return None
    if not {"Open", "Close", "Adj Close", "Volume"}.issubset(hist.columns):
        return None

    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    hist = hist.copy()
    hist.index = idx

    splits_col = hist["Stock Splits"] if "Stock Splits" in hist.columns else pd.Series(0.0, index=hist.index)
    sub = pd.DataFrame(
        {
            "Open": hist["Open"],
            "Close": hist["Close"],
            "Adj Close": hist["Adj Close"],
            "Volume": hist["Volume"],
            "Stock Splits": splits_col,
        }
    ).dropna(subset=["Open", "Close", "Adj Close"])
    sub = sub[(sub["Close"] > 0) & (sub["Open"] > 0)]
    if len(sub) < 260:
        return None

    adj_ratio = sub["Adj Close"] / sub["Close"]
    adj_open = sub["Open"] * adj_ratio

    splits = sub["Stock Splits"].replace(0.0, 1.0).fillna(1.0)
    future_split_mult = splits.shift(-1).fillna(1.0).iloc[::-1].cumprod().iloc[::-1]
    unadj_close = sub["Close"] * future_split_mult

    df = pd.DataFrame(
        {
            "date": sub.index.astype("datetime64[ns]"),
            "adj_open": adj_open.values,
            "adj_close": sub["Adj Close"].values,
            "unadj_close": unadj_close.values,
            "volume": sub["Volume"].values,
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

    entry_open = df["adj_open"].shift(-1)
    entry_close = df["adj_close"].shift(-1)
    for h in HORIZONS:
        r_open = (df["adj_close"].shift(-h) / entry_open) - 1.0
        r_close = (df["adj_close"].shift(-(1 + h)) / entry_close) - 1.0
        df[f"fwd_o_{h}d"] = r_open.where((r_open > -0.8) & (r_open < 1.5))
        df[f"fwd_c_{h}d"] = r_close.where((r_close > -0.8) & (r_close < 1.5))

    return df


def compute_dynamic_exit(panel: pd.DataFrame, i: int, spy_open_map: dict) -> tuple[float, float, int]:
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
    return ret, spy_ret, (exit_idx - entry_idx)


def run_large_scale_study(
    shares_map: dict[str, pd.DataFrame],
    old_set: set[str],
    spy_open_map: dict,
) -> tuple[pd.DataFrame, int, int]:
    tickers = list(shares_map.keys())
    print(f"[2/4] yfinance 배치 다운로드(청크 {YF_CHUNK_SIZE}) 및 {len(tickers):,}종목 평균회귀 검증 중...", flush=True)

    all_events = []
    bin_sums_o = {h: {} for h in HORIZONS}
    bin_cnts_o = {h: {} for h in HORIZONS}
    bin_sums_c = {h: {} for h in HORIZONS}
    bin_cnts_c = {h: {} for h in HORIZONS}

    eval_start_dt = pd.Timestamp(EVAL_START)
    valid_total = 0
    valid_holdout = 0

    for start_i in range(0, len(tickers), YF_CHUNK_SIZE):
        chunk = tickers[start_i : start_i + YF_CHUNK_SIZE]
        try:
            raw = yf.download(
                tickers=chunk,
                start=START_DATE,
                auto_adjust=False,
                actions=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception:
            raw = None

        if raw is None or raw.empty:
            continue

        for sym in chunk:
            hist = extract_ticker_df(raw, sym)
            panel = prepare_panel_from_hist(hist)
            if panel is None:
                continue

            s_df = shares_map[sym].rename(columns={"filed": "date"}).copy()
            s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[ns]")
            merged = pd.merge_asof(panel, s_df, on="date", direction="backward")
            merged["mcap_b"] = (merged["unadj_close"] * merged["shares"]) / 1e9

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
                continue

            is_ho = sym not in old_set
            valid_total += 1
            if is_ho:
                valid_holdout += 1

            fine_bins = np.searchsorted(FINE_EDGES[1:-1], valid_base["mcap_b"].values, side="right")
            d_arr = valid_base["date"].values
            for h in HORIZONS:
                ro_arr = valid_base[f"fwd_o_{h}d"].values
                rc_arr = valid_base[f"fwd_c_{h}d"].values
                so_dict, co_dict = bin_sums_o[h], bin_cnts_o[h]
                sc_dict, cc_dict = bin_sums_c[h], bin_cnts_c[h]
                for d, b, ro, rc in zip(d_arr, fine_bins, ro_arr, rc_arr):
                    k = (d, int(b))
                    if not np.isnan(ro):
                        so_dict[k] = so_dict.get(k, 0.0) + float(ro)
                        co_dict[k] = co_dict.get(k, 0) + 1
                    if not np.isnan(rc):
                        sc_dict[k] = sc_dict.get(k, 0.0) + float(rc)
                        cc_dict[k] = cc_dict.get(k, 0) + 1

            dead_5_20 = (merged["sma5"].shift(1) >= merged["sma20"].shift(1)) & (merged["sma5"] < merged["sma20"])
            dist20 = (merged["adj_close"] / merged["sma20"]) - 1.0
            masks = {
                "MR3_5": (dist20 <= -0.05) & merged["trend_up"] & valid_mask,
                "MR3_7": (dist20 <= -0.07) & merged["trend_up"] & valid_mask,
                "MR3_10": (dist20 <= -0.10) & merged["trend_up"] & valid_mask,
                "MR2": dead_5_20 & merged["trend_up"] & valid_mask,
                "MR4": (merged["rsi2"] < 10.0) & merged["trend_up"] & valid_mask,
            }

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

                    # 동적 청산은 핵심 MR3 계열에만 계산해 속도 최적화
                    if sig_id.startswith("MR3"):
                        dyn_ret, dyn_spy, hold_d = compute_dynamic_exit(merged, i, spy_open_map)
                        dyn_net = dyn_ret - cost if pd.notna(dyn_ret) else np.nan
                        dyn_alpha = (dyn_ret - cost) - dyn_spy if (pd.notna(dyn_ret) and pd.notna(dyn_spy)) else np.nan
                    else:
                        dyn_net, dyn_alpha, hold_d = np.nan, np.nan, 0

                    rec = {
                        "date": row["date"],
                        "ticker": sym,
                        "is_holdout": is_ho,
                        "sig": sig_id,
                        "mcap_b": mcap_b,
                        "bucket": get_bucket_label(fb),
                        "cost": cost,
                        "dyn_net": dyn_net,
                        "dyn_alpha": dyn_alpha,
                        "dyn_hold": hold_d,
                    }
                    for h in HORIZONS:
                        rec[f"fwd_o_{h}d"] = float(row[f"fwd_o_{h}d"]) if pd.notna(row[f"fwd_o_{h}d"]) else np.nan
                        rec[f"fwd_c_{h}d"] = float(row[f"fwd_c_{h}d"]) if pd.notna(row[f"fwd_c_{h}d"]) else np.nan
                    all_events.append(rec)

        done_n = min(start_i + YF_CHUNK_SIZE, len(tickers))
        if done_n % 300 == 0 or done_n == len(tickers):
            print(
                f"    ... 주가 처리 {done_n:,}/{len(tickers):,} (유효 {valid_total:,}종목 · 미개봉 {valid_holdout:,} · 누적 이벤트 {len(all_events):,}건)",
                flush=True,
            )

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise RuntimeError("포착된 평균회귀 이벤트가 없습니다.")

    print(f"[3/4] 총 {len(ev_df):,}건 이벤트의 동일체급 Peer Alpha 계산 중...", flush=True)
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
    ev_df["year"] = ev_df["date"].dt.year
    ev_df["is_oos"] = ev_df["date"] >= pd.Timestamp(SPLIT_DATE)
    return ev_df, valid_total, valid_holdout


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
        a2_cls = "pos" if (pd.notna(r["alpha2x"]) and r["alpha2x"] > 0) else ("neg" if pd.notna(r["alpha2x"]) else "")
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
                f"<td class='{a2_cls}'>{fmt_pct(r['alpha2x'])}</td>"
                f"<td>{fmt_pct(r['alpha_c'])}</td>"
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


def build_report(ev_df: pd.DataFrame, valid_total: int, valid_holdout: int) -> None:
    print("[4/4] 3,000종목 통합 및 순수 미개봉(Hold-Out) 리포트 생성 중...", flush=True)
    ho_df = ev_df[ev_df["is_holdout"]]
    all_rows = []

    # 표 1: 순수 미개봉(Hold-Out) 심판표 — MR3(-5%, -7%, -10%) 핵심 시총 구간
    t1_rows = []
    ho_scopes = [
        ("미개봉 · $5B~$100B (스위트스팟)", lambda d: (d["mcap_b"] >= 5.0) & (d["mcap_b"] < 100.0)),
        ("미개봉 · 시총 ≥ $10B", lambda d: d["mcap_b"] >= 10.0),
        ("미개봉 · $5B~$20B", lambda d: d["bucket"] == "$5B-$20B"),
        ("미개봉 · $1B~$5B (중형)", lambda d: d["bucket"] == "$1B-$5B"),
    ]
    for sig_id, sig_lbl in SIGNALS[:3]:
        s_ho = ho_df[ho_df["sig"] == sig_id]
        for sc_lbl, sc_fn in ho_scopes:
            sub = s_ho[sc_fn(s_ho)]
            for h in (10, 20):
                st = summarize_block(sub, f"net_o_{h}d", f"alpha_o_{h}d", f"alpha_o2x_{h}d", f"alpha_c_{h}d")
                rec = {"section": "holdout_main", "sig": f"{sig_id}: {sig_lbl}", "scope": sc_lbl, "hold": f"{h}D", **st}
                t1_rows.append(rec)
                all_rows.append(rec)

    # 표 2: 전체 3,000종목 통합 — 5개 신호 × ($5B~$100B, ≥$10B) × 5D·10D·20D
    t2_rows = []
    for sig_id, sig_lbl in SIGNALS:
        for sc_lbl, sc_fn in [
            ("전체 · $5B~$100B", lambda d: (d["mcap_b"] >= 5.0) & (d["mcap_b"] < 100.0)),
            ("전체 · 시총 ≥ $10B", lambda d: d["mcap_b"] >= 10.0),
        ]:
            sub = ev_df[(ev_df["sig"] == sig_id) & sc_fn(ev_df)]
            for h in HORIZONS:
                st = summarize_block(sub, f"net_o_{h}d", f"alpha_o_{h}d", f"alpha_o2x_{h}d", f"alpha_c_{h}d")
                rec = {"section": "all_compare", "sig": f"{sig_id}: {sig_lbl}", "scope": sc_lbl, "hold": f"{h}D", **st}
                t2_rows.append(rec)
                all_rows.append(rec)

    # 표 3: 전체 3,000종목 — MR3(-5%, -7%, -10%) 시총 구간별(Bucket) 20D 성과
    t3_rows = []
    for sig_id, sig_lbl in SIGNALS[:3]:
        s_df = ev_df[ev_df["sig"] == sig_id]
        for b_lbl, _ in MCAP_BUCKETS:
            sub = s_df[s_df["bucket"] == b_lbl]
            st = summarize_block(sub, "net_o_20d", "alpha_o_20d", "alpha_o2x_20d", "alpha_c_20d")
            rec = {"section": "bucket_20d", "sig": f"{sig_id}: {sig_lbl}", "scope": b_lbl, "hold": "20D", **st}
            t3_rows.append(rec)
            all_rows.append(rec)

    # 표 4: 연도별 추이 (2016~2026) — MR3(-5%) & MR3(-7%) · $5B~$100B · 20D
    yr_rows_html = []
    for sig_id, sig_lbl in [("MR3_5", "MR3(-5%)"), ("MR3_7", "MR3(-7%)")]:
        sub_all = ev_df[(ev_df["sig"] == sig_id) & (ev_df["mcap_b"] >= 5.0) & (ev_df["mcap_b"] < 100.0)].dropna(subset=["net_o_20d", "alpha_o_20d"])
        for yr, grp in sub_all.groupby("year"):
            ho_grp = grp[grp["is_holdout"]]
            a_all = grp["alpha_o_20d"].mean() * 100.0
            a2_all = grp["alpha_o2x_20d"].mean() * 100.0
            a_ho = ho_grp["alpha_o_20d"].mean() * 100.0 if len(ho_grp) >= 5 else np.nan
            win_all = (grp["net_o_20d"] > 0).mean() * 100.0
            net_all = grp["net_o_20d"].mean() * 100.0
            c1 = "pos" if a_all > 0 else "neg"
            c2 = "pos" if (pd.notna(a_ho) and a_ho > 0) else ("neg" if pd.notna(a_ho) else "")
            yr_rows_html.append(
                f"<tr><td><b>{sig_lbl}</b></td><td>{yr}</td><td>{len(grp):,} ({len(ho_grp):,})</td>"
                f"<td>{win_all:.1f}%</td><td>{net_all:+.2f}%</td>"
                f"<td class='{c1}'>{a_all:+.2f}%</td><td>{a2_all:+.2f}%</td>"
                f"<td class='{c2}'>{fmt_pct(a_ho)}</td></tr>"
            )

    # 표 5: 동적 복귀 청산 (종가 > SMA5 → 익일 시가 청산 · 최대 20D)
    t5_rows = []
    for sig_id, sig_lbl in SIGNALS[:3]:
        for sc_lbl, df_src in [
            ("전체 · $5B~$100B", ev_df[(ev_df["mcap_b"] >= 5.0) & (ev_df["mcap_b"] < 100.0)]),
            ("순수 미개봉 · $5B~$100B", ho_df[(ho_df["mcap_b"] >= 5.0) & (ho_df["mcap_b"] < 100.0)]),
        ]:
            sub = df_src[df_src["sig"] == sig_id]
            avg_h = sub["dyn_hold"].mean() if len(sub) > 0 else np.nan
            h_str = f"평균 {avg_h:.1f}D" if pd.notna(avg_h) else "-"
            st = summarize_block(sub, "dyn_net", "dyn_alpha")
            rec = {"section": "dynamic", "sig": f"{sig_id}: {sig_lbl}", "scope": sc_lbl, "hold": h_str, **st}
            t5_rows.append(rec)
            all_rows.append(rec)

    pd.DataFrame(all_rows).to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    ho_pass = sum(1 for r in t1_rows if r["passed"])
    all_pass = sum(1 for r in t2_rows if r["passed"])
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    html_str = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>미국주식 3,000종목 대규모 평균회귀 백테스트 (2016~2026)</title>
<style>
body{{background:#191919;color:#e6e6e6;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:14px;font-size:12px}}
h2{{font-size:15px;margin:0 0 6px}}
.badges{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.pill{{background:#202020;border:1px solid #30363d;padding:3px 9px;border-radius:5px;font-size:11px;color:#c9d1d9}}
.pill.ok{{background:#16261d;border-color:#2ea043;color:#3fb950;font-weight:700}}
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
<h2>미국주식 최대 3,000종목 대규모 역발상 평균회귀 백테스트 (2016~2026)</h2>
<div class="badges">
  <span class="pill ok">유효 검증 종목: {valid_total:,}개 (순수 미개봉 {valid_holdout:,}개)</span>
  <span class="pill">총 검증 이벤트: {len(ev_df):,}건 (미개봉 {len(ho_df):,}건)</span>
  <span class="pill">미개봉(Hold-Out) PASS: <b>{ho_pass}건</b></span>
  <span class="pill">전체 통합 PASS: <b>{all_pass}건</b></span>
  <span class="pill warn">무료 yfinance 상폐주 미포함 → $5B+ 우량 구간 &amp; 비용2x 우선 판독</span>
</div>
<div class="meta">
  Updated: {now_str} | t일 종가 확정 → t+1 시가 진입 · 시총별 차등 왕복비용(20~60bps) · ±35% 이상치 정제 · 동일체급(본인 제외) Peer Alpha<br>
  * <b>PASS 기준</b>: 동일체급 비용후 Alpha &gt; 0 · 월별 클러스터링 t-값 ≥ 1.8 · 전반기(2016~2020) &amp; 후반기(2021~2026) 모두 플러스
</div>

<h3>1. [최종 심판] 순수 미개봉(Hold-Out · {valid_holdout:,}종목) — MR3(-5% / -7% / -10%) 재현성 검증</h3>
<table><thead><tr><th>신호</th><th>미개봉 시총 범위</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t1_rows, show_extra=True)}</tbody></table>

<h3>2. [전체 {valid_total:,}종목 통합] 5개 신호 × 중대형·대형주 × 5D·10D·20D 전면 비교</h3>
<table><thead><tr><th>신호</th><th>시총 범위</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t2_rows, show_extra=True)}</tbody></table>

<h3>3. [전체 {valid_total:,}종목] MR3 이탈폭별 시총 구간(Bucket) 20D 성과 — 진짜 시총 스위트 스팟 확인</h3>
<table><thead><tr><th>신호</th><th>시총 구간</th><th>보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>시가진입 Alpha</th><th>비용2x Alpha</th><th>익일종가 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t3_rows, show_extra=True)}</tbody></table>

<h3>4. 연도별 Alpha 추이 (2016~2026) — $5B~$100B · 20D 보유 (후반기 감쇠 여부 확인)</h3>
<table><thead><tr><th>신호</th><th>연도</th><th>표본수 (미개봉)</th><th>승률</th><th>비용후 수익</th><th>전체 Alpha</th><th>비용2x Alpha</th><th>미개봉 Alpha</th></tr></thead>
<tbody>{"".join(yr_rows_html)}</tbody></table>

<h3>5. 평균 복귀 동적 청산 (종가 &gt; SMA5 확인 → 익일 시가 청산 · 최대 20D · SPY 대비)</h3>
<table><thead><tr><th>신호</th><th>대상</th><th>평균보유</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동적청산 Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_rows(t5_rows, show_extra=False)}</tbody></table>

</body></html>"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    print(f"    -> 완료! 미개봉 PASS {ho_pass}건 | 전체 PASS {all_pass}건 | {OUT_HTML.resolve()}", flush=True)


if __name__ == "__main__":
    spy_raw = yf.Ticker("SPY").history(start=START_DATE, auto_adjust=False, actions=True)
    spy_df = prepare_panel_from_hist(spy_raw)
    if spy_df is None:
        raise RuntimeError("SPY 가격 데이터를 불러오지 못했습니다.")
    spy_open_map = dict(zip(spy_df["date"].values, spy_df["adj_open"].values))

    univ, old_in_sample_set = fetch_large_universe()
    s_map = collect_all_shares(univ)
    events, valid_tot, valid_ho = run_large_scale_study(s_map, old_in_sample_set, spy_open_map)
    build_report(events, valid_tot, valid_ho)
