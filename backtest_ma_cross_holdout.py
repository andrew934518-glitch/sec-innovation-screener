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

# ======================== 설정값 (v2와 100% 동일 · 동결) ========================
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    raise RuntimeError("SEC_USER_AGENT 환경변수가 비어 있습니다. .env 또는 GitHub Secrets에 등록해 주세요.")

START_DATE = "2015-01-01"
EVAL_START = "2016-01-01"
SPLIT_DATE = "2021-01-01"

# v2에서 사용한 구간 정의 (중복 0건 분리용)
TOP_LARGE_N = 300
MID_SMALL_START = 300
MID_SMALL_END = 1800
MID_SMALL_STEP = 5

CROSS_PAIRS = [
    (5, 20),
    (5, 120),
    (5, 200),
    (20, 120),
    (20, 200),
]
HORIZONS = [20, 60, 120]

COOLDOWN_DAYS = 20
MIN_PRICE_USD = 2.0
MIN_ADV20_USD = 2_000_000
MIN_PEER_CNT = 4
YF_MAX_WORKERS = 4

FINE_EDGES = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e9]
MCAP_BUCKETS = [
    ("<$1B", (0, 1)),
    ("$1B-$5B", (2, 3)),
    ("$5B-$20B", (4, 5)),
    ("$20B-$100B", (6, 7)),
    (">=$100B", (8,)),
]

CACHE_DIR = Path("cache_mcap_holdout")
SHARES_CACHE_FILE = CACHE_DIR / "sec_shares_holdout.json"
OUT_SUMMARY_CSV = Path("ma_cross_holdout_summary.csv")
OUT_HTML = Path("docs/ma_cross_holdout_report.html")

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
SHARES_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
]
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A")
KST = timezone(timedelta(hours=9))

# 사전 등록(Pre-Registered) 5개 가설 + v2 기준 성과 기록
HYPOTHESES = [
    {
        "id": "H1",
        "v2_tag": "v2 PASS",
        "v2_ref": "+1.89% (t=+1.86)",
        "pair": "20x120",
        "h": 60,
        "scope": "all1b",
        "scope_lbl": "시총 ≥ $1B",
        "need_trend": True,
        "vol_mult": 1.5,
        "cond_lbl": "+ 200일선 추세 + 거래량 1.5x",
    },
    {
        "id": "H2",
        "v2_tag": "v2 PASS",
        "v2_ref": "+6.95% (t=+2.19)",
        "pair": "20x200",
        "h": 120,
        "scope": "1b5b",
        "scope_lbl": "$1B~$5B",
        "need_trend": False,
        "vol_mult": 1.5,
        "cond_lbl": "+ 거래량 1.5x 폭발",
    },
    {
        "id": "H3",
        "v2_tag": "v2 PASS",
        "v2_ref": "+8.37% (t=+1.84)",
        "pair": "20x200",
        "h": 120,
        "scope": "1b5b",
        "scope_lbl": "$1B~$5B",
        "need_trend": True,
        "vol_mult": 1.5,
        "cond_lbl": "+ 200일선 추세 + 거래량 1.5x",
    },
    {
        "id": "H4",
        "v2_tag": "v2 근접",
        "v2_ref": "+3.45% (t=+1.77)",
        "pair": "5x120",
        "h": 60,
        "scope": "1b5b",
        "scope_lbl": "$1B~$5B",
        "need_trend": True,
        "vol_mult": 1.5,
        "cond_lbl": "+ 200일선 추세 + 거래량 1.5x",
    },
    {
        "id": "H5",
        "v2_tag": "v2 근접",
        "v2_ref": "+0.97% (t=+1.71)",
        "pair": "5x200",
        "h": 60,
        "scope": "all1b",
        "scope_lbl": "시총 ≥ $1B",
        "need_trend": True,
        "vol_mult": 1.5,
        "cond_lbl": "+ 200일선 추세 + 거래량 1.5x",
    },
]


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


def fetch_holdout_universe() -> tuple[dict[str, dict], int]:
    """기존 v2 600종목을 완전히 제외한 미개봉(Hold-Out) 1,200종목 추출."""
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

    in_sample = clean_list[:TOP_LARGE_N] + clean_list[MID_SMALL_START:MID_SMALL_END:MID_SMALL_STEP]
    in_sample_set = {t for t, _, _ in in_sample}

    holdout_list = [x for x in clean_list[MID_SMALL_START:MID_SMALL_END] if x[0] not in in_sample_set]
    holdout_dict = {t: {"cik": cik, "title": title} for t, cik, title in holdout_list}

    overlap = len(in_sample_set & set(holdout_dict.keys()))
    assert overlap == 0, f"기존 종목과 {overlap}건 중복이 발생했습니다!"
    print(f"[UNIVERSE] 기존 v2: {len(in_sample_set)}종목 제외 -> 미개봉 Hold-Out: {len(holdout_dict)}종목 (중복 {overlap}건)")
    return holdout_dict, overlap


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

    print(f"[1/4] 미개봉 {len(universe)}종목 SEC EDGAR 발행주식수 수집 중...")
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
            if calls % 150 == 0:
                save_shares_cache(cache)
                print(f"    ... SEC 진행 {idx}/{len(universe)} (신규 호출 {calls}건)")

        if recs:
            df = pd.DataFrame(recs)
            df["filed"] = pd.to_datetime(df["filed"]).astype("datetime64[ns]")
            out[sym] = df.sort_values("filed").reset_index(drop=True)

    if calls > 0:
        save_shares_cache(cache)
    print(f"    -> SEC 주식수 확보 완료: {len(out)}종목 (신규 SEC 호출 {calls}건)")
    return out


def reconstruct_ticker_panel(sym: str, shares_df: pd.DataFrame) -> pd.DataFrame | None:
    try:
        hist = yf.Ticker(sym).history(start=START_DATE, auto_adjust=False, actions=True)
    except Exception:
        return None
    if hist is None or hist.empty or len(hist) < 260:
        return None
    if not {"Close", "Adj Close", "Volume", "Stock Splits"}.issubset(hist.columns):
        return None

    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    hist.index = idx

    hist = hist[["Close", "Adj Close", "Volume", "Stock Splits"]].dropna(subset=["Close", "Adj Close"])
    if len(hist) < 260:
        return None

    splits = hist["Stock Splits"].replace(0.0, 1.0).fillna(1.0)
    future_split_mult = splits.shift(-1).fillna(1.0).iloc[::-1].cumprod().iloc[::-1]
    unadj_close = hist["Close"] * future_split_mult

    df = pd.DataFrame(
        {
            "date": hist.index.astype("datetime64[ns]"),
            "adj_close": hist["Adj Close"].values,
            "unadj_close": unadj_close.values,
            "volume": hist["Volume"].values,
        }
    ).sort_values("date")

    s_df = shares_df.rename(columns={"filed": "date"}).copy()
    s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[ns]")

    merged = pd.merge_asof(df, s_df, on="date", direction="backward")
    merged["mcap_b"] = (merged["unadj_close"] * merged["shares"]) / 1e9
    merged["adv20"] = (merged["adj_close"] * merged["volume"]).rolling(20).mean()

    vol_ma20_prev = merged["volume"].rolling(20).mean().shift(1)
    merged["vol_ratio"] = np.where(vol_ma20_prev > 0, merged["volume"] / vol_ma20_prev, np.nan)

    for w in (5, 20, 120, 200):
        merged[f"sma{w}"] = merged["adj_close"].rolling(w).mean()

    merged["trend_up"] = (
        (merged["adj_close"] > merged["sma200"])
        & (merged["sma200"] > merged["sma200"].shift(20))
    )

    entry_px = merged["adj_close"].shift(-1)
    for h in HORIZONS:
        merged[f"fwd_{h}d"] = (merged["adj_close"].shift(-(1 + h)) / entry_px) - 1.0

    merged["ticker"] = sym
    return merged


def run_holdout_study(shares_map: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    print(f"[2/4] 미개봉 {len(shares_map)}종목 주가·시총 복원 및 이벤트 추출 중 (병렬 {YF_MAX_WORKERS}스레드)...")
    all_events = []
    bin_sums = {h: {} for h in HORIZONS}
    bin_cnts = {h: {} for h in HORIZONS}

    eval_start_dt = pd.Timestamp(EVAL_START)
    processed = 0
    done_cnt = 0
    total_cnt = len(shares_map)

    with ThreadPoolExecutor(max_workers=YF_MAX_WORKERS) as ex:
        fut_to_sym = {ex.submit(reconstruct_ticker_panel, sym, s_df): sym for sym, s_df in shares_map.items()}
        for fut in as_completed(fut_to_sym):
            sym = fut_to_sym[fut]
            done_cnt += 1
            try:
                panel = fut.result()
            except Exception:
                panel = None

            if panel is not None:
                valid_mask = (
                    (panel["date"] >= eval_start_dt)
                    & (panel["unadj_close"] >= MIN_PRICE_USD)
                    & (panel["adv20"] >= MIN_ADV20_USD)
                    & (panel["mcap_b"] > 0.05)
                    & (panel["mcap_b"] < 5000.0)
                )
                valid_base = panel.loc[valid_mask]
                if not valid_base.empty:
                    processed += 1
                    fine_bins = np.searchsorted(FINE_EDGES[1:-1], valid_base["mcap_b"].values, side="right")
                    dates_arr = valid_base["date"].values
                    for h in HORIZONS:
                        r_arr = valid_base[f"fwd_{h}d"].values
                        s_dict = bin_sums[h]
                        c_dict = bin_cnts[h]
                        for d, b, r in zip(dates_arr, fine_bins, r_arr):
                            if np.isnan(r):
                                continue
                            k = (d, int(b))
                            s_dict[k] = s_dict.get(k, 0.0) + float(r)
                            c_dict[k] = c_dict.get(k, 0) + 1

                    for fast, slow in CROSS_PAIRS:
                        f_col, s_col = f"sma{fast}", f"sma{slow}"
                        cross = (
                            (panel[f_col].shift(1) <= panel[s_col].shift(1))
                            & (panel[f_col] > panel[s_col])
                            & valid_mask
                        )
                        hit_idxs = np.flatnonzero(cross.values)
                        last_hit = -999
                        for i in hit_idxs:
                            if i - last_hit < COOLDOWN_DAYS:
                                continue
                            last_hit = i
                            row = panel.iloc[i]
                            mcap_b = float(row["mcap_b"])
                            fb = get_fine_bin(mcap_b)
                            rec = {
                                "date": row["date"],
                                "ticker": sym,
                                "pair": f"{fast}x{slow}",
                                "mcap_b": mcap_b,
                                "bucket": get_bucket_label(fb),
                                "trend_up": bool(row["trend_up"]) if pd.notna(row["trend_up"]) else False,
                                "vol_ratio": float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else np.nan,
                                "cost": get_roundtrip_cost(mcap_b),
                            }
                            for h in HORIZONS:
                                rec[f"fwd_{h}d"] = float(row[f"fwd_{h}d"]) if pd.notna(row[f"fwd_{h}d"]) else np.nan
                            all_events.append(rec)

            if done_cnt % 150 == 0 or done_cnt == total_cnt:
                print(f"    ... 주가 처리 {done_cnt}/{total_cnt} (유효 {processed}종목, 누적 이벤트 {len(all_events):,}건)")

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise RuntimeError("Hold-Out 구간에서 포착된 이벤트가 없습니다.")

    bucket_bins_map = {label: bins for label, bins in MCAP_BUCKETS}
    for h in HORIZONS:
        s_dict = bin_sums[h]
        c_dict = bin_cnts[h]
        peer_alphas = []
        for d, b_label, r in zip(ev_df["date"].values, ev_df["bucket"].values, ev_df[f"fwd_{h}d"].values):
            if np.isnan(r):
                peer_alphas.append(np.nan)
                continue
            bins = bucket_bins_map[b_label]
            tot_s = sum(s_dict.get((d, b), 0.0) for b in bins)
            tot_c = sum(c_dict.get((d, b), 0) for b in bins)
            if tot_c >= MIN_PEER_CNT:
                peer_mean = (tot_s - r) / (tot_c - 1)
                peer_alphas.append(r - peer_mean)
            else:
                peer_alphas.append(np.nan)
        ev_df[f"net_{h}d"] = ev_df[f"fwd_{h}d"] - ev_df["cost"]
        ev_df[f"b_net_alpha_{h}d"] = np.array(peer_alphas) - ev_df["cost"].values

    ev_df["ym"] = ev_df["date"].dt.to_period("M").astype(str)
    ev_df["is_oos"] = ev_df["date"] >= pd.Timestamp(SPLIT_DATE)
    print(f"    -> Hold-Out 유효 {processed}종목 · 총 {len(ev_df):,}건 이벤트 및 동일체급 Alpha 산출 완료")
    return ev_df, processed


def calc_stats(sub: pd.DataFrame, h: int) -> dict:
    tmp = sub[[f"net_{h}d", f"b_net_alpha_{h}d", "ym", "is_oos"]].dropna()
    n = len(tmp)
    if n < 20:
        return {
            "n": n, "win": np.nan, "net_avg": np.nan, "net_alpha": np.nan,
            "t_stat": np.nan, "is_a": np.nan, "oos_a": np.nan, "passed": False,
        }

    m_alp = tmp.groupby("ym")[f"b_net_alpha_{h}d"].mean()
    t_stat = (
        m_alp.mean() / (m_alp.std(ddof=1) / np.sqrt(len(m_alp)))
        if len(m_alp) >= 6 and m_alp.std(ddof=1) > 0
        else np.nan
    )
    is_s = tmp.loc[~tmp["is_oos"], f"b_net_alpha_{h}d"]
    oos_s = tmp.loc[tmp["is_oos"], f"b_net_alpha_{h}d"]
    is_a = is_s.mean() * 100.0 if len(is_s) >= 5 else np.nan
    oos_a = oos_s.mean() * 100.0 if len(oos_s) >= 5 else np.nan
    net_alpha = float(tmp[f"b_net_alpha_{h}d"].mean() * 100.0)

    passed = bool(
        net_alpha > 0
        and pd.notna(t_stat) and t_stat >= 1.8
        and pd.notna(is_a) and is_a > 0
        and pd.notna(oos_a) and oos_a > 0
    )
    return {
        "n": n,
        "win": round(float((tmp[f"net_{h}d"] > 0).mean() * 100.0), 1),
        "net_avg": round(float(tmp[f"net_{h}d"].mean() * 100.0), 2),
        "net_alpha": round(net_alpha, 2),
        "t_stat": round(float(t_stat), 2) if pd.notna(t_stat) else np.nan,
        "is_a": round(float(is_a), 2) if pd.notna(is_a) else np.nan,
        "oos_a": round(float(oos_a), 2) if pd.notna(oos_a) else np.nan,
        "passed": passed,
    }


def slice_by_hypothesis(
    ev_df: pd.DataFrame,
    hyp: dict,
    vol_override: float | None = None,
    ignore_filters: bool = False,
) -> pd.DataFrame:
    d = ev_df[ev_df["pair"] == hyp["pair"]]
    if hyp["scope"] == "all1b":
        d = d[d["mcap_b"] >= 1.0]
    elif hyp["scope"] == "1b5b":
        d = d[d["bucket"] == "$1B-$5B"]

    if ignore_filters:
        return d

    if hyp["need_trend"]:
        d = d[d["trend_up"]]
    vm = hyp["vol_mult"] if vol_override is None else vol_override
    if vm is not None:
        d = d[d["vol_ratio"] >= vm]
    return d


def fmt_pct(v) -> str:
    return f"{v:+.2f}%" if pd.notna(v) else "-"


def fmt_t(v) -> str:
    return f"{v:+.2f}" if pd.notna(v) else "-"


def build_report(ev_df: pd.DataFrame, valid_tickers: int, overlap: int) -> None:
    print("[3/4] 사전 등록 5개 가설 채점 및 강건성 검증 리포트 생성 중...")
    summary_rows = []

    # 표 1: 사전 등록 5개 가설 Go/No-Go 심판
    h_rows_html = []
    pass_ids = []
    for hyp in HYPOTHESES:
        sub = slice_by_hypothesis(ev_df, hyp)
        st = calc_stats(sub, hyp["h"])
        summary_rows.append(
            {
                "section": "main",
                "id": hyp["id"],
                "pair": hyp["pair"],
                "scope": hyp["scope_lbl"],
                "cond": hyp["cond_lbl"],
                **st,
            }
        )
        if st["passed"]:
            pass_ids.append(hyp["id"])

        verdict = "<span class='pass'>PASS (재현)</span>" if st["passed"] else "<span class='fail'>FAIL (기각)</span>"
        if pd.isna(st["net_avg"]):
            h_rows_html.append(
                f"<tr><td><b>{hyp['id']}</b> <span class='sub'>({hyp['v2_tag']})</span></td>"
                f"<td><b>{hyp['pair']}</b> ({hyp['h']}D)</td><td>{hyp['scope_lbl']}</td><td>{hyp['cond_lbl']}</td>"
                f"<td class='sub'>{hyp['v2_ref']}</td><td>{st['n']}</td>"
                f"<td colspan='5' class='sub'>표본 부족(&lt;20)</td><td>{verdict}</td></tr>"
            )
            continue

        alp_cls = "pos" if st["net_alpha"] > 0 else "neg"
        t_cls = (
            "pos"
            if (pd.notna(st["t_stat"]) and st["t_stat"] >= 1.8)
            else ("neg" if (pd.notna(st["t_stat"]) and st["t_stat"] <= -1.8) else "")
        )
        h_rows_html.append(
            f"<tr><td><b>{hyp['id']}</b> <span class='sub'>({hyp['v2_tag']})</span></td>"
            f"<td><b>{hyp['pair']}</b> ({hyp['h']}D)</td><td>{hyp['scope_lbl']}</td><td>{hyp['cond_lbl']}</td>"
            f"<td class='sub'>{hyp['v2_ref']}</td><td>{st['n']:,}</td><td>{st['win']:.1f}%</td>"
            f"<td>{fmt_pct(st['net_avg'])}</td><td class='{alp_cls}'>{fmt_pct(st['net_alpha'])}</td>"
            f"<td class='{t_cls}'>{fmt_t(st['t_stat'])}</td>"
            f"<td>{fmt_pct(st['is_a'])} / {fmt_pct(st['oos_a'])}</td><td>{verdict}</td></tr>"
        )

    # 표 2: 동일 Hold-Out 내 필터 없는 단순 돌파 대조군 (+ 5x20 역신호 재현 확인)
    ctrl_defs = [
        ("대조: 5×20 단순 돌파", "5x20", 20, "all1b", "시총 ≥ $1B"),
        ("대조: 20×120 단순 돌파 (H1 비교)", "20x120", 60, "all1b", "시총 ≥ $1B"),
        ("대조: 20×200 단순 돌파 (H2·H3 비교)", "20x200", 120, "1b5b", "$1B~$5B"),
        ("대조: 5×120 단순 돌파 (H4 비교)", "5x120", 60, "1b5b", "$1B~$5B"),
        ("대조: 5×200 단순 돌파 (H5 비교)", "5x200", 60, "all1b", "시총 ≥ $1B"),
    ]
    ctrl_rows_html = []
    for lbl, pair, h, sc, sc_lbl in ctrl_defs:
        sub = slice_by_hypothesis(
            ev_df,
            {"pair": pair, "scope": sc, "need_trend": False, "vol_mult": None},
            ignore_filters=True,
        )
        st = calc_stats(sub, h)
        summary_rows.append(
            {"section": "control", "id": lbl, "pair": pair, "scope": sc_lbl, "cond": "단순 돌파", **st}
        )
        if pd.isna(st["net_avg"]):
            ctrl_rows_html.append(
                f"<tr><td>{lbl}</td><td>{pair} ({h}D)</td><td>{sc_lbl}</td><td>{st['n']}</td>"
                f"<td colspan='5' class='sub'>표본 부족</td></tr>"
            )
            continue

        alp_cls = "pos" if st["net_alpha"] > 0 else "neg"
        t_cls = (
            "pos"
            if (pd.notna(st["t_stat"]) and st["t_stat"] >= 1.8)
            else ("neg" if (pd.notna(st["t_stat"]) and st["t_stat"] <= -1.8) else "")
        )
        ctrl_rows_html.append(
            f"<tr><td><b>{lbl}</b></td><td>{pair} ({h}D)</td><td>{sc_lbl}</td><td>{st['n']:,}</td>"
            f"<td>{st['win']:.1f}%</td><td>{fmt_pct(st['net_avg'])}</td>"
            f"<td class='{alp_cls}'>{fmt_pct(st['net_alpha'])}</td>"
            f"<td class='{t_cls}'>{fmt_t(st['t_stat'])}</td>"
            f"<td>{fmt_pct(st['is_a'])} / {fmt_pct(st['oos_a'])}</td></tr>"
        )

    # 표 3: 거래량 기준 민감도(Robustness) 점검 (1.3x / 1.5x / 1.7x)
    rob_rows_html = []
    for hyp in HYPOTHESES:
        for vm in (1.3, 1.5, 1.7):
            sub = slice_by_hypothesis(ev_df, hyp, vol_override=vm)
            st = calc_stats(sub, hyp["h"])
            hl = " class='hl'" if vm == 1.5 else ""
            base_tag = " (기준)" if vm == 1.5 else ""
            if pd.isna(st["net_avg"]):
                rob_rows_html.append(
                    f"<tr{hl}><td><b>{hyp['id']}</b> ({hyp['pair']} · {hyp['scope_lbl']})</td>"
                    f"<td>거래량 ≥ {vm:.1f}x{base_tag}</td><td>{st['n']}</td>"
                    f"<td colspan='4' class='sub'>표본 부족</td></tr>"
                )
                continue

            alp_cls = "pos" if st["net_alpha"] > 0 else "neg"
            t_cls = (
                "pos"
                if (pd.notna(st["t_stat"]) and st["t_stat"] >= 1.8)
                else ("neg" if (pd.notna(st["t_stat"]) and st["t_stat"] <= -1.8) else "")
            )
            rob_rows_html.append(
                f"<tr{hl}><td><b>{hyp['id']}</b> ({hyp['pair']} · {hyp['scope_lbl']})</td>"
                f"<td>거래량 ≥ {vm:.1f}x{base_tag}</td><td>{st['n']:,}</td>"
                f"<td>{st['win']:.1f}%</td><td class='{alp_cls}'>{fmt_pct(st['net_alpha'])}</td>"
                f"<td class='{t_cls}'>{fmt_t(st['t_stat'])}</td>"
                f"<td>{fmt_pct(st['is_a'])} / {fmt_pct(st['oos_a'])}</td></tr>"
            )

    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    pass_joined = ", ".join(pass_ids)
    final_pill = (
        f"<span class='pill ok'>최종 생존 공식: {pass_joined} ({len(pass_ids)}/5 PASS)</span>"
        if pass_ids
        else "<span class='pill fail-pill'>최종 생존 공식: 0/5 (전면 기각 — 다중검정 착시 판명)</span>"
    )

    h_tbody = "".join(h_rows_html)
    ctrl_tbody = "".join(ctrl_rows_html)
    rob_tbody = "".join(rob_rows_html)

    html_str = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>미개봉(Hold-Out) 1,200종목 교차검증 리포트</title>
<style>
body{{background:#191919;color:#e6e6e6;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:14px;font-size:12px}}
h2{{font-size:15px;margin:0 0 6px}}
.badges{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.pill{{background:#202020;border:1px solid #30363d;padding:3px 9px;border-radius:5px;font-size:11px;color:#c9d1d9}}
.pill.ok{{background:#16261d;border-color:#2ea043;color:#3fb950;font-weight:700}}
.pill.fail-pill{{background:#2b1818;border-color:#f85149;color:#ff7b72;font-weight:700}}
.meta{{color:#8b949e;margin-bottom:12px;font-size:11px;line-height:1.5}}
h3{{font-size:13px;color:#ffa657;margin:18px 0 6px}}
table{{width:100%;border-collapse:collapse;background:#202020;border:1px solid #2e2e2e}}
th,td{{padding:6px 8px;border-bottom:1px solid #2b2b2b;text-align:right;font-variant-numeric:tabular-nums}}
th:nth-child(-n+4),td:nth-child(-n+4){{text-align:left}}
th{{background:#1a1a1a;color:#8b949e}}
tr.hl{{background:#252a30}}
.pos{{color:#3fb950;font-weight:700}} .neg{{color:#f85149}} .sub{{color:#8b949e}}
.pass{{background:#16261d;color:#3fb950;border:1px solid #2ea043;padding:2px 7px;border-radius:4px;font-weight:700;font-size:10.5px}}
.fail{{background:#2b1818;color:#ff7b72;border:1px solid #5a2626;padding:2px 7px;border-radius:4px;font-weight:700;font-size:10.5px}}
</style></head><body>
<h2>미국주식 이평선 돌파 — 미개봉(Hold-Out) 1,200종목 최종 교차검증 (2016~2026)</h2>
<div class="badges">
  <span class="pill ok">기존 v2 종목 중복: {overlap}건 (완전 미개봉)</span>
  <span class="pill">Hold-Out 유효 종목: {valid_tickers:,}개</span>
  <span class="pill">총 검증 이벤트: {len(ev_df):,}건</span>
  {final_pill}
</div>
<div class="meta">
  Updated: {now_str} | 파라미터 완전 동결(Freeze) · 익거래일(t+1) 진입 · 시총별 차등 비용(20~60bps) · 동일체급(본인 제외) Peer Alpha<br>
  * <b>PASS 판정 기준</b>: 동일체급 비용후 Alpha &gt; 0 · 월별 클러스터링 t-값 ≥ 1.8 · 전반기(2016~2020) &amp; 후반기(2021~2026) 모두 플러스
</div>

<h3>1. 사전 등록 5개 공식 최종 Go/No-Go 심판표 (v2 vs 미개봉 Hold-Out)</h3>
<table><thead><tr><th>가설</th><th>조합(보유)</th><th>시총 범위</th><th>동결 필터 조건</th><th>기존 v2 참고</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>Hold-Out Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>최종 판정</th></tr></thead>
<tbody>{h_tbody}</tbody></table>

<h3>2. 동일 Hold-Out 내 필터 없는 단순 돌파 대조군 (필터 효과 &amp; 5×20 역신호 재현 확인)</h3>
<table><thead><tr><th>대조군</th><th>조합(보유)</th><th>시총 범위</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>Hold-Out Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th></tr></thead>
<tbody>{ctrl_tbody}</tbody></table>

<h3>3. 거래량 배수 강건성(Robustness) 점검 — 1.5x 주변 평탄도 확인 (참고용)</h3>
<table><thead><tr><th>가설</th><th>거래량 기준</th><th>표본수</th><th>승률</th><th>Hold-Out Alpha</th><th>월별 t-값</th><th>전반기 / 후반기</th></tr></thead>
<tbody>{rob_tbody}</tbody></table>
</body></html>"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    print(f"[4/4] 완료! 최종 PASS: {len(pass_ids)}/5 ({pass_ids}) | 리포트: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    univ, overlap_cnt = fetch_holdout_universe()
    s_map = collect_all_shares(univ)
    events, valid_n = run_holdout_study(s_map)
    build_report(events, valid_n, overlap_cnt)
