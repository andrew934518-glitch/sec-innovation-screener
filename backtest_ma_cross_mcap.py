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

START_DATE = "2015-01-01"          # 200일선 워밍업 포함
EVAL_START = "2016-01-01"
SPLIT_DATE = "2021-01-01"          # 전반기(IS) / 후반기(OOS) 분리 기준일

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
    (120, 200),
]
HORIZONS = [20, 60, 120]
PRIMARY_H = {"5x20": 20, "5x120": 60, "5x200": 60, "20x120": 60, "20x200": 120, "120x200": 120}

COOLDOWN_DAYS = 20
MIN_PRICE_USD = 2.0
MIN_ADV20_USD = 2_000_000
VOL_SPIKE_MULT = 1.5               # 거래량 폭발 필터 기준 (직전 20일 평균 대비 배수)
MIN_PEER_CNT = 4                   # 동일 날짜·동일 체급 최소 종목 수 (본인 포함 4개 이상)

# 세부 시총 bin 경계 ($B) — 모든 구간/컷오프를 정확히 조합할 수 있도록 분할
FINE_EDGES = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e9]

MCAP_BUCKETS = [
    ("<$1B", (0, 1)),
    ("$1B-$5B", (2, 3)),
    ("$5B-$20B", (4, 5)),
    ("$20B-$100B", (6, 7)),
    (">=$100B", (8,)),
]
MCAP_CUTOFFS = [
    (">=$0.5B", 0.5, tuple(range(1, 9))),
    (">=$1B", 1.0, tuple(range(2, 9))),
    (">=$2B", 2.0, tuple(range(3, 9))),
    (">=$5B", 5.0, tuple(range(4, 9))),
    (">=$10B", 10.0, tuple(range(5, 9))),
    (">=$20B", 20.0, tuple(range(6, 9))),
    (">=$50B", 50.0, tuple(range(7, 9))),
]


def get_fine_bin(mcap_b: float) -> int:
    for i in range(len(FINE_EDGES) - 1):
        if FINE_EDGES[i] <= mcap_b < FINE_EDGES[i + 1]:
            return i
    return len(FINE_EDGES) - 2


def get_bucket_label(fine_bin: int) -> tuple[str, tuple[int, ...]]:
    for label, bins in MCAP_BUCKETS:
        if fine_bin in bins:
            return label, bins
    return ">=$100B", (8,)


def get_roundtrip_cost(mcap_b: float) -> float:
    if mcap_b < 1.0:
        return 0.0060  # 60 bps
    if mcap_b < 5.0:
        return 0.0040  # 40 bps
    if mcap_b < 20.0:
        return 0.0030  # 30 bps
    return 0.0020      # 20 bps


CACHE_DIR = Path("cache_mcap_bt")
SHARES_CACHE_FILE = CACHE_DIR / "sec_shares_cache.json"
OUT_EVENTS_CSV = Path("ma_cross_mcap_events.csv")
OUT_SUMMARY_CSV = Path("ma_cross_mcap_summary.csv")
OUT_HTML = Path("docs/ma_cross_mcap_backtest.html")

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
SHARES_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
]
VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A")
KST = timezone(timedelta(hours=9))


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

    print(f"[1/4] SEC EDGAR 발행주식수 시계열 로드 중 (대상 {len(universe)}종목)...")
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
            if calls % 100 == 0:
                save_shares_cache(cache)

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

    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    hist.index = idx

    hist = hist[["Close", "Adj Close", "Volume", "Stock Splits"]].dropna(subset=["Close", "Adj Close"])
    if len(hist) < 260:
        return None

    # 액면분할 역적용으로 당시 실제 미조정 주가 복원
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

    # 거래량 급증 배수 (직전 20거래일 평균 거래량 대비 당일 거래량)
    vol_ma20_prev = merged["volume"].rolling(20).mean().shift(1)
    merged["vol_ratio"] = np.where(vol_ma20_prev > 0, merged["volume"] / vol_ma20_prev, np.nan)

    # 이평선 계산 (Adj Close 기준)
    for w in (5, 20, 120, 200):
        merged[f"sma{w}"] = merged["adj_close"].rolling(w).mean()

    # 장기 상승추세 필터: 종가 > 200일선 & 200일선이 20거래일 전보다 우상향
    merged["trend_up"] = (
        (merged["adj_close"] > merged["sma200"])
        & (merged["sma200"] > merged["sma200"].shift(20))
    )

    # 익거래일(t+1) 진입 기준 미래 수익률
    entry_px = merged["adj_close"].shift(-1)
    for h in HORIZONS:
        merged[f"fwd_{h}d"] = (merged["adj_close"].shift(-(1 + h)) / entry_px) - 1.0

    merged["ticker"] = sym
    return merged


def run_event_study(shares_map: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict, dict]:
    print(f"[2/4] 주가·시총 복원 및 동일 체급(Fine-Bin) Peer 수익률 집계 중 ({len(shares_map)}종목)...")
    all_events = []
    # bin_sums[h][(date, fine_bin)] = sum of fwd_{h}d
    bin_sums = {h: {} for h in HORIZONS}
    bin_cnts = {h: {} for h in HORIZONS}

    eval_start_dt = pd.Timestamp(EVAL_START)
    processed = 0

    for idx, (sym, s_df) in enumerate(shares_map.items(), start=1):
        panel = reconstruct_ticker_panel(sym, s_df)
        if panel is None:
            continue
        processed += 1

        valid_mask = (
            (panel["date"] >= eval_start_dt)
            & (panel["unadj_close"] >= MIN_PRICE_USD)
            & (panel["adv20"] >= MIN_ADV20_USD)
            & (panel["mcap_b"] > 0.05)
            & (panel["mcap_b"] < 5000.0)
        )
        valid_base = panel.loc[valid_mask].copy()
        if valid_base.empty:
            continue

        fine_bins = np.searchsorted(FINE_EDGES[1:-1], valid_base["mcap_b"].values, side="right")
        valid_base["fine_bin"] = fine_bins

        # 날짜 × 시총 세부구간별 합계·건수 누적 (동일 체급 Peer Alpha 산출용)
        dates_arr = valid_base["date"].values
        bins_arr = valid_base["fine_bin"].values
        for h in HORIZONS:
            r_arr = valid_base[f"fwd_{h}d"].values
            s_dict = bin_sums[h]
            c_dict = bin_cnts[h]
            for d, b, r in zip(dates_arr, bins_arr, r_arr):
                if np.isnan(r):
                    continue
                k = (d, int(b))
                s_dict[k] = s_dict.get(k, 0.0) + float(r)
                c_dict[k] = c_dict.get(k, 0) + 1

        # 6가지 이평선 상향 돌파 포착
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
                b_label, _ = get_bucket_label(fb)
                vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else np.nan
                rec = {
                    "date": row["date"],
                    "ticker": sym,
                    "pair": f"{fast}x{slow}",
                    "mcap_b": mcap_b,
                    "fine_bin": fb,
                    "bucket": b_label,
                    "trend_up": bool(row["trend_up"]) if pd.notna(row["trend_up"]) else False,
                    "vol_spike": bool(pd.notna(vr) and vr >= VOL_SPIKE_MULT),
                    "cost": get_roundtrip_cost(mcap_b),
                }
                for h in HORIZONS:
                    rec[f"fwd_{h}d"] = float(row[f"fwd_{h}d"]) if pd.notna(row[f"fwd_{h}d"]) else np.nan
                all_events.append(rec)

        if idx % 100 == 0:
            print(f"    ... 처리 {idx}/{len(shares_map)} (유효 {processed}종목, 누적 이벤트 {len(all_events):,}건)")

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise RuntimeError("포착된 돌파 이벤트가 없습니다.")

    # 각 이벤트의 동일 체급(Same-Bucket) 비신호(본인 제외) Peer Alpha 계산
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
        ev_df[f"b_alpha_{h}d"] = peer_alphas
        ev_df[f"b_net_alpha_{h}d"] = ev_df[f"b_alpha_{h}d"] - ev_df["cost"]

    ev_df["ym"] = ev_df["date"].dt.to_period("M").astype(str)
    ev_df["is_oos"] = ev_df["date"] >= pd.Timestamp(SPLIT_DATE)
    ev_df.to_csv(OUT_EVENTS_CSV, index=False, encoding="utf-8-sig")
    print(f"    -> 총 {len(ev_df):,}건 이벤트 추출 및 동일 체급 Alpha 보정 완료")
    return ev_df, bin_sums, bin_cnts


def calc_cutoff_net_alpha(sub: pd.DataFrame, h: int, bins: tuple[int, ...], bin_sums: dict, bin_cnts: dict) -> pd.Series:
    """컷오프(>= $X) 유니버스 내 동일 날짜 본인 제외 Peer 대비 비용후 초과수익 산출."""
    s_dict = bin_sums[h]
    c_dict = bin_cnts[h]
    vals = []
    for d, r, cost in zip(sub["date"].values, sub[f"fwd_{h}d"].values, sub["cost"].values):
        if np.isnan(r):
            vals.append(np.nan)
            continue
        tot_s = sum(s_dict.get((d, b), 0.0) for b in bins)
        tot_c = sum(c_dict.get((d, b), 0) for b in bins)
        if tot_c >= MIN_PEER_CNT:
            peer_mean = (tot_s - r) / (tot_c - 1)
            vals.append((r - peer_mean) - cost)
        else:
            vals.append(np.nan)
    return pd.Series(vals, index=sub.index)


def calc_stats(sub: pd.DataFrame, h: int, alpha_series: pd.Series) -> dict:
    tmp = pd.DataFrame(
        {
            "net_r": sub[f"net_{h}d"],
            "net_alpha": alpha_series,
            "ym": sub["ym"],
            "is_oos": sub["is_oos"],
        }
    ).dropna()
    n = len(tmp)
    if n < 20:
        return {"n": n, "win": np.nan, "net_avg": np.nan, "net_alpha": np.nan, "t_stat": np.nan, "is_a": np.nan, "oos_a": np.nan}

    m_alp = tmp.groupby("ym")["net_alpha"].mean()
    t_stat = (
        m_alp.mean() / (m_alp.std(ddof=1) / np.sqrt(len(m_alp)))
        if len(m_alp) >= 6 and m_alp.std(ddof=1) > 0
        else np.nan
    )
    is_s = tmp.loc[~tmp["is_oos"], "net_alpha"]
    oos_s = tmp.loc[tmp["is_oos"], "net_alpha"]
    is_a = is_s.mean() * 100.0 if len(is_s) >= 5 else np.nan
    oos_a = oos_s.mean() * 100.0 if len(oos_s) >= 5 else np.nan

    return {
        "n": n,
        "win": round(float((tmp["net_r"] > 0).mean() * 100.0), 1),
        "net_avg": round(float(tmp["net_r"].mean() * 100.0), 2),
        "net_alpha": round(float(tmp["net_alpha"].mean() * 100.0), 2),
        "t_stat": round(float(t_stat), 2) if pd.notna(t_stat) else np.nan,
        "is_a": round(float(is_a), 2) if pd.notna(is_a) else np.nan,
        "oos_a": round(float(oos_a), 2) if pd.notna(oos_a) else np.nan,
    }


def build_summary_and_html(ev_df: pd.DataFrame, bin_sums: dict, bin_cnts: dict) -> None:
    print("[3/4] 동일체급 Alpha 매트릭스 및 추세·거래량 필터 비교 집계 중...")
    rows = []

    # 표 1: 시총 구간별 (동일 체급 Peer 대비 비용후 Alpha)
    for pair in [f"{f}x{s}" for f, s in CROSS_PAIRS]:
        h = PRIMARY_H[pair]
        p_df = ev_df[ev_df["pair"] == pair]
        for label, _ in MCAP_BUCKETS:
            sub = p_df[p_df["bucket"] == label]
            st = calc_stats(sub, h, sub[f"b_net_alpha_{h}d"])
            rows.append({"section": "bucket", "pair": pair, "horizon": f"{h}D", "label": label, **st})

    # 표 2: 시총 컷오프(이상) (동일 컷오프 Peer 대비 비용후 Alpha)
    for pair in [f"{f}x{s}" for f, s in CROSS_PAIRS]:
        h = PRIMARY_H[pair]
        p_df = ev_df[ev_df["pair"] == pair]
        for label, cut_val, bins in MCAP_CUTOFFS:
            sub = p_df[p_df["mcap_b"] >= cut_val]
            c_alpha = calc_cutoff_net_alpha(sub, h, bins, bin_sums, bin_cnts)
            st = calc_stats(sub, h, c_alpha)
            rows.append({"section": "cutoff", "pair": pair, "horizon": f"{h}D", "label": label, **st})

    # 표 3 & 표 4: 필터 비교 (기본 vs 장기상승추세 vs 거래량1.5x vs 추세+거래량)
    # 각 이벤트는 이미 자기 시총구간 Peer 대비 Alpha를 쓰므로 체급 혼합 왜곡 없음
    filter_defs = [
        ("기본 (단순 돌파)", lambda d: pd.Series(True, index=d.index)),
        ("+ 200일선 상승추세", lambda d: d["trend_up"]),
        ("+ 거래량 1.5x 폭발", lambda d: d["vol_spike"]),
        ("+ 추세 + 거래량 1.5x", lambda d: d["trend_up"] & d["vol_spike"]),
    ]

    for sec_name, base_df in [
        ("filter_all1b", ev_df[ev_df["mcap_b"] >= 1.0]),
        ("filter_1b5b", ev_df[ev_df["bucket"] == "$1B-$5B"]),
    ]:
        for pair in [f"{f}x{s}" for f, s in CROSS_PAIRS]:
            h = PRIMARY_H[pair]
            p_df = base_df[base_df["pair"] == pair]
            for f_label, f_fn in filter_defs:
                sub = p_df[f_fn(p_df)]
                st = calc_stats(sub, h, sub[f"b_net_alpha_{h}d"])
                rows.append({"section": sec_name, "pair": pair, "horizon": f"{h}D", "label": f_label, **st})

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    def fmt_p(v) -> str:
        return f"{v:+.2f}%" if pd.notna(v) else "-"

    def render_table(df_part: pd.DataFrame) -> str:
        trs = []
        for r in df_part.itertuples():
            if pd.isna(r.net_avg):
                trs.append(
                    f"<tr><td><b>{r.pair}</b></td><td>{r.horizon}</td><td>{r.label}</td>"
                    f"<td>{r.n}</td><td colspan='6' class='sub'>표본 부족 (&lt;20)</td></tr>"
                )
                continue
            alp_cls = "pos" if (pd.notna(r.net_alpha) and r.net_alpha > 0) else "neg"
            t_cls = "pos" if (pd.notna(r.t_stat) and r.t_stat >= 1.8) else ("neg" if (pd.notna(r.t_stat) and r.t_stat <= -1.8) else "")
            is_pass = (
                pd.notna(r.net_alpha) and r.net_alpha > 0
                and pd.notna(r.t_stat) and r.t_stat >= 1.8
                and pd.notna(r.is_a) and r.is_a > 0
                and pd.notna(r.oos_a) and r.oos_a > 0
            )
            badge = "<span class='pass'>PASS</span>" if is_pass else "-"
            trs.append(
                f"<tr>"
                f"<td><b>{r.pair}</b></td><td>{r.horizon}</td><td>{r.label}</td>"
                f"<td>{r.n:,}</td><td>{r.win:.1f}%</td><td>{fmt_p(r.net_avg)}</td>"
                f"<td class='{alp_cls}'>{fmt_p(r.net_alpha)}</td>"
                f"<td class='{t_cls}'>{f'{r.t_stat:+.2f}' if pd.notna(r.t_stat) else '-'}</td>"
                f"<td>{fmt_p(r.is_a)} / {fmt_p(r.oos_a)}</td>"
                f"<td>{badge}</td>"
                f"</tr>"
            )
        return "".join(trs)

    pass_cnt = int(
        (
            (sum_df["net_alpha"] > 0)
            & (sum_df["t_stat"] >= 1.8)
            & (sum_df["is_a"] > 0)
            & (sum_df["oos_a"] > 0)
        ).sum()
    )
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    html_str = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>미국주식 6종 이평선 돌파 × 동일체급 Alpha 정밀 백테스트 (v2)</title>
<style>
body{{background:#191919;color:#e6e6e6;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:14px;font-size:12px}}
h2{{font-size:15px;margin:0 0 4px}}
.meta{{color:#8b949e;margin-bottom:12px;font-size:11px;line-height:1.5}}
h3{{font-size:13px;color:#ffa657;margin:18px 0 6px}}
table{{width:100%;border-collapse:collapse;background:#202020;border:1px solid #2e2e2e}}
th,td{{padding:5.5px 8px;border-bottom:1px solid #2b2b2b;text-align:right;font-variant-numeric:tabular-nums}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}}
th{{background:#1a1a1a;color:#8b949e}}
tr:hover{{background:#262626}}
.pos{{color:#3fb950;font-weight:700}} .neg{{color:#f85149}} .sub{{color:#8b949e;text-align:center}}
.pass{{background:#16261d;color:#3fb950;border:1px solid #2ea043;padding:1px 6px;border-radius:4px;font-weight:700;font-size:10.5px}}
</style></head><body>
<h2>미국주식 6종 이평선 돌파 × 동일 체급 Peer Alpha 정밀 백테스트 (v2 · 2016~2026)</h2>
<div class="meta">
  Updated: {now_str} | 총 이벤트: {len(ev_df):,}건 | 전체 PASS: <b>{pass_cnt}건</b><br>
  * <b>동일체급 비용후 Alpha</b> = 신호 종목 수익률 − 당일 같은 시총구간(본인 제외) Peer 평균 − 왕복비용(20~60bps)<br>
  * <b>PASS 기준</b> = 비용후 Alpha &gt; 0 · 월별 t-값 ≥ 1.8 · 전반기(2016~2020) &amp; 후반기(2021~2026) 모두 플러스
</div>

<h3>1. 시총 구간별(Bucket) 순수 타이밍 Alpha — 승자 역선택 착시 제거 후</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>시총 구간</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동일체급 Alpha(비용후)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["section"] == "bucket"])}</tbody></table>

<h3>2. 시총 컷오프(이상) 성과 — 해당 컷오프 유니버스 Peer 대비 비용후 Alpha</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>시총 기준</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동일컷오프 Alpha(비용후)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["section"] == "cutoff"])}</tbody></table>

<h3>3. 200일선 상승추세 · 거래량 1.5배 필터 비교 (시총 ≥ $1B 전체 · 동일체급 보정)</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>필터 조건</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동일체급 Alpha(비용후)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["section"] == "filter_all1b"])}</tbody></table>

<h3>4. 200일선 상승추세 · 거래량 1.5배 필터 비교 ($1B~$5B 중형 구간 집중 검증)</h3>
<table><thead><tr><th>조합</th><th>보유</th><th>필터 조건</th><th>표본수</th><th>승률</th><th>비용후 수익</th><th>동일체급 Alpha(비용후)</th><th>월별 t-값</th><th>전반기 / 후반기</th><th>판정</th></tr></thead>
<tbody>{render_table(sum_df[sum_df["section"] == "filter_1b5b"])}</tbody></table>

</body></html>"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    print(f"[4/4] 완료! PASS {pass_cnt}건 | 리포트: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    univ = fetch_stratified_universe()
    s_map = collect_all_shares(univ)
    events, b_sums, b_cnts = run_event_study(s_map)
    build_summary_and_html(events, b_sums, b_cnts)
