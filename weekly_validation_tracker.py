import html
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# ======================== 설정값 ========================
INNO_CSV = Path("innovation_screener_top25.csv")
BN_CSV = Path("bottleneck_value_top25.csv")
HISTORY_FILE = Path("validation_history/weekly_snapshots.json")
OUT_HTML = Path("docs/validation_tracker.html")

TOP_N_EVAL = 10            # 코호트 수익률 채점 기준 (상위 10종목 동일비중)
HORIZONS = {"1m": 21, "3m": 63, "6m": 126}  # 거래일 기준 1M / 3M / 6M
YF_BATCH_SIZE = 150
KST = timezone(timedelta(hours=9))

BADGE_ORDER = ["선결제", "재고소진", "가동률↑", "마진↑", "증설주의"]


def _sfloat(val) -> float | None:
    try:
        f = float(val)
        return round(f, 2) if np.isfinite(f) else None
    except Exception:
        return None


def _extract_bn_badges(row: pd.Series) -> list[str]:
    badges = []
    cl_vs_rev = _sfloat(row.get("cl_vs_rev"))
    inv_spread = _sfloat(row.get("inv_spread"))
    rev_yoy = _sfloat(row.get("rev_yoy"))
    asset_turn = _sfloat(row.get("asset_turn_yoy"))
    gpm_d = _sfloat(row.get("gpm_delta"))
    gpm_h = _sfloat(row.get("gpm_vs_hist"))
    capex_d = _sfloat(row.get("capex_ratio_delta"))

    if cl_vs_rev is not None and cl_vs_rev > 0:
        badges.append("선결제")
    if inv_spread is not None and inv_spread > 0 and rev_yoy is not None and rev_yoy > 0:
        badges.append("재고소진")
    if asset_turn is not None and asset_turn > 0:
        badges.append("가동률↑")
    if gpm_d is not None and gpm_d >= 2.0 and (gpm_h is None or gpm_h > 0):
        badges.append("마진↑")
    if capex_d is not None and capex_d >= 4.0:
        badges.append("증설주의")
    return badges


def read_snapshot_csv(path: Path, track: str) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if df.empty or "ticker" not in df.columns:
        return []

    items = []
    for rank, (_, r) in enumerate(df.head(25).iterrows(), start=1):
        sym = str(r.get("ticker", "")).strip().upper()
        if not sym:
            continue
        item = {
            "rank": rank,
            "ticker": sym,
            "title": str(r.get("title", "")).strip(),
            "score": _sfloat(r.get("score")),
            "signal_price": _sfloat(r.get("price")),
            "sector_kr": str(r.get("sector_kr", "-")).strip() if "sector_kr" in df.columns else "-",
            "badges": _extract_bn_badges(r) if track == "bottleneck" else [],
        }
        items.append(item)
    return items


def load_history() -> dict:
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("snapshots"), dict):
                return data
        except Exception:
            pass
    return {"snapshots": {}}


def save_history(hist: dict) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")


def get_latest_us_trading_date() -> str:
    raw = yf.download("SPY", period="15d", auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return datetime.now(KST).strftime("%Y-%m-%d")
    idx = pd.to_datetime(raw.index).tz_localize(None).normalize()
    return idx.max().strftime("%Y-%m-%d")


def download_close_matrix(tickers: list[str], start_date: str) -> pd.DataFrame:
    uniq = sorted(set(tickers) | {"SPY", "QQQ"})
    frames = []
    for i in range(0, len(uniq), YF_BATCH_SIZE):
        batch = uniq[i : i + YF_BATCH_SIZE]
        raw = yf.download(
            tickers=batch,
            start=start_date,
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            c = raw["Close"]
        else:
            c = pd.DataFrame({batch[0]: raw["Close"]})
        c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
        frames.append(c)

    if not frames:
        raise RuntimeError("yfinance 가격 데이터를 불러오지 못했습니다.")

    merged = pd.concat(frames, axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()].sort_index()
    return merged


def _stock_return(close_df: pd.DataFrame, sym: str, entry_pos: int, end_pos: int) -> float | None:
    if sym not in close_df.columns or entry_pos > end_pos:
        return None
    s_entry = close_df[sym].iloc[entry_pos : min(entry_pos + 3, end_pos + 1)].dropna()
    if s_entry.empty:
        return None
    p0 = float(s_entry.iloc[0])
    # 상장폐지·거래정지 종목도 누락하지 않고 기간 내 마지막 거래가로 평가
    s_exit = close_df[sym].iloc[entry_pos : end_pos + 1].dropna()
    if s_exit.empty or p0 <= 0:
        return None
    p1 = float(s_exit.iloc[-1])
    return (p1 / p0 - 1.0) * 100.0


def _eval_group_window(
    close_df: pd.DataFrame, tickers: list[str], entry_pos: int, end_pos: int
) -> dict | None:
    spy_ret = _stock_return(close_df, "SPY", entry_pos, end_pos)
    qqq_ret = _stock_return(close_df, "QQQ", entry_pos, end_pos)
    if spy_ret is None:
        return None

    rets = []
    for sym in tickers:
        r = _stock_return(close_df, sym, entry_pos, end_pos)
        if r is not None and np.isfinite(r):
            rets.append(r)
    if not rets:
        return None

    avg_ret = float(np.mean(rets))
    hit_rate = float(np.mean([1.0 if r > spy_ret else 0.0 for r in rets]) * 100.0)
    return {
        "ret": round(avg_ret, 2),
        "spy": round(spy_ret, 2),
        "qqq": round(qqq_ret, 2) if qqq_ret is not None else None,
        "alpha_spy": round(avg_ret - spy_ret, 2),
        "alpha_qqq": round(avg_ret - qqq_ret, 2) if qqq_ret is not None else None,
        "hit_rate": round(hit_rate, 1),
        "n": len(rets),
    }


def evaluate_all_cohorts(snapshots: dict, close_df: pd.DataFrame) -> tuple[list[dict], dict, dict]:
    """모든 봉인 주차 평가 + 트랙별 요약 + 병목 배지별 성과 집계."""
    sorted_dates = sorted(snapshots.keys())
    cohort_rows = []
    agg = {
        track: {h: [] for h in ("cur", "1m", "3m", "6m")}
        for track in ("innovation", "bottleneck")
    }
    badge_samples = {
        b: {"cur_count": 0, "cur": [], "1m": [], "3m": []}
        for b in BADGE_ORDER
    }

    latest_snap_date = sorted_dates[-1] if sorted_dates else ""

    for snap_date in sorted_dates:
        snap = snapshots[snap_date]
        sig_ts = pd.Timestamp(snap["signal_us_date"])
        future_idx = close_df.index[close_df.index > sig_ts]

        inno_items = snap.get("innovation", [])
        bn_items = snap.get("bottleneck", [])
        inno_top = [x["ticker"] for x in inno_items[:TOP_N_EVAL]]
        bn_top = [x["ticker"] for x in bn_items[:TOP_N_EVAL]]

        if snap_date == latest_snap_date:
            for item in bn_items:
                for b in item.get("badges", []):
                    if b in badge_samples:
                        badge_samples[b]["cur_count"] += 1

        if len(future_idx) == 0:
            cohort_rows.append(
                {
                    "snap_date": snap_date,
                    "signal_us_date": snap["signal_us_date"],
                    "entry_date": "익거래일 대기",
                    "days_held": 0,
                    "inno": {},
                    "bn": {},
                    "inno_preview": ", ".join(inno_top[:4]),
                    "bn_preview": ", ".join(bn_top[:4]),
                }
            )
            continue

        entry_ts = future_idx[0]
        entry_pos = int(close_df.index.get_loc(entry_ts))
        latest_pos = len(close_df.index) - 1
        days_held = latest_pos - entry_pos

        row_res = {
            "snap_date": snap_date,
            "signal_us_date": snap["signal_us_date"],
            "entry_date": entry_ts.strftime("%Y-%m-%d"),
            "days_held": days_held,
            "inno": {},
            "bn": {},
            "inno_preview": ", ".join(inno_top[:4]),
            "bn_preview": ", ".join(bn_top[:4]),
        }

        windows = [("cur", latest_pos)]
        for h_key, h_days in HORIZONS.items():
            if days_held >= h_days:
                windows.append((h_key, entry_pos + h_days))

        for h_key, end_pos in windows:
            ir = _eval_group_window(close_df, inno_top, entry_pos, end_pos)
            br = _eval_group_window(close_df, bn_top, entry_pos, end_pos)
            if ir:
                row_res["inno"][h_key] = ir
                agg["innovation"][h_key].append(ir)
            if br:
                row_res["bn"][h_key] = br
                agg["bottleneck"][h_key].append(br)

        # 병목 배지별 성과 표본 누적 (최소 5거래일 이상 경과한 코호트만 집계)
        if days_held >= 5:
            for h_key, end_pos in [("cur", latest_pos)] + [
                (k, entry_pos + d) for k, d in (("1m", 21), ("3m", 63)) if days_held >= d
            ]:
                spy_r = _stock_return(close_df, "SPY", entry_pos, end_pos)
                if spy_r is None:
                    continue
                for item in bn_items:
                    r = _stock_return(close_df, item["ticker"], entry_pos, end_pos)
                    if r is None:
                        continue
                    alpha = r - spy_r
                    for b in item.get("badges", []):
                        if b in badge_samples:
                            badge_samples[b][h_key].append((r, alpha, 1.0 if r > spy_r else 0.0))

        cohort_rows.append(row_res)

    return cohort_rows, agg, badge_samples


def compute_streaks(snapshots: dict, close_df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """최신 스냅샷 종목들의 연속 포착 주수 · 양대 트랙 동시 포착 · 최초 포착 후 수익률 계산."""
    sorted_dates = sorted(snapshots.keys())
    if not sorted_dates:
        return [], []

    latest_date = sorted_dates[-1]
    latest = snapshots[latest_date]
    inno_latest = {x["ticker"]: x for x in latest.get("innovation", [])}
    bn_latest = {x["ticker"]: x for x in latest.get("bottleneck", [])}
    dual_tickers = sorted(set(inno_latest.keys()) & set(bn_latest.keys()))

    all_latest_syms = sorted(set(inno_latest.keys()) | set(bn_latest.keys()))
    rows = []

    for sym in all_latest_syms:
        in_inno = sym in inno_latest
        in_bn = sym in bn_latest

        def track_stats(track_key: str) -> tuple[int, int, str | None, str | None]:
            streak = 0
            for d in reversed(sorted_dates):
                syms = {x["ticker"] for x in snapshots[d].get(track_key, [])}
                if sym in syms:
                    streak += 1
                else:
                    break
            appear_dates = [
                d for d in sorted_dates if any(x["ticker"] == sym for x in snapshots[d].get(track_key, []))
            ]
            first_d = appear_dates[0] if appear_dates else None
            first_us = snapshots[first_d]["signal_us_date"] if first_d else None
            return streak, len(appear_dates), first_d, first_us

        i_streak, i_tot, i_first, i_us = track_stats("innovation")
        b_streak, b_tot, b_first, b_us = track_stats("bottleneck")

        first_candidates = [(d, u) for d, u in ((i_first, i_us), (b_first, b_us)) if d]
        first_date, first_us = min(first_candidates, key=lambda x: x[0])

        since_ret = None
        since_alpha = None
        future_idx = close_df.index[close_df.index > pd.Timestamp(first_us)]
        if len(future_idx) > 0:
            ep = int(close_df.index.get_loc(future_idx[0]))
            lp = len(close_df.index) - 1
            if lp >= ep:
                sr = _stock_return(close_df, sym, ep, lp)
                spy_r = _stock_return(close_df, "SPY", ep, lp)
                if sr is not None:
                    since_ret = round(sr, 1)
                    if spy_r is not None:
                        since_alpha = round(sr - spy_r, 1)

        meta = bn_latest.get(sym) or inno_latest.get(sym)
        rows.append(
            {
                "ticker": sym,
                "title": meta["title"],
                "sector_kr": bn_latest[sym]["sector_kr"] if in_bn else "-",
                "dual": in_inno and in_bn,
                "inno_rank": inno_latest[sym]["rank"] if in_inno else None,
                "bn_rank": bn_latest[sym]["rank"] if in_bn else None,
                "max_streak": max(i_streak, b_streak),
                "inno_streak": i_streak,
                "bn_streak": b_streak,
                "total_wks": max(i_tot, b_tot),
                "first_date": first_date,
                "since_ret": since_ret,
                "since_alpha": since_alpha,
                "badges": bn_latest[sym]["badges"] if in_bn else [],
            }
        )

    rows.sort(
        key=lambda r: (
            0 if r["dual"] else 1,
            -r["max_streak"],
            -r["total_wks"],
            min(r["inno_rank"] or 99, r["bn_rank"] or 99),
        )
    )
    return rows, dual_tickers


def _fmt_pct(v: float | None, signed: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:+.1f}%" if signed else f"{v:.1f}%"


def _cls_val(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "sub"
    if v > 0:
        return "pos"
    if v < 0:
        return "neg"
    return ""


def _summarize_agg(items: list[dict]) -> dict | None:
    if not items:
        return None
    q_alphas = [x["alpha_qqq"] for x in items if x.get("alpha_qqq") is not None]
    return {
        "n_wk": len(items),
        "ret": round(float(np.mean([x["ret"] for x in items])), 2),
        "alpha_spy": round(float(np.mean([x["alpha_spy"] for x in items])), 2),
        "alpha_qqq": round(float(np.mean(q_alphas)), 2) if q_alphas else None,
        "hit_rate": round(float(np.mean([x["hit_rate"] for x in items])), 1),
    }


def build_html_report(
    cohort_rows: list[dict],
    agg: dict,
    badge_samples: dict,
    streak_rows: list[dict],
    dual_tickers: list[str],
    now_str: str,
) -> str:
    # 1) 상단 KPI 요약
    n_weeks = len(cohort_rows)
    inno_cur = _summarize_agg(agg["innovation"]["cur"])
    bn_cur = _summarize_agg(agg["bottleneck"]["cur"])

    def kpi_block(res: dict | None) -> tuple[str, str, str]:
        if not res:
            return "진입 대기", "익거래일(t+1) 종가 기준 시작", "sub"
        val_s = f"{res['ret']:+.1f}%"
        sub_s = f"vs SPY {res['alpha_spy']:+.1f}%p · 승률 {res['hit_rate']:.0f}%"
        return val_s, sub_s, _cls_val(res["alpha_spy"])

    inno_kpi_v, inno_kpi_s, inno_kpi_c = kpi_block(inno_cur)
    bn_kpi_v, bn_kpi_s, bn_kpi_c = kpi_block(bn_cur)
    dual_text = ", ".join(dual_tickers[:6]) if dual_tickers else "없음"

    # 2) 탭1 상단: 기간별 성적표
    summary_trs = []
    for label, key in (("1-1. 혁신 모멘텀 (Top 10)", "innovation"), ("1-2. 저평가 병목 (Top 10)", "bottleneck")):
        cells = [f"<td><b>{label}</b></td>"]
        for h_key in ("cur", "1m", "3m", "6m"):
            s = _summarize_agg(agg[key][h_key])
            if not s:
                cells.append("<td class='sub'>대기</td>")
            else:
                ac = _cls_val(s["alpha_spy"])
                cells.append(
                    f"<td><b>{s['ret']:+.1f}%</b> "
                    f"<span class='{ac}'>({s['alpha_spy']:+.1f}%p)</span>"
                    f"<div class='sub'>승률 {s['hit_rate']:.0f}% · {s['n_wk']}주</div></td>"
                )
        summary_trs.append("<tr>" + "".join(cells) + "</tr>")

    # 3) 탭1 하단: 주간 코호트 로그 (최신순 12주)
    cohort_trs = []
    for r in reversed(cohort_rows[-12:]):
        ic = r["inno"].get("cur")
        bc = r["bn"].get("cur")
        if not ic and not bc:
            cohort_trs.append(
                f"<tr>"
                f"<td><b>{r['snap_date']}</b></td>"
                f"<td class='sub'>{r['entry_date']}</td>"
                f"<td class='sub'>0D</td>"
                f"<td class='sub'>진입 대기</td><td class='sub'>진입 대기</td>"
                f"<td class='sub'>-</td><td class='sub'>-</td>"
                f"<td class='clip sub' title='{html.escape(r['inno_preview'])}'>{html.escape(r['inno_preview'])}</td>"
                f"<td class='clip sub' title='{html.escape(r['bn_preview'])}'>{html.escape(r['bn_preview'])}</td>"
                f"</tr>"
            )
            continue

        def fmt_cell(d: dict | None) -> str:
            if not d:
                return "<td class='sub'>-</td>"
            ac = _cls_val(d["alpha_spy"])
            return f"<td><b>{d['ret']:+.1f}%</b> <span class='{ac}'>({d['alpha_spy']:+.1f}%p)</span></td>"

        spy_v = (ic or bc).get("spy")
        qqq_v = (ic or bc).get("qqq")
        cohort_trs.append(
            f"<tr>"
            f"<td><b>{r['snap_date']}</b></td>"
            f"<td class='sub'>{r['entry_date']}</td>"
            f"<td>{r['days_held']}D</td>"
            f"{fmt_cell(ic)}{fmt_cell(bc)}"
            f"<td class='{_cls_val(spy_v)}'>{_fmt_pct(spy_v)}</td>"
            f"<td class='{_cls_val(qqq_v)}'>{_fmt_pct(qqq_v)}</td>"
            f"<td class='clip sub' title='{html.escape(r['inno_preview'])}'>{html.escape(r['inno_preview'])}</td>"
            f"<td class='clip sub' title='{html.escape(r['bn_preview'])}'>{html.escape(r['bn_preview'])}</td>"
            f"</tr>"
        )

    # 4) 탭2: 연속 포착 & 동시 포착 상위 25종목
    streak_trs = []
    for idx, r in enumerate(streak_rows[:25], start=1):
        if r["dual"]:
            track_bd = "<span class='bd b-org'>양대트랙</span>"
            rank_s = f"혁신#{r['inno_rank']} / 병목#{r['bn_rank']}"
        elif r["inno_rank"] is not None:
            track_bd = "<span class='bd b-grn'>혁신</span>"
            rank_s = f"혁신 #{r['inno_rank']}"
        else:
            track_bd = "<span class='bd b-blue'>병목</span>"
            rank_s = f"병목 #{r['bn_rank']}"

        bds = " ".join(f"<span class='bd b-sub'>{b}</span>" for b in r["badges"][:3]) or "<span class='sub'>-</span>"
        ret_s = _fmt_pct(r["since_ret"]) if r["since_ret"] is not None else "대기"
        alp_s = f"({_fmt_pct(r['since_alpha'])})" if r["since_alpha"] is not None else ""
        streak_trs.append(
            f"<tr>"
            f"<td class='sub'>{idx}</td>"
            f"<td><b>{html.escape(r['ticker'])}</b></td>"
            f"<td class='clip' title='{html.escape(r['title'])}'>{html.escape(r['title'])}</td>"
            f"<td>{track_bd}</td>"
            f"<td class='sub'>{rank_s}</td>"
            f"<td class='org'><b>{r['max_streak']}주</b> <span class='sub'>(누적 {r['total_wks']}주)</span></td>"
            f"<td class='sub'>{r['first_date']}</td>"
            f"<td class='{_cls_val(r['since_ret'])}'>{ret_s} <span class='{_cls_val(r['since_alpha'])}'>{alp_s}</span></td>"
            f"<td>{bds}</td>"
            f"</tr>"
        )

    # 5) 탭3: 병목 배지별 성과
    badge_trs = []
    for b in BADGE_ORDER:
        info = badge_samples[b]
        cur_s = info["cur"]
        m1_s = info["1m"]
        m3_s = info["3m"]

        def fmt_bs(arr: list[tuple[float, float, float]]) -> str:
            if not arr:
                return "<td class='sub'>5거래일 대기</td>"
            avg_r = float(np.mean([x[0] for x in arr]))
            avg_a = float(np.mean([x[1] for x in arr]))
            hit = float(np.mean([x[2] for x in arr]) * 100.0)
            return (
                f"<td><b>{avg_r:+.1f}%</b> <span class='{_cls_val(avg_a)}'>({avg_a:+.1f}%p)</span>"
                f" <span class='sub'>승률 {hit:.0f}% · n={len(arr)}</span></td>"
            )

        b_cls = "b-amb" if b == "증설주의" else "b-blue"
        badge_trs.append(
            f"<tr>"
            f"<td><span class='bd {b_cls}'>{b}</span></td>"
            f"<td>{info['cur_count']}종목</td>"
            f"{fmt_bs(cur_s)}"
            f"{fmt_bs(m1_s)}"
            f"{fmt_bs(m3_s)}"
            f"</tr>"
        )

    template = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>주간 봉인 정합성 검증 대시보드 (Forward Validation)</title>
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
    gap: 10px; flex-wrap: wrap; margin-bottom: 8px;
  }
  h2 { font-size: 13.5px; color: #f3f3f3; margin-bottom: 2px; }
  .meta { font-size: 10px; color: #8b949e; }
  .tabs { display: flex; gap: 5px; flex-wrap: wrap; }
  .tab-btn {
    background: #191919; color: #8b949e; border: 1px solid #303030;
    border-radius: 6px; padding: 5px 9px; font-size: 10.2px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }
  .tab-btn:hover { color: #e6e6e6; border-color: #484f58; }
  .tab-btn.active { background: #16261d; color: #3fb950; border-color: #2ea043; }
  .kpis {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin-bottom: 10px;
  }
  .kpi {
    background: #191919; border: 1px solid #2c2c2c; border-radius: 7px; padding: 7px 10px;
  }
  .kpi-lbl { font-size: 9.5px; color: #8b949e; margin-bottom: 3px; }
  .kpi-val { font-size: 14px; font-weight: 700; color: #f3f3f3; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 9.2px; color: #8b949e; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .section-sub { font-size: 10.3px; font-weight: 700; color: #ffa657; margin: 8px 0 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; margin-bottom: 6px; }
  th, td { padding: 4.5px 5.5px; border-bottom: 1px solid #282828; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; white-space: nowrap; }
  tr:hover { background: #262626; }
  .clip { max-width: 165px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pos { color: #3fb950; font-weight: 700; }
  .neg { color: #f85149; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.2px; }
  .bd { display: inline-block; font-size: 8.8px; padding: 1px 5px; border-radius: 3px; font-weight: 700; margin-right: 2px; }
  .b-grn { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .b-blue { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .b-org { background: #2b2113; color: #ffa657; border: 1px solid #8a5a18; }
  .b-amb { background: #2b2113; color: #e3b341; border: 1px solid #6b4e16; }
  .b-sub { background: #262626; color: #c9d1d9; border: 1px solid #3a3a3a; }
  .note { margin-top: 6px; font-size: 9.4px; color: #8b949e; line-height: 1.45; }
  @media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
<div class="card">
  <div class="header-row">
    <div>
      <h2>주간 봉인 정합성 검증 대시보드 (Zero-Bias Forward Validation)</h2>
      <div class="meta">매주 토요일 Top 25 시그널 영구 봉인 · 익거래일(t+1) 수정종가 진입 기준 vs SPY/QQQ 알파 채점 | Updated: __NOW__</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-perf', this)">트랙별 성적표 &amp; 주간 로그</button>
      <button class="tab-btn" onclick="switchTab('tab-streak', this)">연속 포착 &amp; 동시 포착</button>
      <button class="tab-btn" onclick="switchTab('tab-badge', this)">병목 배지별 성과</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">누적 봉인 주차</div>
      <div class="kpi-val">__N_WEEKS__주</div>
      <div class="kpi-sub">과거 봉인 기록 수정 불가(PIT)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">1-1. 혁신 Top 10 (누적 평균)</div>
      <div class="kpi-val __INNO_C__">__INNO_V__</div>
      <div class="kpi-sub">__INNO_S__</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">1-2. 병목 Top 10 (누적 평균)</div>
      <div class="kpi-val __BN_C__">__BN_V__</div>
      <div class="kpi-sub">__BN_S__</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">양대 트랙 동시 포착</div>
      <div class="kpi-val org">__DUAL_CNT__종목</div>
      <div class="kpi-sub" title="__DUAL_TXT__">__DUAL_TXT__</div>
    </div>
  </div>

  <div id="tab-perf" class="tab-panel active">
    <div class="section-sub">1. 트랙별 기간 확정 성적표 — 평균 수익률 (괄호: SPY 대비 알파 %p · 승률은 SPY 상회 비율)</div>
    <table>
      <thead>
        <tr>
          <th>전략 트랙</th><th>현재 누적 (전체 코호트)</th><th>1M 확정 (21거래일)</th><th>3M 확정 (63거래일)</th><th>6M 확정 (126거래일)</th>
        </tr>
      </thead>
      <tbody>__SUMMARY_TRS__</tbody>
    </table>

    <div class="section-sub">2. 주간 봉인 코호트 로그 (최근 12주 · 매주 Top 10 동일비중 진입 후 현재까지 성과)</div>
    <table>
      <thead>
        <tr>
          <th>봉인일</th><th>진입일(t+1)</th><th>경과</th>
          <th>혁신 Top10 (vs SPY)</th><th>병목 Top10 (vs SPY)</th>
          <th>SPY</th><th>QQQ</th><th>혁신 상위 4</th><th>병목 상위 4</th>
        </tr>
      </thead>
      <tbody>__COHORT_TRS__</tbody>
    </table>
  </div>

  <div id="tab-streak" class="tab-panel">
    <div class="section-sub">최신 봉인 기준 연속 포착 &amp; 양대 트랙 동시 포착 랭킹 (일시적 노이즈 제거 · 지속 주도주 압축)</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>티커</th><th>기업명</th><th>트랙</th><th>최신 순위</th>
          <th>연속 포착</th><th>최초 포착일</th><th>포착 후 수익 (vs SPY)</th><th>병목 배지</th>
        </tr>
      </thead>
      <tbody>__STREAK_TRS__</tbody>
    </table>
  </div>

  <div id="tab-badge" class="tab-panel">
    <div class="section-sub">1-2 병목 대시보드 정량 배지별 사후 성과 (봉인 후 5거래일 이상 경과 표본 누적 · 괄호는 SPY 대비 알파)</div>
    <table>
      <thead>
        <tr>
          <th>병목 신호 배지</th><th>최신 해당 수</th><th>현재 누적 평균 (vs SPY)</th><th>1M 확정 평균 (vs SPY)</th><th>3M 확정 평균 (vs SPY)</th>
        </tr>
      </thead>
      <tbody>__BADGE_TRS__</tbody>
    </table>
  </div>

  <div class="note">
    * <b>검증 원칙:</b> 1주일 단기 등락이 아닌 <b>1M · 3M · 6M 확정 구간의 SPY 대비 알파와 승률</b>로 모델 정합성을 판정합니다. 검증 기간(최소 3~6개월) 동안 스크리너 게이트를 임의로 자주 바꾸지 않아야 과최적화 없는 진짜 실력을 확인할 수 있습니다.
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
        .replace("__N_WEEKS__", str(n_weeks))
        .replace("__INNO_V__", inno_kpi_v)
        .replace("__INNO_S__", inno_kpi_s)
        .replace("__INNO_C__", inno_kpi_c)
        .replace("__BN_V__", bn_kpi_v)
        .replace("__BN_S__", bn_kpi_s)
        .replace("__BN_C__", bn_kpi_c)
        .replace("__DUAL_CNT__", str(len(dual_tickers)))
        .replace("__DUAL_TXT__", html.escape(dual_text))
        .replace("__SUMMARY_TRS__", "".join(summary_trs))
        .replace("__COHORT_TRS__", "".join(cohort_trs))
        .replace("__STREAK_TRS__", "".join(streak_trs))
        .replace("__BADGE_TRS__", "".join(badge_trs))
    )


def main() -> None:
    now_kst = datetime.now(KST)
    today_kst = now_kst.strftime("%Y-%m-%d")
    now_str = now_kst.strftime("%Y-%m-%d %H:%M KST")

    hist = load_history()
    snapshots = hist["snapshots"]

    inno_items = read_snapshot_csv(INNO_CSV, "innovation")
    bn_items = read_snapshot_csv(BN_CSV, "bottleneck")
    if not inno_items and not bn_items:
        raise RuntimeError("봉인할 CSV 파일이 없습니다. 두 스크리너를 먼저 실행해 주세요.")

    signal_us_date = get_latest_us_trading_date()

    # 과거 봉인 주차는 절대 덮어쓰지 않음(PIT 보존). 오늘 날짜 스냅샷만 생성/갱신
    snapshots[today_kst] = {
        "sealed_at_kst": now_str,
        "signal_us_date": signal_us_date,
        "innovation": inno_items,
        "bottleneck": bn_items,
    }
    save_history(hist)
    print(f"[1/3] 주간 스냅샷 봉인 완료: {today_kst} (미국 기준일 {signal_us_date} | 혁신 {len(inno_items)} · 병목 {len(bn_items)})")

    # 전체 봉인 종목 가격 이력 다운로드
    all_tickers = []
    min_sig_date = min(s["signal_us_date"] for s in snapshots.values())
    start_dt = (datetime.strptime(min_sig_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

    for snap in snapshots.values():
        all_tickers.extend(x["ticker"] for x in snap.get("innovation", []))
        all_tickers.extend(x["ticker"] for x in snap.get("bottleneck", []))

    print(f"[2/3] 사후 수익률 검증용 주가 조회 중 (기준일 {start_dt}~ · 고유 {len(set(all_tickers))}종목)...")
    close_df = download_close_matrix(all_tickers, start_dt)

    cohort_rows, agg, badge_samples = evaluate_all_cohorts(snapshots, close_df)
    streak_rows, dual_tickers = compute_streaks(snapshots, close_df)

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(
        build_html_report(cohort_rows, agg, badge_samples, streak_rows, dual_tickers, now_str),
        encoding="utf-8",
    )
    print(f"[3/3] 검증 대시보드 생성 완료: {OUT_HTML.resolve()} (누적 {len(cohort_rows)}주 · 양대트랙 {len(dual_tickers)}종목)")


if __name__ == "__main__":
    main()
