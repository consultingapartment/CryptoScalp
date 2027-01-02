import datetime as dt
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import (
    FUNDING_COLUMNS,
    KLINE_COLUMNS,
    PROJECT_ROOT,
    REPORT_COLUMNS,
    UTC8,
    get_json,
    get_klines_ip_weight,
    load_config,
    read_csv_safe,
    require_bool,
    validate_exact_session_window,
    write_csv_with_headers,
)
from paper_trade_evaluator import evaluate_day
from telegram_notifier import notify_1005_report, notify_error

# ======================================================================
# MODULE 4 (10:05 UTC+8): POINT-IN-TIME COLLECTOR + AUTO EVALUATOR (v3.2.6 Stable)
# Audit fixes vs v3.2.1:
#  1) Funding interval in report binds specifically to the 08:00 settlement
#     (`fr_0800_interval_h`) + all session settlements (`session_settlement_intervals_h`),
#     never silently mixing a later 10:00 interval into the 08:00 report.
#  2) `compute_partial_rv_contiguous_only()` filters strictly to
#     [07:00:00, 10:00:00) UTC+8 for date_str and reports out_of_window_excluded.
# ======================================================================


def is_in_session_funding_window(f_ms: int, win_start_ms: int, win_end_ms: int) -> bool:
    return win_start_ms <= f_ms < win_end_ms


def compute_session_rv_3h(
    kdf: pd.DataFrame,
    date_str: str,
    interval: str = "5m",
) -> float:
    if not validate_exact_session_window(kdf, date_str, interval):
        return float("nan")

    s = kdf.sort_values("open_time_utc_ms")
    o1 = float(s["open"].iloc[0])
    closes = s["close"].astype(float).values
    if o1 <= 0 or np.any(closes <= 0):
        return float("nan")

    first_ret = np.log(closes[0] / o1)
    cc_rets = np.log(closes[1:] / closes[:-1])
    total_sq = (first_ret ** 2) + float(np.sum(cc_rets ** 2))
    return round(float(np.sqrt(total_sq) * 100.0), 4)


def compute_partial_rv_contiguous_only(
    kdf: pd.DataFrame,
    date_str: str,
    step_ms: int = 300_000,
) -> tuple[float, int, int]:
    """
    Diagnostic partial RV strictly filtered to [07:00:00, 10:00:00) UTC+8 for date_str:
      - Excludes any bar outside [07:00, 10:00) and reports out_of_window_excluded
      - Rejects duplicate timestamps -> (NaN, -1, out_of_window_excluded)
      - Computes returns ONLY over contiguous segments (no cross-gap returns)
      - Returns (rv_pct, gap_count, out_of_window_excluded).
    """
    if kdf is None or kdf.empty or "open_time_utc_ms" not in kdf.columns:
        return float("nan"), 0, 0

    win_start_ms = int(dt.datetime.fromisoformat(f"{date_str}T07:00:00+08:00").timestamp() * 1000)
    win_end_ms = int(dt.datetime.fromisoformat(f"{date_str}T10:00:00+08:00").timestamp() * 1000)

    ts_all = kdf["open_time_utc_ms"].astype("int64")
    in_mask = (ts_all >= win_start_ms) & (ts_all < win_end_ms)
    out_of_window = int((~in_mask).sum())
    s_in = kdf.loc[in_mask].copy()
    if s_in.empty:
        return float("nan"), 0, out_of_window

    ts_in = s_in["open_time_utc_ms"].astype("int64").tolist()
    if len(ts_in) != len(set(ts_in)):
        return float("nan"), -1, out_of_window

    s = s_in.sort_values("open_time_utc_ms").reset_index(drop=True)
    opens = s["open"].astype(float).values
    closes = s["close"].astype(float).values
    ts = s["open_time_utc_ms"].astype("int64").values
    if np.any(opens <= 0) or np.any(closes <= 0):
        return float("nan"), 0, out_of_window

    sq_sum = 0.0
    gap_count = 0
    for i in range(len(s)):
        if i == 0:
            r = np.log(closes[i] / opens[i])
        elif int(ts[i] - ts[i - 1]) == step_ms:
            r = np.log(closes[i] / closes[i - 1])
        else:
            gap_count += 1
            r = np.log(closes[i] / opens[i])
        sq_sum += float(r ** 2)

    return round(float(np.sqrt(sq_sum) * 100.0), 4), gap_count, out_of_window


def get_window_kline_limit(interval: str) -> int:
    if interval == "5m":
        return 50   # weight=1 ([1, 100))
    if interval == "1m":
        return 180  # weight=2 ([100, 500))
    raise ValueError(f"Unsupported interval: {interval}")


def fetch_window_klines(
    symbol: str,
    date_str: str,
    cfg: dict[str, Any],
    interval: str = "5m",
) -> list[dict[str, Any]]:
    cc = cfg["collector_1005"]
    start_ms = int(dt.datetime.fromisoformat(f"{date_str}T{cc['window_start_ub']}+08:00").timestamp() * 1000)
    end_ms = int(dt.datetime.fromisoformat(f"{date_str}T{cc['window_end_ub']}+08:00").timestamp() * 1000) - 1
    limit = get_window_kline_limit(interval)
    _ = get_klines_ip_weight(limit)

    raw = get_json(
        "/fapi/v1/klines",
        {"symbol": symbol, "interval": interval, "startTime": start_ms, "endTime": end_ms, "limit": limit},
        cfg=cfg,
    )
    rows = []
    for k in raw:
        open_ms = int(k[0])
        local_dt = dt.datetime.fromtimestamp(open_ms / 1000.0, tz=UTC8)
        vol, qvol = float(k[5]), float(k[7])
        buy_base, buy_quote = float(k[9]), float(k[10])
        rows.append({
            "date": date_str,
            "symbol": symbol,
            "interval": interval,
            "local_time_ub": local_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "time_slot": local_dt.strftime("%H:%M"),
            "open_time_utc_ms": open_ms,
            "close_time_utc_ms": int(k[6]),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume_base": vol,
            "volume_usdt": qvol,
            "trades": int(k[8]),
            "delta_usdt": round(2.0 * buy_quote - qvol, 2),
            "taker_buy_ratio_pct": round((buy_base / vol * 100.0) if vol else 50.0, 4),
        })
    return rows


def fetch_funding_history_48h(symbol: str, date_str: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cc = cfg["collector_1005"]
    win_start_ms = int(dt.datetime.fromisoformat(f"{date_str}T{cc['window_start_ub']}+08:00").timestamp() * 1000)
    win_end_ms = int(dt.datetime.fromisoformat(f"{date_str}T{cc['window_end_ub']}+08:00").timestamp() * 1000)
    fetch_end_ms = win_end_ms + 5 * 60_000
    fetch_start_ms = fetch_end_ms - int(cc["funding_lookback_hours"]) * 3_600_000

    raw = get_json(
        "/fapi/v1/fundingRate",
        {"symbol": symbol, "startTime": fetch_start_ms, "endTime": fetch_end_ms, "limit": 100},
        cfg=cfg,
    )
    rows = []
    prev_ms = None
    for f in raw:
        f_ms = int(f["fundingTime"])
        interval_h = round((f_ms - prev_ms) / 3_600_000.0, 1) if prev_ms is not None else np.nan
        prev_ms = f_ms
        local_dt = dt.datetime.fromtimestamp(f_ms / 1000.0, tz=UTC8)
        rows.append({
            "date": date_str,
            "symbol": symbol,
            "funding_time_ub": local_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "funding_time_utc_ms": f_ms,
            "funding_rate_pct": round(float(f["fundingRate"]) * 100.0, 6),
            "mark_price": float(f["markPrice"]) if f.get("markPrice") else np.nan,
            "actual_interval_h": interval_h,
            "in_0700_1000_window": is_in_session_funding_window(f_ms, win_start_ms, win_end_ms),
        })
    return rows


def build_symbol_report_row(
    date_str: str,
    srow: pd.Series,
    k5_rows: list[dict[str, Any]],
    k1_rows: list[dict[str, Any]],
    f_rows: list[dict[str, Any]],
    cc_cfg: dict[str, Any],
) -> dict[str, Any]:
    expected_5m = int(cc_cfg.get("expected_5m_bars", 36))
    expected_1m = int(cc_cfg.get("expected_1m_bars", 180))
    fetch_1m = require_bool("collector_1005.fetch_1m_klines", cc_cfg.get("fetch_1m_klines", True))

    win_f = [x for x in f_rows if x["in_0700_1000_window"]]
    settled_times = ",".join(x["funding_time_ub"][11:16] for x in win_f) or "none"
    total_win_fr = round(sum(x["funding_rate_pct"] for x in win_f), 5)

    # Risk #2 Fix: Bind interval specifically to the 08:00 settlement & session settlements!
    f08 = [x for x in win_f if x["funding_time_ub"][11:16] == "08:00"]
    fr_0800 = f08[0]["funding_rate_pct"] if f08 else np.nan
    fr_0800_int = f08[0]["actual_interval_h"] if (f08 and pd.notna(f08[0].get("actual_interval_h"))) else np.nan
    sess_ints_list = [
        f"{x['funding_time_ub'][11:16]}={float(x['actual_interval_h']):.1f}"
        for x in win_f if pd.notna(x.get("actual_interval_h"))
    ]
    session_settlement_intervals = ",".join(sess_ints_list) or "none"
    valid_48h_ints = [x["actual_interval_h"] for x in f_rows if pd.notna(x.get("actual_interval_h"))]
    latest_48h_int = valid_48h_ints[-1] if valid_48h_ints else np.nan

    k5_df = pd.DataFrame(k5_rows) if k5_rows else pd.DataFrame(columns=KLINE_COLUMNS)
    k1_df = pd.DataFrame(k1_rows) if k1_rows else pd.DataFrame(columns=KLINE_COLUMNS)

    n_5m, n_1m = len(k5_df), len(k1_df)
    dup_5m = n_5m != k5_df["open_time_utc_ms"].nunique() if n_5m > 0 else False
    dup_1m = n_1m != k1_df["open_time_utc_ms"].nunique() if n_1m > 0 else False

    exact_5m = validate_exact_session_window(k5_df, date_str, "5m")
    exact_1m = validate_exact_session_window(k1_df, date_str, "1m")

    cov_5m = round((n_5m / expected_5m) * 100.0, 2) if expected_5m > 0 else 0.0
    cov_1m = round((n_1m / expected_1m) * 100.0, 2) if expected_1m > 0 else 0.0

    if fetch_1m:
        if exact_1m and exact_5m:
            data_status, incomplete, rec_res = "COMPLETE_1M_AND_5M", False, "1m"
        elif exact_5m and not exact_1m:
            data_status, incomplete, rec_res = "COMPLETE_5M_INCOMPLETE_1M", True, "5m"
        elif exact_1m and not exact_5m:
            data_status, incomplete, rec_res = "COMPLETE_1M_INCOMPLETE_5M", True, "1m"
        else:
            data_status, incomplete, rec_res = "INCOMPLETE_DATA", True, "NONE"
    else:
        if exact_5m:
            data_status, incomplete, rec_res = "COMPLETE_5M_ONLY", False, "5m"
        else:
            data_status, incomplete, rec_res = "INCOMPLETE_DATA", True, "NONE"

    rv_3h_5m = compute_session_rv_3h(k5_df, date_str, "5m")
    rv_3h_1m = compute_session_rv_3h(k1_df, date_str, "1m")
    if pd.isna(rv_3h_5m) and n_5m > 0:
        partial_rv, partial_gaps, out_win_excl = compute_partial_rv_contiguous_only(k5_df, date_str, step_ms=300_000)
    else:
        partial_rv, partial_gaps, out_win_excl = np.nan, 0, 0

    row: dict[str, Any] = {
        "date": date_str,
        "rank_0600": int(srow["rank"]),
        "symbol": str(srow["symbol"]),
        "top_candidate": bool(srow.get("is_top_candidate", False)),
        "data_status": data_status,
        "incomplete_data": bool(incomplete),
        "recommended_eval_resolution": rec_res,
        "bars_5m_fetched": n_5m,
        "bars_5m_expected": expected_5m,
        "data_coverage_5m_pct": cov_5m,
        "bars_5m_exact_window": exact_5m,
        "bars_5m_has_duplicates": dup_5m,
        "bars_1m_fetched": n_1m,
        "bars_1m_expected": expected_1m,
        "data_coverage_1m_pct": cov_1m,
        "bars_1m_exact_window": exact_1m,
        "bars_1m_has_duplicates": dup_1m,
        "fr_0800_interval_h": fr_0800_int,
        "session_settlement_intervals_h": session_settlement_intervals,
        "latest_48h_interval_h": latest_48h_int,
        "settlements_07_10": settled_times,
        "fr_0800_pct": fr_0800,
        "total_fr_07_10_pct": total_win_fr,
        "pre_0730_0800_pct": np.nan,
        "post_0800_5m_pct": np.nan,
        "post_0800_10m_pct": np.nan,
        "vol_spike_0800x": np.nan,
        "sess_rv_3h_5m_complete_pct": rv_3h_5m,
        "sess_rv_3h_1m_complete_pct": rv_3h_1m,
        "sess_rv_5m_partial_contiguous_pct": partial_rv,
        "sess_rv_5m_partial_gap_count": partial_gaps,
        "sess_rv_5m_out_of_window_excluded": out_win_excl,
        "sess_ret_pct": np.nan,
        "sess_rng_pct": np.nan,
    }

    if n_5m > 0 and not dup_5m:
        k_idx = k5_df.sort_values("open_time_utc_ms").set_index("time_slot")
        row["sess_ret_pct"] = round((k_idx["close"].iloc[-1] / k_idx["open"].iloc[0] - 1.0) * 100.0, 3)
        row["sess_rng_pct"] = round((k_idx["high"].max() / k_idx["low"].min() - 1.0) * 100.0, 3)
        if {"07:30", "07:55", "08:00", "08:05"}.issubset(k_idx.index):
            row["pre_0730_0800_pct"] = round((k_idx.loc["07:55", "close"] / k_idx.loc["07:30", "open"] - 1.0) * 100.0, 3)
            row["post_0800_5m_pct"] = round((k_idx.loc["08:00", "close"] / k_idx.loc["08:00", "open"] - 1.0) * 100.0, 3)
            row["post_0800_10m_pct"] = round((k_idx.loc["08:05", "close"] / k_idx.loc["08:00", "open"] - 1.0) * 100.0, 3)
            v755 = float(k_idx.loc["07:55", "volume_usdt"])
            row["vol_spike_0800x"] = round(float(k_idx.loc["08:00", "volume_usdt"]) / v755, 2) if v755 > 0 else np.nan
    return row


def run_1005_collector(target_date: str | None = None, base_dir: Path = PROJECT_ROOT) -> None:
    cfg = load_config()
    cc = cfg["collector_1005"]
    pause = cfg["api"]["request_pause_sec"]
    date_str = target_date or dt.datetime.now(UTC8).strftime("%Y-%m-%d")

    snap = read_csv_safe(base_dir / "data" / "snapshots" / f"snapshot_{date_str}.csv")
    if snap.empty:
        write_csv_with_headers(pd.DataFrame(), base_dir / "data" / "klines" / f"klines_{date_str}.csv", KLINE_COLUMNS)
        write_csv_with_headers(pd.DataFrame(), base_dir / "data" / "klines_1m" / f"klines_1m_{date_str}.csv", KLINE_COLUMNS)
        write_csv_with_headers(pd.DataFrame(), base_dir / "data" / "funding" / f"funding_{date_str}.csv", FUNDING_COLUMNS)
        write_csv_with_headers(pd.DataFrame(), base_dir / "data" / "reports" / f"report_{date_str}.csv", REPORT_COLUMNS)
        eval_df = evaluate_day(date_str, base_dir=base_dir)
        cum_df = read_csv_safe(base_dir / "data" / "reports" / "cumulative_strategy_summary.csv")
        notify_1005_report(date_str, pd.DataFrame(columns=REPORT_COLUMNS), eval_df, cum_df, cfg=cfg)
        return

    all_k5, all_k1, all_fund, summary = [], [], [], []
    fetch_1m = require_bool("collector_1005.fetch_1m_klines", cc.get("fetch_1m_klines", True))

    for _, srow in snap.iterrows():
        sym = str(srow["symbol"])
        k5 = fetch_window_klines(sym, date_str, cfg, interval="5m")
        k1 = fetch_window_klines(sym, date_str, cfg, interval="1m") if fetch_1m else []
        fr = fetch_funding_history_48h(sym, date_str, cfg)
        all_k5.extend(k5)
        all_k1.extend(k1)
        all_fund.extend(fr)
        summary.append(build_symbol_report_row(date_str, srow, k5, k1, fr, cc))
        time.sleep(pause)

    write_csv_with_headers(pd.DataFrame(all_k5), base_dir / "data" / "klines" / f"klines_{date_str}.csv", KLINE_COLUMNS)
    write_csv_with_headers(pd.DataFrame(all_k1), base_dir / "data" / "klines_1m" / f"klines_1m_{date_str}.csv", KLINE_COLUMNS)
    write_csv_with_headers(pd.DataFrame(all_fund), base_dir / "data" / "funding" / f"funding_{date_str}.csv", FUNDING_COLUMNS)
    write_csv_with_headers(pd.DataFrame(summary), base_dir / "data" / "reports" / f"report_{date_str}.csv", REPORT_COLUMNS)

    eval_df = evaluate_day(date_str, base_dir=base_dir)
    cum_df = read_csv_safe(base_dir / "data" / "reports" / "cumulative_strategy_summary.csv")
    notify_1005_report(date_str, pd.DataFrame(summary), eval_df, cum_df, cfg=cfg)


if __name__ == "__main__":
    try:
        run_1005_collector()
    except Exception as exc:
        notify_error("collect_1005", str(exc))
        raise
