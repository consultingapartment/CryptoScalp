import datetime as dt
import time
from typing import Any

import numpy as np
import pandas as pd

from common import (
    PROJECT_ROOT,
    SNAPSHOT_COLUMNS,
    STAGE2_COLUMNS,
    UTC8,
    get_json,
    load_config,
    measure_rpi_depth,
    evaluate_timestamp_freshness,
    measure_standard_depth,
    require_bool,
    write_csv_with_headers,
)
from ma_context import validate_closed_klines
from telegram_notifier import notify_0600_snapshot, notify_error

# ======================================================================
# MODULE 1 (06:00 UTC+8): POINT-IN-TIME SCANNER (v3.2.6 Stable)
# Audit fixes:
#  1) Bar continuity check (exact 300,000ms spacing across all 13 bars)
#  2) Exact 60m dual RV: 12 CC returns + 12 OC returns
#  3) Separate features: norm_max_bar_range_15m AND norm_abs_net_15m_move
#  4) Full PIT timestamps: scan_start_server_ms, scan_end_server_ms,
#     stage1_server_ms, book_time_ms, depth E/T/lastUpdateId & freshness
#  5) RPI (/fapi/v1/rpiDepth, limit=1000, weight=20) queried ONLY on final
#     snapshot (<=10) or primary candidates (<=3), never on all 40 union coins
# ======================================================================


def compute_dual_realized_vol(
    closed_bars: list[list[Any]],
    server_ms: int | None = None,
) -> dict[str, Any]:
    """
    Requires >=13 strictly closed, CONTIGUOUS, PIT-validated 5m bars (exact 300,000ms step).
    - Validates open_time alignment, exact close_time, OHLC consistency, volume & non-NaN values
      via ma_context.validate_closed_klines().
    - Close-Close RV uses 13 closes -> 12 returns (exact 60m)
    - Open-Close RV uses ONLY last 12 bars -> 12 returns (exact 60m)
    """
    if not closed_bars or len(closed_bars) < 13:
        return {}

    bars_13 = closed_bars[-13:]
    try:
        validate_closed_klines(
            bars_13,
            server_ms=server_ms,
            tf_label="scan_0600:5m",
            allow_empty=False,
            expected_interval_ms=300_000,
            enforce_continuity=True,
            min_fields=8,
            validate_volume=True,
        )
    except ValueError:
        return {}

    bars_12 = bars_13[1:]  # Exact last 12 closed bars = 60 minutes

    closes_13 = np.array([float(k[4]) for k in bars_13], dtype=float)
    opens_12 = np.array([float(k[1]) for k in bars_12], dtype=float)
    highs_12 = np.array([float(k[2]) for k in bars_12], dtype=float)
    lows_12 = np.array([float(k[3]) for k in bars_12], dtype=float)
    closes_12 = np.array([float(k[4]) for k in bars_12], dtype=float)
    qvols_12 = np.array([float(k[7]) for k in bars_12], dtype=float)

    if np.any(closes_13 <= 0) or np.any(opens_12 <= 0):
        return {}

    cc_log_rets = np.log(closes_13[1:] / closes_13[:-1])   # 12 returns
    oc_log_rets = np.log(closes_12 / opens_12)             # 12 returns

    rv_1h_cc_pct = float(np.sqrt(np.sum(cc_log_rets ** 2)) * 100.0)
    rv_1h_oc_pct = float(np.sqrt(np.sum(oc_log_rets ** 2)) * 100.0)
    bar_ranges_pct = (highs_12 - lows_12) / opens_12 * 100.0
    net_15m = float((closes_12[-1] / opens_12[-3] - 1.0) * 100.0)

    return {
        "closed_bars_used_cc": len(cc_log_rets),
        "closed_bars_used_oc": len(oc_log_rets),
        "rv_1h_cc_pct": round(rv_1h_cc_pct, 4),
        "rv_1h_oc_pct": round(rv_1h_oc_pct, 4),
        "rv_cc_oc_diff_pct": round(rv_1h_cc_pct - rv_1h_oc_pct, 4),
        "mean_5m_range_1h_pct": round(float(np.mean(bar_ranges_pct)), 4),
        "max_5m_range_15m_pct": round(float(np.max(bar_ranges_pct[-3:])), 4),
        "last_5m_abs_move_pct": round(float(abs(cc_log_rets[-1]) * 100.0), 4),
        "net_15m_move_pct": round(net_15m, 4),
        "abs_net_15m_move_pct": round(abs(net_15m), 4),
        "median_5m_vol_usdt": round(float(np.median(qvols_12)), 2),
        "last_15m_avg_vol_usdt": round(float(np.mean(qvols_12[-3:])), 2),
    }


def evaluate_scanner_depth_gate(
    std_d: dict[str, Any],
    min_depth_req: float,
    require_full_band: bool = False,
) -> bool:
    """
    Evaluate 06:00 order-book depth gate.
    - When require_full_band=True: requires BOTH std_depth_band_fully_covered and depth >= min_depth_req.
    - When require_full_band=False (default, matches pre_entry_gate.py): passes if depth >= min_depth_req
      even when 1,000 levels on a deep book (e.g. BTC/ETH) fill inside a narrower band than ±0.10%.
    """
    req_full = require_bool("scanner_0600.require_depth_band_fully_covered", require_full_band)
    min_side = float(std_d.get("std_min_side_depth_usdt", 0.0))
    covered = bool(std_d.get("std_depth_band_fully_covered", False))
    if not np.isfinite(min_side) or min_side < min_depth_req:
        return False
    if req_full and not covered:
        return False
    return True


def build_range_rv_union(
    all_with_rv: list[dict[str, Any]],
    top_range_n: int = 25,
    top_rv_n: int = 15,
    max_union: int = 40,
) -> list[dict[str, Any]]:
    """Union(Top 25 by 24h Range, Top 15 by 1h RV_CC over ALL Stage-1 perpetuals) -> <= 40."""
    by_range = sorted(all_with_rv, key=lambda x: x["range_24h_pct"], reverse=True)[:top_range_n]
    by_rv = sorted(all_with_rv, key=lambda x: x["rv_1h_cc_pct"], reverse=True)[:top_rv_n]

    seen: set[str] = set()
    union: list[dict[str, Any]] = []
    for pool in (by_range, by_rv):
        for row in pool:
            if row["symbol"] not in seen:
                seen.add(row["symbol"])
                union.append(row)
    return union[:max_union]


def add_normalized_scores(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Cross-sectional percentile normalization (0..1) with accurate feature names."""
    if df.empty:
        return df
    df = df.copy()
    df["norm_rv_1h_cc"] = df["rv_1h_cc_pct"].rank(pct=True).round(4)
    df["norm_max_bar_range_15m"] = df["max_5m_range_15m_pct"].rank(pct=True).round(4)
    df["norm_abs_net_15m_move"] = df["abs_net_15m_move_pct"].rank(pct=True).round(4)
    df["norm_range_24h"] = df["range_24h_pct"].rank(pct=True).round(4)
    df["activity_score_norm"] = (
        weights["rv_1h_cc"] * df["norm_rv_1h_cc"]
        + weights["max_bar_range_15m"] * df["norm_max_bar_range_15m"]
        + weights["abs_net_15m_move"] * df["norm_abs_net_15m_move"]
        + weights["range_24h"] * df["norm_range_24h"]
    ).round(4)
    return df


def run_0600_scanner() -> pd.DataFrame:
    cfg = load_config()
    sc = cfg["scanner_0600"]
    api_cfg = cfg["api"]
    pause = api_cfg["request_pause_sec"]
    max_book_age_ms = int(api_cfg.get("max_book_age_ms", 2000))

    scan_start_server_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])
    start_ub = dt.datetime.fromtimestamp(scan_start_server_ms / 1000.0, tz=UTC8)
    date_str = start_ub.strftime("%Y-%m-%d")
    start_ts_str = start_ub.strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{start_ts_str} UTC+8] Stage 1: Bulk Binance Futures endpoints татаж байна...")
    ex_info = get_json("/fapi/v1/exchangeInfo", cfg=cfg)
    tickers = get_json("/fapi/v1/ticker/24hr", cfg=cfg)
    premiums = get_json("/fapi/v1/premiumIndex", cfg=cfg)
    funding_infos = get_json("/fapi/v1/fundingInfo", cfg=cfg)
    books = get_json("/fapi/v1/ticker/bookTicker", cfg=cfg)
    stage1_server_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])

    eligible = [
        s["symbol"]
        for s in ex_info["symbols"]
        if s["status"] == "TRADING"
        and s["contractType"] == "PERPETUAL"
        and s["quoteAsset"] == "USDT"
        and s["marginAsset"] == "USDT"
    ]

    t_map = {x["symbol"]: x for x in tickers}
    p_map = {x["symbol"]: x for x in premiums}
    b_map = {x["symbol"]: x for x in books}
    fi_map = {x["symbol"]: x for x in funding_infos}

    stage1_rows: list[dict[str, Any]] = []
    for sym in eligible:
        t, p, b = t_map.get(sym), p_map.get(sym), b_map.get(sym)
        if not (t and p and b):
            continue
        o, h, l, c = float(t["openPrice"]), float(t["highPrice"]), float(t["lowPrice"]), float(t["lastPrice"])
        qvol = float(t["quoteVolume"])
        bid, ask = float(b["bidPrice"]), float(b["askPrice"])
        if not (o > 0 and h > l > 0 and bid > 0 and ask >= bid):
            continue

        spread_pct = (ask - bid) / bid * 100.0
        if qvol < sc["min_quote_volume_24h_usdt"] or spread_pct > sc["max_spread_pct"]:
            continue

        book_time_ms = int(b["time"]) if b.get("time") is not None else None
        book_fresh = evaluate_timestamp_freshness(book_time_ms, stage1_server_ms, max_book_age_ms)
        fi = fi_map.get(sym)

        stage1_rows.append({
            "snapshot_date": date_str,
            "scan_start_ub": start_ts_str,
            "scan_start_server_ms": scan_start_server_ms,
            "stage1_server_ms": stage1_server_ms,
            "symbol": sym,
            "last_price": c,
            "mid_price": round((bid + ask) / 2.0, 8),
            "range_24h_pct": round((h - l) / o * 100.0, 3),
            "change_24h_pct": round(float(t["priceChangePercent"]), 3),
            "pos_in_range_pct": round((c - l) / (h - l) * 100.0, 2),
            "quote_vol_24h_m": round(qvol / 1e6, 2),
            "spread_pct": round(spread_pct, 4),
            "book_time_ms": book_time_ms,
            "book_age_ms": book_fresh["age_ms"],
            "book_freshness_status": book_fresh["freshness_status"],
            "book_is_fresh": book_fresh["is_fresh"],
            "last_funding_rate_pct": round(float(p["lastFundingRate"]) * 100.0, 4),
            "funding_interval_h": int(fi["fundingIntervalHours"]) if fi else 8,
            "funding_interval_adjusted": bool(fi),
            "next_funding_ub": dt.datetime.fromtimestamp(
                int(p["nextFundingTime"]) / 1000.0, tz=UTC8
            ).strftime("%H:%M"),
        })

    print(f"Stage 1 тэнцсэн: {len(stage1_rows)} гэрээ -> Бүгд дээр 1h RV тооцож байна...")

    # Stage 2A: Compute exact 60m contiguous RV across ALL Stage-1 liquidity-eligible contracts
    all_with_rv: list[dict[str, Any]] = []
    for row in stage1_rows:
        raw_k = get_json("/fapi/v1/klines", {"symbol": row["symbol"], "interval": "5m", "limit": 15}, cfg=cfg)
        closed = [k for k in raw_k if isinstance(k, (list, tuple)) and len(k) >= 8 and int(k[6]) < stage1_server_ms]
        act = compute_dual_realized_vol(closed, server_ms=stage1_server_ms)
        if not act:
            continue
        all_with_rv.append({**row, **act})
        time.sleep(pause * 0.4)

    union_candidates = build_range_rv_union(
        all_with_rv,
        top_range_n=sc["pool_top_24h_range"],
        top_rv_n=sc["pool_top_1h_rv"],
        max_union=sc["max_union_size"],
    )
    print(f"Stage 2B Union (<= {sc['max_union_size']}): {len(union_candidates)} койн -> Standard /depth шалгаж байна...")

    min_depth_req = sc["planned_position_usdt"] * sc["min_depth_to_pos_ratio"]
    require_full_band = require_bool("scanner_0600.require_depth_band_fully_covered", sc.get("require_depth_band_fully_covered", False))
    enriched: list[dict[str, Any]] = []
    for row in union_candidates:
        std_d = measure_standard_depth(
            row["symbol"], row["mid_price"], sc["depth_band_pct"],
            server_time_ms=None, max_book_age_ms=max_book_age_ms, cfg=cfg,
        )
        # Fetch serverTime AFTER depth response so valid book T <= serverTime (no artificial negative age)
        post_depth_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])
        ref_d_ts = std_d["depth_transaction_time"] if std_d["depth_transaction_time"] is not None else std_d["depth_event_time"]
        d_fresh = evaluate_timestamp_freshness(int(ref_d_ts) if ref_d_ts is not None else None, post_depth_ms, max_book_age_ms)
        std_d["depth_age_ms"] = d_fresh["age_ms"]
        std_d["depth_clock_skew_ms"] = d_fresh["clock_skew_ms"]
        std_d["depth_freshness_status"] = d_fresh["freshness_status"]
        std_d["depth_is_fresh"] = d_fresh["is_fresh"]
        passes_depth = evaluate_scanner_depth_gate(std_d, min_depth_req, require_full_band=require_full_band)
        passes_5m_vol = row["median_5m_vol_usdt"] >= sc["min_median_5m_vol_usdt"]
        passes_freshness = bool(std_d["depth_is_fresh"] and row["book_is_fresh"])
        passes_gate = passes_depth and passes_5m_vol and passes_freshness

        is_primary = (
            passes_gate
            and sc["primary_range_pos_min"] <= row["pos_in_range_pct"] <= sc["primary_range_pos_max"]
            and abs(row["last_funding_rate_pct"]) < sc["primary_max_abs_funding_pct"]
        )

        enriched.append({
            **row,
            **std_d,
            "depth_to_pos_ratio": round(std_d["std_min_side_depth_usdt"] / sc["planned_position_usdt"], 2),
            "passes_depth": passes_depth,
            "passes_5m_vol": passes_5m_vol,
            "passes_freshness": passes_freshness,
            "passes_liquidity_gate": passes_gate,
            "is_primary_eligible": is_primary,
        })
        time.sleep(pause)

    scan_end_server_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])
    end_ts_str = dt.datetime.fromtimestamp(scan_end_server_ms / 1000.0, tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    scan_dur_ms = scan_end_server_ms - scan_start_server_ms

    for rec in enriched:
        rec["scan_end_ub"] = end_ts_str
        rec["scan_end_server_ms"] = scan_end_server_ms
        rec["scan_duration_ms"] = scan_dur_ms

    df_stage2 = add_normalized_scores(pd.DataFrame(enriched), sc["score_weights"])
    write_csv_with_headers(df_stage2, PROJECT_ROOT / "data" / "debug_stage2" / f"stage2_{date_str}.csv", STAGE2_COLUMNS)

    snap_path = PROJECT_ROOT / "data" / "snapshots" / f"snapshot_{date_str}.csv"
    if df_stage2.empty:
        write_csv_with_headers(pd.DataFrame(), snap_path, SNAPSHOT_COLUMNS)
        print(f"[{date_str}] Stage 2 хоосон -> NO-TRADE snapshot (header-тэй).")
        notify_0600_snapshot(date_str, pd.DataFrame(columns=SNAPSHOT_COLUMNS), scan_dur_ms, 0, cfg=cfg)
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    df_tradable = (
        df_stage2[df_stage2["passes_liquidity_gate"]]
        .sort_values("activity_score_norm", ascending=False)
        .head(sc["max_snapshot_coins"])
        .copy()
    )

    if df_tradable.empty:
        write_csv_with_headers(pd.DataFrame(), snap_path, SNAPSHOT_COLUMNS)
        print(f"[{date_str}] Шүүлтэд тэнцсэн койн 0 -> NO-TRADE snapshot (header-тэй).")
        notify_0600_snapshot(date_str, pd.DataFrame(columns=SNAPSHOT_COLUMNS), scan_dur_ms, len(df_stage2), cfg=cfg)
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    df_tradable.insert(0, "rank", range(1, len(df_tradable) + 1))
    prim_syms = (
        df_tradable[df_tradable["is_primary_eligible"]]
        .head(sc["primary_candidates"])["symbol"]
        .tolist()
    )
    df_tradable["is_top_candidate"] = df_tradable["symbol"].isin(prim_syms)

    # Query /fapi/v1/rpiDepth (limit=1000, weight=20) ONLY on final snapshot or primary candidates
    rpi_scope = api_cfg.get("rpi_scope", "final_snapshot")
    rpi_rows = []
    for _, trow in df_tradable.iterrows():
        enable_rpi = require_bool("api.enable_rpi_depth", api_cfg.get("enable_rpi_depth", True))
        should_query_rpi = (
            enable_rpi
            and (
                rpi_scope == "final_snapshot"
                or (rpi_scope == "primary_only" and bool(trow["is_top_candidate"]))
            )
        )
        if should_query_rpi:
            rpi_rows.append(measure_rpi_depth(str(trow["symbol"]), float(trow["mid_price"]), sc["depth_band_pct"], cfg=cfg))
            time.sleep(pause)
        else:
            rpi_rows.append({
                "rpi_available": False, "rpi_limit_used": None,
                "rpi_bid_depth_10bps_usdt": None, "rpi_ask_depth_10bps_usdt": None,
                "rpi_min_side_depth_usdt": None, "rpi_error": "skipped_by_rpi_scope",
            })

    rpi_df = pd.DataFrame(rpi_rows, index=df_tradable.index)
    df_tradable = pd.concat([df_tradable, rpi_df], axis=1)
    write_csv_with_headers(df_tradable, snap_path, SNAPSHOT_COLUMNS)

    print(f"\n=== 06:00 POINT-IN-TIME SNAPSHOT ({date_str}) — Duration: {scan_dur_ms}ms | Тэнцсэн: {len(df_tradable)}/{len(df_stage2)} ===")
    print(df_tradable[["rank", "symbol", "is_top_candidate", "rv_1h_cc_pct", "abs_net_15m_move_pct",
                       "activity_score_norm", "std_min_side_depth_usdt", "rpi_min_side_depth_usdt", "depth_age_ms"]].to_string(index=False))
    notify_0600_snapshot(date_str, df_tradable, scan_dur_ms, len(df_stage2), cfg=cfg)
    return df_tradable


if __name__ == "__main__":
    try:
        run_0600_scanner()
    except Exception as exc:
        notify_error("scan_0600", str(exc))
        raise
