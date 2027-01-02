import datetime as dt
from typing import Any

import numpy as np

from common import PROJECT_ROOT, SIGNAL_COLUMNS, UTC8, get_json, load_config, read_csv_safe
from ma_context import calc_bollinger_z, calc_ma, evaluate_ma_context
from pre_entry_gate import log_paper_signal
from telegram_notifier import notify_error, notify_signals

# ======================================================================
# MODULE 2 (07:00-09:45 UTC+8): RULE-BASED SIGNAL GENERATOR (v3.2.5)
# Updates over v3.2.4 (100% compatible with SQLite dedup, Telegram & tests):
#  1) Multi-timeframe MA context (15m MA9/29 + 5m MA9/29/99) in Tag/Shadow
#     mode by default, plus strong-trend guard for POST_0800_DRIFT_FADE.
#  2) INTRADAY_IMPULSE_MOMENTUM opens at 07:05 (configurable) with climax
#     wick & Bollinger stretch guards to avoid chasing exhaustion candles.
#  3) New Rule D: MA_PULLBACK_REJECTION catches clean trend-continuation
#     rejections off the 5m MA9..MA29 ribbon in the direction of MA99.
#  4) Per-setup TP/SL/hold overrides + concise cycle logging when 0 signals.
# ======================================================================


def evaluate_post_0800_drift_fade(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str, int | None]:
    """
    Fades moderate 07:30-07:55 pre-funding drift right after 08:00 UTC+8.
    Returns (side, meta, trigger_bar_open_ms) anchored to the exact 07:55 bar
    so cron delays (08:00..08:15) never miss OR duplicate the setup.
    """
    w_start = str(rule_cfg.get("fade_window_start_ub", "08:00"))
    w_end = str(rule_cfg.get("fade_window_end_ub", "08:15"))
    if not rule_cfg.get("enabled", True) or not (w_start <= slot_ub <= w_end) or len(closed_bars) < 6:
        return None, "", None

    target_slots = ["07:30", "07:35", "07:40", "07:45", "07:50", "07:55"]
    by_slot: dict[str, list[Any]] = {}
    for k in closed_bars:
        k_slot = dt.datetime.fromtimestamp(int(k[0]) / 1000.0, tz=UTC8).strftime("%H:%M")
        by_slot[k_slot] = k

    if not all(s in by_slot for s in target_slots):
        return None, "", None

    bars_6 = [by_slot[s] for s in target_slots]
    times = [int(k[0]) for k in bars_6]
    if any(times[i] - times[i - 1] != 300_000 for i in range(1, 6)):
        return None, "", None

    open_0730 = float(bars_6[0][1])
    close_0755 = float(bars_6[-1][4])
    bar_0755_open_ms = int(bars_6[-1][0])
    if open_0730 <= 0:
        return None, "", None

    pre30_pct = (close_0755 / open_0730 - 1.0) * 100.0
    if rule_cfg["min_pre30_abs_pct"] <= abs(pre30_pct) <= rule_cfg["max_pre30_abs_pct"]:
        side = "SHORT" if pre30_pct > 0 else "LONG"
        return side, f"pre30_pct={pre30_pct:+.3f}%;eval_slot={slot_ub}", bar_0755_open_ms
    return None, "", None


def evaluate_impulse_momentum(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str]:
    """Evaluated on strictly closed 5m bars with optional climax wick & BB guards."""
    start_ub = str(rule_cfg.get("start_ub", "08:05"))
    if not rule_cfg.get("enabled", True) or slot_ub < start_ub or len(closed_bars) < 13:
        return None, ""

    prev_12 = closed_bars[-13:-1]
    last_bar = closed_bars[-1]
    o, h, l, c = float(last_bar[1]), float(last_bar[2]), float(last_bar[3]), float(last_bar[4])
    vol_base, qvol = float(last_bar[5]), float(last_bar[7])
    taker_buy_base = float(last_bar[9])
    if o <= 0 or vol_base <= 0:
        return None, ""

    log_ret_pct = float(np.log(c / o) * 100.0)
    med_vol = float(np.median([float(k[7]) for k in prev_12]))
    vol_ratio = (qvol / med_vol) if med_vol > 0 else 0.0
    buy_ratio_pct = (taker_buy_base / vol_base) * 100.0

    # Upper cap prevents chasing extreme blow-off spikes
    max_ret = rule_cfg.get("max_bar_log_ret_pct")
    if max_ret is not None and abs(log_ret_pct) > float(max_ret):
        return None, ""

    bar_range = h - l
    upper_wick_ratio = ((h - max(o, c)) / bar_range) if bar_range > 0 else 0.0
    lower_wick_ratio = ((min(o, c) - l) / bar_range) if bar_range > 0 else 0.0
    max_wick = rule_cfg.get("max_adverse_wick_ratio")

    bb_period = int(rule_cfg.get("bb_period", 20))
    bb_climax_std = rule_cfg.get("bb_climax_std")
    z_bb = 0.0
    if bb_climax_std is not None and len(closed_bars) >= bb_period:
        closes = np.array([float(k[4]) for k in closed_bars[-bb_period:]], dtype=float)
        z_bb = calc_bollinger_z(closes, bb_period)

    meta = (
        f"bar_ret={log_ret_pct:+.3f}%;vol_x={vol_ratio:.2f};buy_pct={buy_ratio_pct:.1f}"
        + (f";z_bb={z_bb:+.2f}" if bb_climax_std is not None else "")
    )

    if (
        log_ret_pct >= rule_cfg["min_bar_log_ret_pct"]
        and vol_ratio >= rule_cfg["min_vol_ratio"]
        and buy_ratio_pct >= rule_cfg["long_min_taker_buy_pct"]
    ):
        if max_wick is not None and upper_wick_ratio > float(max_wick):
            return None, ""
        if bb_climax_std is not None and z_bb >= float(bb_climax_std):
            return None, ""
        return "LONG", meta

    if (
        log_ret_pct <= -rule_cfg["min_bar_log_ret_pct"]
        and vol_ratio >= rule_cfg["min_vol_ratio"]
        and buy_ratio_pct <= rule_cfg["short_max_taker_buy_pct"]
    ):
        if max_wick is not None and lower_wick_ratio > float(max_wick):
            return None, ""
        if bb_climax_std is not None and z_bb <= -float(bb_climax_std):
            return None, ""
        return "SHORT", meta

    return None, ""


def evaluate_ma_pullback_rejection(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str]:
    """
    Rule D (MA_PULLBACK_REJECTION):
    Catches clean trend-continuation rejections off the 5m MA9..MA29 ribbon
    in the direction of MA99 (e.g., downtrend pullback touching MA9/MA29 and
    closing bearish back below MA9).
    """
    if not rule_cfg.get("enabled", False):
        return None, ""

    start_ub = str(rule_cfg.get("start_ub", "07:05"))
    p_fast, p_mid, p_slow = [int(x) for x in rule_cfg.get("periods", [9, 29, 99])]
    ma_type = str(rule_cfg.get("ma_type", "SMA")).upper()
    if slot_ub < start_ub or len(closed_bars) < max(p_slow, 20) + 1:
        return None, ""

    closes = np.array([float(k[4]) for k in closed_bars], dtype=float)
    ma_f = calc_ma(closes, p_fast, ma_type)
    ma_m = calc_ma(closes, p_mid, ma_type)
    ma_s = calc_ma(closes, p_slow, ma_type)

    prev_12 = closed_bars[-13:-1]
    prev_bar = closed_bars[-2]
    last_bar = closed_bars[-1]

    o, h, l, c = float(last_bar[1]), float(last_bar[2]), float(last_bar[3]), float(last_bar[4])
    prev_c = float(prev_bar[4])
    vol_base, qvol = float(last_bar[5]), float(last_bar[7])
    taker_buy_base = float(last_bar[9])
    if o <= 0 or vol_base <= 0:
        return None, ""

    log_ret_pct = float(np.log(c / o) * 100.0)
    med_vol = float(np.median([float(k[7]) for k in prev_12]))
    vol_ratio = (qvol / med_vol) if med_vol > 0 else 0.0
    buy_ratio_pct = (taker_buy_base / vol_base) * 100.0

    bar_range = h - l
    upper_wick_ratio = ((h - max(o, c)) / bar_range) if bar_range > 0 else 0.0
    lower_wick_ratio = ((min(o, c) - l) / bar_range) if bar_range > 0 else 0.0

    lookback = int(rule_cfg.get("pullback_lookback_bars", 3))
    recent = closed_bars[-lookback:]
    recent_max_h = max(float(k[2]) for k in recent)
    recent_min_l = min(float(k[3]) for k in recent)

    touch_tol = float(rule_cfg.get("touch_tolerance_pct", 0.08)) / 100.0
    ma_slow_buf = float(rule_cfg.get("ma_slow_buffer_pct", 0.30)) / 100.0
    min_ret = float(rule_cfg.get("min_bar_log_ret_pct", 0.22))
    max_ret = float(rule_cfg.get("max_bar_log_ret_pct", 1.20))
    min_vol_ratio = float(rule_cfg.get("min_vol_ratio", 1.10))
    max_wick = float(rule_cfg.get("max_adverse_wick_ratio", 0.35))
    long_min_buy = float(rule_cfg.get("long_min_taker_buy_pct", 52.0))
    short_max_buy = float(rule_cfg.get("short_max_taker_buy_pct", 48.0))
    bb_period = int(rule_cfg.get("bb_period", 20))
    bb_climax_std = float(rule_cfg.get("bb_climax_std", 2.3))
    z_bb = calc_bollinger_z(closes, bb_period)

    meta = f"bar_ret={log_ret_pct:+.3f}%;vol_x={vol_ratio:.2f};buy_pct={buy_ratio_pct:.1f};z_bb={z_bb:+.2f}"

    if (
        ma_m < ma_s
        and c < ma_f
        and c < ma_m
        and c < ma_s
        and recent_max_h >= ma_f * (1.0 - touch_tol)
        and recent_max_h <= ma_s * (1.0 + ma_slow_buf)
        and -max_ret <= log_ret_pct <= -min_ret
        and c < prev_c
        and vol_ratio >= min_vol_ratio
        and buy_ratio_pct <= short_max_buy
        and lower_wick_ratio <= max_wick
        and z_bb > -bb_climax_std
    ):
        return "SHORT", meta

    if (
        ma_m > ma_s
        and c > ma_f
        and c > ma_m
        and c > ma_s
        and recent_min_l <= ma_f * (1.0 + touch_tol)
        and recent_min_l >= ma_s * (1.0 - ma_slow_buf)
        and min_ret <= log_ret_pct <= max_ret
        and c > prev_c
        and vol_ratio >= min_vol_ratio
        and buy_ratio_pct >= long_min_buy
        and upper_wick_ratio <= max_wick
        and z_bb < bb_climax_std
    ):
        return "LONG", meta

    return None, ""


def evaluate_zscore_reversion(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str]:
    n = int(rule_cfg.get("lookback_bars", 12))
    if not rule_cfg.get("enabled", False) or slot_ub < "07:30" or len(closed_bars) < n:
        return None, ""

    closes = np.array([float(k[4]) for k in closed_bars[-n:]], dtype=float)
    mu = float(np.mean(closes))
    sd = float(np.std(closes, ddof=1))
    if sd <= 0:
        return None, ""

    z = (closes[-1] - mu) / sd
    th = float(rule_cfg["z_threshold"])
    if z <= -th:
        return "LONG", f"z={z:.2f}"
    if z >= th:
        return "SHORT", f"z={z:.2f}"
    return None, ""


def run_signal_cycle(target_date: str | None = None) -> list[dict[str, Any]]:
    cfg = load_config()
    sg = cfg["signal_generator"]
    ma_cfg = sg.get("ma_context", {})
    pb_cfg = sg.get("ma_pullback_rejection", {"enabled": False})
    fade_cfg = sg["post_0800_pre_funding_drift_fade"]
    imp_cfg = sg["impulse_momentum"]
    z_cfg = sg["zscore_reversion"]

    try:
        server_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])
    except Exception as exc:
        notify_error("signal_generator", str(exc), cfg=cfg)
        raise

    now_ub = dt.datetime.fromtimestamp(server_ms / 1000.0, tz=UTC8)
    date_str = target_date or now_ub.strftime("%Y-%m-%d")
    slot_ub = now_ub.strftime("%H:%M")

    if not (sg["session_start_ub"] <= slot_ub <= sg["session_end_ub"]):
        print(f"[{now_ub.strftime('%H:%M:%S')}] Арилжааны цонхны гадна ({sg['session_start_ub']}-{sg['session_end_ub']}).")
        return []

    snap = read_csv_safe(PROJECT_ROOT / "data" / "snapshots" / f"snapshot_{date_str}.csv")
    if snap.empty:
        print(f"[{date_str} {slot_ub}] 06:00 snapshot хоосон -> NO-TRADE.")
        return []

    prim = snap[snap["is_top_candidate"] == True]
    if prim.empty:
        print(f"[{date_str} {slot_ub}] Primary кандидат (2-3) байхгүй -> NO-TRADE.")
        return []

    sig_path = PROJECT_ROOT / "data" / "signals" / f"paper_signals_{date_str}.csv"
    emitted: list[dict[str, Any]] = []
    checked_syms: list[str] = []

    use_ma_bars = bool(ma_cfg.get("enabled", False)) or bool(pb_cfg.get("enabled", False))
    ma_type = str(ma_cfg.get("ma_type", pb_cfg.get("ma_type", "SMA"))).upper()
    kline_limit_5m = (200 if ma_type == "EMA" else 120) if use_ma_bars else 24

    for _, row in prim.iterrows():
        sym = str(row["symbol"])
        checked_syms.append(sym)
        existing_sigs = read_csv_safe(sig_path, expected_columns=SIGNAL_COLUMNS)
        if not existing_sigs.empty:
            sym_events = existing_sigs[existing_sigs["symbol"] == sym]["trigger_bar_open_ms"].nunique()
            if sym_events >= int(sg["max_signals_per_coin_per_day"]):
                continue

        raw_k = get_json("/fapi/v1/klines", {"symbol": sym, "interval": "5m", "limit": kline_limit_5m}, cfg=cfg)
        closed = [k for k in raw_k if int(k[6]) < server_ms]
        if not closed:
            continue
        last_closed_bar_open_ms = int(closed[-1][0])

        closed_15m: list[list[Any]] = []
        if ma_cfg.get("enabled", False):
            raw_15m = get_json("/fapi/v1/klines", {"symbol": sym, "interval": "15m", "limit": 60}, cfg=cfg)
            closed_15m = [k for k in raw_15m if int(k[6]) < server_ms]

        fade_side, fade_meta, fade_trig_ms = evaluate_post_0800_drift_fade(closed, slot_ub, fade_cfg)
        pb_side, pb_meta = evaluate_ma_pullback_rejection(closed, slot_ub, pb_cfg)
        imp_side, imp_meta = evaluate_impulse_momentum(closed, slot_ub, imp_cfg)
        z_side, z_meta = evaluate_zscore_reversion(closed, slot_ub, z_cfg)

        checks = [
            ("POST_0800_PRE_FUNDING_DRIFT_FADE", fade_side, fade_meta, fade_trig_ms or last_closed_bar_open_ms, fade_cfg),
            ("MA_PULLBACK_REJECTION", pb_side, pb_meta, last_closed_bar_open_ms, pb_cfg),
            ("INTRADAY_IMPULSE_MOMENTUM", imp_side, imp_meta, last_closed_bar_open_ms, imp_cfg),
            ("MEAN_REVERSION_ZSCORE", z_side, z_meta, last_closed_bar_open_ms, z_cfg),
        ]

        for setup_name, side, meta, trig_ms, r_cfg in checks:
            if side is None:
                continue

            if ma_cfg.get("enabled", False):
                ma_info = evaluate_ma_context(closed, closed_15m, side, ma_cfg=ma_cfg)
                # Guard: never fade against a strong aligned 15m + 5m MA trend
                if (
                    setup_name == "POST_0800_PRE_FUNDING_DRIFT_FADE"
                    and ma_cfg.get("block_fade_against_strong_trend", True)
                    and ma_info["strong_counter"]
                ):
                    print(
                        f"[{date_str} {slot_ub}] {sym} {setup_name} {side} blocked "
                        f"(strong counter-trend: 15m={ma_info['tf15_bias']}, 5m={ma_info['ma5_pos']})"
                    )
                    continue

                if (
                    ma_cfg.get("hard_filter", False)
                    and setup_name in ma_cfg.get("hard_filter_setups", [])
                    and not ma_info["aligned"]
                ):
                    print(
                        f"[{date_str} {slot_ub}] {sym} {setup_name} {side} blocked by MA filter ({ma_info['ma_tag']})"
                    )
                    continue

                meta = f"{ma_info['meta_str']};{meta}" if meta else ma_info["meta_str"]

            tp_pct = float(r_cfg.get("tp_pct", sg["default_tp_pct"]))
            sl_pct = float(r_cfg.get("sl_pct", sg["default_sl_pct"]))
            hold_min = int(r_cfg.get("hold_min", sg["default_hold_min"]))

            recs = log_paper_signal(
                symbol=sym,
                side=side,
                setup_name=setup_name,
                trigger_bar_open_ms=trig_ms,
                execution_modes=sg["execution_modes"],
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                hold_min=hold_min,
                fill_timeout_min=sg["default_fill_timeout_min"],
                signal_meta=meta,
                strategy_signal_time_ms=server_ms,
                max_events_per_coin_per_day=int(sg["max_signals_per_coin_per_day"]),
            )
            emitted.extend(recs)
            break

    if emitted:
        notify_signals(emitted, cfg=cfg)
    else:
        print(f"[{date_str} {slot_ub}] Шалгасан ⭐ койн: {checked_syms} -> дохио 0")
    return emitted


if __name__ == "__main__":
    run_signal_cycle()
