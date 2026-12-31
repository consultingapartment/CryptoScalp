import datetime as dt
from typing import Any

import numpy as np

from common import PROJECT_ROOT, SIGNAL_COLUMNS, UTC8, get_json, load_config, read_csv_safe
from pre_entry_gate import log_paper_signal
from telegram_notifier import notify_error, notify_signals

# ======================================================================
# MODULE 2 (07:00-09:45 UTC+8): RULE-BASED SIGNAL GENERATOR (v3.2.4)
# Updates for GitHub Actions + Telegram:
#  1) POST_0800_PRE_FUNDING_DRIFT_FADE tolerates GitHub Actions cron delay
#     (08:00..08:15 UTC+8) by locating exact closed 07:30..07:55 5m bars
#     and anchoring trigger_bar_open_ms to the 07:55 bar -> SQLite guarantees
#     strictly 1 emission per symbol even if cron runs at 08:04, 08:09, 08:14.
#  2) Sends concise Telegram alerts on newly emitted signals.
# ======================================================================


def evaluate_post_0800_drift_fade(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str, int | None]:
    """
    Fades moderate 07:30-07:55 pre-funding drift right after 08:00 UTC+8.
    Returns (side, meta, trigger_bar_open_ms) anchored to the exact 07:55 bar
    so GitHub Actions cron delays (08:00..08:15) never miss OR duplicate the setup.
    """
    w_start = str(rule_cfg.get("fade_window_start_ub", "08:00"))
    w_end = str(rule_cfg.get("fade_window_end_ub", "08:15"))
    if not rule_cfg.get("enabled", True) or not (w_start <= slot_ub <= w_end) or len(closed_bars) < 6:
        return None, "", None

    # Locate exact 07:30..07:55 UTC+8 closed bars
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
    """Evaluated 08:05-09:45 on strictly closed 5m bars."""
    if not rule_cfg.get("enabled", True) or slot_ub < "08:05" or len(closed_bars) < 13:
        return None, ""

    prev_12 = closed_bars[-13:-1]
    last_bar = closed_bars[-1]
    o, c = float(last_bar[1]), float(last_bar[4])
    vol_base, qvol = float(last_bar[5]), float(last_bar[7])
    taker_buy_base = float(last_bar[9])
    if o <= 0 or vol_base <= 0:
        return None, ""

    log_ret_pct = float(np.log(c / o) * 100.0)
    med_vol = float(np.median([float(k[7]) for k in prev_12]))
    vol_ratio = (qvol / med_vol) if med_vol > 0 else 0.0
    buy_ratio_pct = (taker_buy_base / vol_base) * 100.0
    meta = f"bar_ret={log_ret_pct:+.3f}%;vol_x={vol_ratio:.2f};buy_pct={buy_ratio_pct:.1f}"

    if (
        log_ret_pct >= rule_cfg["min_bar_log_ret_pct"]
        and vol_ratio >= rule_cfg["min_vol_ratio"]
        and buy_ratio_pct >= rule_cfg["long_min_taker_buy_pct"]
    ):
        return "LONG", meta
    if (
        log_ret_pct <= -rule_cfg["min_bar_log_ret_pct"]
        and vol_ratio >= rule_cfg["min_vol_ratio"]
        and buy_ratio_pct <= rule_cfg["short_max_taker_buy_pct"]
    ):
        return "SHORT", meta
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

    for _, row in prim.iterrows():
        sym = str(row["symbol"])
        existing_sigs = read_csv_safe(sig_path, expected_columns=SIGNAL_COLUMNS)
        if not existing_sigs.empty:
            sym_events = existing_sigs[existing_sigs["symbol"] == sym]["trigger_bar_open_ms"].nunique()
            if sym_events >= int(sg["max_signals_per_coin_per_day"]):
                continue

        # limit=24 ensures 07:30..07:55 bars remain in window even if cron fires at 08:15
        raw_k = get_json("/fapi/v1/klines", {"symbol": sym, "interval": "5m", "limit": 24}, cfg=cfg)
        closed = [k for k in raw_k if int(k[6]) < server_ms]
        if not closed:
            continue
        last_closed_bar_open_ms = int(closed[-1][0])

        fade_side, fade_meta, fade_trig_ms = evaluate_post_0800_drift_fade(
            closed, slot_ub, sg["post_0800_pre_funding_drift_fade"]
        )
        imp_side, imp_meta = evaluate_impulse_momentum(closed, slot_ub, sg["impulse_momentum"])
        z_side, z_meta = evaluate_zscore_reversion(closed, slot_ub, sg["zscore_reversion"])

        checks = [
            ("POST_0800_PRE_FUNDING_DRIFT_FADE", fade_side, fade_meta, fade_trig_ms or last_closed_bar_open_ms),
            ("INTRADAY_IMPULSE_MOMENTUM", imp_side, imp_meta, last_closed_bar_open_ms),
            ("MEAN_REVERSION_ZSCORE", z_side, z_meta, last_closed_bar_open_ms),
        ]

        for setup_name, side, meta, trig_ms in checks:
            if side is not None:
                recs = log_paper_signal(
                    symbol=sym,
                    side=side,
                    setup_name=setup_name,
                    trigger_bar_open_ms=trig_ms,
                    execution_modes=sg["execution_modes"],
                    tp_pct=sg["default_tp_pct"],
                    sl_pct=sg["default_sl_pct"],
                    hold_min=sg["default_hold_min"],
                    fill_timeout_min=sg["default_fill_timeout_min"],
                    signal_meta=meta,
                    strategy_signal_time_ms=server_ms,
                    max_events_per_coin_per_day=int(sg["max_signals_per_coin_per_day"]),
                )
                emitted.extend(recs)
                break

    if emitted:
        notify_signals(emitted, cfg=cfg)
    return emitted


if __name__ == "__main__":
    run_signal_cycle()
