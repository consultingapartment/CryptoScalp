import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import (
    EVALUATION_BASE_COLUMNS,
    PROJECT_ROOT,
    SUMMARY_BASE_COLUMNS,
    UTC8,
    load_config,
    read_csv_safe,
    require_bool,
    validate_exact_session_window,
    write_csv_with_headers,
)
from pre_entry_gate import export_signals_csv_from_sqlite

# ======================================================================
# MODULE 5: REALISTIC PAPER TRADE EVALUATOR (v3.2.6 Stable)
# Audit fixes vs v3.2.1:
#  1) Taker execution timestamp strictly uses `execution_proxy_time_ms`
#     (bound to `quote_exchange_time_ms`), eliminating quote/time divergence.
#  2) Maker fill timeout strictly bounded by real elapsed time:
#     `fill_deadline_ms = order_submit_ms + timeout_min * 60_000`
#     (strict_within_deadline rejects bars closing after deadline;
#      flag_straddling_bar marks `fill_timeout_boundary_ambiguous=True`).
#  3) SL-only on ambiguous fill bar now sets `ambiguous_fill_bar=True` and
#     `exit_status=f"AMBIGUOUS_FILL_BAR_{sl_tag}"`.
#  4) MAE split into `mae_confirmed_pct` (strictly post-entry bars only) and
#     `mae_ambiguous_bar_pct` (unknown intrabar order entry bars).
#  5) evaluate_day() auto-recovers paper_signals CSV from SQLite store first.
# ======================================================================


def select_evaluation_bars(
    date_str: str,
    sym_klines_5m: pd.DataFrame | None,
    sym_klines_1m: pd.DataFrame | None,
    require_exact_window: bool = True,
) -> tuple[pd.DataFrame, int, str, str]:
    has_1m_any = sym_klines_1m is not None and not sym_klines_1m.empty
    has_5m_any = sym_klines_5m is not None and not sym_klines_5m.empty

    if require_exact_window:
        if has_1m_any and validate_exact_session_window(sym_klines_1m, date_str, "1m"):
            return sym_klines_1m, 1, "1m", "exact_1m"
        if has_5m_any and validate_exact_session_window(sym_klines_5m, date_str, "5m"):
            note = "fallback_5m_incomplete_1m" if has_1m_any else "exact_5m_no_1m"
            return sym_klines_5m, 5, "5m", note
        return pd.DataFrame(), 0, "NONE", "INCOMPLETE_KLINE_DATA"

    if has_1m_any:
        return sym_klines_1m, 1, "1m", "unvalidated_1m"
    if has_5m_any:
        return sym_klines_5m, 5, "5m", "unvalidated_5m"
    return pd.DataFrame(), 0, "NONE", "NO_KLINE_DATA"


def determine_maker_fill(
    decision: str,
    entry_px: float,
    k_after: pd.DataFrame,
    timeout_min: int,
    target_notional_usdt: float,
    participation_cap: float,
    bar_minutes: int,
    allow_touch: bool = True,
    touch_ratio: float = 0.25,
    min_fill_ratio: float = 0.0,
    order_submit_ms: int | None = None,
    timeout_policy: str = "strict_within_deadline",
) -> tuple[int | None, str, float, bool, int]:
    """
    Real-elapsed-time bounded Maker fill proxy.
    Returns (fill_bar_idx, fill_status, fill_ratio, timeout_boundary_ambiguous, timeout_excess_ms).
    """
    if k_after.empty:
        return None, "UNFILLED_MAKER", 0.0, False, 0

    if order_submit_ms is not None:
        fill_deadline_ms = int(order_submit_ms) + int(timeout_min) * 60_000
    else:
        # Backwards-compatible fallback when unit tests omit order_submit_ms
        if "open_time_utc_ms" in k_after.columns:
            fill_deadline_ms = int(k_after.iloc[0]["open_time_utc_ms"]) + int(timeout_min) * 60_000
        else:
            fill_deadline_ms = None

    max_bars_fallback = max(1, math.ceil(timeout_min / float(bar_minutes)))
    pol = timeout_policy.lower()

    for idx in range(len(k_after)):
        bar = k_after.iloc[idx]
        straddles_deadline = False
        excess_ms = 0

        if fill_deadline_ms is not None and "open_time_utc_ms" in bar.index:
            b_open = int(bar["open_time_utc_ms"])
            b_close = int(bar["close_time_utc_ms"]) if "close_time_utc_ms" in bar.index else (b_open + bar_minutes * 60_000 - 1)
            # Strictly NEVER inspect bars opening at or after real deadline
            if b_open >= fill_deadline_ms:
                break
            if b_close > fill_deadline_ms:
                excess_ms = b_close - fill_deadline_ms
                if pol == "strict_within_deadline":
                    # Bar extends past real elapsed timeout -> cannot assume fill happened before deadline
                    break
                straddles_deadline = True
        elif idx >= max_bars_fallback:
            break

        hi, lo = float(bar["high"]), float(bar["low"])
        bar_qvol = float(bar.get("volume_usdt", 0.0))

        if decision == "LONG":
            strict_through = lo < entry_px
            exact_touch = lo == entry_px
        else:
            strict_through = hi > entry_px
            exact_touch = hi == entry_px

        if strict_through:
            fillable = bar_qvol * participation_cap
            ratio = min(1.0, fillable / max(target_notional_usdt, 1e-9))
            if ratio <= 0.0 or ratio < min_fill_ratio:
                continue
            status = "PROXY_FILLED" if ratio >= 0.999 else "PROXY_PARTIAL_FILL"
            return idx, status, round(ratio, 4), straddles_deadline, excess_ms

        if exact_touch and allow_touch and touch_ratio > 0:
            fillable = bar_qvol * participation_cap
            vol_ratio = min(1.0, fillable / max(target_notional_usdt, 1e-9))
            ratio = min(touch_ratio, vol_ratio)
            if ratio > 0.0 and ratio >= min_fill_ratio:
                return idx, "PROXY_PARTIAL_FILL", round(ratio, 4), straddles_deadline, excess_ms

    return None, "UNFILLED_MAKER", 0.0, False, 0


def compute_tp_maker_fill_ratio(
    decision: str,
    tp_px: float,
    bar_high: float,
    bar_low: float,
    bar_qvol: float,
    remaining_notional_usdt: float,
    tp_cap: float,
    allow_touch: bool = True,
    touch_ratio: float = 0.25,
) -> float:
    if decision == "LONG":
        strict_through = bar_high > tp_px
        exact_touch = bar_high == tp_px
    else:
        strict_through = bar_low < tp_px
        exact_touch = bar_low == tp_px

    if strict_through:
        return round(min(1.0, (bar_qvol * tp_cap) / max(remaining_notional_usdt, 1e-9)), 4)
    if exact_touch and allow_touch and touch_ratio > 0:
        vol_ratio = min(1.0, (bar_qvol * tp_cap) / max(remaining_notional_usdt, 1e-9))
        return round(min(touch_ratio, vol_ratio), 4)
    return 0.0


def compute_sl_fill_price(
    decision: str,
    sl_px: float,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    overshoot_factor: float = 0.25,
) -> tuple[float, str]:
    if decision == "LONG":
        if bar_open < sl_px:
            return bar_open, "SL_GAP_THROUGH"
        overshoot = max(0.0, sl_px - bar_low)
        return max(bar_low, sl_px - overshoot * overshoot_factor), "SL"
    else:
        if bar_open > sl_px:
            return bar_open, "SL_GAP_THROUGH"
        overshoot = max(0.0, bar_high - sl_px)
        return min(bar_high, sl_px + overshoot * overshoot_factor), "SL"


def classify_funding_cashflows_usdt(
    decision: str,
    initial_position_qty: float,
    entry_px: float,
    fill_bar_open_ms: int,
    fill_bar_close_ms: int,
    exit_legs: list[dict[str, Any]],
    exact_fill_time_ms: int | None,
    sym_funding: pd.DataFrame,
) -> dict[str, Any]:
    if sym_funding is None or sym_funding.empty or initial_position_qty <= 0 or not exit_legs:
        return {
            "funding_boundary_status": "NO_FUNDING",
            "confirmed_count": 0, "boundary_count": 0,
            "usd_excl_ambig": 0.0, "usd_incl_ambig": 0.0, "usd_conservative": 0.0,
        }

    side_sign = 1.0 if decision == "LONG" else -1.0
    start_window = exact_fill_time_ms if exact_fill_time_ms is not None else fill_bar_open_ms
    max_exit_close_ms = max(int(leg["bar_close_ms"]) for leg in exit_legs)

    candidates = sym_funding[
        (sym_funding["funding_time_utc_ms"] >= start_window)
        & (sym_funding["funding_time_utc_ms"] <= max_exit_close_ms)
    ]
    if candidates.empty:
        return {
            "funding_boundary_status": "NO_FUNDING",
            "confirmed_count": 0, "boundary_count": 0,
            "usd_excl_ambig": 0.0, "usd_incl_ambig": 0.0, "usd_conservative": 0.0,
        }

    confirmed_cnt = 0
    boundary_cnt = 0
    usd_confirmed = 0.0
    usd_ambiguous = 0.0
    usd_ambig_adverse_only = 0.0

    for _, frow in candidates.iterrows():
        f_ms = int(frow["funding_time_utc_ms"])
        fr_dec = float(frow["funding_rate_pct"]) / 100.0
        mp_raw = frow.get("mark_price", np.nan)
        mark_px = float(mp_raw) if pd.notna(mp_raw) and float(mp_raw) > 0 else entry_px

        strictly_after_fill = (f_ms > exact_fill_time_ms) if exact_fill_time_ms is not None else (f_ms > fill_bar_close_ms)
        strictly_open_frac = sum(float(leg["fraction"]) for leg in exit_legs if int(leg["bar_open_ms"]) > f_ms)
        maybe_open_frac = sum(float(leg["fraction"]) for leg in exit_legs if int(leg["bar_close_ms"]) >= f_ms)

        if strictly_after_fill:
            confirmed_frac = strictly_open_frac
            ambiguous_frac = max(0.0, maybe_open_frac - strictly_open_frac)
        else:
            confirmed_frac = 0.0
            ambiguous_frac = maybe_open_frac

        if confirmed_frac > 1e-9:
            confirmed_cnt += 1
            usd_confirmed += -side_sign * (initial_position_qty * confirmed_frac * mark_px) * fr_dec

        if ambiguous_frac > 1e-9:
            boundary_cnt += 1
            cf_amb = -side_sign * (initial_position_qty * ambiguous_frac * mark_px) * fr_dec
            usd_ambiguous += cf_amb
            if cf_amb < 0:
                usd_ambig_adverse_only += cf_amb

    if confirmed_cnt == 0 and boundary_cnt == 0:
        status = "NO_FUNDING"
    elif boundary_cnt > 0:
        status = "FUNDING_BOUNDARY_AMBIGUOUS"
    else:
        status = "CONFIRMED_OPEN"

    return {
        "funding_boundary_status": status,
        "confirmed_count": confirmed_cnt,
        "boundary_count": boundary_cnt,
        "usd_excl_ambig": usd_confirmed,
        "usd_incl_ambig": usd_confirmed + usd_ambiguous,
        "usd_conservative": usd_confirmed + usd_ambig_adverse_only,
    }


def _select_applied_funding(f_info: dict[str, Any], policy: str) -> float:
    pol = policy.lower()
    if pol == "exclude":
        return f_info["usd_excl_ambig"]
    if pol == "include":
        return f_info["usd_incl_ambig"]
    return f_info["usd_conservative"]


def simulate_position_path(
    decision: str,
    mode: str,
    exec_ref_ms: int,
    entry_px: float,
    tp_px: float,
    sl_px: float,
    hold_min: int,
    timeout_min: int,
    target_notional_usdt: float,
    participation_cap: float,
    bars_df: pd.DataFrame,
    bar_minutes: int,
    sym_funding: pd.DataFrame,
    ev_cfg: dict[str, Any],
) -> dict[str, Any]:
    side_sign = 1.0 if decision == "LONG" else -1.0
    allow_touch = require_bool("evaluator.allow_touch_partial_fill", ev_cfg.get("allow_touch_partial_fill", True))
    touch_ratio = float(ev_cfg.get("touch_partial_fill_ratio", 0.25))
    min_fill_r = float(ev_cfg.get("min_maker_fill_ratio", 0.0))
    timeout_policy = str(ev_cfg.get("maker_timeout_policy", "strict_within_deadline"))
    tp_cap = float(ev_cfg.get("tp_fill_participation_cap", participation_cap))
    tp_is_maker = require_bool("evaluator.tp_is_maker_limit", ev_cfg.get("tp_is_maker_limit", True))
    overshoot_factor = float(ev_cfg.get("sl_overshoot_slip_factor", 0.25))
    max_taker_offset = int(ev_cfg.get("max_taker_bar_offset_ms", 0))
    conservative_sl_first = require_bool("evaluator.conservative_sl_first", ev_cfg.get("conservative_sl_first", True))
    bar_ms = bar_minutes * 60_000
    fill_deadline_ms = exec_ref_ms + int(timeout_min) * 60_000

    if mode == "TAKER":
        k_after = bars_df[bars_df["close_time_utc_ms"] > exec_ref_ms].sort_values("open_time_utc_ms").reset_index(drop=True)
        if k_after.empty:
            return {"filled": False, "fill_status": "NO_POST_SIGNAL_BARS", "exit_status": "NO_POST_SIGNAL_BARS", "fill_ratio": 0.0, "fill_deadline_ms": fill_deadline_ms}
        fill_idx, fill_status, fill_ratio = 0, "TAKER_FILLED", 1.0
        timeout_boundary_ambig, timeout_excess_ms = False, 0
        exact_fill_time_ms: int | None = exec_ref_ms
        taker_bar_offset_ms = max(0, exec_ref_ms - int(k_after.iloc[0]["open_time_utc_ms"]))
        maker_signal_mid_bar = False
        maker_wait_to_next_bar_ms = 0
    else:
        maker_signal_mid_bar = (exec_ref_ms % bar_ms) != 0
        k_after = bars_df[bars_df["open_time_utc_ms"] >= exec_ref_ms].sort_values("open_time_utc_ms").reset_index(drop=True)
        if k_after.empty:
            return {"filled": False, "fill_status": "NO_POST_SIGNAL_BARS", "exit_status": "NO_POST_SIGNAL_BARS", "fill_ratio": 0.0, "fill_deadline_ms": fill_deadline_ms}
        fill_idx, fill_status, fill_ratio, timeout_boundary_ambig, timeout_excess_ms = determine_maker_fill(
            decision, entry_px, k_after, timeout_min, target_notional_usdt,
            participation_cap, bar_minutes, allow_touch, touch_ratio, min_fill_r,
            order_submit_ms=exec_ref_ms, timeout_policy=timeout_policy,
        )
        if fill_idx is None or fill_ratio <= 0.0:
            return {"filled": False, "fill_status": "UNFILLED_MAKER", "exit_status": "UNFILLED_MAKER", "fill_ratio": 0.0, "fill_deadline_ms": fill_deadline_ms}
        exact_fill_time_ms = None
        taker_bar_offset_ms = 0
        maker_wait_to_next_bar_ms = max(0, int(k_after.iloc[fill_idx]["open_time_utc_ms"]) - exec_ref_ms)

    fill_bar = k_after.iloc[fill_idx]
    fill_bar_open_ms = int(fill_bar["open_time_utc_ms"])
    fill_bar_close_ms = int(fill_bar["close_time_utc_ms"])

    if exact_fill_time_ms is not None:
        fill_time_is_exact = True
        fill_time_lower_ms = exact_fill_time_ms
        fill_time_upper_ms = exact_fill_time_ms
        fill_time_proxy_ms = exact_fill_time_ms
    else:
        fill_time_is_exact = False
        fill_time_lower_ms = fill_bar_open_ms
        fill_time_upper_ms = fill_bar_close_ms
        fill_time_proxy_ms = (fill_bar_open_ms + fill_bar_close_ms) // 2

    target_exit_ms = fill_time_lower_ms + hold_min * 60_000
    valid_hold_indices = [
        i for i in range(fill_idx, len(k_after))
        if int(k_after.iloc[i]["open_time_utc_ms"]) < target_exit_ms or i == fill_idx
    ]
    end_idx = valid_hold_indices[-1] + 1

    filled_notional = target_notional_usdt * fill_ratio
    rem_fraction = 1.0
    tp_filled_fraction = 0.0
    exit_legs: list[dict[str, Any]] = []

    ambiguous_fill_bar = False
    exit_status = "TIMEOUT"
    # Issue #3 Fix: Strictly separate confirmed post-entry MAE from ambiguous entry-bar MAE!
    mae_confirmed_pct = 0.0
    mae_ambiguous_bar_pct = 0.0

    for idx in range(fill_idx, end_idx):
        bar = k_after.iloc[idx]
        op, hi, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
        b_open_ms, b_close_ms = int(bar["open_time_utc_ms"]), int(bar["close_time_utc_ms"])
        bar_qvol = float(bar.get("volume_usdt", 0.0))

        if decision == "LONG":
            bar_adv = max(0.0, (entry_px - lo) / entry_px * 100.0)
            sl_hit = lo <= sl_px
            tp_hit = hi >= tp_px
        else:
            bar_adv = max(0.0, (hi - entry_px) / entry_px * 100.0)
            sl_hit = hi >= sl_px
            tp_hit = lo <= tp_px

        is_fill_bar = (idx == fill_idx)
        unknown_intrabar_order = (
            (mode == "MAKER" and is_fill_bar)
            or (mode == "TAKER" and is_fill_bar and taker_bar_offset_ms > max_taker_offset)
        )

        if unknown_intrabar_order:
            # Record MAE ONLY in mae_ambiguous_bar_pct — NEVER pollute mae_confirmed_pct!
            mae_ambiguous_bar_pct = max(mae_ambiguous_bar_pct, bar_adv)
            if sl_hit and tp_hit:
                ambiguous_fill_bar = True
                sl_px_exec, _ = compute_sl_fill_price(decision, sl_px, op, hi, lo, overshoot_factor)
                exit_legs.append({"fraction": rem_fraction, "exit_px": sl_px_exec, "leg_type": "SL", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
                rem_fraction = 0.0
                exit_status = "AMBIGUOUS_FILL_BAR_SL"
                break
            elif tp_hit:
                ambiguous_fill_bar = True
                exit_legs.append({"fraction": rem_fraction, "exit_px": float(bar["close"]), "leg_type": "AMBIGUOUS", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
                rem_fraction = 0.0
                exit_status = "AMBIGUOUS_FILL_BAR"
                break
            elif sl_hit:
                # Issue #3 Fix: SL-only on unknown_intrabar_order bar MUST set ambiguous_fill_bar = True!
                ambiguous_fill_bar = True
                sl_px_exec, sl_tag = compute_sl_fill_price(decision, sl_px, op, hi, lo, overshoot_factor)
                exit_legs.append({"fraction": rem_fraction, "exit_px": sl_px_exec, "leg_type": "SL", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
                rem_fraction = 0.0
                exit_status = f"AMBIGUOUS_FILL_BAR_{sl_tag}"
                break
            continue

        # Strictly post-entry bars -> confirmed MAE
        mae_confirmed_pct = max(mae_confirmed_pct, bar_adv)

        if sl_hit and tp_hit:
            if conservative_sl_first:
                sl_px_exec, sl_tag = compute_sl_fill_price(decision, sl_px, op, hi, lo, overshoot_factor)
                exit_legs.append({"fraction": rem_fraction, "exit_px": sl_px_exec, "leg_type": "SL", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
                rem_fraction = 0.0
                exit_status = "SL_TIEBREAK" if sl_tag == "SL" else "SL_GAP_TIEBREAK"
                break
        elif sl_hit:
            sl_px_exec, sl_tag = compute_sl_fill_price(decision, sl_px, op, hi, lo, overshoot_factor)
            exit_legs.append({"fraction": rem_fraction, "exit_px": sl_px_exec, "leg_type": "SL", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
            rem_fraction = 0.0
            exit_status = "TP_PARTIAL_THEN_" + sl_tag if tp_filled_fraction > 0 else sl_tag
            break

        if tp_hit and rem_fraction > 0:
            if tp_is_maker:
                rem_notional = filled_notional * rem_fraction
                tp_frac_of_rem = compute_tp_maker_fill_ratio(
                    decision, tp_px, hi, lo, bar_qvol, rem_notional, tp_cap, allow_touch, touch_ratio
                )
            else:
                tp_frac_of_rem = 1.0

            if tp_frac_of_rem > 0:
                filled_now = rem_fraction * tp_frac_of_rem
                exit_legs.append({"fraction": filled_now, "exit_px": tp_px, "leg_type": "TP", "bar_open_ms": b_open_ms, "bar_close_ms": b_close_ms})
                tp_filled_fraction += filled_now
                rem_fraction = max(0.0, rem_fraction - filled_now)
                if rem_fraction <= 1e-6:
                    rem_fraction = 0.0
                    exit_status = "TP_PROXY_FILLED" if tp_is_maker else "TP"
                    break

    if rem_fraction > 1e-6:
        last_bar = k_after.iloc[end_idx - 1]
        exit_legs.append({
            "fraction": rem_fraction,
            "exit_px": float(last_bar["close"]),
            "leg_type": "TIMEOUT",
            "bar_open_ms": int(last_bar["open_time_utc_ms"]),
            "bar_close_ms": int(last_bar["close_time_utc_ms"]),
        })
        exit_status = "TP_PARTIAL_THEN_TIMEOUT" if tp_filled_fraction > 0 else "TIMEOUT"

    final_exit_close_ms = max(int(leg["bar_close_ms"]) for leg in exit_legs)
    hold_time_ambiguous = (not fill_time_is_exact) or (taker_bar_offset_ms > 0)
    hold_time_uncertainty_ms = (fill_time_upper_ms - fill_time_lower_ms) + (
        abs(final_exit_close_ms - target_exit_ms) if exit_status.endswith("TIMEOUT") else 0
    )

    maker_fee = float(ev_cfg["maker_fee_pct"])
    taker_fee = float(ev_cfg["taker_fee_pct"])
    entry_fee_pct = maker_fee if mode == "MAKER" else taker_fee
    entry_slip_pct = 0.0 if mode == "MAKER" else float(ev_cfg["taker_entry_slippage_pct"])
    mkt_exit_slip = float(ev_cfg["market_exit_slippage_pct"])

    eff_entry_px = entry_px * (1.0 + side_sign * entry_slip_pct / 100.0)
    pos_qty = filled_notional / eff_entry_px

    blended_exit_px = 0.0
    total_price_pnl_usd = 0.0
    total_exit_fee_usd = 0.0
    weighted_exit_fee_pct = 0.0
    weighted_exit_slip_pct = 0.0

    for leg in exit_legs:
        frac, raw_xpx, leg_type = float(leg["fraction"]), float(leg["exit_px"]), str(leg["leg_type"])
        blended_exit_px += frac * raw_xpx
        if leg_type == "TP" and tp_is_maker:
            x_fee_pct, x_slip_pct = maker_fee, 0.0
        else:
            x_fee_pct, x_slip_pct = taker_fee, mkt_exit_slip
        eff_xpx = raw_xpx * (1.0 - side_sign * x_slip_pct / 100.0)
        leg_qty = pos_qty * frac
        total_price_pnl_usd += side_sign * leg_qty * (eff_xpx - eff_entry_px)
        total_exit_fee_usd += leg_qty * eff_xpx * (x_fee_pct / 100.0)
        weighted_exit_fee_pct += frac * x_fee_pct
        weighted_exit_slip_pct += frac * x_slip_pct

    entry_fee_usd = pos_qty * eff_entry_px * (entry_fee_pct / 100.0)
    total_fee_usd = entry_fee_usd + total_exit_fee_usd

    f_info = classify_funding_cashflows_usdt(
        decision, pos_qty, eff_entry_px,
        fill_bar_open_ms, fill_bar_close_ms,
        exit_legs, exact_fill_time_ms, sym_funding,
    )
    funding_applied_usd = _select_applied_funding(f_info, ev_cfg.get("funding_boundary_policy", "conservative"))
    net_usd = total_price_pnl_usd - total_fee_usd + funding_applied_usd
    net_unlev_pct = (net_usd / filled_notional) * 100.0
    gross_price_pnl_pct = side_sign * (blended_exit_px / entry_px - 1.0) * 100.0
    mae_upper_pct = max(mae_confirmed_pct, mae_ambiguous_bar_pct)

    return {
        "filled": True,
        "fill_status": fill_status,
        "exit_status": exit_status,
        "ambiguous_fill_bar": ambiguous_fill_bar,
        "fill_ratio": fill_ratio,
        "estimated_tp_fill_ratio": round(tp_filled_fraction, 4),
        "fill_deadline_ms": fill_deadline_ms,
        "fill_timeout_boundary_ambiguous": timeout_boundary_ambig,
        "fill_timeout_excess_ms": timeout_excess_ms,
        "fill_time_is_exact": fill_time_is_exact,
        "fill_time_proxy_ms": fill_time_proxy_ms,
        "fill_time_lower_ms": fill_time_lower_ms,
        "fill_time_upper_ms": fill_time_upper_ms,
        "exit_time_utc_ms": final_exit_close_ms,
        "maker_signal_mid_bar": maker_signal_mid_bar,
        "maker_wait_to_next_bar_ms": maker_wait_to_next_bar_ms,
        "hold_time_ambiguous": hold_time_ambiguous,
        "hold_time_uncertainty_ms": hold_time_uncertainty_ms,
        "exit_price": round(blended_exit_px, 8),
        "mae_confirmed_pct": round(mae_confirmed_pct, 4),
        "mae_ambiguous_bar_pct": round(mae_ambiguous_bar_pct, 4),
        "mae_pct": round(mae_upper_pct, 4),
        "gross_price_pnl_pct": round(gross_price_pnl_pct, 4),
        "fee_pct": round(entry_fee_pct + weighted_exit_fee_pct, 4),
        "slippage_pct": round(entry_slip_pct + weighted_exit_slip_pct, 4),
        "funding_boundary_status": f_info["funding_boundary_status"],
        "confirmed_funding_count": f_info["confirmed_count"],
        "boundary_funding_count": f_info["boundary_count"],
        "funding_excl_ambig_usdt": round(f_info["usd_excl_ambig"], 4),
        "funding_incl_ambig_usdt": round(f_info["usd_incl_ambig"], 4),
        "funding_applied_usdt": round(funding_applied_usd, 4),
        "net_usd": net_usd,
        "net_unlevered_pct": round(net_unlev_pct, 4),
        "filled_notional": filled_notional,
    }


def _resolve_execution_reference_ms(sig: pd.Series) -> int:
    """
    Issue #1 Fix: Prefer execution_proxy_time_ms (bound to quote_exchange_time_ms),
    falling back to quote_exchange_time_ms, then signal_time_ms for legacy rows.
    """
    for key in ("execution_proxy_time_ms", "quote_exchange_time_ms", "signal_time_ms"):
        val = sig.get(key)
        if val is not None and pd.notna(val):
            return int(val)
    raise ValueError("Signal missing execution_proxy_time_ms / quote_exchange_time_ms / signal_time_ms")


def evaluate_single_signal(
    sig: pd.Series,
    sym_klines_5m: pd.DataFrame,
    sym_funding: pd.DataFrame,
    ev_cfg: dict[str, Any],
    sym_klines_1m: pd.DataFrame | None = None,
) -> dict[str, Any]:
    decision = str(sig.get("decision", "NO_TRADE")).upper()
    date_str = str(sig.get("signal_date", ""))
    require_exact = require_bool("evaluator.require_exact_session_window", ev_cfg.get("require_exact_session_window", True))

    bars_df, bar_minutes, eval_res_label, fallback_note = select_evaluation_bars(
        date_str, sym_klines_5m, sym_klines_1m, require_exact_window=require_exact
    )

    sig_time_ms = int(sig["signal_time_ms"]) if pd.notna(sig.get("signal_time_ms")) else None
    quote_ex_ms = int(sig["quote_exchange_time_ms"]) if pd.notna(sig.get("quote_exchange_time_ms")) else None
    quote_loc_ms = int(sig["quote_received_local_ms"]) if pd.notna(sig.get("quote_received_local_ms")) else None
    quote_rtt = float(sig["quote_fetch_rtt_ms"]) if pd.notna(sig.get("quote_fetch_rtt_ms")) else None
    quote_ex_to_loc = float(sig["quote_exchange_to_local_ms"]) if pd.notna(sig.get("quote_exchange_to_local_ms")) else None
    clk_offset = float(sig["clock_offset_estimate_ms"]) if pd.notna(sig.get("clock_offset_estimate_ms")) else None
    transit_adj = float(sig["quote_transit_adj_est_ms"]) if pd.notna(sig.get("quote_transit_adj_est_ms")) else None
    actual_exec_ms = int(sig["execution_time_actual_ms"]) if pd.notna(sig.get("execution_time_actual_ms")) else None
    exec_ref_ms = actual_exec_ms if actual_exec_ms is not None else (_resolve_execution_reference_ms(sig) if decision in ("LONG", "SHORT") else sig_time_ms)

    base_out = {
        "signal_id": sig.get("signal_id"),
        "signal_key": sig.get("signal_key", ""),
        "date": date_str,
        "symbol": sig.get("symbol"),
        "setup_name": sig.get("setup_name"),
        "execution_mode": sig.get("execution_mode"),
        "decision": decision,
        "eval_resolution": eval_res_label,
        "data_fallback_note": fallback_note,
        "signal_time_ms": sig_time_ms,
        "quote_exchange_time_ms": quote_ex_ms,
        "quote_received_local_ms": quote_loc_ms,
        "quote_fetch_rtt_ms": quote_rtt,
        "quote_exchange_to_local_ms": quote_ex_to_loc,
        "clock_offset_estimate_ms": clk_offset,
        "quote_transit_adj_est_ms": transit_adj,
        "execution_proxy_time_ms": exec_ref_ms,
        "execution_time_actual_ms": actual_exec_ms,
        "entry_price": sig.get("entry_price"),
        "tp_price": sig.get("tp_price"),
        "sl_price": sig.get("sl_price"),
        "planned_hold_min": sig.get("planned_hold_min"),
    }

    if decision not in ("LONG", "SHORT"):
        return {**base_out, "fill_status": "NO_TRADE", "exit_status": "NO_TRADE", "fn_filled": False, "any_scenario_filled": False, "ambiguous_fill_bar": False, "estimated_fn_fill_ratio": 0.0}

    if bars_df.empty or bar_minutes == 0:
        tag = "INCOMPLETE_KLINE_DATA" if fallback_note == "INCOMPLETE_KLINE_DATA" else "NO_KLINE_DATA"
        return {**base_out, "fill_status": tag, "exit_status": tag, "fn_filled": False, "any_scenario_filled": False, "ambiguous_fill_bar": False, "estimated_fn_fill_ratio": 0.0}

    mode = str(sig.get("execution_mode", "MAKER")).upper()
    entry_px = float(sig["entry_price"])
    tp_px = float(sig["tp_price"])
    sl_px = float(sig["sl_price"])
    hold_min = int(sig.get("planned_hold_min", 10))
    timeout_min = int(sig.get("fill_timeout_min", 5))
    cap = float(ev_cfg.get("maker_volume_participation_cap", 0.05))
    fn_target = float(ev_cfg["fixed_notional_usdt"])
    fm_alloc = float(ev_cfg["fixed_margin_usdt"])

    fn_sim = simulate_position_path(
        decision, mode, int(exec_ref_ms), entry_px, tp_px, sl_px, hold_min, timeout_min,
        fn_target, cap, bars_df, bar_minutes, sym_funding, ev_cfg,
    )

    out: dict[str, Any] = {
        **base_out,
        "fill_status": fn_sim["fill_status"],
        "exit_status": fn_sim["exit_status"],
        "fn_filled": bool(fn_sim["filled"]),
        "any_scenario_filled": bool(fn_sim["filled"]),
        "ambiguous_fill_bar": bool(fn_sim.get("ambiguous_fill_bar", False)),
        "estimated_fn_fill_ratio": float(fn_sim.get("fill_ratio", 0.0)),
        "estimated_tp_fill_ratio": float(fn_sim.get("estimated_tp_fill_ratio", 0.0)) if fn_sim["filled"] else 0.0,
        "maker_timeout_bound_label": (
            "STRICT_TIMEOUT_LOWER_BOUND"
            if str(ev_cfg.get("maker_timeout_policy", "strict_within_deadline")).lower() == "strict_within_deadline"
            else "STRADDLE_UPPER_BOUND"
        ) if mode == "MAKER" else "TAKER_IMMEDIATE",
        "fill_deadline_ms": fn_sim.get("fill_deadline_ms"),
        "fill_timeout_boundary_ambiguous": bool(fn_sim.get("fill_timeout_boundary_ambiguous", False)),
        "fill_timeout_excess_ms": int(fn_sim.get("fill_timeout_excess_ms", 0)),
    }

    # Condition #2: Run flag_straddling_bar sensitivity alongside strict_within_deadline for Maker orders
    if mode == "MAKER":
        strad_cfg = {**ev_cfg, "maker_timeout_policy": "flag_straddling_bar"}
        strad_sim = simulate_position_path(
            decision, mode, int(exec_ref_ms), entry_px, tp_px, sl_px, hold_min, timeout_min,
            fn_target, cap, bars_df, bar_minutes, sym_funding, strad_cfg,
        )
        out["sens_timeout_straddle_filled"] = bool(strad_sim["filled"])
        out["sens_timeout_straddle_ambig"] = bool(strad_sim.get("fill_timeout_boundary_ambiguous", False))
        out["sens_timeout_straddle_fn_net_usdt"] = round(strad_sim["net_usd"], 2) if strad_sim["filled"] else 0.0
    else:
        out["sens_timeout_straddle_filled"] = bool(fn_sim["filled"])
        out["sens_timeout_straddle_ambig"] = False
        out["sens_timeout_straddle_fn_net_usdt"] = round(fn_sim["net_usd"], 2) if fn_sim["filled"] else 0.0

    if fn_sim["filled"]:
        out.update({
            "fill_time_is_exact": fn_sim["fill_time_is_exact"],
            "fill_time_proxy_ms": fn_sim["fill_time_proxy_ms"],
            "fill_time_lower_ms": fn_sim["fill_time_lower_ms"],
            "fill_time_upper_ms": fn_sim["fill_time_upper_ms"],
            "fill_time_ub": dt.datetime.fromtimestamp(fn_sim["fill_time_proxy_ms"] / 1000.0, tz=UTC8).strftime("%H:%M:%S"),
            "exit_time_utc_ms": fn_sim["exit_time_utc_ms"],
            "exit_time_ub": dt.datetime.fromtimestamp(fn_sim["exit_time_utc_ms"] / 1000.0, tz=UTC8).strftime("%H:%M:%S"),
            "maker_signal_mid_bar": fn_sim["maker_signal_mid_bar"],
            "maker_wait_to_next_bar_ms": fn_sim["maker_wait_to_next_bar_ms"],
            "hold_time_ambiguous": fn_sim["hold_time_ambiguous"],
            "hold_time_uncertainty_ms": fn_sim["hold_time_uncertainty_ms"],
            "exit_price": fn_sim["exit_price"],
            "mae_confirmed_pct": fn_sim["mae_confirmed_pct"],
            "mae_ambiguous_bar_pct": fn_sim["mae_ambiguous_bar_pct"],
            "mae_pct": fn_sim["mae_pct"],
            "gross_price_pnl_pct": fn_sim["gross_price_pnl_pct"],
            "fee_pct": fn_sim["fee_pct"],
            "slippage_pct": fn_sim["slippage_pct"],
            "funding_boundary_status": fn_sim["funding_boundary_status"],
            "confirmed_funding_count": fn_sim["confirmed_count"] if "confirmed_count" in fn_sim else fn_sim["confirmed_funding_count"],
            "boundary_funding_count": fn_sim["boundary_funding_count"],
            "fn_funding_excl_ambig_usdt": fn_sim["funding_excl_ambig_usdt"],
            "fn_funding_incl_ambig_usdt": fn_sim["funding_incl_ambig_usdt"],
            "fn_funding_applied_usdt": fn_sim["funding_applied_usdt"],
            "net_unlevered_pct": fn_sim["net_unlevered_pct"],
        })

    for lev in ev_cfg["leverages"]:
        if fn_sim["filled"]:
            approx_liq = fn_sim["mae_pct"] >= (100.0 / lev)
            fn_alloc_margin = fn_target / lev
            fn_deployed_margin = fn_sim["filled_notional"] / lev
            fn_net = -fn_deployed_margin if (approx_liq or fn_sim["net_usd"] <= -fn_deployed_margin) else fn_sim["net_usd"]
            out[f"fn_net_pnl_{lev}x_usdt"] = round(fn_net, 2)
            out[f"fn_roi_allocated_{lev}x_pct"] = round((fn_net / fn_alloc_margin) * 100.0, 2)
            out[f"fn_roi_deployed_{lev}x_pct"] = round((fn_net / fn_deployed_margin) * 100.0, 2) if fn_deployed_margin > 0 else 0.0
        else:
            out[f"fn_net_pnl_{lev}x_usdt"] = 0.0
            out[f"fn_roi_allocated_{lev}x_pct"] = 0.0
            out[f"fn_roi_deployed_{lev}x_pct"] = 0.0

        fm_target_notional = fm_alloc * lev
        fm_sim = simulate_position_path(
            decision, mode, int(exec_ref_ms), entry_px, tp_px, sl_px, hold_min, timeout_min,
            fm_target_notional, cap, bars_df, bar_minutes, sym_funding, ev_cfg,
        )
        if fm_sim["filled"]:
            out["any_scenario_filled"] = True
            fm_fill_r = fm_sim["fill_ratio"]
            fm_deployed_margin = fm_alloc * fm_fill_r
            fm_approx_liq = fm_sim["mae_pct"] >= (100.0 / lev)
            fm_net = -fm_deployed_margin if (fm_approx_liq or fm_sim["net_usd"] <= -fm_deployed_margin) else fm_sim["net_usd"]
            out[f"fm_filled_{lev}x"] = True
            out[f"fm_fill_ratio_{lev}x"] = fm_fill_r
            out[f"fm_net_pnl_{lev}x_usdt"] = round(fm_net, 2)
            out[f"fm_roi_allocated_{lev}x_pct"] = round((fm_net / fm_alloc) * 100.0, 2)
            out[f"fm_roi_deployed_{lev}x_pct"] = round((fm_net / fm_deployed_margin) * 100.0, 2) if fm_deployed_margin > 0 else 0.0
            out[f"approx_liq_flag_{lev}x"] = bool(fm_approx_liq)
        else:
            out[f"fm_filled_{lev}x"] = False
            out[f"fm_fill_ratio_{lev}x"] = 0.0
            out[f"fm_net_pnl_{lev}x_usdt"] = 0.0
            out[f"fm_roi_allocated_{lev}x_pct"] = 0.0
            out[f"fm_roi_deployed_{lev}x_pct"] = 0.0
            out[f"approx_liq_flag_{lev}x"] = False

    for sens_cap in ev_cfg.get("maker_participation_sensitivity", [0.01, 0.02, 0.05]):
        tag = int(round(sens_cap * 100))
        if mode == "MAKER":
            s_sim = simulate_position_path(
                decision, mode, int(exec_ref_ms), entry_px, tp_px, sl_px, hold_min, timeout_min,
                fn_target, float(sens_cap), bars_df, bar_minutes, sym_funding, ev_cfg,
            )
            out[f"sens_cap{tag}p_est_fill_ratio"] = s_sim["fill_ratio"] if s_sim["filled"] else 0.0
            out[f"sens_cap{tag}p_fn_net_usdt"] = round(s_sim["net_usd"], 2) if s_sim["filled"] else 0.0
        else:
            out[f"sens_cap{tag}p_est_fill_ratio"] = 1.0 if fn_sim["filled"] else 0.0
            out[f"sens_cap{tag}p_fn_net_usdt"] = round(fn_sim["net_usd"], 2) if fn_sim["filled"] else 0.0

    for touch_r in ev_cfg.get("touch_fill_sensitivity", [0.0, 0.25, 0.50]):
        ttag = int(round(touch_r * 100))
        t_cfg = {**ev_cfg, "allow_touch_partial_fill": touch_r > 0.0, "touch_partial_fill_ratio": float(touch_r)}
        t_sim = simulate_position_path(
            decision, mode, int(exec_ref_ms), entry_px, tp_px, sl_px, hold_min, timeout_min,
            fn_target, cap, bars_df, bar_minutes, sym_funding, t_cfg,
        )
        out[f"sens_touch{ttag}p_est_tp_ratio"] = t_sim["estimated_tp_fill_ratio"] if t_sim["filled"] else 0.0
        out[f"sens_touch{ttag}p_fn_net_usdt"] = round(t_sim["net_usd"], 2) if t_sim["filled"] else 0.0

    return out


def _build_eval_columns(ev_cfg: dict[str, Any]) -> list[str]:
    cols = list(EVALUATION_BASE_COLUMNS)
    for lev in ev_cfg["leverages"]:
        cols.extend([
            f"fn_net_pnl_{lev}x_usdt", f"fn_roi_allocated_{lev}x_pct", f"fn_roi_deployed_{lev}x_pct",
            f"fm_filled_{lev}x", f"fm_fill_ratio_{lev}x", f"fm_net_pnl_{lev}x_usdt",
            f"fm_roi_allocated_{lev}x_pct", f"fm_roi_deployed_{lev}x_pct",
            f"approx_liq_flag_{lev}x",
        ])
    for sens_cap in ev_cfg.get("maker_participation_sensitivity", [0.01, 0.02, 0.05]):
        tag = int(round(sens_cap * 100))
        cols.extend([f"sens_cap{tag}p_est_fill_ratio", f"sens_cap{tag}p_fn_net_usdt"])
    for touch_r in ev_cfg.get("touch_fill_sensitivity", [0.0, 0.25, 0.50]):
        ttag = int(round(touch_r * 100))
        cols.extend([f"sens_touch{ttag}p_est_tp_ratio", f"sens_touch{ttag}p_fn_net_usdt"])
    return cols


def _build_summary_columns(ev_cfg: dict[str, Any]) -> list[str]:
    cols = list(SUMMARY_BASE_COLUMNS)
    for lev in ev_cfg["leverages"]:
        cols.extend([
            f"fm_filled_count_{lev}x", f"fm_sum_pnl_{lev}x_usdt", f"fn_sum_pnl_{lev}x_usdt",
            f"avg_fm_fill_ratio_{lev}x", f"approx_liq_flags_{lev}x",
        ])
    for sens_cap in ev_cfg.get("maker_participation_sensitivity", [0.01, 0.02, 0.05]):
        tag = int(round(sens_cap * 100))
        cols.append(f"sens_cap{tag}p_sum_fn_usdt")
    for touch_r in ev_cfg.get("touch_fill_sensitivity", [0.0, 0.25, 0.50]):
        ttag = int(round(touch_r * 100))
        cols.append(f"sens_touch{ttag}p_sum_fn_usdt")
    return cols


def evaluate_day(date_str: str, base_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    cfg = load_config()
    ev_cfg = cfg["evaluator"]
    eval_cols = _build_eval_columns(ev_cfg)

    # Issue #4 Fix: Auto-recover signals CSV from ACID SQLite store if present!
    db_path = base_dir / "data" / "signals" / "signals_store.sqlite"
    if db_path.exists():
        export_signals_csv_from_sqlite(date_str, base_dir=base_dir)

    sig_path = base_dir / "data" / "signals" / f"paper_signals_{date_str}.csv"
    k5_path = base_dir / "data" / "klines" / f"klines_{date_str}.csv"
    k1_path = base_dir / "data" / "klines_1m" / f"klines_1m_{date_str}.csv"
    fund_path = base_dir / "data" / "funding" / f"funding_{date_str}.csv"

    sig_df = read_csv_safe(sig_path)
    out_path = base_dir / "data" / "reports" / f"eval_trades_{date_str}.csv"
    if sig_df.empty:
        write_csv_with_headers(pd.DataFrame(), out_path, eval_cols)
        return pd.DataFrame(columns=eval_cols)

    k5_df = read_csv_safe(k5_path)
    k1_df = read_csv_safe(k1_path)
    f_df = read_csv_safe(fund_path)

    results = []
    for _, sig in sig_df.iterrows():
        sym = sig["symbol"]
        sk5 = k5_df[k5_df["symbol"] == sym] if not k5_df.empty else pd.DataFrame()
        sk1 = k1_df[k1_df["symbol"] == sym] if not k1_df.empty else pd.DataFrame()
        sf = f_df[f_df["symbol"] == sym] if not f_df.empty else pd.DataFrame()
        results.append(evaluate_single_signal(sig, sk5, sf, ev_cfg, sym_klines_1m=sk1))

    eval_df = pd.DataFrame(results)
    write_csv_with_headers(eval_df, out_path, eval_cols)
    update_cumulative_summary(base_dir=base_dir, ev_cfg=ev_cfg)
    return eval_df


def update_cumulative_summary(
    base_dir: Path = PROJECT_ROOT,
    ev_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    ev_cfg = ev_cfg or load_config()["evaluator"]
    sum_cols = _build_summary_columns(ev_cfg)
    rep_dir = base_dir / "data" / "reports"
    dfs = [read_csv_safe(fp) for fp in sorted(rep_dir.glob("eval_trades_*.csv"))]
    dfs = [d for d in dfs if not d.empty]
    sum_path = rep_dir / "cumulative_strategy_summary.csv"
    if not dfs:
        write_csv_with_headers(pd.DataFrame(), sum_path, sum_cols)
        return pd.DataFrame(columns=sum_cols)

    all_df = pd.concat(dfs, ignore_index=True)
    summary_rows = []
    for (setup, mode), grp in all_df.groupby(["setup_name", "execution_mode"], dropna=False):
        attempted = grp[grp["decision"].isin(["LONG", "SHORT"])]
        n_att = len(attempted)
        fn_filled = attempted[attempted["fn_filled"] == True]
        n_fill = len(fn_filled)
        n_partial = int((attempted["fill_status"] == "PROXY_PARTIAL_FILL").sum())
        n_unfilled = int((attempted["fill_status"] == "UNFILLED_MAKER").sum())
        n_incomp = int((attempted["fill_status"] == "INCOMPLETE_KLINE_DATA").sum())
        n_ambig_bar = int((attempted["ambiguous_fill_bar"] == True).sum())
        n_ambig_fund = int((fn_filled["funding_boundary_status"] == "FUNDING_BOUNDARY_AMBIGUOUS").sum()) if n_fill else 0

        row: dict[str, Any] = {
            "setup_name": setup,
            "execution_mode": mode,
            "total_signals": len(grp),
            "attempted": n_att,
            "proxy_fill_rate_pct": round((n_fill / n_att * 100.0) if n_att else 0.0, 2),
            "estimated_partial_fill_pct": round((n_partial / n_att * 100.0) if n_att else 0.0, 2),
            "unfilled_rate_pct": round((n_unfilled / n_att * 100.0) if n_att else 0.0, 2),
            "incomplete_kline_count": n_incomp,
            "ambiguous_fill_bar_count": n_ambig_bar,
            "funding_boundary_ambig_count": n_ambig_fund,
            "avg_estimated_fn_fill_ratio": round(fn_filled["estimated_fn_fill_ratio"].mean(), 3) if n_fill else 0.0,
            "win_rate_pct": round(((fn_filled["net_unlevered_pct"] > 0).mean() * 100.0) if n_fill else 0.0, 2),
            "avg_net_unlev_pct": round(fn_filled["net_unlevered_pct"].mean(), 4) if n_fill else 0.0,
            "sens_timeout_straddle_fill_rate_pct": round(
                (attempted["sens_timeout_straddle_filled"].astype(bool).sum() / n_att * 100.0) if n_att and "sens_timeout_straddle_filled" in attempted else 0.0,
                2,
            ),
            "sens_timeout_straddle_sum_fn_usdt": round(
                attempted["sens_timeout_straddle_fn_net_usdt"].sum() if n_att and "sens_timeout_straddle_fn_net_usdt" in attempted else 0.0,
                2,
            ),
        }
        for lev in ev_cfg["leverages"]:
            fm_sub = attempted[attempted[f"fm_filled_{lev}x"] == True]
            row[f"fm_filled_count_{lev}x"] = len(fm_sub)
            row[f"fm_sum_pnl_{lev}x_usdt"] = round(fm_sub[f"fm_net_pnl_{lev}x_usdt"].sum(), 2) if len(fm_sub) else 0.0
            row[f"fn_sum_pnl_{lev}x_usdt"] = round(fn_filled[f"fn_net_pnl_{lev}x_usdt"].sum(), 2) if n_fill else 0.0
            row[f"avg_fm_fill_ratio_{lev}x"] = round(fm_sub[f"fm_fill_ratio_{lev}x"].mean(), 3) if len(fm_sub) else 0.0
            row[f"approx_liq_flags_{lev}x"] = int(fm_sub[f"approx_liq_flag_{lev}x"].sum()) if len(fm_sub) else 0
        for sens_cap in ev_cfg.get("maker_participation_sensitivity", [0.01, 0.02, 0.05]):
            tag = int(round(sens_cap * 100))
            row[f"sens_cap{tag}p_sum_fn_usdt"] = round(attempted[f"sens_cap{tag}p_fn_net_usdt"].sum(), 2) if n_att else 0.0
        for touch_r in ev_cfg.get("touch_fill_sensitivity", [0.0, 0.25, 0.50]):
            ttag = int(round(touch_r * 100))
            row[f"sens_touch{ttag}p_sum_fn_usdt"] = round(attempted[f"sens_touch{ttag}p_fn_net_usdt"].sum(), 2) if n_att else 0.0
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    write_csv_with_headers(sum_df, sum_path, sum_cols)
    return sum_df


if __name__ == "__main__":
    evaluate_day(dt.datetime.now(UTC8).strftime("%Y-%m-%d"))
