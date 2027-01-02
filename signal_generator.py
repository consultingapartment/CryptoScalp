import datetime as dt
import logging
import math
from typing import Any

import numpy as np

from common import PROJECT_ROOT, SIGNAL_COLUMNS, UTC8, get_json, load_config, read_csv_safe
from ma_context import (
    BINANCE_MAX_KLINE_LIMIT,
    DEFAULT_CUMULATIVE_SUMMARY_FILENAME,
    INTERVAL_MS_MAP,
    build_market_regime_tag,
    calc_bollinger_z,
    calc_ma,
    compute_trade_plan,
    evaluate_ma_context,
    load_paper_track_record,
    parse_non_negative_rv,
    require_bool,
    require_finite_float,
    require_hhmm,
    require_strict_int,
    strict_int_ms,
    validate_closed_klines,
)
from pre_entry_gate import log_paper_signal
from telegram_notifier import notify_error, notify_signals

logger = logging.getLogger(__name__)

VALID_SETUP_NAMES = {
    "POST_0800_PRE_FUNDING_DRIFT_FADE",
    "MA_PULLBACK_REJECTION",
    "INTRADAY_IMPULSE_MOMENTUM",
    "MEAN_REVERSION_ZSCORE",
}

# ======================================================================
# MODULE 2 (07:00-09:45 UTC+8): RULE-BASED SIGNAL GENERATOR (v3.2.6 Stable)
# Final hardening fixes:
#  1) Strict boolean validation (require_bool) across ALL config toggles —
#     rejects string "false"/"0" so disabled flags never flip to True.
#  2) Strict 24h 'HH:MM' format (fullmatch) & chronological order checks.
#  3) Safe hard_filter_setups normalization (accepts single setup string or
#     list/tuple; validates against VALID_SETUP_NAMES; never splits chars).
#  4) Pre-multiplication overflow guard for ema_warmup_multiplier (raises
#     ValueError, never OverflowError) + exact 1,500 vs 1,501 boundary check.
#  5) Full raw-payload PIT validation: open_time alignment, exact close_time,
#     ordering, AND consecutive continuity checked across ALL raw bars
#     (including the latest open bar) before closed-bar filtering.
# ======================================================================


def _validate_ma_type_str(value: Any, name: str) -> str:
    mt = str(value).strip().upper()
    if mt not in {"SMA", "EMA"}:
        raise ValueError(f"{name} must be 'SMA' or 'EMA', got {value!r}")
    return mt


def _validate_ascending_periods(raw: Any, expected_len: int, name: str) -> list[int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != expected_len:
        raise ValueError(f"{name} must be a list of {expected_len} ascending integers, got {raw!r}")
    vals = [require_strict_int(f"{name}[{i}]", x, min_val=1) for i, x in enumerate(raw)]
    if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
        raise ValueError(f"{name} must be strictly ascending, got {vals}")
    return vals


def _normalize_hard_filter_setups(raw_setups: Any) -> list[str]:
    if isinstance(raw_setups, str):
        items = [raw_setups]
    elif isinstance(raw_setups, (list, tuple)):
        items = list(raw_setups)
    else:
        raise ValueError(f"ma_context.hard_filter_setups must be a list of setup names, got {raw_setups!r}")

    normalized: list[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, str):
            raise ValueError(f"ma_context.hard_filter_setups[{idx}] must be a setup name string, got {item!r}")
        name = item.strip()
        if name not in VALID_SETUP_NAMES:
            raise ValueError(
                f"Unsupported setup name in ma_context.hard_filter_setups[{idx}]: {name!r}. "
                f"Expected one of {sorted(VALID_SETUP_NAMES)}"
            )
        if name not in normalized:
            normalized.append(name)
    return normalized


def _normalize_per_setup_risk_overrides(
    r_cfg: dict[str, Any],
    setup_label: str,
    default_tp_pct: float,
    default_sl_pct: float,
    default_hold_min: int,
) -> dict[str, Any]:
    out = dict(r_cfg)
    out["tp_pct"] = require_finite_float(f"{setup_label}.tp_pct", out.get("tp_pct", default_tp_pct), strictly_positive=True)
    out["sl_pct"] = require_finite_float(
        f"{setup_label}.sl_pct", out.get("sl_pct", default_sl_pct), strictly_positive=True, max_val_exclusive=100.0
    )
    out["hold_min"] = require_strict_int(f"{setup_label}.hold_min", out.get("hold_min", default_hold_min), min_val=1)
    if "use_structural_sl" in out:
        out["use_structural_sl"] = require_bool(f"{setup_label}.use_structural_sl", out["use_structural_sl"])
    return out


def normalize_and_validate_signal_generator_config(sg: dict[str, Any]) -> dict[str, Any]:
    """
    Validate and return a fully normalized copy of the signal_generator config.
    Enforces strict booleans, HH:MM time windows, ascending integer periods,
    finite thresholds, and valid setup names.
    """
    if not isinstance(sg, dict):
        raise ValueError("signal_generator config must be a mapping")

    norm = dict(sg)
    sess_start = require_hhmm("session_start_ub", norm.get("session_start_ub", "07:00"))
    sess_end = require_hhmm("session_end_ub", norm.get("session_end_ub", "09:45"))
    if sess_start >= sess_end:
        raise ValueError(f"session_start_ub ({sess_start}) must be earlier than session_end_ub ({sess_end})")
    norm["session_start_ub"] = sess_start
    norm["session_end_ub"] = sess_end

    norm["max_signals_per_coin_per_day"] = require_strict_int(
        "max_signals_per_coin_per_day", norm.get("max_signals_per_coin_per_day", 3), min_val=1
    )
    exec_modes = norm.get("execution_modes", ["MAKER", "TAKER"])
    if not isinstance(exec_modes, (list, tuple)) or not exec_modes:
        raise ValueError("execution_modes must be a non-empty list of 'MAKER'/'TAKER'")
    norm["execution_modes"] = [str(m).upper() for m in exec_modes]
    for m in norm["execution_modes"]:
        if m not in {"MAKER", "TAKER"}:
            raise ValueError(f"Unsupported execution_mode: {m!r}")

    def_tp = require_finite_float("default_tp_pct", norm.get("default_tp_pct", 1.0), strictly_positive=True)
    def_sl = require_finite_float(
        "default_sl_pct", norm.get("default_sl_pct", 0.65), strictly_positive=True, max_val_exclusive=100.0
    )
    def_hold = require_strict_int("default_hold_min", norm.get("default_hold_min", 20), min_val=1)
    def_timeout = require_strict_int("default_fill_timeout_min", norm.get("default_fill_timeout_min", 5), min_val=1)
    norm["default_tp_pct"] = def_tp
    norm["default_sl_pct"] = def_sl
    norm["default_hold_min"] = def_hold
    norm["default_fill_timeout_min"] = def_timeout
    norm["cumulative_summary_filename"] = str(
        norm.get("cumulative_summary_filename", DEFAULT_CUMULATIVE_SUMMARY_FILENAME)
    )
    norm["market_regime_use_primary_only"] = require_bool(
        "market_regime_use_primary_only", norm.get("market_regime_use_primary_only", True)
    )
    norm["fetch_btc_1h_regime"] = require_bool("fetch_btc_1h_regime", norm.get("fetch_btc_1h_regime", True))
    norm["ema_warmup_multiplier"] = require_finite_float(
        "ema_warmup_multiplier", norm.get("ema_warmup_multiplier", 2.0), min_val=1.0
    )

    ma_cfg = dict(norm.get("ma_context", {}))
    ma_cfg["enabled"] = require_bool("ma_context.enabled", ma_cfg.get("enabled", False))
    ma_cfg["enforce_interval_continuity"] = require_bool(
        "ma_context.enforce_interval_continuity", ma_cfg.get("enforce_interval_continuity", True)
    )
    ma_cfg["require_htf_1h_4h"] = require_bool("ma_context.require_htf_1h_4h", ma_cfg.get("require_htf_1h_4h", False))
    ma_cfg["fail_closed_on_ma_unavailable"] = require_bool(
        "ma_context.fail_closed_on_ma_unavailable", ma_cfg.get("fail_closed_on_ma_unavailable", True)
    )
    ma_cfg["block_fade_against_strong_trend"] = require_bool(
        "ma_context.block_fade_against_strong_trend", ma_cfg.get("block_fade_against_strong_trend", True)
    )
    ma_cfg["hard_filter"] = require_bool("ma_context.hard_filter", ma_cfg.get("hard_filter", False))
    ma_cfg["require_stacked"] = require_bool("ma_context.require_stacked", ma_cfg.get("require_stacked", False))
    ma_cfg["hard_filter_setups"] = _normalize_hard_filter_setups(
        ma_cfg.get("hard_filter_setups", ["INTRADAY_IMPULSE_MOMENTUM"])
    )
    if ma_cfg["enabled"]:
        ma_cfg["ma_type"] = _validate_ma_type_str(ma_cfg.get("ma_type", "SMA"), "ma_context.ma_type")
        ma_cfg["periods_5m"] = _validate_ascending_periods(ma_cfg.get("periods_5m", [9, 29, 99]), 3, "ma_context.periods_5m")
        ma_cfg["periods_15m"] = _validate_ascending_periods(ma_cfg.get("periods_15m", [9, 29]), 2, "ma_context.periods_15m")
        if "ema_warmup_multiplier" in ma_cfg:
            ma_cfg["ema_warmup_multiplier"] = require_finite_float(
                "ma_context.ema_warmup_multiplier", ma_cfg["ema_warmup_multiplier"], min_val=1.0
            )
    norm["ma_context"] = ma_cfg

    plan_cfg = dict(norm.get("trade_plan", {}))
    if plan_cfg:
        plan_cfg["use_structural_sl"] = require_bool(
            "trade_plan.use_structural_sl", plan_cfg.get("use_structural_sl", True)
        )
        plan_cfg["swing_lookback_bars"] = require_strict_int(
            "trade_plan.swing_lookback_bars", plan_cfg.get("swing_lookback_bars", 5), min_val=1
        )
        plan_cfg["sl_buffer_pct"] = require_finite_float(
            "trade_plan.sl_buffer_pct", plan_cfg.get("sl_buffer_pct", 0.05), min_val=0.0, max_val_exclusive=100.0
        )
        min_sl = require_finite_float(
            "trade_plan.min_sl_pct", plan_cfg.get("min_sl_pct", 0.45), strictly_positive=True, max_val_exclusive=100.0
        )
        max_sl = require_finite_float(
            "trade_plan.max_sl_pct", plan_cfg.get("max_sl_pct", 1.10), strictly_positive=True, max_val_exclusive=100.0
        )
        if max_sl < min_sl:
            raise ValueError(f"trade_plan.max_sl_pct ({max_sl}) < min_sl_pct ({min_sl})")
        rr = require_finite_float("trade_plan.rr_ratio", plan_cfg.get("rr_ratio", 1.50), strictly_positive=True)
        require_finite_float("trade_plan.max_sl_pct * rr_ratio", max_sl * rr, strictly_positive=True)
        plan_cfg["min_sl_pct"] = min_sl
        plan_cfg["max_sl_pct"] = max_sl
        plan_cfg["rr_ratio"] = rr
        plan_cfg["stretch_warn_rv_mult"] = require_finite_float(
            "trade_plan.stretch_warn_rv_mult", plan_cfg.get("stretch_warn_rv_mult", 1.35), strictly_positive=True
        )
        plan_cfg["stretch_warn_abs_pct"] = require_finite_float(
            "trade_plan.stretch_warn_abs_pct", plan_cfg.get("stretch_warn_abs_pct", 1.80), strictly_positive=True
        )
    norm["trade_plan"] = plan_cfg

    fade_cfg = dict(norm.get("post_0800_pre_funding_drift_fade", {"enabled": False}))
    fade_cfg["enabled"] = require_bool("post_0800_pre_funding_drift_fade.enabled", fade_cfg.get("enabled", True))
    if fade_cfg["enabled"]:
        fade_cfg = _normalize_per_setup_risk_overrides(fade_cfg, "post_0800_pre_funding_drift_fade", def_tp, def_sl, def_hold)
        fw_start = require_hhmm("fade.fade_window_start_ub", fade_cfg.get("fade_window_start_ub", "08:00"))
        fw_end = require_hhmm("fade.fade_window_end_ub", fade_cfg.get("fade_window_end_ub", "08:15"))
        if fw_start > fw_end:
            raise ValueError(f"fade_window_start_ub ({fw_start}) must be <= fade_window_end_ub ({fw_end})")
        fade_cfg["fade_window_start_ub"] = fw_start
        fade_cfg["fade_window_end_ub"] = fw_end
        min_p = require_finite_float("fade.min_pre30_abs_pct", fade_cfg.get("min_pre30_abs_pct", 0.40), min_val=0.0)
        max_p = require_finite_float("fade.max_pre30_abs_pct", fade_cfg.get("max_pre30_abs_pct", 1.50), strictly_positive=True)
        if max_p <= min_p:
            raise ValueError(f"fade.max_pre30_abs_pct ({max_p}) must be > min_pre30_abs_pct ({min_p})")
        fade_cfg["min_pre30_abs_pct"] = min_p
        fade_cfg["max_pre30_abs_pct"] = max_p
    norm["post_0800_pre_funding_drift_fade"] = fade_cfg

    imp_cfg = dict(norm.get("impulse_momentum", {"enabled": False}))
    imp_cfg["enabled"] = require_bool("impulse_momentum.enabled", imp_cfg.get("enabled", True))
    if imp_cfg["enabled"]:
        imp_cfg = _normalize_per_setup_risk_overrides(imp_cfg, "impulse_momentum", def_tp, def_sl, def_hold)
        imp_cfg["start_ub"] = require_hhmm("impulse_momentum.start_ub", imp_cfg.get("start_ub", "07:05"))
        min_r = require_finite_float("impulse.min_bar_log_ret_pct", imp_cfg.get("min_bar_log_ret_pct", 0.55), strictly_positive=True)
        imp_cfg["min_bar_log_ret_pct"] = min_r
        if imp_cfg.get("max_bar_log_ret_pct") is not None:
            max_r = require_finite_float("impulse.max_bar_log_ret_pct", imp_cfg["max_bar_log_ret_pct"], strictly_positive=True)
            if max_r < min_r:
                raise ValueError(f"impulse.max_bar_log_ret_pct ({max_r}) < min_bar_log_ret_pct ({min_r})")
            imp_cfg["max_bar_log_ret_pct"] = max_r
        imp_cfg["min_vol_ratio"] = require_finite_float("impulse.min_vol_ratio", imp_cfg.get("min_vol_ratio", 1.7), strictly_positive=True)
        imp_cfg["long_min_taker_buy_pct"] = require_finite_float(
            "impulse.long_min_taker_buy_pct", imp_cfg.get("long_min_taker_buy_pct", 58.0), min_val=0.0, max_val=100.0
        )
        imp_cfg["short_max_taker_buy_pct"] = require_finite_float(
            "impulse.short_max_taker_buy_pct", imp_cfg.get("short_max_taker_buy_pct", 42.0), min_val=0.0, max_val=100.0
        )
        if imp_cfg.get("max_adverse_wick_ratio") is not None:
            imp_cfg["max_adverse_wick_ratio"] = require_finite_float(
                "impulse.max_adverse_wick_ratio", imp_cfg["max_adverse_wick_ratio"], min_val=0.0, max_val=1.0
            )
        imp_cfg["bb_period"] = require_strict_int("impulse.bb_period", imp_cfg.get("bb_period", 20), min_val=2)
        if imp_cfg.get("bb_climax_std") is not None:
            imp_cfg["bb_climax_std"] = require_finite_float(
                "impulse.bb_climax_std", imp_cfg["bb_climax_std"], strictly_positive=True
            )
    norm["impulse_momentum"] = imp_cfg

    pb_cfg = dict(norm.get("ma_pullback_rejection", {"enabled": False}))
    pb_cfg["enabled"] = require_bool("ma_pullback_rejection.enabled", pb_cfg.get("enabled", False))
    if pb_cfg["enabled"]:
        pb_cfg = _normalize_per_setup_risk_overrides(pb_cfg, "ma_pullback_rejection", def_tp, def_sl, def_hold)
        pb_cfg["start_ub"] = require_hhmm("ma_pullback_rejection.start_ub", pb_cfg.get("start_ub", "07:05"))
        pb_cfg["ma_type"] = _validate_ma_type_str(pb_cfg.get("ma_type", "SMA"), "ma_pullback_rejection.ma_type")
        pb_cfg["periods"] = _validate_ascending_periods(pb_cfg.get("periods", [9, 29, 99]), 3, "ma_pullback_rejection.periods")
        pb_cfg["pullback_lookback_bars"] = require_strict_int(
            "ma_pullback_rejection.pullback_lookback_bars", pb_cfg.get("pullback_lookback_bars", 3), min_val=1
        )
        pb_cfg["touch_tolerance_pct"] = require_finite_float(
            "ma_pullback_rejection.touch_tolerance_pct", pb_cfg.get("touch_tolerance_pct", 0.08), min_val=0.0
        )
        pb_cfg["ma_slow_buffer_pct"] = require_finite_float(
            "ma_pullback_rejection.ma_slow_buffer_pct", pb_cfg.get("ma_slow_buffer_pct", 0.30), min_val=0.0
        )
        min_r = require_finite_float(
            "ma_pullback_rejection.min_bar_log_ret_pct", pb_cfg.get("min_bar_log_ret_pct", 0.22), strictly_positive=True
        )
        max_r = require_finite_float(
            "ma_pullback_rejection.max_bar_log_ret_pct", pb_cfg.get("max_bar_log_ret_pct", 1.20), strictly_positive=True
        )
        if max_r < min_r:
            raise ValueError(f"ma_pullback_rejection.max_bar_log_ret_pct ({max_r}) < min_bar_log_ret_pct ({min_r})")
        pb_cfg["min_bar_log_ret_pct"] = min_r
        pb_cfg["max_bar_log_ret_pct"] = max_r
        pb_cfg["min_vol_ratio"] = require_finite_float(
            "ma_pullback_rejection.min_vol_ratio", pb_cfg.get("min_vol_ratio", 1.10), strictly_positive=True
        )
        pb_cfg["long_min_taker_buy_pct"] = require_finite_float(
            "ma_pullback_rejection.long_min_taker_buy_pct", pb_cfg.get("long_min_taker_buy_pct", 52.0), min_val=0.0, max_val=100.0
        )
        pb_cfg["short_max_taker_buy_pct"] = require_finite_float(
            "ma_pullback_rejection.short_max_taker_buy_pct", pb_cfg.get("short_max_taker_buy_pct", 48.0), min_val=0.0, max_val=100.0
        )
        pb_cfg["max_adverse_wick_ratio"] = require_finite_float(
            "ma_pullback_rejection.max_adverse_wick_ratio", pb_cfg.get("max_adverse_wick_ratio", 0.35), min_val=0.0, max_val=1.0
        )
        pb_cfg["bb_period"] = require_strict_int("ma_pullback_rejection.bb_period", pb_cfg.get("bb_period", 20), min_val=2)
        pb_cfg["bb_climax_std"] = require_finite_float(
            "ma_pullback_rejection.bb_climax_std", pb_cfg.get("bb_climax_std", 2.3), strictly_positive=True
        )
    norm["ma_pullback_rejection"] = pb_cfg

    z_cfg = dict(norm.get("zscore_reversion", {"enabled": False}))
    z_cfg["enabled"] = require_bool("zscore_reversion.enabled", z_cfg.get("enabled", False))
    if z_cfg["enabled"]:
        z_cfg = _normalize_per_setup_risk_overrides(z_cfg, "zscore_reversion", def_tp, def_sl, def_hold)
        z_cfg["lookback_bars"] = require_strict_int("zscore_reversion.lookback_bars", z_cfg.get("lookback_bars", 12), min_val=2)
        z_cfg["z_threshold"] = require_finite_float("zscore_reversion.z_threshold", z_cfg.get("z_threshold", 2.2), strictly_positive=True)
    norm["zscore_reversion"] = z_cfg

    return norm


def validate_signal_generator_config(sg: dict[str, Any]) -> None:
    """Backward-compatible entry point that validates signal_generator config."""
    normalize_and_validate_signal_generator_config(sg)


def resolve_regime_ma_type(sg: dict[str, Any]) -> str:
    """Resolve MA type for BTC 1H market regime without letting disabled ma_context override pullback."""
    ma_cfg = sg.get("ma_context", {})
    pb_cfg = sg.get("ma_pullback_rejection", {})
    if require_bool("ma_context.enabled", ma_cfg.get("enabled", False)):
        return _validate_ma_type_str(ma_cfg.get("ma_type", "SMA"), "ma_context.ma_type")
    if require_bool("ma_pullback_rejection.enabled", pb_cfg.get("enabled", False)):
        return _validate_ma_type_str(pb_cfg.get("ma_type", "SMA"), "ma_pullback_rejection.ma_type")
    return "SMA"


def _compute_ema_warmup_limit(slow_period: int, warmup_mult: float, tf_desc: str) -> int:
    """Overflow-safe EMA warm-up bar count with strict BINANCE_MAX_KLINE_LIMIT ceiling."""
    if slow_period <= 0:
        return 0
    max_mult = (BINANCE_MAX_KLINE_LIMIT - 2) / float(slow_period)
    if warmup_mult > max_mult:
        raise ValueError(
            f"Required EMA {tf_desc} klines exceed Binance limit ({BINANCE_MAX_KLINE_LIMIT}) "
            f"for slow_period={slow_period}, ema_warmup_multiplier={warmup_mult}"
        )
    target = int(math.ceil(slow_period * warmup_mult)) + 2
    if target > BINANCE_MAX_KLINE_LIMIT:
        raise ValueError(
            f"Required EMA {tf_desc} klines ({target}) exceeds Binance limit ({BINANCE_MAX_KLINE_LIMIT})"
        )
    return target


def compute_required_kline_limits(sg: dict[str, Any]) -> dict[str, int]:
    """
    Compute required Binance kline fetch limits for 5m, 15m, 1h, 4h from active
    strategy & MA settings (including overflow-safe EMA warm-up multiplier + 2-bar buffer).
    Raises ValueError if ANY required SMA OR EMA warm-up count exceeds
    BINANCE_MAX_KLINE_LIMIT (1,500) — NEVER silently caps required bars.
    """
    ma_cfg = sg.get("ma_context", {})
    pb_cfg = sg.get("ma_pullback_rejection", {})
    imp_cfg = sg.get("impulse_momentum", {})
    z_cfg = sg.get("zscore_reversion", {})
    plan_cfg = sg.get("trade_plan", {})

    warmup_mult = require_finite_float(
        "ema_warmup_multiplier",
        ma_cfg.get("ema_warmup_multiplier", sg.get("ema_warmup_multiplier", 2.0)),
        min_val=1.0,
    )

    req_5m_closed = 24
    ema_5m_slow = 0

    if plan_cfg:
        req_5m_closed = max(
            req_5m_closed,
            require_strict_int("swing_lookback_bars", plan_cfg.get("swing_lookback_bars", 5), min_val=1),
        )

    if require_bool("zscore_reversion.enabled", z_cfg.get("enabled", False)):
        req_5m_closed = max(
            req_5m_closed,
            require_strict_int("zscore_reversion.lookback_bars", z_cfg.get("lookback_bars", 12), min_val=2),
        )

    if require_bool("impulse_momentum.enabled", imp_cfg.get("enabled", True)) and imp_cfg.get("bb_climax_std") is not None:
        req_5m_closed = max(
            req_5m_closed,
            require_strict_int("impulse.bb_period", imp_cfg.get("bb_period", 20), min_val=2),
        )

    if require_bool("ma_pullback_rejection.enabled", pb_cfg.get("enabled", False)):
        pb_periods = _validate_ascending_periods(pb_cfg.get("periods", [9, 29, 99]), 3, "ma_pullback_rejection.periods")
        pb_bb = require_strict_int("ma_pullback_rejection.bb_period", pb_cfg.get("bb_period", 20), min_val=2)
        pb_lb = require_strict_int("ma_pullback_rejection.pullback_lookback_bars", pb_cfg.get("pullback_lookback_bars", 3), min_val=1)
        req_5m_closed = max(req_5m_closed, pb_periods[-1] + 1, pb_bb + 1, pb_lb + 1)
        if _validate_ma_type_str(pb_cfg.get("ma_type", "SMA"), "ma_pullback_rejection.ma_type") == "EMA":
            ema_5m_slow = max(ema_5m_slow, pb_periods[-1])

    ma_enabled = require_bool("ma_context.enabled", ma_cfg.get("enabled", False))
    if ma_enabled:
        p5 = _validate_ascending_periods(ma_cfg.get("periods_5m", [9, 29, 99]), 3, "ma_context.periods_5m")
        req_5m_closed = max(req_5m_closed, p5[-1])
        if _validate_ma_type_str(ma_cfg.get("ma_type", "SMA"), "ma_context.ma_type") == "EMA":
            ema_5m_slow = max(ema_5m_slow, p5[-1])

    min_5m_with_buf = req_5m_closed + 2
    if min_5m_with_buf > BINANCE_MAX_KLINE_LIMIT:
        raise ValueError(
            f"Required 5m klines ({min_5m_with_buf}) exceeds Binance limit ({BINANCE_MAX_KLINE_LIMIT})"
        )
    ema_5m_target = _compute_ema_warmup_limit(ema_5m_slow, warmup_mult, "5m")
    limit_5m = max(min_5m_with_buf, ema_5m_target)

    htf_slow = 29
    htf_is_ema = resolve_regime_ma_type(sg) == "EMA"
    if ma_enabled:
        p_htf = _validate_ascending_periods(ma_cfg.get("periods_15m", [9, 29]), 2, "ma_context.periods_15m")
        htf_slow = max(htf_slow, p_htf[-1])
        htf_is_ema = _validate_ma_type_str(ma_cfg.get("ma_type", "SMA"), "ma_context.ma_type") == "EMA"

    min_htf_with_buf = htf_slow + 2
    if min_htf_with_buf > BINANCE_MAX_KLINE_LIMIT:
        raise ValueError(
            f"Required HTF klines ({min_htf_with_buf}) exceeds Binance limit ({BINANCE_MAX_KLINE_LIMIT})"
        )
    ema_htf_target = _compute_ema_warmup_limit(htf_slow, warmup_mult, "HTF") if htf_is_ema else 0
    htf_target = max(min_htf_with_buf, ema_htf_target)

    return {
        "5m": limit_5m,
        "15m": max(60, htf_target),
        "1h": max(40, htf_target),
        "4h": max(40, htf_target),
    }


def evaluate_post_0800_drift_fade(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
    target_date: str | None = None,
) -> tuple[str | None, str, int | None]:
    """
    Fades moderate 07:30-07:55 pre-funding drift right after 08:00 UTC+8.
    Strictly enforces single calendar date (target_date if given, else latest
    bar's UTC+8 date) AND consecutive 5m timestamps for 07:30..07:55.
    """
    if not require_bool("fade.enabled", rule_cfg.get("enabled", True)):
        return None, "", None

    min_pre30 = require_finite_float("min_pre30_abs_pct", rule_cfg.get("min_pre30_abs_pct", 0.40), min_val=0.0)
    max_pre30 = require_finite_float("max_pre30_abs_pct", rule_cfg.get("max_pre30_abs_pct", 1.50), strictly_positive=True)
    if max_pre30 <= min_pre30:
        raise ValueError(f"max_pre30_abs_pct ({max_pre30}) must be > min_pre30_abs_pct ({min_pre30})")

    w_start = require_hhmm("fade_window_start_ub", rule_cfg.get("fade_window_start_ub", "08:00"))
    w_end = require_hhmm("fade_window_end_ub", rule_cfg.get("fade_window_end_ub", "08:15"))
    if w_start > w_end:
        raise ValueError(f"fade_window_start_ub ({w_start}) must be <= fade_window_end_ub ({w_end})")
    if not (w_start <= slot_ub <= w_end) or len(closed_bars) < 6:
        return None, "", None

    ref_date = target_date or dt.datetime.fromtimestamp(
        strict_int_ms(closed_bars[-1][0], "open_time") / 1000.0, tz=UTC8
    ).strftime("%Y-%m-%d")

    target_slots = ["07:30", "07:35", "07:40", "07:45", "07:50", "07:55"]
    by_slot: dict[str, list[Any]] = {}
    for k in closed_bars:
        open_ms = strict_int_ms(k[0], "open_time")
        k_dt = dt.datetime.fromtimestamp(open_ms / 1000.0, tz=UTC8)
        if k_dt.strftime("%Y-%m-%d") != ref_date:
            continue
        k_slot = k_dt.strftime("%H:%M")
        if k_slot in by_slot:
            return None, "", None
        by_slot[k_slot] = k

    if not all(s in by_slot for s in target_slots):
        return None, "", None

    bars_6 = [by_slot[s] for s in target_slots]
    times = [strict_int_ms(k[0], "open_time") for k in bars_6]
    if any(times[i] - times[i - 1] != 300_000 for i in range(1, 6)):
        return None, "", None

    open_0730 = float(bars_6[0][1])
    close_0755 = float(bars_6[-1][4])
    bar_0755_open_ms = times[-1]
    if open_0730 <= 0 or close_0755 <= 0:
        return None, "", None

    pre30_pct = (close_0755 / open_0730 - 1.0) * 100.0
    if min_pre30 <= abs(pre30_pct) <= max_pre30:
        side = "SHORT" if pre30_pct > 0 else "LONG"
        return side, f"pre30_pct={pre30_pct:+.3f}%;eval_slot={slot_ub}", bar_0755_open_ms
    return None, "", None


def evaluate_impulse_momentum(
    closed_bars: list[list[Any]],
    slot_ub: str,
    rule_cfg: dict[str, Any],
) -> tuple[str | None, str]:
    """Evaluated 07:05-09:45 (configurable) on strictly closed 5m bars with validated BB & wick guards."""
    if not require_bool("impulse_momentum.enabled", rule_cfg.get("enabled", True)):
        return None, ""

    min_ret = require_finite_float("min_bar_log_ret_pct", rule_cfg.get("min_bar_log_ret_pct", 0.55), strictly_positive=True)
    min_vol = require_finite_float("min_vol_ratio", rule_cfg.get("min_vol_ratio", 1.7), strictly_positive=True)
    long_min_buy = require_finite_float("long_min_taker_buy_pct", rule_cfg.get("long_min_taker_buy_pct", 58.0), min_val=0.0, max_val=100.0)
    short_max_buy = require_finite_float("short_max_taker_buy_pct", rule_cfg.get("short_max_taker_buy_pct", 42.0), min_val=0.0, max_val=100.0)

    max_ret_raw = rule_cfg.get("max_bar_log_ret_pct")
    max_ret = require_finite_float("max_bar_log_ret_pct", max_ret_raw, strictly_positive=True) if max_ret_raw is not None else None
    if max_ret is not None and max_ret < min_ret:
        raise ValueError(f"max_bar_log_ret_pct ({max_ret}) < min_bar_log_ret_pct ({min_ret})")

    max_wick_raw = rule_cfg.get("max_adverse_wick_ratio")
    max_wick = require_finite_float("max_adverse_wick_ratio", max_wick_raw, min_val=0.0, max_val=1.0) if max_wick_raw is not None else None

    bb_period = require_strict_int("bb_period", rule_cfg.get("bb_period", 20), min_val=2)
    bb_climax_raw = rule_cfg.get("bb_climax_std")
    bb_climax_std = require_finite_float("bb_climax_std", bb_climax_raw, strictly_positive=True) if bb_climax_raw is not None else None

    start_ub = require_hhmm("impulse_momentum.start_ub", rule_cfg.get("start_ub", "07:05"))
    if slot_ub < start_ub or len(closed_bars) < 13:
        return None, ""

    z_bb = float("nan")
    if bb_climax_std is not None:
        if len(closed_bars) < bb_period:
            return None, ""
        closes = np.array([float(k[4]) for k in closed_bars[-bb_period:]], dtype=float)
        z_bb = calc_bollinger_z(closes, bb_period)
        if not np.isfinite(z_bb):
            return None, ""

    prev_12 = closed_bars[-13:-1]
    last_bar = closed_bars[-1]
    if len(last_bar) < 10 or any(len(k) < 8 for k in prev_12):
        raise ValueError("evaluate_impulse_momentum requires klines with >= 10 fields")

    o, h, l, c = float(last_bar[1]), float(last_bar[2]), float(last_bar[3]), float(last_bar[4])
    vol_base, qvol = float(last_bar[5]), float(last_bar[7])
    taker_buy_base = float(last_bar[9])
    if o <= 0 or c <= 0 or vol_base <= 0:
        return None, ""

    log_ret_pct = float(np.log(c / o) * 100.0)
    med_vol = float(np.median([float(k[7]) for k in prev_12]))
    vol_ratio = (qvol / med_vol) if med_vol > 0 else 0.0
    buy_ratio_pct = (taker_buy_base / vol_base) * 100.0

    if max_ret is not None and abs(log_ret_pct) > max_ret:
        return None, ""

    bar_range = h - l
    upper_wick_ratio = ((h - max(o, c)) / bar_range) if bar_range > 0 else 0.0
    lower_wick_ratio = ((min(o, c) - l) / bar_range) if bar_range > 0 else 0.0

    meta = (
        f"bar_ret={log_ret_pct:+.3f}%;vol_x={vol_ratio:.2f};buy_pct={buy_ratio_pct:.1f}"
        + (f";z_bb={z_bb:+.2f}" if bb_climax_std is not None else "")
    )

    if log_ret_pct >= min_ret and vol_ratio >= min_vol and buy_ratio_pct >= long_min_buy:
        if max_wick is not None and upper_wick_ratio > max_wick:
            return None, ""
        if bb_climax_std is not None and z_bb >= bb_climax_std:
            return None, ""
        return "LONG", meta

    if log_ret_pct <= -min_ret and vol_ratio >= min_vol and buy_ratio_pct <= short_max_buy:
        if max_wick is not None and lower_wick_ratio > max_wick:
            return None, ""
        if bb_climax_std is not None and z_bb <= -bb_climax_std:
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
    in the direction of MA99.
    """
    if not require_bool("ma_pullback_rejection.enabled", rule_cfg.get("enabled", False)):
        return None, ""

    start_ub = require_hhmm("ma_pullback_rejection.start_ub", rule_cfg.get("start_ub", "07:05"))
    p_fast, p_mid, p_slow = _validate_ascending_periods(
        rule_cfg.get("periods", [9, 29, 99]), 3, "ma_pullback_rejection.periods"
    )
    ma_type = _validate_ma_type_str(rule_cfg.get("ma_type", "SMA"), "ma_pullback_rejection.ma_type")
    bb_period = require_strict_int("bb_period", rule_cfg.get("bb_period", 20), min_val=2)
    lookback = require_strict_int("pullback_lookback_bars", rule_cfg.get("pullback_lookback_bars", 3), min_val=1)
    touch_tol = require_finite_float("touch_tolerance_pct", rule_cfg.get("touch_tolerance_pct", 0.08), min_val=0.0) / 100.0
    ma_slow_buf = require_finite_float("ma_slow_buffer_pct", rule_cfg.get("ma_slow_buffer_pct", 0.30), min_val=0.0) / 100.0
    min_ret = require_finite_float("min_bar_log_ret_pct", rule_cfg.get("min_bar_log_ret_pct", 0.22), strictly_positive=True)
    max_ret = require_finite_float("max_bar_log_ret_pct", rule_cfg.get("max_bar_log_ret_pct", 1.20), strictly_positive=True)
    if max_ret < min_ret:
        raise ValueError(f"max_bar_log_ret_pct ({max_ret}) < min_bar_log_ret_pct ({min_ret})")
    min_vol_ratio = require_finite_float("min_vol_ratio", rule_cfg.get("min_vol_ratio", 1.10), strictly_positive=True)
    max_wick = require_finite_float("max_adverse_wick_ratio", rule_cfg.get("max_adverse_wick_ratio", 0.35), min_val=0.0, max_val=1.0)
    long_min_buy = require_finite_float("long_min_taker_buy_pct", rule_cfg.get("long_min_taker_buy_pct", 52.0), min_val=0.0, max_val=100.0)
    short_max_buy = require_finite_float("short_max_taker_buy_pct", rule_cfg.get("short_max_taker_buy_pct", 48.0), min_val=0.0, max_val=100.0)
    bb_climax_std = require_finite_float("bb_climax_std", rule_cfg.get("bb_climax_std", 2.3), strictly_positive=True)

    min_bars_needed = max(p_slow, bb_period, lookback, 13) + 1
    if slot_ub < start_ub or len(closed_bars) < min_bars_needed:
        return None, ""

    closes = np.array([float(k[4]) for k in closed_bars], dtype=float)
    ma_f = calc_ma(closes, p_fast, ma_type)
    ma_m = calc_ma(closes, p_mid, ma_type)
    ma_s = calc_ma(closes, p_slow, ma_type)
    z_bb = calc_bollinger_z(closes, bb_period)
    if not all(np.isfinite(x) for x in (ma_f, ma_m, ma_s, z_bb)):
        return None, ""

    prev_12 = closed_bars[-13:-1]
    prev_bar = closed_bars[-2]
    last_bar = closed_bars[-1]
    if len(last_bar) < 10 or any(len(k) < 8 for k in prev_12):
        raise ValueError("evaluate_ma_pullback_rejection requires klines with >= 10 fields")

    o, h, l, c = float(last_bar[1]), float(last_bar[2]), float(last_bar[3]), float(last_bar[4])
    prev_c = float(prev_bar[4])
    vol_base, qvol = float(last_bar[5]), float(last_bar[7])
    taker_buy_base = float(last_bar[9])
    if o <= 0 or c <= 0 or vol_base <= 0:
        return None, ""

    log_ret_pct = float(np.log(c / o) * 100.0)
    med_vol = float(np.median([float(k[7]) for k in prev_12]))
    vol_ratio = (qvol / med_vol) if med_vol > 0 else 0.0
    buy_ratio_pct = (taker_buy_base / vol_base) * 100.0

    bar_range = h - l
    upper_wick_ratio = ((h - max(o, c)) / bar_range) if bar_range > 0 else 0.0
    lower_wick_ratio = ((min(o, c) - l) / bar_range) if bar_range > 0 else 0.0

    recent = closed_bars[-lookback:]
    recent_max_h = max(float(k[2]) for k in recent)
    recent_min_l = min(float(k[3]) for k in recent)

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
    if not require_bool("zscore_reversion.enabled", rule_cfg.get("enabled", False)):
        return None, ""

    n = require_strict_int("lookback_bars", rule_cfg.get("lookback_bars", 12), min_val=2)
    th = require_finite_float("z_threshold", rule_cfg.get("z_threshold", 2.2), strictly_positive=True)

    if slot_ub < "07:30" or len(closed_bars) < n:
        return None, ""

    closes = np.array([float(k[4]) for k in closed_bars[-n:]], dtype=float)
    z = calc_bollinger_z(closes, n)
    if not np.isfinite(z):
        return None, ""

    if z <= -th:
        return "LONG", f"z={z:.2f}"
    if z >= th:
        return "SHORT", f"z={z:.2f}"
    return None, ""


def _fetch_validated_closed_klines(
    symbol: str,
    interval: str,
    limit: int,
    server_ms: int,
    cfg: dict[str, Any],
    min_fields: int = 10,
    enforce_continuity: bool = True,
) -> tuple[list[list[Any]], str]:
    """
    Validate interval BEFORE calling API, reject ENTIRE payload if ANY row
    (including unclosed bars) violates schema (< min_fields), strict integer
    timestamps, interval open_time alignment, exact close_time == open_time + interval - 1,
    ordering, or consecutive interval continuity (when enforce_continuity=True).
    Then keeps strictly closed bars (close_time < server_ms) and validates OHLC & volume.
    """
    if interval not in INTERVAL_MS_MAP:
        return [], f"UNSUPPORTED_INTERVAL:{interval}"

    expected_ms = INTERVAL_MS_MAP[interval]
    srv_ms = strict_int_ms(server_ms, "server_ms")
    lim = require_strict_int("limit", limit, min_val=1, max_val=BINANCE_MAX_KLINE_LIMIT)
    enforce_cont_b = require_bool("enforce_continuity", enforce_continuity)

    try:
        raw = get_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": lim}, cfg=cfg)
    except Exception as exc:
        logger.warning("Kline fetch failed for %s %s: %s", symbol, interval, exc)
        return [], f"API_ERROR:{exc}"

    if not isinstance(raw, list) or not raw:
        return [], "EMPTY_RESPONSE"

    closed: list[list[Any]] = []
    try:
        prev_raw_open_ms: int | None = None
        for idx, k in enumerate(raw):
            if not isinstance(k, (list, tuple)) or len(k) < min_fields:
                logger.warning("Malformed kline row at %s %s[%d]: len<%d", symbol, interval, idx, min_fields)
                return [], "INVALID_KLINE_SCHEMA"
            open_ms = strict_int_ms(k[0], f"{symbol}:{interval}[{idx}].open_time")
            close_ms = strict_int_ms(k[6], f"{symbol}:{interval}[{idx}].close_time")
            if (open_ms % expected_ms) != 0:
                raise ValueError(f"Misaligned open_time at raw[{idx}]: {open_ms} (interval={expected_ms}ms)")
            expected_close_ms = open_ms + expected_ms - 1
            if close_ms != expected_close_ms:
                raise ValueError(f"Invalid close_time at raw[{idx}]: {close_ms} != expected {expected_close_ms}")
            if prev_raw_open_ms is not None:
                delta = open_ms - prev_raw_open_ms
                if delta <= 0:
                    raise ValueError(
                        f"Non-ascending or duplicate raw candle at [{idx}]: {open_ms} <= {prev_raw_open_ms}"
                    )
                if enforce_cont_b and delta != expected_ms:
                    raise ValueError(
                        f"Gap or irregular raw candle at [{idx}]: delta={delta}ms != expected {expected_ms}ms"
                    )
            prev_raw_open_ms = open_ms
            if close_ms < srv_ms:
                closed.append(k)
    except (TypeError, ValueError, OverflowError, IndexError) as exc:
        logger.warning("Kline schema/parse error for %s %s: %s", symbol, interval, exc)
        return [], f"INVALID_KLINES:{exc}"

    if not closed:
        return [], "NO_CLOSED_BARS"

    try:
        validate_closed_klines(
            closed,
            server_ms=srv_ms,
            tf_label=f"{symbol}:{interval}",
            allow_empty=False,
            expected_interval_ms=expected_ms,
            enforce_continuity=enforce_cont_b,
            min_fields=min_fields,
            validate_volume=True,
        )
    except ValueError as exc:
        logger.warning("Kline validation rejected %s %s: %s", symbol, interval, exc)
        return [], f"INVALID_KLINES:{exc}"

    return closed, "OK"


def _get_fresh_decision_time_ms(cfg: dict[str, Any], fallback_ms: int) -> int:
    """
    Fetch fresh Binance exchange timestamp right when a strategy decision is confirmed.
    On API failure, logs warning and falls back to verified exchange cycle_pit_ms.
    """
    try:
        fresh_ms = strict_int_ms(get_json("/fapi/v1/time", cfg=cfg)["serverTime"], "serverTime")
        return max(fresh_ms, fallback_ms)
    except Exception as exc:
        logger.warning("Fresh exchange time fetch failed; using cycle_pit_ms fallback (%d): %s", fallback_ms, exc)
        return fallback_ms


def _extract_finite_rv(row: Any) -> float | None:
    """Extract non-negative finite RV from a snapshot row (rejects None, pd.NA, bool/np.bool_, text, inf, negative)."""
    return parse_non_negative_rv(row.get("rv_1h_cc_pct", None))


def run_signal_cycle(target_date: str | None = None) -> list[dict[str, Any]]:
    cfg = load_config()
    sg = normalize_and_validate_signal_generator_config(cfg["signal_generator"])
    tg_cfg = cfg.get("telegram", {})
    notify_no_trade = require_bool(
        "telegram.notify_on_no_trade_signals", tg_cfg.get("notify_on_no_trade_signals", False)
    )

    ma_cfg = sg["ma_context"]
    plan_cfg = sg["trade_plan"]
    pb_cfg = sg["ma_pullback_rejection"]
    fade_cfg = sg["post_0800_pre_funding_drift_fade"]
    imp_cfg = sg["impulse_momentum"]
    z_cfg = sg["zscore_reversion"]
    cum_filename = sg["cumulative_summary_filename"]
    enforce_cont = ma_cfg["enforce_interval_continuity"]
    use_prim_for_regime = sg["market_regime_use_primary_only"]
    fetch_btc_regime = sg["fetch_btc_1h_regime"]
    max_daily_events = sg["max_signals_per_coin_per_day"]

    limits = compute_required_kline_limits(sg)
    regime_ma_type = resolve_regime_ma_type(sg)

    try:
        cycle_pit_ms = strict_int_ms(get_json("/fapi/v1/time", cfg=cfg)["serverTime"], "serverTime")
    except Exception as exc:
        notify_error("signal_generator", str(exc), cfg=cfg)
        raise

    now_ub = dt.datetime.fromtimestamp(cycle_pit_ms / 1000.0, tz=UTC8)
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
    reports_dir = PROJECT_ROOT / "data" / "reports"
    emitted: list[dict[str, Any]] = []
    checked_syms: list[str] = []

    btc_1h_bars: list[list[Any]] = []
    if fetch_btc_regime:
        btc_1h_bars, _ = _fetch_validated_closed_klines(
            "BTCUSDT", "1h", limits["1h"], cycle_pit_ms, cfg, min_fields=10, enforce_continuity=enforce_cont
        )
    regime_df = prim if use_prim_for_regime else snap
    mkt_regime_meta = build_market_regime_tag(
        regime_df,
        btc_1h_bars,
        ma_type=regime_ma_type,
        server_ms=cycle_pit_ms,
        enforce_continuity=enforce_cont,
    )

    for _, row in prim.iterrows():
        sym = str(row["symbol"])
        checked_syms.append(sym)
        rv_1h_pct = _extract_finite_rv(row)

        existing_sigs = read_csv_safe(sig_path, expected_columns=SIGNAL_COLUMNS)
        if not existing_sigs.empty:
            sym_events = existing_sigs[existing_sigs["symbol"] == sym]["trigger_bar_open_ms"].nunique()
            if sym_events >= max_daily_events:
                continue

        closed, status_5m = _fetch_validated_closed_klines(
            sym, "5m", limits["5m"], cycle_pit_ms, cfg, min_fields=10, enforce_continuity=enforce_cont
        )
        if status_5m != "OK" or not closed:
            print(f"[{date_str} {slot_ub}] {sym} 5m klines invalid/unavailable ({status_5m}) -> skip.")
            continue
        last_closed_bar_open_ms = strict_int_ms(closed[-1][0], "open_time")

        closed_15m: list[list[Any]] = []
        closed_1h: list[list[Any]] = []
        closed_4h: list[list[Any]] = []
        status_15m = status_1h = status_4h = "DISABLED"
        if ma_cfg["enabled"]:
            closed_15m, status_15m = _fetch_validated_closed_klines(
                sym, "15m", limits["15m"], cycle_pit_ms, cfg, min_fields=10, enforce_continuity=enforce_cont
            )
            closed_1h, status_1h = _fetch_validated_closed_klines(
                sym, "1h", limits["1h"], cycle_pit_ms, cfg, min_fields=10, enforce_continuity=enforce_cont
            )
            closed_4h, status_4h = _fetch_validated_closed_klines(
                sym, "4h", limits["4h"], cycle_pit_ms, cfg, min_fields=10, enforce_continuity=enforce_cont
            )

        fade_side, fade_meta, fade_trig_ms = evaluate_post_0800_drift_fade(
            closed, slot_ub, fade_cfg, target_date=date_str
        )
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

            meta_parts: list[str] = [meta] if meta else []

            if ma_cfg["enabled"]:
                ma_info = evaluate_ma_context(
                    closed,
                    closed_15m,
                    side,
                    ma_cfg=ma_cfg,
                    closed_1h=closed_1h,
                    closed_4h=closed_4h,
                    server_ms=cycle_pit_ms,
                )

                is_fade_guarded = (
                    setup_name == "POST_0800_PRE_FUNDING_DRIFT_FADE"
                    and ma_cfg["block_fade_against_strong_trend"]
                )
                is_hard_filtered = (
                    ma_cfg["hard_filter"]
                    and setup_name in ma_cfg["hard_filter_setups"]
                )
                fail_closed_all = ma_cfg["fail_closed_on_ma_unavailable"]

                if not ma_info["ma_available"]:
                    if is_fade_guarded or is_hard_filtered or fail_closed_all:
                        print(
                            f"[{date_str} {slot_ub}] {sym} {setup_name} {side} blocked: "
                            f"MA_CONTEXT_UNAVAILABLE (req={ma_info['ma_required_tfs']}, "
                            f"15m={status_15m}, 1H={status_1h}, 4H={status_4h})"
                        )
                        continue

                if is_fade_guarded and ma_info["strong_counter"]:
                    print(
                        f"[{date_str} {slot_ub}] {sym} {setup_name} {side} blocked "
                        f"(strong counter-trend: {ma_info['mtf_ribbon']})"
                    )
                    continue

                if is_hard_filtered and not ma_info["aligned"]:
                    print(
                        f"[{date_str} {slot_ub}] {sym} {setup_name} {side} blocked by MA filter ({ma_info['ma_tag']})"
                    )
                    continue

                meta_parts.append(ma_info["meta_str"])

            base_tp = require_finite_float(f"{setup_name}.tp_pct", r_cfg.get("tp_pct", sg["default_tp_pct"]), strictly_positive=True)
            base_sl = require_finite_float(
                f"{setup_name}.sl_pct", r_cfg.get("sl_pct", sg["default_sl_pct"]), strictly_positive=True, max_val_exclusive=100.0
            )
            hold_min = require_strict_int(f"{setup_name}.hold_min", r_cfg.get("hold_min", sg["default_hold_min"]), min_val=1)

            eff_plan_cfg = dict(plan_cfg)
            eff_plan_cfg.setdefault("enforce_interval_continuity", enforce_cont)
            if "use_structural_sl" in r_cfg:
                eff_plan_cfg["use_structural_sl"] = require_bool(f"{setup_name}.use_structural_sl", r_cfg["use_structural_sl"])
            plan = compute_trade_plan(
                closed,
                side,
                default_tp_pct=base_tp,
                default_sl_pct=base_sl,
                rv_1h_pct=rv_1h_pct,
                plan_cfg=eff_plan_cfg,
                server_ms=cycle_pit_ms,
            )
            meta_parts.append(plan["meta_str"])
            meta_parts.append(load_paper_track_record(reports_dir, setup_name, filename=cum_filename))
            meta_parts.append(mkt_regime_meta)

            decision_time_ms = _get_fresh_decision_time_ms(cfg, fallback_ms=cycle_pit_ms)

            recs = log_paper_signal(
                symbol=sym,
                side=side,
                setup_name=setup_name,
                trigger_bar_open_ms=trig_ms,
                execution_modes=sg["execution_modes"],
                tp_pct=plan["tp_pct"],
                sl_pct=plan["sl_pct"],
                hold_min=hold_min,
                fill_timeout_min=sg["default_fill_timeout_min"],
                signal_meta=";".join(p for p in meta_parts if p),
                strategy_signal_time_ms=decision_time_ms,
                max_events_per_coin_per_day=max_daily_events,
            )
            if not recs:
                print(f"[{date_str} {slot_ub}] {sym} {setup_name} {side} -> DEDUP/CAP_SKIP, checking next setup.")
                continue

            emitted.extend(recs)
            decisions = {str(r.get("decision", "NO_TRADE")) for r in recs}
            if decisions & {"LONG", "SHORT"}:
                print(f"[{date_str} {slot_ub}] {sym} {setup_name} {side} -> EMITTED_TRADE ({len(recs)} rows)")
                break

            print(
                f"[{date_str} {slot_ub}] {sym} {setup_name} {side} -> EMITTED_GATE_NO_TRADE ({len(recs)} rows), "
                "checking next setup."
            )
            continue

    to_notify = [r for r in emitted if notify_no_trade or str(r.get("decision")) in ("LONG", "SHORT")]
    if to_notify:
        notify_signals(to_notify, cfg=cfg)
    elif not emitted:
        print(f"[{date_str} {slot_ub}] Шалгасан ⭐ койн: {checked_syms} -> дохио 0")
    else:
        print(
            f"[{date_str} {slot_ub}] Шалгасан ⭐ койн: {checked_syms} -> "
            f"зөвхөн NO_TRADE ({len(emitted)} мөр CSV-д бүртгэгдсэн)"
        )
    return emitted


if __name__ == "__main__":
    run_signal_cycle()
