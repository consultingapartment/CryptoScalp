import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VALID_SIDES = {"LONG", "SHORT"}
VALID_MA_TYPES = {"SMA", "EMA"}
DEFAULT_CUMULATIVE_SUMMARY_FILENAME = "cumulative_strategy_summary.csv"
BINANCE_MAX_KLINE_LIMIT = 1500

INTERVAL_MS_MAP: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

_INT_STR_RE = re.compile(r"[+-]?\d+")
_HHMM_RE = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        res = pd.isna(value)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def require_bool(name: str, value: Any) -> bool:
    """Strictly require a native Python bool or NumPy np.bool_ (rejects 'false', '0', 1, None, etc.)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def require_hhmm(name: str, value: Any) -> str:
    """Strictly validate a 24-hour 'HH:MM' time string (00:00..23:59) using fullmatch (rejects trailing newline)."""
    if not isinstance(value, str) or _HHMM_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be in 'HH:MM' (00:00-23:59) format, got {value!r}")
    return value


def _validate_side(side: str) -> str:
    s = str(side).strip().upper()
    if s not in VALID_SIDES:
        raise ValueError(f"Invalid side: {side!r}. Expected 'LONG' or 'SHORT'.")
    return s


def _validate_ma_type(ma_type: str) -> str:
    mt = str(ma_type).strip().upper()
    if mt not in VALID_MA_TYPES:
        raise ValueError(f"Unsupported MA type: {ma_type!r}. Expected 'SMA' or 'EMA'.")
    return mt


def require_strict_int(
    name: str,
    value: Any,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """
    Strictly parse an integer value:
      - Rejects bool, np.bool_, None, pd.NA, NaN, inf, fractional floats (e.g. 9.8),
        and fractional strings.
      - Handles OverflowError cleanly.
    """
    if _is_bool_like(value) or _is_missing_scalar(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, str):
        s = value.strip()
        if _INT_STR_RE.fullmatch(s) is None:
            raise ValueError(f"{name} must be an integer string, got {value!r}")
        iv = int(s)
    elif isinstance(value, (float, np.floating)):
        try:
            fv = float(value)
            if not np.isfinite(fv) or not fv.is_integer():
                raise ValueError(f"{name} must be a whole integer, got {value!r}")
            iv = int(fv)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a whole integer, got {value!r}") from exc
    else:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")

    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def strict_int_ms(value: Any, field_name: str = "timestamp_ms") -> int:
    """Validate and return a non-negative whole millisecond timestamp."""
    return require_strict_int(field_name, value, min_val=0)


def require_finite_float(
    name: str,
    value: Any,
    min_val: float | None = None,
    strictly_positive: bool = False,
    max_val: float | None = None,
    max_val_exclusive: float | None = None,
) -> float:
    """Strictly parse a finite float (rejects bool, np.bool_, None, pd.NA, NaN, inf)."""
    if _is_bool_like(value) or _is_missing_scalar(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {f}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    if max_val_exclusive is not None and f >= max_val_exclusive:
        raise ValueError(f"{name} must be < {max_val_exclusive}, got {f}")
    return f


def parse_non_negative_rv(value: Any) -> float | None:
    """Safely parse a realized-volatility value; returns None for None/pd.NA/bool/np.bool_/text/NaN/inf/negative."""
    if _is_bool_like(value) or _is_missing_scalar(value):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(f) or f < 0.0:
        return None
    return f


def validate_closed_klines(
    bars: list[list[Any]],
    server_ms: int | None = None,
    tf_label: str = "5m",
    allow_empty: bool = False,
    expected_interval_ms: int | None = None,
    enforce_continuity: bool = True,
    min_fields: int = 5,
    validate_volume: bool = True,
) -> list[list[Any]]:
    """
    Validate kline integrity and enforce zero-lookahead PIT invariants:
      - Non-empty (unless allow_empty=True)
      - Minimum schema field count (default 5; strategy fetcher enforces >= 10)
      - Strict integer millisecond open_time and close_time (rejects fractional floats, NaN, inf, bool/np.bool_)
      - Strictly increasing open_time (rejects unsorted or duplicate candles)
      - When expected_interval_ms is provided (ALWAYS checked for PIT safety):
          * open_time aligns to exact exchange interval boundary (open_ms % interval == 0)
          * close_time (k[6]) == open_ms + expected_interval_ms - 1
          * When enforce_continuity=True: consecutive candle delta == expected_interval_ms
      - Finite, positive, and consistent OHLC values (h >= max(o, c), l <= min(o, c))
      - Finite, non-negative volume / quote_volume / taker_buy_base (and taker_buy <= vol)
      - When server_ms is provided: close_time < server_ms (zero lookahead)
    """
    allow_empty_b = require_bool("allow_empty", allow_empty)
    enforce_cont_b = require_bool("enforce_continuity", enforce_continuity)
    validate_vol_b = require_bool("validate_volume", validate_volume)

    if not bars:
        if allow_empty_b:
            return []
        raise ValueError(f"validate_closed_klines({tf_label}) requires at least one bar")

    srv_ms = strict_int_ms(server_ms, "server_ms") if server_ms is not None else None
    min_f = require_strict_int("min_fields", min_fields, min_val=5)
    req_fields = max(min_f, 7 if (srv_ms is not None or expected_interval_ms is not None) else 5)
    exp_int = (
        require_strict_int("expected_interval_ms", expected_interval_ms, min_val=1)
        if expected_interval_ms is not None
        else None
    )

    prev_open_ms: int | None = None
    for idx, k in enumerate(bars):
        if not isinstance(k, (list, tuple)) or len(k) < req_fields:
            raise ValueError(
                f"Invalid {tf_label} kline schema at index {idx}: expected sequence with >= {req_fields} fields"
            )

        open_ms = strict_int_ms(k[0], f"{tf_label}[{idx}].open_time")

        if exp_int is not None and (open_ms % exp_int) != 0:
            raise ValueError(f"Misaligned {tf_label} open_time at index {idx}: {open_ms} (interval={exp_int}ms)")

        if prev_open_ms is not None:
            if open_ms <= prev_open_ms:
                raise ValueError(
                    f"Non-ascending or duplicate {tf_label} candle timestamp at index {idx}: "
                    f"{open_ms} <= {prev_open_ms}"
                )
            if exp_int is not None and enforce_cont_b and (open_ms - prev_open_ms) != exp_int:
                raise ValueError(
                    f"Gap or irregular interval in {tf_label} candle at index {idx}: "
                    f"delta={open_ms - prev_open_ms}ms != expected {exp_int}ms"
                )
        prev_open_ms = open_ms

        o = require_finite_float(f"{tf_label}[{idx}].open", k[1], strictly_positive=True)
        h = require_finite_float(f"{tf_label}[{idx}].high", k[2], strictly_positive=True)
        l = require_finite_float(f"{tf_label}[{idx}].low", k[3], strictly_positive=True)
        c = require_finite_float(f"{tf_label}[{idx}].close", k[4], strictly_positive=True)

        if h < max(o, c) or l > min(o, c) or h < l:
            raise ValueError(f"Inconsistent OHLC candle in {tf_label} at index {idx}: {(o, h, l, c)}")

        if len(k) >= 7:
            close_ms = strict_int_ms(k[6], f"{tf_label}[{idx}].close_time")
            if close_ms < open_ms:
                raise ValueError(
                    f"Corrupt {tf_label} candle at index {idx}: close_time {close_ms} < open_time {open_ms}"
                )
            if exp_int is not None:
                expected_close_ms = open_ms + exp_int - 1
                if close_ms != expected_close_ms:
                    raise ValueError(
                        f"Invalid {tf_label} close_time at index {idx}: "
                        f"{close_ms} != expected {expected_close_ms}"
                    )
            if srv_ms is not None and close_ms >= srv_ms:
                raise ValueError(
                    f"Lookahead violation in {tf_label} candle at index {idx}: "
                    f"close_time {close_ms} >= server_ms {srv_ms}"
                )

        if validate_vol_b:
            vol_base = (
                require_finite_float(f"{tf_label}[{idx}].volume_base", k[5], min_val=0.0)
                if len(k) >= 6
                else None
            )
            if len(k) >= 8:
                require_finite_float(f"{tf_label}[{idx}].quote_volume", k[7], min_val=0.0)
            if len(k) >= 10:
                taker_buy_base = require_finite_float(f"{tf_label}[{idx}].taker_buy_base", k[9], min_val=0.0)
                if vol_base is not None and taker_buy_base > vol_base * (1.0 + 1e-6) + 1e-9:
                    raise ValueError(
                        f"Inconsistent {tf_label} candle at index {idx}: "
                        f"taker_buy_base ({taker_buy_base}) > volume_base ({vol_base})"
                    )
    return bars


def calc_ma(values: np.ndarray, period: int, ma_type: str = "SMA") -> float:
    """
    Compute SMA or EMA on strictly closed bar closes.
    Note on EMA convergence: after k updates past the initial p-bar SMA seed,
    remaining seed weight is (1 - 2/(p+1))^k (~13.5% at 2*p total bars; ~1% at ~3.3*p bars).
    """
    mt = _validate_ma_type(ma_type)
    p = require_strict_int("period", period, min_val=1)

    arr = np.asarray(values, dtype=float)
    if len(arr) < p:
        return float("nan")

    if mt == "EMA":
        if not np.all(np.isfinite(arr)):
            return float("nan")
        alpha = 2.0 / (p + 1.0)
        ema = float(np.mean(arr[:p]))
        for v in arr[p:]:
            ema = alpha * float(v) + (1.0 - alpha) * ema
        return ema

    win = arr[-p:]
    if not np.all(np.isfinite(win)):
        return float("nan")
    return float(np.mean(win))


def calc_bollinger_z(closes: np.ndarray, period: int = 20) -> float:
    """
    Return z-score of the latest close relative to trailing Bollinger window.
    Returns NaN when data is insufficient, non-finite, or zero-variance.
    """
    p = require_strict_int("period", period, min_val=2)

    arr = np.asarray(closes, dtype=float)
    if len(arr) < p:
        return float("nan")

    win = arr[-p:]
    if not np.all(np.isfinite(win)):
        return float("nan")

    mu = float(np.mean(win))
    sd = float(np.std(win, ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        return float("nan")
    return float((win[-1] - mu) / sd)


def get_tf_direction(
    closed_bars: list[list[Any]],
    fast: int = 9,
    slow: int = 29,
    ma_type: str = "SMA",
    server_ms: int | None = None,
    tf_label: str = "TF",
    expected_interval_ms: int | None = None,
    enforce_continuity: bool = True,
) -> str:
    """Return BULL / BEAR / NEUTRAL / NA for a validated closed kline series."""
    mt = _validate_ma_type(ma_type)
    f_p = require_strict_int("fast", fast, min_val=1)
    s_p = require_strict_int("slow", slow, min_val=1)
    enforce_cont_b = require_bool("enforce_continuity", enforce_continuity)

    if not closed_bars:
        return "NA"
    validate_closed_klines(
        closed_bars,
        server_ms=server_ms,
        tf_label=tf_label,
        allow_empty=False,
        expected_interval_ms=expected_interval_ms,
        enforce_continuity=enforce_cont_b,
    )

    if len(closed_bars) < max(f_p, s_p):
        return "NA"

    closes = np.array([float(k[4]) for k in closed_bars], dtype=float)
    px = float(closes[-1])
    ma_f = calc_ma(closes, f_p, mt)
    ma_s = calc_ma(closes, s_p, mt)
    if not (np.isfinite(px) and np.isfinite(ma_f) and np.isfinite(ma_s)):
        return "NA"
    if px > ma_f and px > ma_s:
        return "BULL"
    if px < ma_f and px < ma_s:
        return "BEAR"
    return "NEUTRAL"


def _dir_arrow(bias: str) -> str:
    return {"BULL": "↑", "BEAR": "↓", "NEUTRAL": "→"}.get(bias, "?")


def evaluate_ma_context(
    closed_5m: list[list[Any]],
    closed_15m: list[list[Any]],
    side: str,
    ma_cfg: dict[str, Any] | None = None,
    closed_1h: list[list[Any]] | None = None,
    closed_4h: list[list[Any]] | None = None,
    server_ms: int | None = None,
) -> dict[str, Any]:
    """
    Point-in-time multi-timeframe MA alignment evaluator on validated closed bars:
      - 5m MA(fast < mid < slow) position (ABOVE_ALL / BELOW_ALL / MIXED) & stack
      - 15m, 1H, 4H MA(fast < slow) directional ribbon + alignment score (0..4)
    Fail-closed scope:
      - Default (require_htf_1h_4h=False): ma_available enforces 5m + 15m;
        1H and 4H are informational ribbon context.
      - Strict (require_htf_1h_4h=True): ma_available enforces 5m + 15m + 1H + 4H.
    Pass server_ms to strictly enforce zero-lookahead across all timeframes.
    """
    s = _validate_side(side)
    cfg = ma_cfg or {}
    ma_type = _validate_ma_type(str(cfg.get("ma_type", "SMA")))

    raw_p5 = cfg.get("periods_5m", [9, 29, 99])
    if not isinstance(raw_p5, (list, tuple)) or len(raw_p5) != 3:
        raise ValueError(f"periods_5m must contain exactly 3 ascending integers, got {raw_p5!r}")
    p5_fast = require_strict_int("periods_5m[0]", raw_p5[0], min_val=1)
    p5_mid = require_strict_int("periods_5m[1]", raw_p5[1], min_val=1)
    p5_slow = require_strict_int("periods_5m[2]", raw_p5[2], min_val=1)
    if not (p5_fast < p5_mid < p5_slow):
        raise ValueError(f"periods_5m must satisfy 0 < fast < mid < slow, got {(p5_fast, p5_mid, p5_slow)}")

    raw_phtf = cfg.get("periods_15m", [9, 29])
    if not isinstance(raw_phtf, (list, tuple)) or len(raw_phtf) != 2:
        raise ValueError(f"periods_15m must contain exactly 2 ascending integers, got {raw_phtf!r}")
    p_htf_fast = require_strict_int("periods_15m[0]", raw_phtf[0], min_val=1)
    p_htf_slow = require_strict_int("periods_15m[1]", raw_phtf[1], min_val=1)
    if not (p_htf_fast < p_htf_slow):
        raise ValueError(f"periods_15m must satisfy 0 < fast < slow, got {(p_htf_fast, p_htf_slow)}")

    require_stacked = require_bool("ma_context.require_stacked", cfg.get("require_stacked", False))
    enforce_continuity = require_bool(
        "ma_context.enforce_interval_continuity", cfg.get("enforce_interval_continuity", True)
    )
    require_htf_1h_4h = require_bool("ma_context.require_htf_1h_4h", cfg.get("require_htf_1h_4h", False))

    if closed_5m:
        validate_closed_klines(
            closed_5m,
            server_ms=server_ms,
            tf_label="5m",
            expected_interval_ms=INTERVAL_MS_MAP["5m"],
            enforce_continuity=enforce_continuity,
        )
    if closed_15m:
        validate_closed_klines(
            closed_15m,
            server_ms=server_ms,
            tf_label="15m",
            expected_interval_ms=INTERVAL_MS_MAP["15m"],
            enforce_continuity=enforce_continuity,
        )
    if closed_1h:
        validate_closed_klines(
            closed_1h,
            server_ms=server_ms,
            tf_label="1H",
            expected_interval_ms=INTERVAL_MS_MAP["1h"],
            enforce_continuity=enforce_continuity,
        )
    if closed_4h:
        validate_closed_klines(
            closed_4h,
            server_ms=server_ms,
            tf_label="4H",
            expected_interval_ms=INTERVAL_MS_MAP["4h"],
            enforce_continuity=enforce_continuity,
        )

    req_scope = "5m,15m,1H,4H" if require_htf_1h_4h else "5m,15m"

    def _unavailable(
        tf5: str = "NA",
        tf15: str = "NA",
        tf1h: str = "NA",
        tf4h: str = "NA",
        ma5_pos_val: str = "NA",
        ma5_stack_val: str = "NA",
    ) -> dict[str, Any]:
        ribbon = f"5m{_dir_arrow(tf5)} 15m{_dir_arrow(tf15)} 1H{_dir_arrow(tf1h)} 4H{_dir_arrow(tf4h)}"
        return {
            "ma_available": False,
            "ma_required_tfs": req_scope,
            "htf_1h_4h_complete": (tf1h != "NA" and tf4h != "NA"),
            "ma_tag": "MA_CONTEXT_UNAVAILABLE",
            "badge": "⚪MA_NA",
            "aligned": False,
            "strong_counter": False,
            "tf5_bias": tf5,
            "tf15_bias": tf15,
            "tf1h_bias": tf1h,
            "tf4h_bias": tf4h,
            "mtf_score": 0,
            "mtf_total": 0,
            "mtf_ribbon": ribbon,
            "ma5_pos": ma5_pos_val,
            "ma5_stack": ma5_stack_val,
            "pit_verified": server_ms is not None,
            "meta_str": f"ma_tag=MA_CONTEXT_UNAVAILABLE;tf15={tf15};ma5_pos={ma5_pos_val}",
        }

    if len(closed_5m) < p5_slow or len(closed_15m) < p_htf_slow:
        return _unavailable()

    c5 = np.array([float(k[4]) for k in closed_5m], dtype=float)
    px5 = float(c5[-1])
    ma5_f = calc_ma(c5, p5_fast, ma_type)
    ma5_m = calc_ma(c5, p5_mid, ma_type)
    ma5_s = calc_ma(c5, p5_slow, ma_type)
    if not all(np.isfinite(x) for x in (px5, ma5_f, ma5_m, ma5_s)):
        raise ValueError("Non-finite 5m MA computation encountered")

    if px5 > max(ma5_f, ma5_m, ma5_s):
        ma5_pos = "ABOVE_ALL"
        tf5_bias = "BULL"
    elif px5 < min(ma5_f, ma5_m, ma5_s):
        ma5_pos = "BELOW_ALL"
        tf5_bias = "BEAR"
    else:
        ma5_pos = "MIXED"
        tf5_bias = "BULL" if (px5 > ma5_f and px5 > ma5_m) else ("BEAR" if (px5 < ma5_f and px5 < ma5_m) else "NEUTRAL")

    if px5 > ma5_f > ma5_m > ma5_s:
        ma5_stack = "BULL_STACK"
    elif px5 < ma5_f < ma5_m < ma5_s:
        ma5_stack = "BEAR_STACK"
    else:
        ma5_stack = "NONE"

    tf15_bias = get_tf_direction(
        closed_15m,
        p_htf_fast,
        p_htf_slow,
        ma_type,
        server_ms=server_ms,
        tf_label="15m",
        expected_interval_ms=INTERVAL_MS_MAP["15m"],
        enforce_continuity=enforce_continuity,
    )
    tf1h_bias = get_tf_direction(
        closed_1h or [],
        p_htf_fast,
        p_htf_slow,
        ma_type,
        server_ms=server_ms,
        tf_label="1H",
        expected_interval_ms=INTERVAL_MS_MAP["1h"],
        enforce_continuity=enforce_continuity,
    )
    tf4h_bias = get_tf_direction(
        closed_4h or [],
        p_htf_fast,
        p_htf_slow,
        ma_type,
        server_ms=server_ms,
        tf_label="4H",
        expected_interval_ms=INTERVAL_MS_MAP["4h"],
        enforce_continuity=enforce_continuity,
    )

    if tf15_bias == "NA":
        return _unavailable(tf5_bias, "NA", tf1h_bias, tf4h_bias, ma5_pos, ma5_stack)
    if require_htf_1h_4h and (tf1h_bias == "NA" or tf4h_bias == "NA"):
        return _unavailable(tf5_bias, tf15_bias, tf1h_bias, tf4h_bias, ma5_pos, ma5_stack)

    target_bias = "BULL" if s == "LONG" else "BEAR"

    tf_list = [("5m", tf5_bias), ("15m", tf15_bias), ("1H", tf1h_bias), ("4H", tf4h_bias)]
    valid_tfs = [(lbl, b) for lbl, b in tf_list if b != "NA"]
    mtf_total = len(valid_tfs)
    mtf_score = sum(1 for _, b in valid_tfs if b == target_bias)
    mtf_ribbon = " ".join(f"{lbl}{_dir_arrow(b)}" for lbl, b in tf_list)

    if s == "LONG":
        pos_ok = (ma5_stack == "BULL_STACK") if require_stacked else (ma5_pos == "ABOVE_ALL")
        aligned = (tf15_bias == "BULL") and pos_ok
        strong_counter = (tf15_bias == "BEAR") and (ma5_pos == "BELOW_ALL")
        counter = (tf15_bias == "BEAR") or (ma5_pos == "BELOW_ALL")
    else:
        pos_ok = (ma5_stack == "BEAR_STACK") if require_stacked else (ma5_pos == "BELOW_ALL")
        aligned = (tf15_bias == "BEAR") and pos_ok
        strong_counter = (tf15_bias == "BULL") and (ma5_pos == "ABOVE_ALL")
        counter = (tf15_bias == "BULL") or (ma5_pos == "ABOVE_ALL")

    if aligned:
        ma_tag, badge = "TREND_ALIGNED", "🟢ALIGNED"
    elif counter:
        ma_tag, badge = "COUNTER_TREND", "🟡COUNTER"
    else:
        ma_tag, badge = "MIXED", "⚪MIXED"

    meta_str = (
        f"ma_tag={ma_tag};mtf={mtf_ribbon};mtf_score={mtf_score}/{mtf_total};"
        f"tf15={tf15_bias};ma5_pos={ma5_pos};ma5={ma5_f:.4f}/{ma5_m:.4f}/{ma5_s:.4f}"
    )
    return {
        "ma_available": True,
        "ma_required_tfs": req_scope,
        "htf_1h_4h_complete": (tf1h_bias != "NA" and tf4h_bias != "NA"),
        "ma_tag": ma_tag,
        "badge": badge,
        "aligned": aligned,
        "strong_counter": strong_counter,
        "tf5_bias": tf5_bias,
        "tf15_bias": tf15_bias,
        "tf1h_bias": tf1h_bias,
        "tf4h_bias": tf4h_bias,
        "mtf_score": mtf_score,
        "mtf_total": mtf_total,
        "mtf_ribbon": mtf_ribbon,
        "ma5_pos": ma5_pos,
        "ma5_stack": ma5_stack,
        "ma5_fast": ma5_f,
        "pit_verified": server_ms is not None,
        "meta_str": meta_str,
    }


def compute_trade_plan(
    closed_5m: list[list[Any]],
    side: str,
    default_tp_pct: float,
    default_sl_pct: float,
    rv_1h_pct: Any = None,
    plan_cfg: dict[str, Any] | None = None,
    server_ms: int | None = None,
) -> dict[str, Any]:
    """
    Execution & risk plan for 5m scalping:
      - Validates side, all numeric/boolean plan parameters (including SL < 100% and finite TP product),
        OHLC/volume integrity & PIT zero-lookahead
      - Safely handles non-numeric / pd.NA / np.bool_ / negative rv_1h_pct by treating invalid RV as unavailable (0.0)
      - Computes raw structural SL behind recent N-bar swing high/low
      - Explicitly distinguishes true structural SL vs RISK_CAPPED_NOT_STRUCTURAL
        when max_sl_pct pulls the stop inside the swing level
      - Computes 35-50% pullback limit zone & 1h stretch ratio
    """
    s = _validate_side(side)
    def_tp = require_finite_float("default_tp_pct", default_tp_pct, strictly_positive=True)
    def_sl = require_finite_float("default_sl_pct", default_sl_pct, strictly_positive=True, max_val_exclusive=100.0)

    if not closed_5m:
        raise ValueError("compute_trade_plan requires at least one closed 5m bar")
    cfg = plan_cfg or {}
    enforce_continuity = require_bool(
        "trade_plan.enforce_interval_continuity", cfg.get("enforce_interval_continuity", True)
    )
    validate_closed_klines(
        closed_5m,
        server_ms=server_ms,
        tf_label="5m",
        expected_interval_ms=INTERVAL_MS_MAP["5m"],
        enforce_continuity=enforce_continuity,
    )

    use_struct = require_bool("trade_plan.use_structural_sl", cfg.get("use_structural_sl", True))
    lookback = require_strict_int("swing_lookback_bars", cfg.get("swing_lookback_bars", 5), min_val=1)
    sl_buf_pct = require_finite_float(
        "sl_buffer_pct", cfg.get("sl_buffer_pct", 0.05), min_val=0.0, max_val_exclusive=100.0
    )
    min_sl_pct = require_finite_float(
        "min_sl_pct", cfg.get("min_sl_pct", 0.45), strictly_positive=True, max_val_exclusive=100.0
    )
    max_sl_pct = require_finite_float(
        "max_sl_pct", cfg.get("max_sl_pct", 1.10), strictly_positive=True, max_val_exclusive=100.0
    )
    if max_sl_pct < min_sl_pct:
        raise ValueError(f"Invalid SL bounds: min_sl_pct={min_sl_pct}, max_sl_pct={max_sl_pct}")
    rr_ratio = require_finite_float("rr_ratio", cfg.get("rr_ratio", 1.50), strictly_positive=True)
    stretch_warn_mult = require_finite_float(
        "stretch_warn_rv_mult", cfg.get("stretch_warn_rv_mult", 1.35), strictly_positive=True
    )
    stretch_warn_abs_pct = require_finite_float(
        "stretch_warn_abs_pct", cfg.get("stretch_warn_abs_pct", 1.80), strictly_positive=True
    )

    last_bar = closed_5m[-1]
    o, h, l, c = float(last_bar[1]), float(last_bar[2]), float(last_bar[3]), float(last_bar[4])

    recent = closed_5m[-lookback:] if len(closed_5m) >= lookback else closed_5m
    swing_high = max(float(k[2]) for k in recent)
    swing_low = min(float(k[3]) for k in recent)

    if s == "LONG":
        raw_sl_px = swing_low * (1.0 - sl_buf_pct / 100.0)
        raw_sl_pct = (c - raw_sl_px) / c * 100.0
    else:
        raw_sl_px = swing_high * (1.0 + sl_buf_pct / 100.0)
        raw_sl_pct = (raw_sl_px - c) / c * 100.0

    sl_is_structure_clamped = False
    sl_is_floor_clamped = False

    if use_struct:
        if raw_sl_pct > max_sl_pct:
            sl_pct = round(max_sl_pct, 3)
            sl_is_structure_clamped = True
            sl_source = "RISK_CAPPED_NOT_STRUCTURAL"
        elif raw_sl_pct < min_sl_pct:
            sl_pct = round(min_sl_pct, 3)
            sl_is_floor_clamped = True
            sl_source = f"struct_{lookback}bar_minfloor"
        else:
            sl_pct = round(raw_sl_pct, 3)
            sl_source = f"struct_{lookback}bar"
        raw_tp = sl_pct * rr_ratio
        tp_pct = round(require_finite_float("tp_pct", raw_tp, strictly_positive=True), 3)
        require_finite_float("tp_pct", tp_pct, strictly_positive=True)
    else:
        sl_pct = def_sl
        tp_pct = def_tp
        sl_source = "fixed"

    capped_sl_px = c * (1.0 - sl_pct / 100.0) if s == "LONG" else c * (1.0 + sl_pct / 100.0)

    bar_span = max(abs(c - o), (h - l) * 0.5)
    if s == "LONG":
        pb_low = c - bar_span * 0.50
        pb_high = c - bar_span * 0.35
    else:
        pb_low = c + bar_span * 0.35
        pb_high = c + bar_span * 0.50

    bars_1h = closed_5m[-12:] if len(closed_5m) >= 12 else closed_5m
    low_1h = min(float(k[3]) for k in bars_1h)
    high_1h = max(float(k[2]) for k in bars_1h)
    if s == "LONG":
        move_1h_pct = (c / low_1h - 1.0) * 100.0
    else:
        move_1h_pct = (1.0 - c / high_1h) * 100.0

    rv_clean = parse_non_negative_rv(rv_1h_pct)
    rv_ref = rv_clean if (rv_clean is not None and rv_clean > 0.0) else 0.0
    stretch_x = (move_1h_pct / rv_ref) if rv_ref > 0 else 0.0
    is_stretched = (stretch_x >= stretch_warn_mult) or (move_1h_pct >= stretch_warn_abs_pct)

    def _fmt_px(px: float) -> str:
        if px >= 100:
            return f"{px:.2f}"
        if px >= 1:
            return f"{px:.4f}"
        return f"{px:.6f}"

    meta_str = (
        f"pb_zone={_fmt_px(pb_low)}-{_fmt_px(pb_high)};sl_src={sl_source};"
        f"raw_sl_pct={raw_sl_pct:.2f}%;sl_clamped={'1' if sl_is_structure_clamped else '0'};"
        f"move1h={move_1h_pct:.2f}%;stretch_x={stretch_x:.2f};stretched={'1' if is_stretched else '0'}"
    )
    return {
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "sl_source": sl_source,
        "raw_sl_px": round(raw_sl_px, 8),
        "raw_sl_pct": round(raw_sl_pct, 3),
        "capped_sl_px": round(capped_sl_px, 8),
        "sl_is_structure_clamped": sl_is_structure_clamped,
        "sl_is_floor_clamped": sl_is_floor_clamped,
        "pb_low": pb_low,
        "pb_high": pb_high,
        "move_1h_pct": round(move_1h_pct, 2),
        "stretch_x": round(stretch_x, 2),
        "is_stretched": is_stretched,
        "meta_str": meta_str,
    }


def load_paper_track_record(
    reports_dir: Path,
    setup_name: str,
    execution_mode: str = "MAKER",
    min_reliable_n: int = 15,
    filename: str = DEFAULT_CUMULATIVE_SUMMARY_FILENAME,
) -> str:
    """
    Read cumulative strategy summary CSV (matches paper_trade_evaluator.py writer:
    cumulative_strategy_summary.csv) and return compact track-record string.
    """
    cum_path = reports_dir / filename
    if not cum_path.exists() or cum_path.stat().st_size == 0:
        return "paper_n=0;paper_fill=0.0;paper_win=0.0;paper_pnl=0.00;paper_low=1"
    try:
        df = pd.read_csv(cum_path)
        if df.empty or "setup_name" not in df.columns:
            logger.warning("Cumulative summary %s missing setup_name column or empty.", cum_path)
            return "paper_n=0;paper_fill=0.0;paper_win=0.0;paper_pnl=0.00;paper_low=1"
        sub = df[df["setup_name"] == setup_name]
        if sub.empty:
            return "paper_n=0;paper_fill=0.0;paper_win=0.0;paper_pnl=0.00;paper_low=1"
        if "execution_mode" in sub.columns:
            pref = sub[sub["execution_mode"] == execution_mode]
            row = pref.iloc[0] if not pref.empty else sub.iloc[0]
        else:
            row = sub.iloc[0]
        n_att = int(row.get("attempted", 0))
        fill_pct = float(row.get("proxy_fill_rate_pct", 0.0))
        win_pct = float(row.get("win_rate_pct", 0.0))
        pnl_usd = float(row.get("fn_sum_pnl_5x_usdt", 0.0))
        low_flag = "1" if n_att < min_reliable_n else "0"
        return f"paper_n={n_att};paper_fill={fill_pct:.0f};paper_win={win_pct:.0f};paper_pnl={pnl_usd:+.2f};paper_low={low_flag}"
    except Exception as exc:
        logger.warning("Failed to load paper track record from %s: %s", cum_path, exc)
        return "paper_n=0;paper_fill=0.0;paper_win=0.0;paper_pnl=0.00;paper_low=1"


def build_market_regime_tag(
    snap_df: pd.DataFrame | None,
    btc_1h_bars: list[list[Any]] | None,
    ma_type: str = "SMA",
    server_ms: int | None = None,
    enforce_continuity: bool = True,
) -> str:
    """
    Summarize session volatility from selected candidates (finite non-negative rv_1h_cc_pct mean)
    plus BTCUSDT 1H direction using consistent continuity & PIT settings.
    """
    mt = _validate_ma_type(ma_type)
    enforce_cont_b = require_bool("enforce_continuity", enforce_continuity)
    cand_avg_rv = 0.0
    if snap_df is not None and not snap_df.empty and "rv_1h_cc_pct" in snap_df.columns:
        raw_vals = pd.to_numeric(snap_df["rv_1h_cc_pct"], errors="coerce").to_numpy(dtype=float)
        finite_vals = raw_vals[np.isfinite(raw_vals) & (raw_vals >= 0.0)]
        if len(finite_vals) > 0:
            cand_avg_rv = float(np.mean(finite_vals))

    if cand_avg_rv >= 1.50:
        vol_lvl = "HIGH"
    elif cand_avg_rv >= 0.75:
        vol_lvl = "MED"
    elif cand_avg_rv > 0:
        vol_lvl = "LOW"
    else:
        vol_lvl = "NA"

    btc_dir = get_tf_direction(
        btc_1h_bars or [],
        9,
        29,
        mt,
        server_ms=server_ms,
        tf_label="BTC_1H",
        expected_interval_ms=INTERVAL_MS_MAP["1h"],
        enforce_continuity=enforce_cont_b,
    )
    return f"cand_vol={vol_lvl};candidate_avg_rv={cand_avg_rv:.2f}%;btc1h={btc_dir}"
