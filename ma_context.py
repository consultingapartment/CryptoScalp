from typing import Any
import numpy as np


def calc_ma(values: np.ndarray, period: int, ma_type: str = "SMA") -> float:
    """Compute SMA or EMA on strictly closed bar closes."""
    if len(values) < period:
        return float("nan")
    if ma_type.upper() == "EMA":
        alpha = 2.0 / (period + 1.0)
        ema = float(np.mean(values[:period]))
        for v in values[period:]:
            ema = alpha * float(v) + (1.0 - alpha) * ema
        return ema
    return float(np.mean(values[-period:]))


def calc_bollinger_z(closes: np.ndarray, period: int = 20) -> float:
    """Return z-score of the latest close relative to trailing Bollinger window."""
    if len(closes) < period:
        return 0.0
    win = closes[-period:]
    mu = float(np.mean(win))
    sd = float(np.std(win, ddof=1))
    if sd <= 0:
        return 0.0
    return (float(win[-1]) - mu) / sd


def evaluate_ma_context(
    closed_5m: list[list[Any]],
    closed_15m: list[list[Any]],
    side: str,
    ma_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Zero-lookahead multi-timeframe MA alignment evaluator on closed bars:
      - 15m MA(9, 29) directional bias (BULL / BEAR / NEUTRAL)
      - 5m MA(9, 29, 99) position (ABOVE_ALL / BELOW_ALL / MIXED) & stack
    """
    cfg = ma_cfg or {}
    ma_type = str(cfg.get("ma_type", "SMA")).upper()
    p5_fast, p5_mid, p5_slow = [int(x) for x in cfg.get("periods_5m", [9, 29, 99])]
    p15_fast, p15_slow = [int(x) for x in cfg.get("periods_15m", [9, 29])]
    require_stacked = bool(cfg.get("require_stacked", False))

    if len(closed_5m) < p5_slow or len(closed_15m) < p15_slow:
        return {
            "ma_tag": "INSUFFICIENT_DATA",
            "badge": "⚪MA_NA",
            "aligned": False,
            "strong_counter": False,
            "tf15_bias": "NA",
            "ma5_pos": "NA",
            "ma5_stack": "NA",
            "meta_str": "MA=⚪MA_NA;ma_tag=INSUFFICIENT_DATA;tf15=NA;ma5_pos=NA",
        }

    c5 = np.array([float(k[4]) for k in closed_5m], dtype=float)
    c15 = np.array([float(k[4]) for k in closed_15m], dtype=float)

    px5 = float(c5[-1])
    ma5_f = calc_ma(c5, p5_fast, ma_type)
    ma5_m = calc_ma(c5, p5_mid, ma_type)
    ma5_s = calc_ma(c5, p5_slow, ma_type)

    px15 = float(c15[-1])
    ma15_f = calc_ma(c15, p15_fast, ma_type)
    ma15_s = calc_ma(c15, p15_slow, ma_type)

    if px5 > max(ma5_f, ma5_m, ma5_s):
        ma5_pos = "ABOVE_ALL"
    elif px5 < min(ma5_f, ma5_m, ma5_s):
        ma5_pos = "BELOW_ALL"
    else:
        ma5_pos = "MIXED"

    if px5 > ma5_f > ma5_m > ma5_s:
        ma5_stack = "BULL_STACK"
    elif px5 < ma5_f < ma5_m < ma5_s:
        ma5_stack = "BEAR_STACK"
    else:
        ma5_stack = "NONE"

    if px15 > ma15_f and px15 > ma15_s:
        tf15_bias = "BULL"
    elif px15 < ma15_f and px15 < ma15_s:
        tf15_bias = "BEAR"
    else:
        tf15_bias = "NEUTRAL"

    s = side.upper()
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
        f"MA={badge};ma_tag={ma_tag};tf15={tf15_bias};ma5_pos={ma5_pos};"
        f"ma5={ma5_f:.4f}/{ma5_m:.4f}/{ma5_s:.4f};ma15={ma15_f:.4f}/{ma15_s:.4f}"
    )
    return {
        "ma_tag": ma_tag,
        "badge": badge,
        "aligned": aligned,
        "strong_counter": strong_counter,
        "tf15_bias": tf15_bias,
        "ma5_pos": ma5_pos,
        "ma5_stack": ma5_stack,
        "meta_str": meta_str,
    }
