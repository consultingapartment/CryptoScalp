import datetime as dt
import pandas as pd


def make_exact_session_bars(
    date_str: str = "2026-12-31",
    interval: str = "5m",
    symbol: str = "TESTUSDT",
    base_price: float = 100.0,
    base_vol_usdt: float = 1_000_000.0,
    overrides: dict[int, dict] | None = None,
) -> pd.DataFrame:
    """Build exact duplicate-free [07:00:00, 10:00:00) UTC+8 session bars (36x5m or 180x1m)."""
    n_bars, step_ms = (36, 300_000) if interval == "5m" else (180, 60_000)
    start_ms = int(dt.datetime.fromisoformat(f"{date_str}T07:00:00+08:00").timestamp() * 1000)
    overrides = overrides or {}
    rows = []
    for i in range(n_bars):
        o_ms = start_ms + i * step_ms
        c_ms = o_ms + step_ms - 1
        row = {
            "date": date_str,
            "symbol": symbol,
            "interval": interval,
            "time_slot": f"{7 + (i * (5 if interval == '5m' else 1)) // 60:02d}:{(i * (5 if interval == '5m' else 1)) % 60:02d}",
            "open_time_utc_ms": o_ms,
            "close_time_utc_ms": c_ms,
            "open": base_price,
            "high": base_price * 1.001,
            "low": base_price * 0.999,
            "close": base_price,
            "volume_usdt": base_vol_usdt,
        }
        if i in overrides:
            row.update(overrides[i])
        rows.append(row)
    return pd.DataFrame(rows)
