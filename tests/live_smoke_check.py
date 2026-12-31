"""
LIVE Binance USD-M Futures Integration Smoke Test (Opt-in Network Test)
Usage:
    python tests/live_smoke_check.py --symbol BTCUSDT

Hits REAL public Binance USD-M Futures endpoints (no API keys required) and
saves a verbatim verification log to logs/live_smoke_{YYYY-MM-DD}_{SYMBOL}.log
to satisfy v3.2.2 Acceptance Criterion #10.
"""
import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect_1005 import fetch_funding_history_48h, fetch_window_klines
from telegram_notifier import notify_error, send_telegram_message
from common import (
    PROJECT_ROOT,
    UTC8,
    ensure_dir,
    fetch_server_time_with_offset,
    get_json,
    load_config,
    measure_rpi_depth,
    measure_standard_depth,
    validate_exact_session_window,
)


def run_live_smoke(symbol: str = "BTCUSDT", save_log: bool = True, notify_tg: bool = False) -> None:
    cfg = load_config()
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log(f"=== LIVE BINANCE API INTEGRATION SMOKE TEST ({symbol}) ===")
    t_info = fetch_server_time_with_offset(cfg=cfg)
    server_ms = t_info["server_time_ms"]
    log(f"1. /fapi/v1/time OK -> serverTime={server_ms}, rtt={t_info['server_time_rtt_ms']}ms, clock_offset_estimate={t_info['clock_offset_estimate_ms']}ms")

    t1 = time.perf_counter()
    book = get_json("/fapi/v1/ticker/bookTicker", {"symbol": symbol}, cfg=cfg)
    rtt_book = (time.perf_counter() - t1) * 1000.0
    bid, ask = float(book["bidPrice"]), float(book["askPrice"])
    mid = (bid + ask) / 2.0
    assert bid > 0 and ask >= bid, f"Invalid quote: {book}"
    log(f"2. /fapi/v1/ticker/bookTicker OK -> bid={bid}, ask={ask}, spread={(ask-bid)/bid*100:.4f}%, time={book.get('time')}, rtt={rtt_book:.1f}ms")

    std_d = measure_standard_depth(symbol, mid, band_pct=0.10, server_time_ms=None, cfg=cfg)
    post_ms = int(get_json("/fapi/v1/time", cfg=cfg)["serverTime"])
    ref_t = std_d["depth_transaction_time"] or std_d["depth_event_time"]
    age_ms = (post_ms - int(ref_t)) if ref_t else None
    log(f"3. /fapi/v1/depth OK -> min_depth=${std_d['std_min_side_depth_usdt']:,.0f}, "
        f"limit={std_d['std_depth_limit_used']}, covered={std_d['std_depth_band_fully_covered']}, "
        f"E={std_d['depth_event_time']}, T={std_d['depth_transaction_time']}, age_ms={age_ms}")

    rpi_d = measure_rpi_depth(symbol, mid, band_pct=0.10, cfg=cfg)
    log(f"4. /fapi/v1/rpiDepth (limit=1000, weight=20) -> available={rpi_d['rpi_available']}, "
        f"min_depth={rpi_d['rpi_min_side_depth_usdt']}, err='{rpi_d['rpi_error']}'")

    now_ub = dt.datetime.fromtimestamp(server_ms / 1000.0, tz=UTC8)
    today_str = now_ub.strftime("%Y-%m-%d")
    yest = (now_ub - dt.timedelta(days=1)).strftime("%Y-%m-%d")
    k5 = fetch_window_klines(symbol, yest, cfg, interval="5m")
    k1 = fetch_window_klines(symbol, yest, cfg, interval="1m")
    c5 = validate_exact_session_window(pd.DataFrame(k5), yest, "5m") if k5 else False
    c1 = validate_exact_session_window(pd.DataFrame(k1), yest, "1m") if k1 else False
    log(f"5. /fapi/v1/klines ({yest} 07:00-10:00) -> 5m: {len(k5)}/36 (exact={c5}), 1m: {len(k1)}/180 (exact={c1})")

    fr = fetch_funding_history_48h(symbol, yest, cfg)
    log(f"6. /fapi/v1/fundingRate (48h) -> {len(fr)} settlements fetched")
    log("=== LIVE SMOKE TEST COMPLETED ===")

    if save_log:
        log_dir = ensure_dir(PROJECT_ROOT / "logs")
        log_path = log_dir / f"live_smoke_{today_str}_{symbol}.log"
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved live smoke log: {log_path}")
    if notify_tg:
        send_telegram_message("<b>[LIVE SMOKE TEST OK]</b>\n<pre>" + "\n".join(lines)[:3500] + "</pre>", cfg=cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--no-save-log", action="store_true")
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()
    try:
        run_live_smoke(args.symbol, save_log=not args.no_save_log, notify_tg=args.notify_telegram)
    except Exception as exc:
        if args.notify_telegram:
            notify_error("live_smoke_check", str(exc))
        raise
