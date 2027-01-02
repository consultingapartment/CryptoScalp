import datetime as dt
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from common import (
    PROJECT_ROOT,
    SIGNAL_COLUMNS,
    UTC8,
    CrossPlatformFileLock,
    ensure_dir,
    evaluate_timestamp_freshness,
    fetch_server_time_with_offset,
    get_json,
    load_config,
    measure_rpi_depth,
    measure_standard_depth,
    require_bool,
)

# ======================================================================
# MODULE 3 (07:00-10:00 UTC+8): LIVE PRE-ENTRY GATE & ACID SIGNAL STORE (v3.2.6 Stable)
# Fixes vs v3.2.2:
#  1) Windows native & Linux/WSL compatibility:
#     - SQLite persistence relies natively on BEGIN IMMEDIATE + busy_timeout
#       + PRIMARY KEY (zero fcntl dependency).
#     - CSV export uses CrossPlatformFileLock (fcntl on POSIX, msvcrt on Windows,
#       atomic O_EXCL fallback) + Windows-safe os.replace() retry loop.
#  2) Separates quote latency from clock skew:
#     - quote_fetch_rtt_ms (perf_counter HTTP RTT)
#     - quote_exchange_to_local_ms (raw local_received - exchange_quote_time)
#     - clock_offset_estimate_ms (NTP midpoint vs /fapi/v1/time)
#     - quote_transit_adj_est_ms (clock-offset-adjusted one-way transit estimate)
#     - execution_proxy_time_ms (backtest proxy) vs execution_time_actual_ms (None in paper)
# ======================================================================

_CSV_EXPORT_LOCK = threading.RLock()
_SQLITE_INIT_LOCK = threading.RLock()


def is_funding_window_blocked(
    mins_to_funding: float,
    hold_min: int,
    buffer_min: int = 1,
) -> bool:
    return 0.0 <= mins_to_funding <= float(hold_min + buffer_min)


def compute_reference_prices(side: str, bid: float, ask: float) -> tuple[float, float]:
    if not (bid > 0 and ask > 0 and ask >= bid):
        raise ValueError(f"Invalid bid/ask quote: bid={bid}, ask={ask}")
    s = side.upper()
    if s == "LONG":
        return bid, ask
    if s == "SHORT":
        return ask, bid
    raise ValueError(f"Unsupported side '{side}'. Expected LONG or SHORT.")


def make_signal_key(
    symbol: str,
    setup_name: str,
    trigger_bar_open_ms: int,
    execution_mode: str,
) -> str:
    return f"{symbol}|{setup_name}|{int(trigger_bar_open_ms)}|{execution_mode.upper()}"


def _init_signals_db(conn: sqlite3.Connection) -> None:
    """
    Initialize SQLite schema & WAL mode safely across Windows and Linux.
    Sets busy_timeout FIRST and retries transient lock during initial WAL setup.
    """
    conn.execute("PRAGMA busy_timeout=30000;")
    with _SQLITE_INIT_LOCK:
        for attempt in range(8):
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS signals (
                        signal_key TEXT PRIMARY KEY,
                        signal_date TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        setup_name TEXT NOT NULL,
                        trigger_bar_open_ms INTEGER NOT NULL,
                        execution_mode TEXT NOT NULL,
                        created_ms INTEGER NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_signals_date_sym ON signals(signal_date, symbol)"
                )
                return
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 7:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise


def _persist_signals_atomic_sqlite(
    db_path: Path,
    records: list[dict[str, Any]],
    max_events_per_coin_per_day: int | None = None,
) -> list[dict[str, Any]]:
    """
    Primary cross-process ACID serialization via SQLite native BEGIN IMMEDIATE
    + busy_timeout=30000 + PRIMARY KEY (works identically on Windows native & Linux/WSL).
    Enforces BOTH unique signal_key AND per-coin daily event cap atomically.
    """
    if not records:
        return []

    ensure_dir(db_path.parent)
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    inserted: list[dict[str, Any]] = []
    try:
        _init_signals_db(conn)
        # Retry BEGIN IMMEDIATE briefly if another OS process holds initial schema lock
        for attempt in range(8):
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 7:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise

        now_ms = int(time.time() * 1000)
        for rec in records:
            s_date = str(rec["signal_date"])
            sym = str(rec["symbol"])
            trig_ms = int(rec["trigger_bar_open_ms"])
            sig_key = str(rec["signal_key"])

            exists = conn.execute(
                "SELECT 1 FROM signals WHERE signal_key = ?", (sig_key,)
            ).fetchone()
            if exists:
                continue

            if max_events_per_coin_per_day is not None:
                # MAKER and TAKER sharing trigger_bar_open_ms count as ONE signal event
                same_event = conn.execute(
                    "SELECT 1 FROM signals WHERE signal_date = ? AND symbol = ? AND trigger_bar_open_ms = ? LIMIT 1",
                    (s_date, sym, trig_ms),
                ).fetchone()
                if not same_event:
                    cnt_row = conn.execute(
                        "SELECT COUNT(DISTINCT trigger_bar_open_ms) FROM signals WHERE signal_date = ? AND symbol = ?",
                        (s_date, sym),
                    ).fetchone()
                    current_events = int(cnt_row[0]) if cnt_row else 0
                    if current_events >= int(max_events_per_coin_per_day):
                        continue

            payload_str = json.dumps(rec, ensure_ascii=False)
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO signals(
                    signal_key, signal_date, symbol, setup_name,
                    trigger_bar_open_ms, execution_mode, created_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig_key, s_date, sym, str(rec["setup_name"]),
                    trig_ms, str(rec["execution_mode"]), now_ms, payload_str,
                ),
            )
            if cur.rowcount == 1:
                inserted.append(rec)

        conn.execute("COMMIT")
        return inserted
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()


def _atomic_replace_with_retry(src_tmp: str, dst_path: Path, retries: int = 8) -> None:
    """Windows-safe os.replace() with short backoff for transient PermissionError."""
    for attempt in range(retries):
        try:
            os.replace(src_tmp, dst_path)
            return
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(0.03 * (attempt + 1))
                continue
            raise


def export_signals_csv_from_sqlite(
    date_str: str,
    base_dir: Path | None = None,
) -> Path:
    base_dir = base_dir if base_dir is not None else PROJECT_ROOT
    """
    Crash-recovery & cross-process serialized CSV exporter:
    Uses CrossPlatformFileLock (fcntl on POSIX, msvcrt on Windows, atomic O_EXCL fallback)
    + atomic temp file + os.replace() so neither Windows nor Linux concurrent processes
    can corrupt or lose a committed SQLite signal.
    """
    sig_dir = ensure_dir(base_dir / "data" / "signals")
    db_path = sig_dir / "signals_store.sqlite"
    csv_path = sig_dir / f"paper_signals_{date_str}.csv"
    lock_file = sig_dir / ".signals_export.lock"

    if not db_path.exists():
        return csv_path

    with CrossPlatformFileLock(lock_file, thread_lock=_CSV_EXPORT_LOCK):
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            _init_signals_db(conn)
            rows = conn.execute(
                "SELECT payload_json FROM signals WHERE signal_date = ? ORDER BY created_ms ASC, signal_key ASC",
                (date_str,),
            ).fetchall()
        finally:
            conn.close()

        records = [json.loads(r[0]) for r in rows]
        if records:
            df = pd.DataFrame(records)
            for col in SIGNAL_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            df = df[SIGNAL_COLUMNS]
        else:
            df = pd.DataFrame(columns=SIGNAL_COLUMNS)

        fd, tmp_name = tempfile.mkstemp(prefix=f".paper_signals_{date_str}_", suffix=".tmp", dir=str(sig_dir))
        os.close(fd)
        try:
            df.to_csv(tmp_name, index=False, encoding="utf-8-sig")
            _atomic_replace_with_retry(tmp_name, csv_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise
    return csv_path


def check_live_entry_gate(
    symbol: str,
    hold_min: int | None = None,
    planned_pos_usdt: float | None = None,
    allow_funding_cross: bool = False,
    strategy_signal_time_ms: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    allow_funding_cross = require_bool("allow_funding_cross", allow_funding_cross)
    cfg = cfg or load_config()
    gc = cfg["pre_entry_gate"]
    api_cfg = cfg["api"]
    hold = hold_min if hold_min is not None else gc["default_hold_min"]
    pos_usdt = planned_pos_usdt if planned_pos_usdt is not None else gc["planned_position_usdt"]
    buffer_min = gc["funding_buffer_min"]
    max_book_age_ms = int(gc.get("max_book_age_ms", api_cfg.get("max_book_age_ms", 2000)))

    # 1. Fetch Book Ticker quote FIRST and record exact HTTP RTT + local received timestamp
    _t_req_start = time.perf_counter()
    book = get_json("/fapi/v1/ticker/bookTicker", {"symbol": symbol}, cfg=cfg)
    quote_received_local_ms = int(time.time() * 1000)
    quote_fetch_rtt_ms = round((time.perf_counter() - _t_req_start) * 1000.0, 2)
    prem = get_json("/fapi/v1/premiumIndex", {"symbol": symbol}, cfg=cfg)

    bid = float(book.get("bidPrice", 0.0))
    ask = float(book.get("askPrice", 0.0))
    quote_exchange_time_ms = int(book["time"]) if book.get("time") is not None else None
    valid_quote = bid > 0 and ask > 0 and ask >= bid

    reasons: list[str] = []
    if not valid_quote:
        t_info = fetch_server_time_with_offset(cfg=cfg, time_fetcher=get_json)
        server_ms = t_info["server_time_ms"]
        book_fresh = evaluate_timestamp_freshness(quote_exchange_time_ms, server_ms, max_book_age_ms)
        reasons.append(f"invalid_book_quote(bid={bid},ask={ask})")
        mid = 0.0
        spread_pct = 999.0
        std_d = {
            "std_min_side_depth_usdt": 0.0, "std_depth_band_fully_covered": False,
            "depth_event_time": None, "depth_transaction_time": None,
            "depth_last_update_id": None, "depth_response_local_ms": None,
            "depth_age_ms": None, "depth_clock_skew_ms": None,
            "depth_freshness_status": "UNVERIFIED_INVALID_QUOTE", "depth_is_fresh": False,
        }
        rpi_d = {"rpi_available": False, "rpi_min_side_depth_usdt": None}
    else:
        mid = (bid + ask) / 2.0
        spread_pct = (ask - bid) / bid * 100.0
        std_d = measure_standard_depth(
            symbol, mid, gc["depth_band_pct"],
            server_time_ms=None, max_book_age_ms=max_book_age_ms, cfg=cfg,
        )
        # 2. Fetch /fapi/v1/time AFTER quote & depth -> also gives NTP-style clock_offset_estimate_ms!
        t_info = fetch_server_time_with_offset(cfg=cfg, time_fetcher=get_json)
        server_ms = t_info["server_time_ms"]
        book_fresh = evaluate_timestamp_freshness(quote_exchange_time_ms, server_ms, max_book_age_ms)

        ref_d_ts = std_d["depth_transaction_time"] if std_d["depth_transaction_time"] is not None else std_d["depth_event_time"]
        depth_fresh = evaluate_timestamp_freshness(
            int(ref_d_ts) if ref_d_ts is not None else None, server_ms, max_book_age_ms
        )
        std_d["depth_age_ms"] = depth_fresh["age_ms"]
        std_d["depth_clock_skew_ms"] = depth_fresh["clock_skew_ms"]
        std_d["depth_freshness_status"] = depth_fresh["freshness_status"]
        std_d["depth_is_fresh"] = depth_fresh["is_fresh"]

        enable_rpi = require_bool("api.enable_rpi_depth", api_cfg.get("enable_rpi_depth", False))
        rpi_live = require_bool("api.rpi_in_live_gate", api_cfg.get("rpi_in_live_gate", False))
        if enable_rpi and rpi_live:
            rpi_d = measure_rpi_depth(symbol, mid, gc["depth_band_pct"], cfg=cfg)
        else:
            rpi_d = {"rpi_available": False, "rpi_min_side_depth_usdt": None}

        if spread_pct > gc["max_spread_pct"]:
            reasons.append(f"spread_high({spread_pct:.4f}%)")
        if not book_fresh["is_fresh"]:
            reasons.append(f"book_ticker_{book_fresh['freshness_status'].lower()}(age={book_fresh['age_ms']}ms)")
        if not std_d["depth_is_fresh"]:
            reasons.append(f"order_book_{std_d['depth_freshness_status'].lower()}(age={std_d['depth_age_ms']}ms)")
        if std_d["std_min_side_depth_usdt"] < pos_usdt * gc["min_depth_to_pos_ratio"]:
            if not std_d["std_depth_band_fully_covered"]:
                reasons.append("std_depth_band_uncovered")
            reasons.append(f"std_depth_thin(${std_d['std_min_side_depth_usdt']:,.0f})")

    next_fund_ms = int(prem["nextFundingTime"])
    mins_to_funding = (next_fund_ms - server_ms) / 60_000.0
    last_fr_pct = float(prem["lastFundingRate"]) * 100.0
    funding_blocked = is_funding_window_blocked(mins_to_funding, hold, buffer_min)
    if funding_blocked and not allow_funding_cross:
        reasons.append(f"funding_cross_blocked(mins={mins_to_funding:.1f}<=hold{hold}+buf{buffer_min})")

    sig_time = int(strategy_signal_time_ms) if strategy_signal_time_ms is not None else server_ms
    exec_proxy_ms = quote_exchange_time_ms if quote_exchange_time_ms is not None else sig_time

    # Separate raw local-vs-exchange delta from estimated clock offset!
    clock_offset_est = t_info["clock_offset_estimate_ms"]
    server_time_rtt = t_info["server_time_rtt_ms"]
    raw_ex_to_local = (
        quote_received_local_ms - quote_exchange_time_ms
        if quote_exchange_time_ms is not None else None
    )
    transit_adj_est = (
        round(raw_ex_to_local - clock_offset_est, 2)
        if raw_ex_to_local is not None else None
    )

    check_dt = dt.datetime.fromtimestamp(sig_time / 1000.0, tz=UTC8)
    return {
        "signal_date": check_dt.strftime("%Y-%m-%d"),
        "check_time_ub": check_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "signal_time_ms": sig_time,
        "quote_exchange_time_ms": quote_exchange_time_ms,
        "quote_received_local_ms": quote_received_local_ms,
        "quote_fetch_rtt_ms": quote_fetch_rtt_ms,
        "quote_exchange_to_local_ms": raw_ex_to_local,
        "clock_offset_estimate_ms": clock_offset_est,
        "server_time_rtt_ms": server_time_rtt,
        "quote_transit_adj_est_ms": transit_adj_est,
        "execution_proxy_time_ms": exec_proxy_ms,
        "execution_time_actual_ms": None,  # Strictly None in paper mode; populated ONLY on real exchange fills
        "symbol": symbol,
        "live_bid": bid,
        "live_ask": ask,
        "live_mid": round(mid, 8),
        "live_spread_pct": round(spread_pct, 4),
        "live_book_time_ms": quote_exchange_time_ms,
        "live_book_response_local_ms": quote_received_local_ms,
        "live_book_age_ms": book_fresh["age_ms"],
        "live_book_clock_skew_ms": book_fresh["clock_skew_ms"],
        "live_book_freshness_status": book_fresh["freshness_status"],
        "live_book_is_fresh": book_fresh["is_fresh"],
        "live_std_min_depth_10bps_usdt": std_d["std_min_side_depth_usdt"],
        "live_std_depth_covered": std_d["std_depth_band_fully_covered"],
        "live_depth_event_time": std_d["depth_event_time"],
        "live_depth_transaction_time": std_d["depth_transaction_time"],
        "live_depth_last_update_id": std_d["depth_last_update_id"],
        "live_depth_response_local_ms": std_d["depth_response_local_ms"],
        "live_depth_age_ms": std_d["depth_age_ms"],
        "live_depth_clock_skew_ms": std_d["depth_clock_skew_ms"],
        "live_depth_freshness_status": std_d["depth_freshness_status"],
        "live_depth_is_fresh": std_d["depth_is_fresh"],
        "live_rpi_available": rpi_d["rpi_available"],
        "live_rpi_min_depth_10bps_usdt": rpi_d["rpi_min_side_depth_usdt"],
        "live_last_funding_rate_pct": round(last_fr_pct, 4),
        "mins_to_funding": round(mins_to_funding, 2),
        "funding_blocked": funding_blocked,
        "gate_passed": len(reasons) == 0,
        "no_trade_reason": "; ".join(reasons),
    }


def log_paper_signals_from_gate(
    gate: dict[str, Any],
    side: str,
    setup_name: str,
    trigger_bar_open_ms: int,
    execution_modes: list[str] | tuple[str, ...] = ("MAKER", "TAKER"),
    tp_pct: float = 0.70,
    sl_pct: float = 0.45,
    hold_min: int = 10,
    fill_timeout_min: int = 5,
    signal_meta: str = "",
    max_events_per_coin_per_day: int | None = None,
    export_csv: bool = True,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    export_csv = require_bool("export_csv", export_csv)
    base_dir = base_dir if base_dir is not None else PROJECT_ROOT
    sig_dir = ensure_dir(base_dir / "data" / "signals")
    db_path = sig_dir / "signals_store.sqlite"

    req_side = side.upper()
    valid_quote = gate["live_bid"] > 0 and gate["live_ask"] >= gate["live_bid"]
    maker_px, taker_px = (
        compute_reference_prices(req_side, gate["live_bid"], gate["live_ask"])
        if valid_quote else (None, None)
    )

    quote_ex_ms = gate.get("quote_exchange_time_ms", gate.get("live_book_time_ms"))
    quote_loc_ms = gate.get("quote_received_local_ms", gate.get("live_book_response_local_ms"))
    sig_time_ms = int(gate["signal_time_ms"])
    exec_proxy_ms = int(gate.get("execution_proxy_time_ms") or quote_ex_ms or sig_time_ms)

    candidate_records: list[dict[str, Any]] = []
    for raw_mode in execution_modes:
        mode = raw_mode.upper()
        if mode not in ("MAKER", "TAKER"):
            raise ValueError(f"Unsupported execution_mode: {mode}")

        sig_key = make_signal_key(gate["symbol"], setup_name, trigger_bar_open_ms, mode)
        decision = req_side if gate["gate_passed"] else "NO_TRADE"
        if decision in ("LONG", "SHORT"):
            entry_px = maker_px if mode == "MAKER" else taker_px
            if decision == "LONG":
                tp_px = entry_px * (1.0 + tp_pct / 100.0)
                sl_px = entry_px * (1.0 - sl_pct / 100.0)
            else:
                tp_px = entry_px * (1.0 - tp_pct / 100.0)
                sl_px = entry_px * (1.0 + sl_pct / 100.0)
        else:
            entry_px = tp_px = sl_px = None

        rec = {
            **gate,
            "signal_id": f"{gate['signal_date']}_{gate['symbol']}_{setup_name}_{mode}_{exec_proxy_ms}",
            "signal_key": sig_key,
            "trigger_bar_open_ms": int(trigger_bar_open_ms),
            "signal_time_ms": sig_time_ms,
            "quote_exchange_time_ms": quote_ex_ms,
            "quote_received_local_ms": quote_loc_ms,
            "quote_fetch_rtt_ms": gate.get("quote_fetch_rtt_ms"),
            "quote_exchange_to_local_ms": gate.get("quote_exchange_to_local_ms"),
            "clock_offset_estimate_ms": gate.get("clock_offset_estimate_ms"),
            "server_time_rtt_ms": gate.get("server_time_rtt_ms"),
            "quote_transit_adj_est_ms": gate.get("quote_transit_adj_est_ms"),
            "execution_proxy_time_ms": exec_proxy_ms,
            "execution_time_actual_ms": gate.get("execution_time_actual_ms", None),
            "setup_name": setup_name,
            "requested_side": req_side,
            "execution_mode": mode,
            "decision": decision,
            "maker_ref_price": round(maker_px, 8) if maker_px is not None else None,
            "taker_ref_price": round(taker_px, 8) if taker_px is not None else None,
            "entry_price": round(entry_px, 8) if entry_px is not None else None,
            "tp_price": round(tp_px, 8) if tp_px is not None else None,
            "sl_price": round(sl_px, 8) if sl_px is not None else None,
            "tp_pct": tp_pct,
            "sl_pct": sl_pct,
            "planned_hold_min": hold_min,
            "fill_timeout_min": fill_timeout_min,
            "signal_meta": signal_meta,
        }
        candidate_records.append(rec)

    inserted = _persist_signals_atomic_sqlite(
        db_path, candidate_records, max_events_per_coin_per_day=max_events_per_coin_per_day
    )
    if inserted and export_csv:
        export_signals_csv_from_sqlite(str(gate["signal_date"]), base_dir=base_dir)
    return inserted


def log_paper_signal(
    symbol: str,
    side: str,
    setup_name: str = "MANUAL_SETUP",
    trigger_bar_open_ms: int | None = None,
    execution_modes: list[str] | tuple[str, ...] = ("MAKER", "TAKER"),
    tp_pct: float = 0.70,
    sl_pct: float = 0.45,
    hold_min: int | None = None,
    fill_timeout_min: int | None = None,
    allow_funding_cross: bool = False,
    signal_meta: str = "",
    strategy_signal_time_ms: int | None = None,
    max_events_per_coin_per_day: int | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    allow_funding_cross = require_bool("allow_funding_cross", allow_funding_cross)
    base_dir = base_dir if base_dir is not None else PROJECT_ROOT
    cfg = load_config()
    gc = cfg["pre_entry_gate"]
    hold = hold_min if hold_min is not None else gc["default_hold_min"]
    timeout_m = fill_timeout_min if fill_timeout_min is not None else gc["default_fill_timeout_min"]

    gate = check_live_entry_gate(
        symbol=symbol,
        hold_min=hold,
        allow_funding_cross=allow_funding_cross,
        strategy_signal_time_ms=strategy_signal_time_ms,
        cfg=cfg,
    )
    bar_ms = trigger_bar_open_ms if trigger_bar_open_ms is not None else (gate["signal_time_ms"] // 300_000) * 300_000
    return log_paper_signals_from_gate(
        gate=gate,
        side=side,
        setup_name=setup_name,
        trigger_bar_open_ms=bar_ms,
        execution_modes=execution_modes,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        hold_min=hold,
        fill_timeout_min=timeout_m,
        signal_meta=signal_meta,
        max_events_per_coin_per_day=max_events_per_coin_per_day,
        base_dir=base_dir,
    )
