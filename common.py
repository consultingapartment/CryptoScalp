import ast
import datetime as dt
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

try:
    import fcntl  # POSIX (Linux, WSL, macOS)
except ImportError:
    fcntl = None  # type: ignore

try:
    import msvcrt  # Windows native Python
except ImportError:
    msvcrt = None  # type: ignore

import numpy as np
import pandas as pd
import requests

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

UTC8 = dt.timezone(dt.timedelta(hours=8))
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

logger = logging.getLogger("trading_research_v3_2_6")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

# ======================================================================
# EXPLICIT CSV SCHEMAS (Guarantees zero 0-byte CSVs across ALL modules)
# ======================================================================

STAGE2_COLUMNS = [
    "snapshot_date", "scan_start_ub", "scan_end_ub", "scan_start_server_ms", "scan_end_server_ms",
    "scan_duration_ms", "stage1_server_ms", "symbol", "last_price", "mid_price",
    "range_24h_pct", "change_24h_pct", "pos_in_range_pct", "quote_vol_24h_m", "spread_pct",
    "book_time_ms", "book_age_ms", "book_freshness_status", "book_is_fresh",
    "last_funding_rate_pct", "funding_interval_h", "funding_interval_adjusted", "next_funding_ub",
    "std_bid_depth_10bps_usdt", "std_ask_depth_10bps_usdt", "std_min_side_depth_usdt",
    "std_depth_band_fully_covered", "std_depth_limit_used",
    "depth_event_time", "depth_transaction_time", "depth_last_update_id",
    "depth_response_local_ms", "depth_age_ms", "depth_clock_skew_ms", "depth_freshness_status", "depth_is_fresh",
    "closed_bars_used_cc", "closed_bars_used_oc", "rv_1h_cc_pct", "rv_1h_oc_pct", "rv_cc_oc_diff_pct",
    "mean_5m_range_1h_pct", "max_5m_range_15m_pct", "last_5m_abs_move_pct",
    "net_15m_move_pct", "abs_net_15m_move_pct", "median_5m_vol_usdt", "last_15m_avg_vol_usdt",
    "depth_to_pos_ratio", "passes_depth", "passes_5m_vol", "passes_freshness", "passes_liquidity_gate",
    "is_primary_eligible", "norm_rv_1h_cc", "norm_max_bar_range_15m", "norm_abs_net_15m_move",
    "norm_range_24h", "activity_score_norm",
]

SNAPSHOT_COLUMNS = [
    "rank",
    *STAGE2_COLUMNS,
    "is_top_candidate",
    "rpi_available",
    "rpi_limit_used",
    "rpi_bid_depth_10bps_usdt",
    "rpi_ask_depth_10bps_usdt",
    "rpi_min_side_depth_usdt",
    "rpi_error",
]

SIGNAL_COLUMNS = [
    "signal_id", "signal_key", "trigger_bar_open_ms", "signal_date", "check_time_ub",
    "signal_time_ms", "quote_exchange_time_ms", "quote_received_local_ms",
    "quote_fetch_rtt_ms", "quote_exchange_to_local_ms",
    "clock_offset_estimate_ms", "server_time_rtt_ms", "quote_transit_adj_est_ms",
    "execution_proxy_time_ms", "execution_time_actual_ms",
    "symbol", "setup_name", "requested_side", "execution_mode", "decision",
    "live_bid", "live_ask", "live_mid", "live_spread_pct",
    "live_book_time_ms", "live_book_response_local_ms", "live_book_age_ms",
    "live_book_clock_skew_ms", "live_book_freshness_status", "live_book_is_fresh",
    "live_std_min_depth_10bps_usdt", "live_std_depth_covered",
    "live_depth_event_time", "live_depth_transaction_time", "live_depth_last_update_id",
    "live_depth_response_local_ms", "live_depth_age_ms", "live_depth_clock_skew_ms",
    "live_depth_freshness_status", "live_depth_is_fresh",
    "live_rpi_available", "live_rpi_min_depth_10bps_usdt",
    "live_last_funding_rate_pct", "mins_to_funding", "funding_blocked",
    "gate_passed", "no_trade_reason",
    "maker_ref_price", "taker_ref_price", "entry_price", "tp_price", "sl_price",
    "tp_pct", "sl_pct", "planned_hold_min", "fill_timeout_min", "signal_meta",
]

KLINE_COLUMNS = [
    "date", "symbol", "interval", "local_time_ub", "time_slot",
    "open_time_utc_ms", "close_time_utc_ms", "open", "high", "low", "close",
    "volume_base", "volume_usdt", "trades", "delta_usdt", "taker_buy_ratio_pct",
]

FUNDING_COLUMNS = [
    "date", "symbol", "funding_time_ub", "funding_time_utc_ms",
    "funding_rate_pct", "mark_price", "actual_interval_h", "in_0700_1000_window",
]

REPORT_COLUMNS = [
    "date", "rank_0600", "symbol", "top_candidate",
    "data_status", "incomplete_data", "recommended_eval_resolution",
    "bars_5m_fetched", "bars_5m_expected", "data_coverage_5m_pct", "bars_5m_exact_window", "bars_5m_has_duplicates",
    "bars_1m_fetched", "bars_1m_expected", "data_coverage_1m_pct", "bars_1m_exact_window", "bars_1m_has_duplicates",
    "fr_0800_interval_h", "session_settlement_intervals_h", "latest_48h_interval_h",
    "settlements_07_10", "fr_0800_pct", "total_fr_07_10_pct",
    "pre_0730_0800_pct", "post_0800_5m_pct", "post_0800_10m_pct", "vol_spike_0800x",
    "sess_rv_3h_5m_complete_pct", "sess_rv_3h_1m_complete_pct",
    "sess_rv_5m_partial_contiguous_pct", "sess_rv_5m_partial_gap_count", "sess_rv_5m_out_of_window_excluded",
    "sess_ret_pct", "sess_rng_pct",
]

EVALUATION_BASE_COLUMNS = [
    "signal_id", "signal_key", "date", "symbol", "setup_name", "execution_mode",
    "decision", "eval_resolution", "data_fallback_note",
    "signal_time_ms", "quote_exchange_time_ms", "quote_received_local_ms",
    "quote_fetch_rtt_ms", "quote_exchange_to_local_ms", "clock_offset_estimate_ms",
    "quote_transit_adj_est_ms", "execution_proxy_time_ms", "execution_time_actual_ms",
    "entry_price", "tp_price", "sl_price", "planned_hold_min",
    "fill_status", "exit_status", "fn_filled", "any_scenario_filled", "ambiguous_fill_bar",
    "estimated_fn_fill_ratio", "estimated_tp_fill_ratio",
    "maker_timeout_bound_label", "fill_deadline_ms", "fill_timeout_boundary_ambiguous", "fill_timeout_excess_ms",
    "sens_timeout_straddle_filled", "sens_timeout_straddle_ambig", "sens_timeout_straddle_fn_net_usdt",
    "fill_time_is_exact", "fill_time_proxy_ms", "fill_time_lower_ms", "fill_time_upper_ms",
    "fill_time_ub", "exit_time_utc_ms", "exit_time_ub",
    "maker_signal_mid_bar", "maker_wait_to_next_bar_ms", "hold_time_ambiguous", "hold_time_uncertainty_ms",
    "exit_price", "mae_confirmed_pct", "mae_ambiguous_bar_pct", "mae_pct",
    "gross_price_pnl_pct", "fee_pct", "slippage_pct",
    "funding_boundary_status", "confirmed_funding_count", "boundary_funding_count",
    "fn_funding_excl_ambig_usdt", "fn_funding_incl_ambig_usdt", "fn_funding_applied_usdt",
    "net_unlevered_pct",
]

SUMMARY_BASE_COLUMNS = [
    "setup_name", "execution_mode", "total_signals", "attempted",
    "proxy_fill_rate_pct", "estimated_partial_fill_pct", "unfilled_rate_pct",
    "incomplete_kline_count", "ambiguous_fill_bar_count", "funding_boundary_ambig_count",
    "avg_estimated_fn_fill_ratio", "win_rate_pct", "avg_net_unlev_pct",
    "sens_timeout_straddle_fill_rate_pct", "sens_timeout_straddle_sum_fn_usdt",
]


def require_bool(name: str, value: Any) -> bool:
    """Strictly require a native Python bool or NumPy np.bool_ (rejects 'false', '0', 1, None, etc.)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        return ast.literal_eval(val)
    except Exception:
        return val.strip('"').strip("'")


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line
        in_q, q_ch = False, ""
        for idx, ch in enumerate(line):
            if ch in ('"', "'"):
                if not in_q:
                    in_q, q_ch = True, ch
                elif ch == q_ch:
                    in_q = False
            elif ch == "#" and not in_q:
                line = line[:idx]
                break
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, rest = line.strip().partition(":")
        key, rest = key.strip(), rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            node: dict[str, Any] = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    return _fallback_yaml_load(text)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_csv_safe(path: str | Path, expected_columns: list[str] | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=expected_columns or [])
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=expected_columns or [])


def write_csv_with_headers(
    df: pd.DataFrame,
    path: str | Path,
    columns: list[str],
) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    if df.empty:
        out_df = pd.DataFrame(columns=columns)
    else:
        out_df = df.copy()
        for col in columns:
            if col not in out_df.columns:
                out_df[col] = None
        extra_cols = [c for c in out_df.columns if c not in columns]
        out_df = out_df[columns + extra_cols]
    out_df.to_csv(p, index=False, encoding="utf-8-sig")


def validate_exact_session_window(
    kdf: pd.DataFrame,
    date_str: str,
    interval: str,
) -> bool:
    """
    Strictly validates that kdf contains the EXACT, duplicate-free, contiguous
    [07:00:00, 10:00:00) UTC+8 session bars for date_str:
      - 5m: 36 bars starting at {date_str}T07:00:00+08:00, step 300,000 ms
      - 1m: 180 bars starting at {date_str}T07:00:00+08:00, step 60,000 ms
    Rejects duplicates (even if 36 unique remain), shifted windows, missing or extra bars.
    """
    settings = {"5m": (36, 300_000), "1m": (180, 60_000)}
    if interval not in settings or kdf is None or kdf.empty or "open_time_utc_ms" not in kdf.columns:
        return False

    expected_bars, step_ms = settings[interval]
    start_ms = int(dt.datetime.fromisoformat(f"{date_str}T07:00:00+08:00").timestamp() * 1000)
    expected = [start_ms + i * step_ms for i in range(expected_bars)]
    ts = kdf["open_time_utc_ms"].astype("int64").tolist()
    return len(ts) == expected_bars and len(set(ts)) == expected_bars and sorted(ts) == expected


def evaluate_timestamp_freshness(
    ref_ts_ms: int | None,
    server_time_ms: int | None,
    max_age_ms: int,
) -> dict[str, Any]:
    """
    Strict freshness evaluator (v3.2.1):
      - Missing ref_ts_ms or server_time_ms -> UNVERIFIED_MISSING_TS, is_fresh=False
      - Future ref_ts_ms (raw_age_ms < 0)   -> CLOCK_SKEW_FUTURE_TS, signed age preserved, is_fresh=False
      - raw_age_ms > max_age_ms             -> STALE, is_fresh=False
      - 0 <= raw_age_ms <= max_age_ms       -> FRESH, is_fresh=True
    """
    if ref_ts_ms is None or server_time_ms is None:
        return {
            "age_ms": None,
            "clock_skew_ms": None,
            "freshness_status": "UNVERIFIED_MISSING_TS",
            "is_fresh": False,
        }
    raw_age = int(server_time_ms) - int(ref_ts_ms)
    if raw_age < 0:
        return {
            "age_ms": raw_age,
            "clock_skew_ms": raw_age,
            "freshness_status": "CLOCK_SKEW_FUTURE_TS",
            "is_fresh": False,
        }
    if raw_age > max_age_ms:
        return {
            "age_ms": raw_age,
            "clock_skew_ms": 0,
            "freshness_status": "STALE",
            "is_fresh": False,
        }
    return {
        "age_ms": raw_age,
        "clock_skew_ms": 0,
        "freshness_status": "FRESH",
        "is_fresh": True,
    }


def get_binance_proxies() -> dict[str, str] | None:
    """Optional proxy from BINANCE_PROXY_URL env var (e.g. for GitHub Actions US IP 451 bypass)."""
    proxy = (os.environ.get("BINANCE_PROXY_URL") or "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def get_json(
    path: str,
    params: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> Any:
    api_cfg = (cfg or load_config())["api"]
    base_url = (os.environ.get("BINANCE_BASE_URL") or api_cfg["base_url"]).strip().rstrip("/")
    url = base_url + path
    timeout = api_cfg.get("timeout_sec", 15)
    retries = int(api_cfg.get("retries", 3))
    proxies = get_binance_proxies()

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req_kwargs: dict[str, Any] = {"params": params, "timeout": timeout}
            if proxies:
                req_kwargs["proxies"] = proxies
            r = requests.get(url, **req_kwargs)
            if r.status_code == 451:
                body_preview = (r.text or "")[:200]
                raise RuntimeError(
                    f"HTTP 451 GEO_BLOCKED on {path}: Binance blocked this runner IP (typically US GitHub runner). "
                    f"Set BINANCE_PROXY_URL / BINANCE_BASE_URL secret or use a non-US runner. body={body_preview}"
                )
            if r.status_code == 418:
                ra = r.headers.get("Retry-After")
                wait = int(ra) if ra and ra.isdigit() else 60 * attempt
                body_preview = (r.text or "")[:200]
                last_err = RuntimeError(f"HTTP 418 IP_BAN | Retry-After={ra} | body={body_preview}")
                logger.error("HTTP 418 IP BAN on %s (Retry-After=%s, attempt %d/%d).", path, ra, attempt, retries)
                if wait > 120 or attempt == retries:
                    break
                time.sleep(wait)
                continue
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                wait = int(ra) if ra and ra.isdigit() else 2 * attempt
                body_preview = (r.text or "")[:200]
                last_err = RuntimeError(f"HTTP 429 RATE_LIMIT | Retry-After={ra} | body={body_preview}")
                logger.warning("HTTP 429 Rate Limit on %s (Retry-After=%s, attempt %d/%d).", path, ra, attempt, retries)
                if attempt == retries:
                    break
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
            if "HTTP 451 GEO_BLOCKED" in str(exc):
                break
            if attempt < retries:
                time.sleep(attempt)
            else:
                break
    raise RuntimeError(f"Binance API failed after {retries} attempts ({path}): {last_err}")


def measure_standard_depth(
    symbol: str,
    mid_price: float,
    band_pct: float = 0.10,
    server_time_ms: int | None = None,
    max_book_age_ms: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Measure standard REST order-book depth (/fapi/v1/depth, excludes RPI orders)
    within ±band_pct around mid_price. Starts at limit=50 (weight=2) and escalates
    to limit=500 (weight=10) only if ±band_pct is not fully covered.
    Records E, T, lastUpdateId, response_received_local_ms, and strict freshness.
    """
    cfg = cfg or load_config()
    max_age = max_book_age_ms if max_book_age_ms is not None else int(cfg["api"].get("max_book_age_ms", 2000))
    low_bound = mid_price * (1.0 - band_pct / 100.0)
    high_bound = mid_price * (1.0 + band_pct / 100.0)

    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    bid_covered = False
    ask_covered = False
    used_limit = 50
    last_payload: dict[str, Any] = {}
    resp_local_ms = int(time.time() * 1000)

    for lim in (50, 500, 1000):
        used_limit = lim
        d = get_json("/fapi/v1/depth", {"symbol": symbol, "limit": lim}, cfg=cfg)
        resp_local_ms = int(time.time() * 1000)
        last_payload = d
        bids = [(float(p), float(q)) for p, q in d.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in d.get("asks", [])]
        bid_covered = bool(bids) and bids[-1][0] <= low_bound
        ask_covered = bool(asks) and asks[-1][0] >= high_bound
        if bid_covered and ask_covered:
            break

    bid_depth = sum(p * q for p, q in bids if p >= low_bound)
    ask_depth = sum(p * q for p, q in asks if p <= high_bound)

    ev_t = last_payload.get("E")
    tx_t = last_payload.get("T")
    upd_id = last_payload.get("lastUpdateId")
    ref_ts = tx_t if tx_t is not None else ev_t
    fresh = evaluate_timestamp_freshness(
        int(ref_ts) if ref_ts is not None else None,
        server_time_ms,
        max_age,
    )

    return {
        "std_bid_depth_10bps_usdt": round(bid_depth, 2),
        "std_ask_depth_10bps_usdt": round(ask_depth, 2),
        "std_min_side_depth_usdt": round(min(bid_depth, ask_depth), 2),
        "std_depth_band_fully_covered": bool(bid_covered and ask_covered),
        "std_depth_limit_used": used_limit,
        "depth_event_time": ev_t,
        "depth_transaction_time": tx_t,
        "depth_last_update_id": upd_id,
        "depth_response_local_ms": resp_local_ms,
        "depth_age_ms": fresh["age_ms"],
        "depth_clock_skew_ms": fresh["clock_skew_ms"],
        "depth_freshness_status": fresh["freshness_status"],
        "depth_is_fresh": fresh["is_fresh"],
    }


def measure_rpi_depth(
    symbol: str,
    mid_price: float,
    band_pct: float = 0.10,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Query Binance /fapi/v1/rpiDepth (limit=1000 only, IP weight=20). Never summed with /depth."""
    cfg = cfg or load_config()
    if not require_bool("api.enable_rpi_depth", cfg["api"].get("enable_rpi_depth", True)):
        return {
            "rpi_available": False, "rpi_limit_used": None,
            "rpi_bid_depth_10bps_usdt": None, "rpi_ask_depth_10bps_usdt": None,
            "rpi_min_side_depth_usdt": None, "rpi_error": "disabled_in_config",
        }

    low_bound = mid_price * (1.0 - band_pct / 100.0)
    high_bound = mid_price * (1.0 + band_pct / 100.0)
    try:
        d = get_json("/fapi/v1/rpiDepth", {"symbol": symbol, "limit": 1000}, cfg=cfg)
        bids = [(float(p), float(q)) for p, q in d.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in d.get("asks", [])]
        b_dep = sum(p * q for p, q in bids if p >= low_bound)
        a_dep = sum(p * q for p, q in asks if p <= high_bound)
        return {
            "rpi_available": True, "rpi_limit_used": 1000,
            "rpi_bid_depth_10bps_usdt": round(b_dep, 2),
            "rpi_ask_depth_10bps_usdt": round(a_dep, 2),
            "rpi_min_side_depth_usdt": round(min(b_dep, a_dep), 2),
            "rpi_error": "",
        }
    except Exception as exc:
        logger.warning("RPI depth fetch failed for %s: %s", symbol, exc)
        return {
            "rpi_available": False, "rpi_limit_used": 1000,
            "rpi_bid_depth_10bps_usdt": None, "rpi_ask_depth_10bps_usdt": None,
            "rpi_min_side_depth_usdt": None, "rpi_error": str(exc),
        }


def get_klines_ip_weight(limit: int) -> int:
    """Official Binance USD-M Futures /fapi/v1/klines IP weight schedule."""
    if limit < 1 or limit > 1500:
        raise ValueError(f"Invalid Binance klines limit: {limit} (allowed: 1..1500)")
    if limit < 100:
        return 1
    if limit < 500:
        return 2
    if limit <= 1000:
        return 5
    return 10


def get_depth_ip_weight(limit: int) -> int:
    mapping = {5: 2, 10: 2, 20: 2, 50: 2, 100: 5, 500: 10, 1000: 20}
    if limit not in mapping:
        raise ValueError(f"Unsupported /fapi/v1/depth limit: {limit}")
    return mapping[limit]


def get_rpi_depth_ip_weight(limit: int) -> int:
    if limit != 1000:
        raise ValueError(f"Unsupported /fapi/v1/rpiDepth limit: {limit} (only 1000 is supported)")
    return 20


class CrossPlatformFileLock:
    """
    Cross-platform advisory file lock supporting:
      1) POSIX (Linux / WSL / macOS): fcntl.flock(fd, LOCK_EX)
      2) Windows native Python: msvcrt.locking(fd, LK_NBLCK, 1) with 1-byte lockfile & retry
      3) Fallback (any OS without fcntl/msvcrt): atomic O_CREAT | O_EXCL lockfile
    Combines with an optional in-process threading.RLock so both threads and OS
    processes serialize cleanly on Windows AND Linux/WSL.
    """

    def __init__(
        self,
        lock_path: str | Path,
        thread_lock: Any = None,
        timeout_sec: float = 30.0,
        poll_interval_sec: float = 0.02,
        backend_override: str | None = None,
    ):
        self.lock_path = Path(lock_path)
        self.thread_lock = thread_lock
        self.timeout_sec = float(timeout_sec)
        self.poll_interval_sec = float(poll_interval_sec)
        self.backend_override = backend_override
        self._fp: Any = None
        self._excl_fd: int | None = None
        self.active_backend: str = ""

    def _select_backend(self) -> str:
        if self.backend_override:
            return self.backend_override
        if fcntl is not None:
            return "fcntl"
        if msvcrt is not None:
            return "msvcrt"
        return "atomic_file"

    def __enter__(self) -> "CrossPlatformFileLock":
        if self.thread_lock is not None:
            self.thread_lock.acquire()
        ensure_dir(self.lock_path.parent)
        backend = self._select_backend()
        self.active_backend = backend
        deadline = time.monotonic() + self.timeout_sec

        try:
            if backend == "fcntl":
                if fcntl is None:
                    raise RuntimeError("fcntl backend requested on non-POSIX platform")
                self._fp = open(self.lock_path, "a+b")
                while True:
                    try:
                        fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for fcntl lock: {self.lock_path}")
                        time.sleep(self.poll_interval_sec)

            elif backend == "msvcrt":
                if msvcrt is None:
                    raise RuntimeError("msvcrt backend requested on non-Windows platform")
                # Ensure lock file exists and has at least 1 byte (required by msvcrt.locking)
                if not self.lock_path.exists() or self.lock_path.stat().st_size == 0:
                    with open(self.lock_path, "a+b") as init_f:
                        if init_f.tell() == 0:
                            init_f.write(b"\x00")
                            init_f.flush()
                self._fp = open(self.lock_path, "r+b")
                while True:
                    try:
                        self._fp.seek(0)
                        msvcrt.locking(self._fp.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for msvcrt lock: {self.lock_path}")
                        time.sleep(self.poll_interval_sec)

            else:
                # Portable atomic O_CREAT | O_EXCL fallback
                excl_path = self.lock_path.with_suffix(self.lock_path.suffix + ".excl")
                while True:
                    try:
                        self._excl_fd = os.open(str(excl_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                        os.write(self._excl_fd, f"{os.getpid()}\n".encode("ascii"))
                        break
                    except FileExistsError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for atomic lockfile: {excl_path}")
                        time.sleep(self.poll_interval_sec)
            return self
        except Exception:
            self._cleanup()
            if self.thread_lock is not None:
                self.thread_lock.release()
            raise

    def _cleanup(self) -> None:
        if self._fp is not None:
            try:
                if self.active_backend == "fcntl" and fcntl is not None:
                    fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
                elif self.active_backend == "msvcrt" and msvcrt is not None:
                    self._fp.seek(0)
                    msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
            except Exception:
                pass
            finally:
                try:
                    self._fp.close()
                except Exception:
                    pass
                self._fp = None

        if self._excl_fd is not None:
            excl_path = self.lock_path.with_suffix(self.lock_path.suffix + ".excl")
            try:
                os.close(self._excl_fd)
            except Exception:
                pass
            self._excl_fd = None
            try:
                if excl_path.exists():
                    excl_path.unlink()
            except Exception:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            self._cleanup()
        finally:
            if self.thread_lock is not None:
                self.thread_lock.release()


def fetch_server_time_with_offset(
    cfg: dict[str, Any] | None = None,
    time_fetcher: Any = None,
) -> dict[str, Any]:
    """
    Query Binance /fapi/v1/time and compute NTP-style local-vs-exchange clock offset:
      local_mid_ms = (local_req_ms + local_resp_ms) / 2
      clock_offset_estimate_ms = local_mid_ms - server_time_ms
        (> 0 => local wall clock is ahead of exchange; < 0 => behind exchange)
    """
    fetcher = time_fetcher or get_json
    t_req_wall = time.time() * 1000.0
    t_perf_start = time.perf_counter()
    resp = fetcher("/fapi/v1/time", cfg=cfg)
    rtt_ms = (time.perf_counter() - t_perf_start) * 1000.0
    t_resp_wall = time.time() * 1000.0

    server_ms = int(resp["serverTime"])
    local_mid_ms = (t_req_wall + t_resp_wall) / 2.0
    clock_offset_ms = local_mid_ms - float(server_ms)

    return {
        "server_time_ms": server_ms,
        "server_time_rtt_ms": round(rtt_ms, 2),
        "clock_offset_estimate_ms": round(clock_offset_ms, 2),
    }
