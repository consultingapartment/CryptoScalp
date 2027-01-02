import argparse
import datetime as dt
import html
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import PROJECT_ROOT, UTC8, ensure_dir, load_config, read_csv_safe
from ma_context import require_bool, require_strict_int
from telegram_notifier import _parse_csv_bool, notify_error, send_telegram_message

# ======================================================================
# MODULE 7: MULTI-HORIZON PERIODIC QUANT REVIEW & MISTAKE-PREVENTION ENGINE
# Strictly READ-ONLY on strategy/config/signals data (v3.2.6 Stable):
#  - Tracks independent rolling horizons: 14d, 30d, 45d, 60d
#  - Runs daily at 10:30 UTC+8 (after 10:05 collector) and fires automatically
#    only on the exact day each horizon reaches its cadence (>= H days)
#  - Scales min_sample_n by horizon (14d:15, 30d:25, 45d:35, 60d:45)
#  - Type I (Loss Prevention): A/B filter slices (MA, Direction, Stretch, SL, BTC, Time)
#  - Type II (Missed Profit Root-Cause):
#      1) Unfilled Maker vs Filled Taker counterfactual
#      2) Entry Gate NO_TRADE counterfactual on 1m/5m klines
#      3) Stop-Hunt / Too-Tight SL recovery check (+30m post-SL klines)
#      4) Early TIMEOUT check (+15m post-timeout klines before SL)
#      5) 06:00 Scanner missed big movers (non-primary vs primary + gate cause)
#  - Repeat-Mistake Prevention:
#      * Ranked Top Loss & Missed-Profit Dollar Ledger
#      * Cross-horizon & historical report RECURRING_MISTAKE detection
#  - Writes Markdown reports to data/reports/periodic_review_{H}d_YYYY-MM-DD.md
#    and sends concise HTML-escaped summary cards to Telegram
# ======================================================================

_DATE_FILE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_ISSUE_COMMENT_RE = re.compile(r"<!--\s*ISSUE_CODES:\s*([A-Z0-9_,]*)\s*-->")

DEFAULT_HORIZONS: tuple[int, ...] = (14, 30, 45, 60)
HORIZON_MIN_SAMPLE_N: dict[int, int] = {
    14: 15,
    30: 25,
    45: 35,
    60: 45,
}
HORIZON_STAGE_LABELS: dict[int, str] = {
    14: "Урьдчилсан оношлогоо (Early Diagnostics)",
    30: "Сарын шүүлтүүр ба алдагдсан боломжийн үнэлгээ (30d Review)",
    45: "Дунд хугацааны тогтвортой байдал (45d Regime Stability)",
    60: "Бүрэн мөчлөгийн шийдвэр (60d Live Scaling Readiness)",
}
_DEFAULT_WINDOW_DAYS = 14
_DEFAULT_MIN_GAP_DAYS = 14
_DEFAULT_MIN_SAMPLE_N = 15
_FN_NOTIONAL_5X_DEFAULT = 10_000.0
_COUNTERFACTUAL_ROUNDTRIP_COST_PCT = 0.20  # 0.05%x2 taker fee + 0.05%x2 slippage


def _parse_iso_date(value: str, name: str = "date") -> dt.date:
    try:
        return dt.date.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def _extract_date_from_filename(path: Path) -> dt.date | None:
    m = _DATE_FILE_RE.search(path.name)
    if not m:
        return None
    try:
        return dt.date.fromisoformat(m.group(1))
    except ValueError:
        return None


def parse_horizons(raw_horizons: str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Parse and strictly validate horizon days (e.g. '14,30,45,60' -> [14, 30, 45, 60])."""
    if raw_horizons is None:
        return list(DEFAULT_HORIZONS)
    if isinstance(raw_horizons, str):
        parts = [p.strip() for p in raw_horizons.split(",") if p.strip()]
    elif isinstance(raw_horizons, (list, tuple)):
        parts = list(raw_horizons)
    else:
        raise ValueError(f"horizons must be a comma-separated string or list of positive ints, got {raw_horizons!r}")

    if not parts:
        raise ValueError("horizons cannot be empty")

    out: list[int] = []
    for idx, item in enumerate(parts):
        h = require_strict_int(f"horizons[{idx}]", item, min_val=1, max_val=365)
        if h not in out:
            out.append(h)
    return sorted(out)


def default_min_sample_for_horizon(horizon_days: int) -> int:
    h = require_strict_int("horizon_days", horizon_days, min_val=1)
    if h in HORIZON_MIN_SAMPLE_N:
        return HORIZON_MIN_SAMPLE_N[h]
    return max(15, int(round(h * 0.75)))


def parse_signal_meta(meta: Any) -> dict[str, str]:
    """Parse semicolon-separated key=value pairs from paper_signals.signal_meta."""
    kv: dict[str, str] = {}
    if meta is None:
        return kv
    try:
        res = pd.isna(meta)
        if isinstance(res, (bool, np.bool_)) and bool(res):
            return kv
    except (TypeError, ValueError):
        pass
    for part in str(meta).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def classify_sl_group(sl_src: str) -> str:
    s = str(sl_src or "").strip()
    if s == "RISK_CAPPED_NOT_STRUCTURAL":
        return "RISK_CAPPED"
    if s.startswith("struct_"):
        return "STRUCTURAL"
    if s == "fixed":
        return "FIXED"
    return "UNKNOWN"


def classify_time_bucket(check_time_ub: Any) -> str:
    if check_time_ub is None:
        return "UNKNOWN"
    try:
        res = pd.isna(check_time_ub)
        if isinstance(res, (bool, np.bool_)) and bool(res):
            return "UNKNOWN"
    except (TypeError, ValueError):
        pass
    s = str(check_time_ub).strip()
    m = re.search(r"(\d{2}:\d{2})", s)
    if not m:
        return "UNKNOWN"
    hhmm = m.group(1)
    if hhmm < "08:00":
        return "07:00-07:55"
    if hhmm < "08:30":
        return "08:00-08:29"
    return "08:30-09:45"


def _normalize_gate_reason_bucket(reason: Any) -> str:
    """Group parameterized no_trade_reason strings like 'spread_high(0.08%)' into stable buckets."""
    if reason is None:
        return "unknown"
    try:
        res = pd.isna(reason)
        if isinstance(res, (bool, np.bool_)) and bool(res):
            return "unknown"
    except (TypeError, ValueError):
        pass
    first = str(reason).split(";")[0].strip()
    if not first:
        return "unknown"
    return first.split("(")[0].strip() or "unknown"


def _base_event_key(signal_key: str) -> str:
    """Strip trailing |MAKER or |TAKER so paired execution rows share one event key."""
    s = str(signal_key or "").strip()
    if "|" in s:
        head, tail = s.rsplit("|", 1)
        if tail.upper() in {"MAKER", "TAKER"}:
            return head
    return s


def check_horizon_cadence(
    reports_dir: Path,
    as_of_date: dt.date,
    horizon_days: int,
    force: bool = False,
) -> tuple[bool, str]:
    """
    Determine whether the specific horizon review (14d / 30d / 45d / 60d) should run on as_of_date.
    """
    h = require_strict_int("horizon_days", horizon_days, min_val=1)
    force_b = require_bool("force", force)
    if force_b:
        return True, f"FORCED({h}d)"

    if not reports_dir.exists():
        return False, f"NO_REPORTS_DIR({h}d)"

    patterns = [f"periodic_review_{h}d_*.md"]
    if h == 14:
        patterns.append("biweekly_review_*.md")

    prev_dates: list[dt.date] = []
    for pat in patterns:
        for fp in reports_dir.glob(pat):
            d = _extract_date_from_filename(fp)
            if d is not None and d <= as_of_date:
                prev_dates.append(d)

    if prev_dates:
        last_rev = max(prev_dates)
        elapsed = (as_of_date - last_rev).days
        if elapsed < h:
            return False, f"SKIPPED_CADENCE({h}d:last={last_rev.isoformat()},elapsed={elapsed}d<{h}d)"
        return True, f"DUE({h}d:last={last_rev.isoformat()},elapsed={elapsed}d)"

    eval_dates: list[dt.date] = []
    for fp in reports_dir.glob("eval_trades_*.csv"):
        d = _extract_date_from_filename(fp)
        if d is not None and d <= as_of_date:
            eval_dates.append(d)

    if not eval_dates:
        return False, f"NO_EVAL_DATA({h}d)"

    earliest = min(eval_dates)
    span_days = (as_of_date - earliest).days + 1
    if span_days < h:
        return False, f"WAITING_INITIAL_WINDOW({h}d:earliest={earliest.isoformat()},span={span_days}d<{h}d)"
    return True, f"INITIAL_DUE({h}d:earliest={earliest.isoformat()},span={span_days}d)"


def check_biweekly_cadence(
    reports_dir: Path,
    as_of_date: dt.date,
    min_gap_days: int = _DEFAULT_MIN_GAP_DAYS,
    force: bool = False,
) -> tuple[bool, str]:
    """Backward-compatible wrapper around check_horizon_cadence()."""
    return check_horizon_cadence(reports_dir, as_of_date, horizon_days=min_gap_days, force=force)


def load_prior_issue_codes(reports_dir: Path, as_of_date: dt.date) -> dict[str, int]:
    """
    Scan previously saved periodic_review_*.md / biweekly_review_*.md files (strictly before as_of_date)
    for embedded <!-- ISSUE_CODES: ... --> tags to detect recurring mistakes across cycles.
    """
    counts: dict[str, int] = {}
    if not reports_dir.exists():
        return counts
    seen_files: set[Path] = set()
    for pat in ("periodic_review_*.md", "biweekly_review_*.md"):
        for fp in sorted(reports_dir.glob(pat)):
            if fp in seen_files:
                continue
            seen_files.add(fp)
            d = _extract_date_from_filename(fp)
            if d is None or d >= as_of_date:
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for m in _ISSUE_COMMENT_RE.finditer(txt):
                for code in m.group(1).split(","):
                    c = code.strip()
                    if c:
                        counts[c] = counts.get(c, 0) + 1
    return counts


def _load_daily_kline_lookup(
    base_dir: Path,
    dates: list[str],
) -> dict[tuple[str, str], pd.DataFrame]:
    """
    Load 1m klines (falling back to 5m klines per date/symbol) for counterfactual
    post-SL, post-timeout, and NO_TRADE simulations. Strictly READ-ONLY.
    """
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    k1_dir = base_dir / "data" / "klines_1m"
    k5_dir = base_dir / "data" / "klines"

    for d in sorted(set(dates)):
        for kdir in (k1_dir, k5_dir):
            prefix = "klines_1m_" if kdir == k1_dir else "klines_"
            fp = kdir / f"{prefix}{d}.csv"
            if not fp.exists() or fp.stat().st_size == 0:
                continue
            df = read_csv_safe(fp)
            if df.empty or "symbol" not in df.columns or "open_time_utc_ms" not in df.columns:
                continue
            df = df.copy()
            for col in ("open_time_utc_ms", "close_time_utc_ms", "open", "high", "low", "close"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["open_time_utc_ms", "high", "low", "close"])
            for sym, grp in df.groupby("symbol"):
                key = (d, str(sym))
                if key not in lookup:
                    lookup[key] = grp.sort_values("open_time_utc_ms").reset_index(drop=True)
    return lookup


def load_window_dataset(
    base_dir: Path,
    as_of_date: dt.date,
    window_days: int = _DEFAULT_WINDOW_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load and left-join eval_trades_YYYY-MM-DD.csv with paper_signals_YYYY-MM-DD.csv
    across the inclusive calendar window [as_of_date - window_days + 1, as_of_date].
    Strictly READ-ONLY.
    """
    win_days = require_strict_int("window_days", window_days, min_val=1)
    start_date = as_of_date - dt.timedelta(days=win_days - 1)

    rep_dir = base_dir / "data" / "reports"
    sig_dir = base_dir / "data" / "signals"

    eval_frames: list[pd.DataFrame] = []
    eval_dates_loaded: list[str] = []
    if rep_dir.exists():
        for fp in sorted(rep_dir.glob("eval_trades_*.csv")):
            d = _extract_date_from_filename(fp)
            if d is None or not (start_date <= d <= as_of_date):
                continue
            df = read_csv_safe(fp)
            if df.empty:
                continue
            df = df.copy()
            if "date" not in df.columns:
                df["date"] = d.isoformat()
            else:
                df["date"] = df["date"].fillna(d.isoformat()).astype(str)
            eval_frames.append(df)
            eval_dates_loaded.append(d.isoformat())

    sig_frames: list[pd.DataFrame] = []
    if sig_dir.exists():
        for fp in sorted(sig_dir.glob("paper_signals_*.csv")):
            d = _extract_date_from_filename(fp)
            if d is None or not (start_date <= d <= as_of_date):
                continue
            df = read_csv_safe(fp)
            if df.empty:
                continue
            df = df.copy()
            date_col = "signal_date" if "signal_date" in df.columns else "date"
            if date_col in df.columns:
                df["date"] = df[date_col].fillna(d.isoformat()).astype(str)
            else:
                df["date"] = d.isoformat()
            sig_frames.append(df)

    meta_info = {
        "start_date": start_date.isoformat(),
        "end_date": as_of_date.isoformat(),
        "window_days": win_days,
        "stage_label": HORIZON_STAGE_LABELS.get(win_days, f"{win_days}-Day Review"),
        "eval_files_count": len(eval_frames),
        "eval_dates": sorted(set(eval_dates_loaded)),
    }

    if not eval_frames:
        return pd.DataFrame(), meta_info

    ev_all = pd.concat(eval_frames, ignore_index=True)
    if "signal_key" in ev_all.columns:
        ev_all["signal_key"] = ev_all["signal_key"].fillna("").astype(str)
        ev_all = ev_all.drop_duplicates(subset=["date", "signal_key"], keep="last").reset_index(drop=True)

    if sig_frames:
        sig_all = pd.concat(sig_frames, ignore_index=True)
        if "signal_key" in sig_all.columns:
            sig_all["signal_key"] = sig_all["signal_key"].fillna("").astype(str)
            sig_all = sig_all.drop_duplicates(subset=["date", "signal_key"], keep="last")
            sig_keep = [
                c
                for c in (
                    "date",
                    "signal_key",
                    "check_time_ub",
                    "requested_side",
                    "live_bid",
                    "live_ask",
                    "live_mid",
                    "tp_pct",
                    "sl_pct",
                    "signal_meta",
                    "live_spread_pct",
                    "no_trade_reason",
                )
                if c in sig_all.columns
            ]
            merge_cols = ["date", "signal_key"] + [
                c for c in sig_keep if c not in ("date", "signal_key") and c not in ev_all.columns
            ]
            merged = ev_all.merge(sig_all[merge_cols], on=["date", "signal_key"], how="left")
        else:
            merged = ev_all
    else:
        merged = ev_all

    merged["decision"] = merged.get("decision", pd.Series(dtype=str)).fillna("NO_TRADE").astype(str).str.upper()
    merged["execution_mode"] = merged.get("execution_mode", pd.Series(dtype=str)).fillna("MAKER").astype(str).str.upper()
    merged["setup_name"] = merged.get("setup_name", pd.Series(dtype=str)).fillna("UNKNOWN").astype(str)
    merged["fill_status"] = merged.get("fill_status", pd.Series(dtype=str)).fillna("").astype(str).str.upper()
    merged["exit_status"] = merged.get("exit_status", pd.Series(dtype=str)).fillna("").astype(str).str.upper()
    if "signal_key" in merged.columns:
        merged["base_event_key"] = merged["signal_key"].map(_base_event_key)
    else:
        merged["base_event_key"] = ""

    for bcol in ("fn_filled", "ambiguous_fill_bar", "fill_timeout_boundary_ambiguous"):
        if bcol in merged.columns:
            merged[bcol] = merged[bcol].map(lambda v: _parse_csv_bool(v, default=False))
        else:
            merged[bcol] = False

    for ncol in (
        "net_unlevered_pct",
        "fn_net_pnl_5x_usdt",
        "mae_confirmed_pct",
        "mae_pct",
        "sl_pct",
        "tp_pct",
        "entry_price",
        "tp_price",
        "sl_price",
        "live_bid",
        "live_ask",
        "live_mid",
        "signal_time_ms",
        "execution_proxy_time_ms",
        "exit_time_utc_ms",
        "planned_hold_min",
    ):
        if ncol in merged.columns:
            merged[ncol] = pd.to_numeric(merged[ncol], errors="coerce")
        else:
            merged[ncol] = np.nan

    parsed_meta = [parse_signal_meta(m) for m in merged.get("signal_meta", [None] * len(merged))]
    merged["ma_tag"] = [kv.get("ma_tag", "NA") for kv in parsed_meta]
    merged["mtf_score"] = [kv.get("mtf_score", "NA") for kv in parsed_meta]
    merged["stretched_flag"] = [
        "STRETCHED" if kv.get("stretched") == "1" else ("NORMAL" if kv.get("stretched") == "0" else "NA")
        for kv in parsed_meta
    ]
    merged["sl_group"] = [classify_sl_group(kv.get("sl_src", "")) for kv in parsed_meta]
    merged["btc1h"] = [kv.get("btc1h", "NA") for kv in parsed_meta]
    merged["time_bucket"] = [classify_time_bucket(t) for t in merged.get("check_time_ub", [None] * len(merged))]

    return merged, meta_info


def _compute_max_drawdown_usdt(pnl_series: np.ndarray) -> float:
    valid = pnl_series[np.isfinite(pnl_series)]
    if len(valid) == 0:
        return 0.0
    equity = np.concatenate(([0.0], np.cumsum(valid)))
    peaks = np.maximum.accumulate(equity)
    drawdowns = peaks - equity
    return round(float(np.max(drawdowns)), 2)


def summarize_trade_group(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core quantitative metrics for a trade slice without double-counting."""
    total_rows = int(len(df))
    attempted = df[df["decision"].isin(["LONG", "SHORT"])]
    n_att = int(len(attempted))
    incomplete = attempted[attempted["fill_status"].isin(["INCOMPLETE_KLINE_DATA", "NO_KLINE_DATA"])]
    n_incomp = int(len(incomplete))
    evaluable = attempted[~attempted["fill_status"].isin(["INCOMPLETE_KLINE_DATA", "NO_KLINE_DATA"])]
    n_eval = int(len(evaluable))

    filled = evaluable[evaluable["fn_filled"] == True]
    if not filled.empty:
        sort_cols = [c for c in ("date", "signal_time_ms", "signal_key") if c in filled.columns]
        if sort_cols:
            filled = filled.sort_values(sort_cols, kind="mergesort")
    n_fill = int(len(filled))

    valid_ret = filled["net_unlevered_pct"].to_numpy(dtype=float)
    valid_ret = valid_ret[np.isfinite(valid_ret)]
    n_valid = int(len(valid_ret))

    pnl_5x_arr = filled["fn_net_pnl_5x_usdt"].to_numpy(dtype=float)
    pnl_5x_valid = pnl_5x_arr[np.isfinite(pnl_5x_arr)]
    net_pnl_5x = float(np.sum(pnl_5x_valid)) if len(pnl_5x_valid) > 0 else 0.0
    max_dd_5x = _compute_max_drawdown_usdt(pnl_5x_valid)
    gross_wins = float(np.sum(pnl_5x_valid[pnl_5x_valid > 0])) if len(pnl_5x_valid) > 0 else 0.0
    gross_losses = float(np.sum(pnl_5x_valid[pnl_5x_valid < 0])) if len(pnl_5x_valid) > 0 else 0.0
    if gross_losses < 0.0:
        profit_factor = round(gross_wins / abs(gross_losses), 2)
    elif gross_wins > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    fill_rate = round((n_fill / n_eval) * 100.0, 1) if n_eval > 0 else 0.0
    win_rate = round(float(np.mean(valid_ret > 0.0) * 100.0), 1) if n_valid > 0 else 0.0
    expectancy = round(float(np.mean(valid_ret)), 3) if n_valid > 0 else 0.0

    n_ambig = int(filled["ambiguous_fill_bar"].sum()) if n_fill > 0 else 0
    ambig_rate = round((n_ambig / n_fill) * 100.0, 1) if n_fill > 0 else 0.0

    exit_s = filled["exit_status"] if n_fill > 0 else pd.Series(dtype=str)
    sl_hits = int(exit_s.str.contains("SL", na=False).sum()) if n_fill > 0 else 0
    tp_hits = int(exit_s.str.startswith("TP", na=False).sum()) if n_fill > 0 else 0
    to_hits = int(exit_s.str.endswith("TIMEOUT", na=False).sum()) if n_fill > 0 else 0

    mae_vals = filled["mae_confirmed_pct"].to_numpy(dtype=float)
    mae_vals = mae_vals[np.isfinite(mae_vals)]
    avg_mae = round(float(np.mean(mae_vals)), 3) if len(mae_vals) > 0 else 0.0

    return {
        "total_rows": total_rows,
        "attempted": n_att,
        "incomplete": n_incomp,
        "evaluable": n_eval,
        "filled": n_fill,
        "fill_rate_pct": fill_rate,
        "win_rate_pct": win_rate,
        "expectancy_pct": expectancy,
        "profit_factor": profit_factor,
        "net_pnl_5x_usdt": round(net_pnl_5x, 2),
        "max_drawdown_5x_usdt": max_dd_5x,
        "ambig_count": n_ambig,
        "ambig_rate_pct": ambig_rate,
        "sl_rate_pct": round((sl_hits / n_fill) * 100.0, 1) if n_fill > 0 else 0.0,
        "tp_rate_pct": round((tp_hits / n_fill) * 100.0, 1) if n_fill > 0 else 0.0,
        "timeout_rate_pct": round((to_hits / n_fill) * 100.0, 1) if n_fill > 0 else 0.0,
        "avg_mae_confirmed_pct": avg_mae,
    }


def _breakdown_by_column(df_mode: pd.DataFrame, col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if df_mode.empty or col not in df_mode.columns:
        return out
    for val, grp in df_mode.groupby(col, dropna=False):
        key = str(val) if pd.notna(val) else "NA"
        stats = summarize_trade_group(grp)
        if stats["attempted"] > 0:
            out[key] = stats
    return out


# ======================================================================
# TYPE II: MISSED-PROFIT & COUNTERFACTUAL ROOT-CAUSE ANALYZERS (5 MODULES)
# ======================================================================

def analyze_missed_unfilled_maker(df: pd.DataFrame) -> dict[str, Any]:
    """
    Missed Opportunity #1:
    Pair MAKER and TAKER rows of the exact same signal event (date, base_event_key).
    Measure how many UNFILLED_MAKER events were profitable when executed as TAKER.
    """
    empty = {
        "paired_unfilled_count": 0,
        "taker_win_count": 0,
        "taker_win_rate_pct": 0.0,
        "missed_net_pnl_5x_usdt": 0.0,
        "missed_winners_pnl_5x_usdt": 0.0,
        "by_setup": {},
    }
    if df.empty or "base_event_key" not in df.columns:
        return empty

    mk = df[(df["execution_mode"] == "MAKER") & (df["fill_status"] == "UNFILLED_MAKER") & (df["fn_filled"] == False)]
    tk = df[(df["execution_mode"] == "TAKER") & (df["fn_filled"] == True)]
    if mk.empty or tk.empty:
        return empty

    paired = mk[["date", "base_event_key", "setup_name", "symbol"]].merge(
        tk[["date", "base_event_key", "net_unlevered_pct", "fn_net_pnl_5x_usdt", "exit_status"]],
        on=["date", "base_event_key"],
        how="inner",
    )
    if paired.empty:
        return empty

    rets = paired["net_unlevered_pct"].to_numpy(dtype=float)
    pnls = paired["fn_net_pnl_5x_usdt"].to_numpy(dtype=float)
    valid_mask = np.isfinite(rets) & np.isfinite(pnls)
    paired = paired.loc[valid_mask].copy()
    if paired.empty:
        return empty

    n_total = int(len(paired))
    wins = paired[paired["net_unlevered_pct"] > 0.0]
    n_wins = int(len(wins))
    net_missed = float(paired["fn_net_pnl_5x_usdt"].sum())
    win_missed = float(wins["fn_net_pnl_5x_usdt"].sum()) if n_wins > 0 else 0.0

    by_setup: dict[str, dict[str, Any]] = {}
    for setup, grp in paired.groupby("setup_name"):
        g_wins = grp[grp["net_unlevered_pct"] > 0.0]
        by_setup[str(setup)] = {
            "unfilled_count": int(len(grp)),
            "taker_wins": int(len(g_wins)),
            "taker_win_rate_pct": round((len(g_wins) / len(grp)) * 100.0, 1),
            "missed_net_pnl_5x_usdt": round(float(grp["fn_net_pnl_5x_usdt"].sum()), 2),
        }

    return {
        "paired_unfilled_count": n_total,
        "taker_win_count": n_wins,
        "taker_win_rate_pct": round((n_wins / n_total) * 100.0, 1),
        "missed_net_pnl_5x_usdt": round(net_missed, 2),
        "missed_winners_pnl_5x_usdt": round(win_missed, 2),
        "by_setup": by_setup,
    }


def _simulate_conservative_path(
    side: str,
    entry_px: float,
    tp_px: float,
    sl_px: float,
    bars_after: pd.DataFrame,
    roundtrip_cost_pct: float = _COUNTERFACTUAL_ROUNDTRIP_COST_PCT,
) -> tuple[str, float]:
    """Conservative TP/SL/Timeout counterfactual simulator (SL first on same-bar tie)."""
    if bars_after.empty or entry_px <= 0:
        return "NO_DATA", 0.0
    side_sign = 1.0 if side == "LONG" else -1.0
    for _, b in bars_after.iterrows():
        hi, lo = float(b["high"]), float(b["low"])
        if side == "LONG":
            sl_hit = lo <= sl_px
            tp_hit = hi >= tp_px
        else:
            sl_hit = hi >= sl_px
            tp_hit = lo <= tp_px
        if sl_hit:
            gross = side_sign * (sl_px / entry_px - 1.0) * 100.0
            return "SL", round(gross - roundtrip_cost_pct, 4)
        if tp_hit:
            gross = side_sign * (tp_px / entry_px - 1.0) * 100.0
            return "TP", round(gross - roundtrip_cost_pct, 4)
    last_close = float(bars_after.iloc[-1]["close"])
    gross = side_sign * (last_close / entry_px - 1.0) * 100.0
    return "TIMEOUT", round(gross - roundtrip_cost_pct, 4)


def analyze_no_trade_counterfactual(
    df_primary: pd.DataFrame,
    kline_lookup: dict[tuple[str, str], pd.DataFrame],
    notional_usdt: float = _FN_NOTIONAL_5X_DEFAULT,
) -> dict[str, Any]:
    """
    Missed Opportunity #2:
    Simulate Entry-Gate blocked (NO_TRADE) signals on actual 1m/5m post-signal klines
    to separate capital-saving gates from overly strict profit-blocking gates.
    """
    out: dict[str, Any] = {
        "total_no_trade": 0,
        "evaluated": 0,
        "missed_winners": 0,
        "saved_losers": 0,
        "net_counterfactual_5x_usdt": 0.0,
        "by_reason": {},
    }
    if df_primary.empty:
        return out

    nt = df_primary[df_primary["decision"] == "NO_TRADE"]
    out["total_no_trade"] = int(len(nt))
    if nt.empty or not kline_lookup:
        return out

    per_reason: dict[str, list[dict[str, Any]]] = {}
    for _, row in nt.iterrows():
        d = str(row["date"])
        sym = str(row["symbol"])
        kdf = kline_lookup.get((d, sym))
        if kdf is None or kdf.empty:
            continue
        side = str(row.get("requested_side", "")).strip().upper()
        if side not in {"LONG", "SHORT"}:
            continue
        entry_px = row.get("live_ask") if side == "LONG" else row.get("live_bid")
        if pd.isna(entry_px) or float(entry_px) <= 0:
            entry_px = row.get("live_mid")
        tp_pct = row.get("tp_pct")
        sl_pct = row.get("sl_pct")
        sig_ms = row.get("execution_proxy_time_ms")
        if pd.isna(sig_ms):
            sig_ms = row.get("signal_time_ms")
        hold_m = row.get("planned_hold_min")
        if any(pd.isna(x) for x in (entry_px, tp_pct, sl_pct, sig_ms)):
            continue
        entry_f, tp_f, sl_f = float(entry_px), float(tp_pct), float(sl_pct)
        if entry_f <= 0 or tp_f <= 0 or sl_f <= 0:
            continue
        hold_int = int(hold_m) if pd.notna(hold_m) and float(hold_m) >= 1 else 20
        start_ms = int(sig_ms)
        end_ms = start_ms + hold_int * 60_000

        bars_win = kdf[(kdf["open_time_utc_ms"] >= start_ms) & (kdf["open_time_utc_ms"] < end_ms)]
        if bars_win.empty:
            continue

        tp_px = entry_f * (1.0 + tp_f / 100.0) if side == "LONG" else entry_f * (1.0 - tp_f / 100.0)
        sl_px = entry_f * (1.0 - sl_f / 100.0) if side == "LONG" else entry_f * (1.0 + sl_f / 100.0)
        outcome, net_pct = _simulate_conservative_path(side, entry_f, tp_px, sl_px, bars_win)
        pnl_usd = notional_usdt * (net_pct / 100.0)
        reason_bucket = _normalize_gate_reason_bucket(row.get("no_trade_reason"))
        per_reason.setdefault(reason_bucket, []).append({"outcome": outcome, "net_pct": net_pct, "pnl_usd": pnl_usd})

    all_items = [it for lst in per_reason.values() for it in lst]
    if not all_items:
        return out

    out["evaluated"] = len(all_items)
    out["missed_winners"] = sum(1 for x in all_items if x["net_pct"] > 0.0)
    out["saved_losers"] = sum(1 for x in all_items if x["net_pct"] <= 0.0)
    out["net_counterfactual_5x_usdt"] = round(sum(x["pnl_usd"] for x in all_items), 2)

    for r_key, items in per_reason.items():
        n = len(items)
        wins = sum(1 for x in items if x["net_pct"] > 0.0)
        net_u = sum(x["pnl_usd"] for x in items)
        win_r = round((wins / n) * 100.0, 1)
        verdict = "TOO_STRICT_MISSED_PROFIT" if (win_r >= 55.0 and net_u > 0.0) else "PROTECTIVE_SAVED_LOSS"
        out["by_reason"][r_key] = {
            "count": n,
            "cf_wins": wins,
            "cf_win_rate_pct": win_r,
            "cf_net_pnl_5x_usdt": round(net_u, 2),
            "verdict": verdict,
        }
    return out


def analyze_stop_hunt_sl(
    df_primary: pd.DataFrame,
    kline_lookup: dict[tuple[str, str], pd.DataFrame],
    post_sl_window_min: int = 30,
    notional_usdt: float = _FN_NOTIONAL_5X_DEFAULT,
) -> dict[str, Any]:
    """
    Missed Opportunity #3:
    For filled trades that exited on SL, inspect the next `post_sl_window_min` minutes
    of klines to count how often price reversed and hit the original tp_price (stop-hunt / tight SL),
    plus the median extra SL overshoot (%) required to survive those wicks.
    """
    out: dict[str, Any] = {
        "sl_evaluated": 0,
        "stop_hunt_count": 0,
        "stop_hunt_rate_pct": 0.0,
        "median_overshoot_beyond_sl_pct": 0.0,
        "estimated_swing_cost_5x_usdt": 0.0,
    }
    if df_primary.empty or not kline_lookup:
        return out

    filled_sl = df_primary[
        (df_primary["fn_filled"] == True)
        & (df_primary["decision"].isin(["LONG", "SHORT"]))
        & (df_primary["exit_status"].str.contains("SL", na=False))
    ]
    if filled_sl.empty:
        return out

    overshoots: list[float] = []
    swing_costs: list[float] = []
    evaluated = 0

    for _, row in filled_sl.iterrows():
        d, sym = str(row["date"]), str(row["symbol"])
        kdf = kline_lookup.get((d, sym))
        if kdf is None or kdf.empty:
            continue
        side = str(row["decision"])
        entry_px, tp_px, sl_px, exit_ms = (
            row.get("entry_price"),
            row.get("tp_price"),
            row.get("sl_price"),
            row.get("exit_time_utc_ms"),
        )
        if any(pd.isna(x) for x in (entry_px, tp_px, sl_px, exit_ms)):
            continue
        entry_f, tp_f, sl_f, ex_ms = float(entry_px), float(tp_px), float(sl_px), int(exit_ms)
        if entry_f <= 0 or tp_f <= 0 or sl_f <= 0:
            continue

        post_bars = kdf[
            (kdf["open_time_utc_ms"] > ex_ms)
            & (kdf["open_time_utc_ms"] <= ex_ms + post_sl_window_min * 60_000)
        ]
        if post_bars.empty:
            continue
        evaluated += 1

        worst_beyond_pct = 0.0
        recovered_to_tp = False
        for _, b in post_bars.iterrows():
            hi, lo = float(b["high"]), float(b["low"])
            if side == "LONG":
                beyond = max(0.0, (sl_f - lo) / entry_f * 100.0)
                worst_beyond_pct = max(worst_beyond_pct, beyond)
                if hi >= tp_f:
                    recovered_to_tp = True
                    break
            else:
                beyond = max(0.0, (hi - sl_f) / entry_f * 100.0)
                worst_beyond_pct = max(worst_beyond_pct, beyond)
                if lo <= tp_f:
                    recovered_to_tp = True
                    break

        if recovered_to_tp:
            overshoots.append(worst_beyond_pct)
            actual_pnl = float(row["fn_net_pnl_5x_usdt"]) if pd.notna(row.get("fn_net_pnl_5x_usdt")) else 0.0
            tp_dist_pct = abs(tp_f / entry_f - 1.0) * 100.0
            est_tp_pnl = notional_usdt * max(0.0, tp_dist_pct - 0.10) / 100.0
            swing_costs.append(max(0.0, est_tp_pnl - actual_pnl))

    out["sl_evaluated"] = evaluated
    out["stop_hunt_count"] = len(overshoots)
    out["stop_hunt_rate_pct"] = round((len(overshoots) / evaluated) * 100.0, 1) if evaluated > 0 else 0.0
    out["median_overshoot_beyond_sl_pct"] = round(float(np.median(overshoots)), 3) if overshoots else 0.0
    out["estimated_swing_cost_5x_usdt"] = round(float(sum(swing_costs)), 2)
    return out


def analyze_early_timeout_exits(
    df_primary: pd.DataFrame,
    kline_lookup: dict[tuple[str, str], pd.DataFrame],
    extra_hold_min: int = 15,
    notional_usdt: float = _FN_NOTIONAL_5X_DEFAULT,
) -> dict[str, Any]:
    """
    Missed Opportunity #4:
    For filled trades that closed on TIMEOUT, inspect the next `extra_hold_min` minutes
    to count how often price reached original tp_price BEFORE hitting sl_price.
    """
    out: dict[str, Any] = {
        "timeout_evaluated": 0,
        "reached_tp_after_timeout": 0,
        "early_timeout_rate_pct": 0.0,
        "missed_extra_pnl_5x_usdt": 0.0,
    }
    if df_primary.empty or not kline_lookup:
        return out

    filled_to = df_primary[
        (df_primary["fn_filled"] == True)
        & (df_primary["decision"].isin(["LONG", "SHORT"]))
        & (df_primary["exit_status"].str.endswith("TIMEOUT", na=False))
    ]
    if filled_to.empty:
        return out

    evaluated = 0
    hit_tp_cnt = 0
    missed_extra_usd = 0.0

    for _, row in filled_to.iterrows():
        d, sym = str(row["date"]), str(row["symbol"])
        kdf = kline_lookup.get((d, sym))
        if kdf is None or kdf.empty:
            continue
        side = str(row["decision"])
        entry_px, tp_px, sl_px, exit_ms = (
            row.get("entry_price"),
            row.get("tp_price"),
            row.get("sl_price"),
            row.get("exit_time_utc_ms"),
        )
        if any(pd.isna(x) for x in (entry_px, tp_px, sl_px, exit_ms)):
            continue
        entry_f, tp_f, sl_f, ex_ms = float(entry_px), float(tp_px), float(sl_px), int(exit_ms)
        if entry_f <= 0 or tp_f <= 0 or sl_f <= 0:
            continue

        post_bars = kdf[
            (kdf["open_time_utc_ms"] > ex_ms)
            & (kdf["open_time_utc_ms"] <= ex_ms + extra_hold_min * 60_000)
        ]
        if post_bars.empty:
            continue
        evaluated += 1

        outcome, _ = _simulate_conservative_path(side, entry_f, tp_f, sl_f, post_bars, roundtrip_cost_pct=0.10)
        if outcome == "TP":
            hit_tp_cnt += 1
            actual_pnl = float(row["fn_net_pnl_5x_usdt"]) if pd.notna(row.get("fn_net_pnl_5x_usdt")) else 0.0
            tp_dist_pct = abs(tp_f / entry_f - 1.0) * 100.0
            est_tp_pnl = notional_usdt * max(0.0, tp_dist_pct - 0.10) / 100.0
            missed_extra_usd += max(0.0, est_tp_pnl - actual_pnl)

    out["timeout_evaluated"] = evaluated
    out["reached_tp_after_timeout"] = hit_tp_cnt
    out["early_timeout_rate_pct"] = round((hit_tp_cnt / evaluated) * 100.0, 1) if evaluated > 0 else 0.0
    out["missed_extra_pnl_5x_usdt"] = round(missed_extra_usd, 2)
    return out


def analyze_scanner_missed_movers(
    base_dir: Path,
    as_of_date: dt.date,
    window_days: int,
) -> dict[str, Any]:
    """
    Missed Opportunity #5:
    Compare 06:00 Primary candidates (top_candidate=True) vs non-primary ranks 4..10
    across data/reports/report_YYYY-MM-DD.csv + data/snapshots/snapshot_YYYY-MM-DD.csv
    to detect days where the biggest session mover was filtered out at 06:00.
    """
    start_date = as_of_date - dt.timedelta(days=window_days - 1)
    rep_dir = base_dir / "data" / "reports"
    snap_dir = base_dir / "data" / "snapshots"

    out: dict[str, Any] = {
        "days_analyzed": 0,
        "days_with_bigger_non_primary": 0,
        "missed_mover_rate_pct": 0.0,
        "avg_range_gap_pct": 0.0,
        "exclusion_causes": {},
        "top_missed_examples": [],
    }
    if not rep_dir.exists():
        return out

    gaps: list[float] = []
    causes: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    days_checked = 0

    for fp in sorted(rep_dir.glob("report_*.csv")):
        d = _extract_date_from_filename(fp)
        if d is None or not (start_date <= d <= as_of_date):
            continue
        rdf = read_csv_safe(fp)
        if rdf.empty or "top_candidate" not in rdf.columns or "sess_rng_pct" not in rdf.columns:
            continue
        rdf = rdf.copy()
        rdf["top_b"] = rdf["top_candidate"].map(lambda v: _parse_csv_bool(v, default=False))
        rdf["sess_rng_pct"] = pd.to_numeric(rdf["sess_rng_pct"], errors="coerce")
        rdf = rdf.dropna(subset=["sess_rng_pct"])
        prim = rdf[rdf["top_b"] == True]
        non_prim = rdf[rdf["top_b"] == False]
        if prim.empty or non_prim.empty:
            continue
        days_checked += 1

        best_prim_rng = float(prim["sess_rng_pct"].max())
        best_np_row = non_prim.sort_values("sess_rng_pct", ascending=False).iloc[0]
        best_np_rng = float(best_np_row["sess_rng_pct"])
        gap = best_np_rng - best_prim_rng

        if gap >= 1.0 and best_np_rng >= best_prim_rng * 1.25:
            gaps.append(gap)
            sym = str(best_np_row["symbol"])
            cause = "rank_cut_gt_3"
            snap_fp = snap_dir / f"snapshot_{d.isoformat()}.csv"
            if snap_fp.exists():
                sdf = read_csv_safe(snap_fp)
                if not sdf.empty and "symbol" in sdf.columns:
                    s_match = sdf[sdf["symbol"] == sym]
                    if not s_match.empty:
                        sr = s_match.iloc[0]
                        pos_pct = pd.to_numeric(sr.get("pos_in_range_pct", np.nan), errors="coerce")
                        fr_pct = pd.to_numeric(sr.get("last_funding_rate_pct", np.nan), errors="coerce")
                        if pd.notna(pos_pct) and not (25.0 <= float(pos_pct) <= 90.0):
                            cause = "primary_range_pos_gate"
                        elif pd.notna(fr_pct) and abs(float(fr_pct)) >= 0.25:
                            cause = "primary_funding_gate"
            causes[cause] = causes.get(cause, 0) + 1
            examples.append({
                "date": d.isoformat(),
                "symbol": sym,
                "non_primary_rng_pct": round(best_np_rng, 2),
                "best_primary_rng_pct": round(best_prim_rng, 2),
                "gap_pct": round(gap, 2),
                "cause": cause,
            })

    out["days_analyzed"] = days_checked
    out["days_with_bigger_non_primary"] = len(gaps)
    out["missed_mover_rate_pct"] = round((len(gaps) / days_checked) * 100.0, 1) if days_checked > 0 else 0.0
    out["avg_range_gap_pct"] = round(float(np.mean(gaps)), 2) if gaps else 0.0
    out["exclusion_causes"] = causes
    out["top_missed_examples"] = sorted(examples, key=lambda x: x["gap_pct"], reverse=True)[:5]
    return out


def build_multi_horizon_comparison(
    base_dir: Path,
    as_of_date: dt.date,
    horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
    primary_mode: str = "MAKER",
) -> list[dict[str, Any]]:
    """Build side-by-side performance snapshots across 14d, 30d, 45d, 60d windows."""
    pmode = str(primary_mode).strip().upper()
    rows: list[dict[str, Any]] = []
    for h in parse_horizons(horizons):
        df_h, meta_h = load_window_dataset(base_dir, as_of_date, window_days=h)
        if df_h.empty:
            st = summarize_trade_group(pd.DataFrame(columns=[
                "decision", "fill_status", "fn_filled", "net_unlevered_pct",
                "fn_net_pnl_5x_usdt", "ambiguous_fill_bar", "exit_status", "mae_confirmed_pct",
            ]))
            active_m = pmode
        else:
            sub = df_h[df_h["execution_mode"] == pmode]
            active_m = pmode if not sub.empty else str(df_h["execution_mode"].iloc[0])
            st = summarize_trade_group(df_h[df_h["execution_mode"] == active_m])
        rows.append({
            "horizon_days": h,
            "start_date": meta_h["start_date"],
            "end_date": meta_h["end_date"],
            "active_days": len(meta_h["eval_dates"]),
            "mode": active_m,
            "min_sample_n": default_min_sample_for_horizon(h),
            **st,
        })
    return rows


def build_loss_and_missed_ledger(
    ab_slices: dict[str, dict[str, dict[str, Any]]],
    missed: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Build a dollar-ranked ledger combining BOTH realized loss leaks (Type I)
    and quantified missed-profit opportunities (Type II) so the biggest leaks stand out first.
    """
    items: list[dict[str, Any]] = []

    ct = ab_slices.get("ma_tag", {}).get("COUNTER_TREND")
    if ct and ct["filled"] > 0 and ct["net_pnl_5x_usdt"] < 0:
        items.append({
            "code": "MA_FILTER",
            "kind": "REALIZED_LOSS",
            "label": f"COUNTER_TREND арилжаанууд (n={ct['filled']}, Win {ct['win_rate_pct']:.0f}%)",
            "impact_usdt": round(abs(ct["net_pnl_5x_usdt"]), 2),
            "prevention": "config.yaml -> ma_context.hard_filter: true",
        })

    st_yes = ab_slices.get("stretched", {}).get("STRETCHED")
    if st_yes and st_yes["filled"] > 0 and st_yes["net_pnl_5x_usdt"] < 0:
        items.append({
            "code": "STRETCH_GUARD",
            "kind": "REALIZED_LOSS",
            "label": f"Сунасан хөдөлгөөн хөөсөн (stretched=1, n={st_yes['filled']})",
            "impact_usdt": round(abs(st_yes["net_pnl_5x_usdt"]), 2),
            "prevention": "stretched=1 үед hard-block нэмэх эсвэл stretch_warn_rv_mult бууруулах",
        })

    sl_cap = ab_slices.get("sl_group", {}).get("RISK_CAPPED")
    if sl_cap and sl_cap["filled"] > 0 and sl_cap["net_pnl_5x_usdt"] < 0:
        items.append({
            "code": "STOP_LOSS",
            "kind": "REALIZED_LOSS",
            "label": f"Swing-ээс дотор орсон RISK_CAPPED SL (n={sl_cap['filled']}, SL {sl_cap['sl_rate_pct']:.0f}%)",
            "impact_usdt": round(abs(sl_cap["net_pnl_5x_usdt"]), 2),
            "prevention": "RISK_CAPPED дохиог алгасах эсвэл trade_plan.max_sl_pct өсгөх",
        })

    um = missed.get("unfilled_maker", {})
    if um.get("paired_unfilled_count", 0) > 0 and um.get("missed_net_pnl_5x_usdt", 0.0) > 0:
        items.append({
            "code": "MISSED_UNFILLED_MAKER",
            "kind": "MISSED_PROFIT",
            "label": f"UNFILLED_MAKER → TAKER ашигтай (n={um['paired_unfilled_count']}, Win {um['taker_win_rate_pct']:.0f}%)",
            "impact_usdt": round(float(um["missed_net_pnl_5x_usdt"]), 2),
            "prevention": "default_fill_timeout_min 5->8 болгох эсвэл тухайн setup-ийг TAKER болгох",
        })

    nt_cf = missed.get("no_trade_cf", {})
    if nt_cf.get("evaluated", 0) > 0 and nt_cf.get("net_counterfactual_5x_usdt", 0.0) > 0:
        items.append({
            "code": "MISSED_OVER_TIGHT_GATE",
            "kind": "MISSED_PROFIT",
            "label": f"Entry Gate сайн дохио хаасан (n={nt_cf['evaluated']}, CF Win {nt_cf['missed_winners']}/{nt_cf['evaluated']})",
            "impact_usdt": round(float(nt_cf["net_counterfactual_5x_usdt"]), 2),
            "prevention": "Ашиг хаасан gate-ийн босгыг (spread/depth/funding) дахин шалгах",
        })

    sh = missed.get("stop_hunt_sl", {})
    if sh.get("stop_hunt_count", 0) > 0 and sh.get("estimated_swing_cost_5x_usdt", 0.0) > 0:
        items.append({
            "code": "STOP_HUNT_SL",
            "kind": "MISSED_PROFIT",
            "label": f"SL цохиод +30м-д эргэж TP хүрсэн ({sh['stop_hunt_count']}/{sh['sl_evaluated']} = {sh['stop_hunt_rate_pct']:.0f}%)",
            "impact_usdt": round(float(sh["estimated_swing_cost_5x_usdt"]), 2),
            "prevention": f"sl_buffer_pct / min_sl_pct-ийг +{sh['median_overshoot_beyond_sl_pct']:.2f}% орчим тэлж шалгах",
        })

    et = missed.get("early_timeout", {})
    if et.get("reached_tp_after_timeout", 0) > 0 and et.get("missed_extra_pnl_5x_usdt", 0.0) > 0:
        items.append({
            "code": "EARLY_TIMEOUT",
            "kind": "MISSED_PROFIT",
            "label": f"TIMEOUT-ын дараа +15м-д TP хүрсэн ({et['reached_tp_after_timeout']}/{et['timeout_evaluated']} = {et['early_timeout_rate_pct']:.0f}%)",
            "impact_usdt": round(float(et["missed_extra_pnl_5x_usdt"]), 2),
            "prevention": "default_hold_min-ийг 20->30 болгож сунгаж шалгах",
        })

    items.sort(key=lambda x: x["impact_usdt"], reverse=True)
    return items[:6]


def analyze_biweekly_performance(
    df: pd.DataFrame,
    meta_info: dict[str, Any],
    primary_mode: str = "MAKER",
    min_sample_n: int | None = None,
    horizon_comparison: list[dict[str, Any]] | None = None,
    base_dir: Path | None = None,
    prior_issue_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    Build complete quantitative summary:
      - Type I loss diagnostics (A/B filters, setup pruning, regime drift)
      - Type II missed-profit diagnostics (unfilled maker, NO_TRADE CF, stop-hunt SL, early timeout, scanner missed movers)
      - Ranked Loss & Missed-Profit Dollar Ledger + Recurring-Mistake flags
    """
    win_days = int(meta_info.get("window_days", _DEFAULT_WINDOW_DAYS))
    eff_min_n = (
        require_strict_int("min_sample_n", min_sample_n, min_val=1)
        if min_sample_n is not None
        else default_min_sample_for_horizon(win_days)
    )
    pmode = str(primary_mode).strip().upper()
    if pmode not in {"MAKER", "TAKER"}:
        raise ValueError(f"primary_mode must be 'MAKER' or 'TAKER', got {primary_mode!r}")

    prior_counts = prior_issue_counts or {}

    if df.empty:
        return {
            "meta": meta_info,
            "primary_mode": pmode,
            "min_sample_n": eff_min_n,
            "overall_by_mode": {},
            "by_setup_mode": {},
            "ab_slices": {},
            "missed_opportunities": {},
            "loss_and_missed_ledger": [],
            "horizon_comparison": horizon_comparison or [],
            "no_trade_count": 0,
            "top_no_trade_reasons": [],
            "issue_codes": [],
            "recurring_issue_codes": [],
            "recommendations": [
                {
                    "priority": "INFO",
                    "category": "SAMPLE_SIZE",
                    "recurring": False,
                    "title": f"Энэ {win_days} хоногт үнэлэгдсэн арилжааны өгөгдөл олдсонгүй",
                    "detail": "data/reports/eval_trades_*.csv хоосон тул тохиргоо өөрчлөхгүй, өгөгдөл цуглуулж үргэлжлүүлнэ.",
                }
            ],
        }

    overall_by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("MAKER", "TAKER"):
        sub = df[df["execution_mode"] == mode]
        if not sub.empty:
            overall_by_mode[mode] = summarize_trade_group(sub)

    by_setup_mode: dict[str, dict[str, Any]] = {}
    for (setup, mode), grp in df.groupby(["setup_name", "execution_mode"], dropna=False):
        stats = summarize_trade_group(grp)
        if stats["attempted"] > 0:
            by_setup_mode[f"{setup}|{mode}"] = {"setup_name": str(setup), "execution_mode": str(mode), **stats}

    active_mode = pmode if pmode in overall_by_mode else next(iter(overall_by_mode.keys()), pmode)
    df_primary = df[df["execution_mode"] == active_mode]

    nt_df = df_primary[df_primary["decision"] == "NO_TRADE"]
    nt_count = int(len(nt_df))
    top_nt: list[tuple[str, int]] = []
    if nt_count > 0 and "no_trade_reason" in nt_df.columns:
        vc = nt_df["no_trade_reason"].map(_normalize_gate_reason_bucket).value_counts().head(5)
        top_nt = [(str(k), int(v)) for k, v in vc.items()]

    ab_slices = {
        "direction": _breakdown_by_column(df_primary, "decision"),
        "ma_tag": _breakdown_by_column(df_primary, "ma_tag"),
        "stretched": _breakdown_by_column(df_primary, "stretched_flag"),
        "sl_group": _breakdown_by_column(df_primary, "sl_group"),
        "btc1h": _breakdown_by_column(df_primary, "btc1h"),
        "time_bucket": _breakdown_by_column(df_primary, "time_bucket"),
    }

    as_of_d = _parse_iso_date(meta_info["end_date"], "end_date")
    kline_lookup = _load_daily_kline_lookup(base_dir, meta_info.get("eval_dates", [])) if base_dir is not None else {}

    missed_opportunities = {
        "unfilled_maker": analyze_missed_unfilled_maker(df),
        "no_trade_cf": analyze_no_trade_counterfactual(df_primary, kline_lookup),
        "stop_hunt_sl": analyze_stop_hunt_sl(df_primary, kline_lookup),
        "early_timeout": analyze_early_timeout_exits(df_primary, kline_lookup),
        "scanner_missed_movers": (
            analyze_scanner_missed_movers(base_dir, as_of_d, win_days) if base_dir is not None else {}
        ),
    }
    ledger = build_loss_and_missed_ledger(ab_slices, missed_opportunities)

    recs: list[dict[str, Any]] = []
    prim_stats = overall_by_mode.get(active_mode, {})
    taker_stats = overall_by_mode.get("TAKER", {})
    sub_min_n = max(5, eff_min_n // 2)

    def _add_rec(priority: str, category: str, title: str, detail: str) -> None:
        is_rec = prior_counts.get(category, 0) >= 1
        eff_prio = "HIGH" if (is_rec and priority == "MEDIUM") else priority
        prefix = f"🔁 ДАВТАГДСАН ({prior_counts[category] + 1}x): " if is_rec else ""
        recs.append({
            "priority": eff_prio,
            "category": category,
            "recurring": is_rec,
            "title": prefix + title,
            "detail": detail,
        })

    # 1) Data quality gate FIRST
    if prim_stats.get("attempted", 0) > 0:
        incomp_rate = (prim_stats["incomplete"] / prim_stats["attempted"]) * 100.0
        if prim_stats["incomplete"] >= 3 and incomp_rate >= 20.0:
            _add_rec(
                "HIGH",
                "DATA_QUALITY",
                f"Дутуу Kline өгөгдөл өндөр ({prim_stats['incomplete']}/{prim_stats['attempted']} = {incomp_rate:.0f}%)",
                "Параметр өөрчлөхийн өмнө 10:05 collector (1m/5m таталт) болон snapshot-ийн давхар ажиллагааг шалга.",
            )
        if prim_stats["filled"] >= eff_min_n and prim_stats["ambig_rate_pct"] >= 25.0:
            _add_rec(
                "MEDIUM",
                "EXECUTION_QUALITY",
                f"AMBIGUOUS_FILL_BAR өндөр ({prim_stats['ambig_rate_pct']:.0f}%)",
                "1m kline бүрэн татагдаж байгаа эсэх болон entry bar дээрх хэт ойр TP/SL зайг шалга.",
            )

    # 2) Missed Opportunity #1: Unfilled Maker vs Filled Taker
    um = missed_opportunities["unfilled_maker"]
    if active_mode == "MAKER" and um["paired_unfilled_count"] >= sub_min_n:
        if um["missed_net_pnl_5x_usdt"] > 0.0 and um["taker_win_rate_pct"] >= 50.0:
            worst_setup = max(
                um["by_setup"].items(),
                key=lambda kv: kv[1]["missed_net_pnl_5x_usdt"],
                default=("", {}),
            )
            setup_hint = f" (хамгийн их алдсан: {worst_setup[0]} ${worst_setup[1]['missed_net_pnl_5x_usdt']:+.2f})" if worst_setup[0] else ""
            _add_rec(
                "HIGH",
                "MISSED_UNFILLED_MAKER",
                f"MAKER дүүрэлгүй ашиг алдсан ({um['taker_win_count']}/{um['paired_unfilled_count']} TAKER ашигтай, нийт ${um['missed_net_pnl_5x_usdt']:+.2f}){setup_hint}",
                "default_fill_timeout_min-ийг 5->8 болгох эсвэл тухайн setup-д TAKER оролтыг үндсэн болгон турш.",
            )
    elif active_mode == "MAKER" and prim_stats.get("evaluable", 0) >= eff_min_n and prim_stats["fill_rate_pct"] < 35.0:
        taker_note = (
            f" (TAKER: Win {taker_stats['win_rate_pct']:.0f}%, Exp {taker_stats['expectancy_pct']:+.2f}%, FN ${taker_stats['net_pnl_5x_usdt']:+.2f})"
            if taker_stats.get("filled", 0) >= eff_min_n
            else ""
        )
        _add_rec(
            "MEDIUM",
            "MAKER_FILL",
            f"MAKER fill rate хэт бага ({prim_stats['fill_rate_pct']:.1f}%, eval n={prim_stats['evaluable']})",
            f"default_fill_timeout_min-ийг 5->8 болгох эсвэл TAKER гүйцэтгэлийг харьцуул{taker_note}.",
        )

    # 3) Missed Opportunity #2: Entry Gate NO_TRADE counterfactual
    nt_cf = missed_opportunities["no_trade_cf"]
    for r_key, r_st in nt_cf.get("by_reason", {}).items():
        if r_st["count"] >= sub_min_n and r_st["verdict"] == "TOO_STRICT_MISSED_PROFIT":
            _add_rec(
                "MEDIUM",
                "MISSED_OVER_TIGHT_GATE",
                f"Entry Gate ({r_key}) ашигтай дохио хааж байна (n={r_st['count']}, CF Win {r_st['cf_win_rate_pct']:.0f}%, 5x ${r_st['cf_net_pnl_5x_usdt']:+.2f})",
                f"pre_entry_gate доторх '{r_key}' босгыг бага зэрэг суллах боломжийг шалга (алдагдал хаадаг бусад gate-ийг хэвээр үлдээ).",
            )

    # 4) Missed Opportunity #5: 06:00 Scanner missed big movers
    sc_m = missed_opportunities.get("scanner_missed_movers", {})
    if sc_m.get("days_analyzed", 0) >= max(7, win_days // 2) and sc_m.get("missed_mover_rate_pct", 0.0) >= 40.0:
        top_cause = max(sc_m["exclusion_causes"].items(), key=lambda kv: kv[1], default=("rank_cut_gt_3", 0))[0]
        cause_fix = {
            "rank_cut_gt_3": "scanner_0600.primary_candidates-ийг 3->4 болгон өргөтгөх",
            "primary_range_pos_gate": "scanner_0600.primary_range_pos_min/max (25-90%) мужийг хянах",
            "primary_funding_gate": "scanner_0600.primary_max_abs_funding_pct (0.25%) босгыг хянах",
        }.get(top_cause, "06:00 онооны жинг (score_weights) шалгах")
        _add_rec(
            "MEDIUM",
            "SCANNER_MISSED_MOVERS",
            f"06:00 Scanner том хөдөлгөөнтэй койныг алдсан ({sc_m['days_with_bigger_non_primary']}/{sc_m['days_analyzed']} өдөр = {sc_m['missed_mover_rate_pct']:.0f}%, дундаж зөрүү +{sc_m['avg_range_gap_pct']:.2f}%)",
            f"Гол шалтгаан: {top_cause} -> {cause_fix}.",
        )

    # 5) Strict minimum filled sample guard
    if prim_stats.get("filled", 0) < eff_min_n:
        recs.append({
            "priority": "HOLD",
            "category": "SAMPLE_SIZE",
            "recurring": False,
            "title": f"Түүвэр дутуу ({win_days}d {active_mode} filled n={prim_stats.get('filled', 0)} < {eff_min_n})",
            "detail": "Статистик ач холбогдол хүрээгүй тул стратегийн тохиргоо өөрчлөхгүй — v3.2.6 Stable-ийг хэвээр үргэлжлүүлж өгөгдөл цуглуул.",
        })
    else:
        # 6) Missed Opportunity #3: Stop-Hunt / Too-Tight SL
        sh = missed_opportunities["stop_hunt_sl"]
        if sh["sl_evaluated"] >= sub_min_n and sh["stop_hunt_rate_pct"] >= 35.0:
            _add_rec(
                "HIGH",
                "STOP_HUNT_SL",
                f"Стоп цохиод +30м-д эргэж TP хүрсэн ({sh['stop_hunt_count']}/{sh['sl_evaluated']} = {sh['stop_hunt_rate_pct']:.0f}%, медиан илүү зөрүү +{sh['median_overshoot_beyond_sl_pct']:.2f}%, өртөг ${sh['estimated_swing_cost_5x_usdt']:.0f})",
                f"SL хэт шахуу байна — trade_plan.sl_buffer_pct болон min_sl_pct-ийг +{max(0.05, sh['median_overshoot_beyond_sl_pct']):.2f}% орчим тэлж шалга.",
            )

        # 7) Missed Opportunity #4: Early Timeout before TP
        et = missed_opportunities["early_timeout"]
        if et["timeout_evaluated"] >= sub_min_n and et["early_timeout_rate_pct"] >= 35.0 and et["missed_extra_pnl_5x_usdt"] > 0:
            _add_rec(
                "MEDIUM",
                "EARLY_TIMEOUT",
                f"TIMEOUT-аар эрт гарсны дараа +15м-д TP хүрсэн ({et['reached_tp_after_timeout']}/{et['timeout_evaluated']} = {et['early_timeout_rate_pct']:.0f}%, алдсан нэмэлт ашиг +${et['missed_extra_pnl_5x_usdt']:.0f})",
                "default_hold_min-ийг 20->30 минут болгон сунгаж шалга.",
            )

        # 8) MA Context A/B
        ma_s = ab_slices["ma_tag"]
        al = ma_s.get("TREND_ALIGNED")
        ct = ma_s.get("COUNTER_TREND")
        if ct and ct["filled"] >= eff_min_n and ct["expectancy_pct"] < -0.05:
            al_ok = al and al["filled"] >= sub_min_n and (
                (al["win_rate_pct"] - ct["win_rate_pct"]) >= 10.0
                or (al["expectancy_pct"] - ct["expectancy_pct"]) >= 0.15
            )
            if al_ok:
                _add_rec(
                    "HIGH",
                    "MA_FILTER",
                    f"COUNTER_TREND алдагдалтай (n={ct['filled']}, Win {ct['win_rate_pct']:.0f}%, Exp {ct['expectancy_pct']:+.2f}%)",
                    f"TREND_ALIGNED (Win {al['win_rate_pct']:.0f}%, Exp {al['expectancy_pct']:+.2f}%) илүү тул config.yaml -> ma_context.hard_filter: true болго.",
                )

        # 9) Stretched chase A/B
        st_s = ab_slices["stretched"]
        st_yes = st_s.get("STRETCHED")
        st_no = st_s.get("NORMAL")
        if st_yes and st_yes["filled"] >= eff_min_n and st_yes["expectancy_pct"] < -0.05:
            if st_no and st_no["filled"] >= sub_min_n and st_no["expectancy_pct"] > st_yes["expectancy_pct"] + 0.10:
                _add_rec(
                    "HIGH",
                    "STRETCH_GUARD",
                    f"Сунасан хөдөлгөөн хөөх нь алдагдалтай (stretched n={st_yes['filled']}, Win {st_yes['win_rate_pct']:.0f}%, Exp {st_yes['expectancy_pct']:+.2f}%)",
                    f"Хэвийн дохио (Win {st_no['win_rate_pct']:.0f}%, Exp {st_no['expectancy_pct']:+.2f}%) илүү тул stretched=1 үед дохиог хатуу блоклох шүүлт нэм.",
                )

        # 10) Structural vs Risk-Capped SL A/B
        sl_s = ab_slices["sl_group"]
        sl_cap = sl_s.get("RISK_CAPPED")
        sl_str = sl_s.get("STRUCTURAL")
        if sl_cap and sl_cap["filled"] >= eff_min_n and sl_cap["expectancy_pct"] < -0.05:
            if sl_str and sl_str["filled"] >= sub_min_n and (sl_cap["sl_rate_pct"] - sl_str["sl_rate_pct"]) >= 15.0:
                _add_rec(
                    "MEDIUM",
                    "STOP_LOSS",
                    f"RISK_CAPPED SL илүү олон стоп цохиж байна (SL {sl_cap['sl_rate_pct']:.0f}% vs Struct {sl_str['sl_rate_pct']:.0f}%)",
                    "Swing-ээс дотор орсон дохиог алгасах эсвэл trade_plan.max_sl_pct-ийг 1.10->1.30 болгон шалга.",
                )

        # 11) Directional skew: LONG vs SHORT
        dir_s = ab_slices["direction"]
        lng = dir_s.get("LONG")
        sht = dir_s.get("SHORT")
        if lng and sht:
            for weak_lbl, weak, strong_lbl, strong in (("LONG", lng, "SHORT", sht), ("SHORT", sht, "LONG", lng)):
                if weak["filled"] >= eff_min_n and weak["win_rate_pct"] < 40.0 and weak["expectancy_pct"] < -0.10:
                    if strong["filled"] >= sub_min_n and strong["expectancy_pct"] > 0.0:
                        param = "long_min_taker_buy_pct" if weak_lbl == "LONG" else "short_max_taker_buy_pct"
                        _add_rec(
                            "MEDIUM",
                            "DIRECTIONAL_EDGE",
                            f"{weak_lbl} чиглэл сул (n={weak['filled']}, Win {weak['win_rate_pct']:.0f}%, Exp {weak['expectancy_pct']:+.2f}%)",
                            f"{strong_lbl} (Exp {strong['expectancy_pct']:+.2f}%) ашигтай байгаа тул {weak_lbl}-ийн {param} босгыг чангатга.",
                        )

        # 12) Underperforming setup
        for item in by_setup_mode.values():
            if item["execution_mode"] != active_mode:
                continue
            if item["filled"] >= eff_min_n and item["expectancy_pct"] < -0.10 and item["win_rate_pct"] < 42.0:
                _add_rec(
                    "HIGH",
                    "SETUP_PRUNING",
                    f"{item['setup_name']} ({active_mode}) сөрөг хүлээлттэй (n={item['filled']}, Win {item['win_rate_pct']:.0f}%, FN ${item['net_pnl_5x_usdt']:+.2f})",
                    "Уг setup-ийг түр унтраах (enabled: false) эсвэл шүүлтүүрийг чангатгахыг хяна.",
                )

        # 13) Hold-time / Timeout diagnostic (fallback when klines unavailable)
        if not any(r["category"] == "EARLY_TIMEOUT" for r in recs):
            if prim_stats["timeout_rate_pct"] >= 50.0 and prim_stats["expectancy_pct"] > 0.05:
                _add_rec(
                    "LOW",
                    "HOLD_TIME",
                    f"TIMEOUT хувь өндөр ({prim_stats['timeout_rate_pct']:.0f}%) ч дундаж өгөөж эерэг ({prim_stats['expectancy_pct']:+.2f}%)",
                    "Ашигтай арилжаанууд TP хүрэхээс өмнө цаг дуусаж хаагдаж байж магадгүй — default_hold_min-ийг 20->30 болгож тестэл.",
                )

        # 14) Regime drift detection on 30d/45d/60d reviews
        if win_days >= 30 and horizon_comparison:
            h14 = next((x for x in horizon_comparison if x["horizon_days"] == 14), None)
            if h14 and h14["filled"] >= 10:
                if prim_stats["expectancy_pct"] > 0.05 and h14["expectancy_pct"] < -0.15:
                    _add_rec(
                        "MEDIUM",
                        "REGIME_DRIFT",
                        f"Сүүлийн 14 хоногт гүйцэтгэл суларсан (14d Exp {h14['expectancy_pct']:+.2f}% vs {win_days}d Exp {prim_stats['expectancy_pct']:+.2f}%)",
                        "Зах зээлийн дэглэм өөрчлөгдсөн байж магадгүй — позицийн эрсдэлээ түр 50% бууруулж ажигла.",
                    )

        # 15) 60-day live-scaling readiness verdict
        if win_days >= 60:
            if (
                prim_stats["profit_factor"] >= 1.25
                and prim_stats["expectancy_pct"] >= 0.08
                and prim_stats["net_pnl_5x_usdt"] > 0.0
            ):
                recs.append({
                    "priority": "OK",
                    "category": "LIVE_SCALING_READY",
                    "recurring": False,
                    "title": f"60 хоногийн шалгуур хангасан (PF {_fmt_pf(prim_stats['profit_factor'])}, Exp {prim_stats['expectancy_pct']:+.2f}%, 5x ${prim_stats['net_pnl_5x_usdt']:+.2f}, MaxDD ${prim_stats['max_drawdown_5x_usdt']:.2f})",
                    "detail": "Бага хэмжээний бодит арилжаа (жишээ нь $10 risk/trade) руу шилжих эсвэл дараагийн v3.3 шинэчлэлийг төлөвлөх боломжтой.",
                })

        if not recs:
            recs.append({
                "priority": "OK",
                "category": "STABLE",
                "recurring": False,
                "title": f"Томоохон гажуудал илрээгүй — одоогийн v3.2.6 тохиргоо {win_days} хоногт тогтвортой байна",
                "detail": (
                    f"{active_mode}: n={prim_stats['filled']}, Win {prim_stats['win_rate_pct']:.1f}%, "
                    f"Exp {prim_stats['expectancy_pct']:+.3f}%, PF {_fmt_pf(prim_stats['profit_factor'])}, "
                    f"5x ${prim_stats['net_pnl_5x_usdt']:+.2f}, MaxDD ${prim_stats['max_drawdown_5x_usdt']:.2f}."
                ),
            })

    actionable_codes = sorted({
        r["category"]
        for r in recs
        if r["category"] not in {"SAMPLE_SIZE", "STABLE", "LIVE_SCALING_READY"}
    })
    recurring_codes = sorted({r["category"] for r in recs if r.get("recurring")})

    return {
        "meta": meta_info,
        "primary_mode": active_mode,
        "min_sample_n": eff_min_n,
        "overall_by_mode": overall_by_mode,
        "by_setup_mode": by_setup_mode,
        "ab_slices": ab_slices,
        "missed_opportunities": missed_opportunities,
        "loss_and_missed_ledger": ledger,
        "horizon_comparison": horizon_comparison or [],
        "no_trade_count": nt_count,
        "top_no_trade_reasons": top_nt,
        "issue_codes": actionable_codes,
        "recurring_issue_codes": recurring_codes,
        "recommendations": recs,
    }


def _fmt_pf(pf: float) -> str:
    if pf == float("inf"):
        return "inf"
    return f"{pf:.2f}"


def render_markdown_report(analysis: dict[str, Any]) -> str:
    meta = analysis["meta"]
    win_days = int(meta.get("window_days", _DEFAULT_WINDOW_DAYS))
    stage = meta.get("stage_label", f"{win_days}-Day Review")
    pmode = analysis["primary_mode"]
    lines = [
        f"# {win_days}-Day Quantitative Review ({meta['start_date']} .. {meta['end_date']})",
        "",
        f"- **Үнэлгээний үе шат:** {stage}",
        f"- **Идэвхтэй үнэлгээний өдөр:** {len(meta['eval_dates'])} ({', '.join(meta['eval_dates']) or 'байхгүй'})",
        f"- **Үндсэн A/B шинжилгээний горим:** `{pmode}` (MAKER/TAKER давхар тоолохгүй)",
        f"- **Түүврийн хамгаалалтын босго:** `n >= {analysis['min_sample_n']}`",
        f"- **Gate NO_TRADE тоо ({pmode}):** {analysis['no_trade_count']}",
        "",
        "## 1. Нийт гүйцэтгэл (Execution Mode)",
        "| Горим | Attempted | Incomp | Eval | Filled | Fill% | Win% | Exp% | PF | 5x Net PnL | MaxDD 5x | SL% | TP% | Timeout% | Avg MAE% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode, st in analysis["overall_by_mode"].items():
        lines.append(
            f"| {mode} | {st['attempted']} | {st['incomplete']} | {st['evaluable']} | {st['filled']} | "
            f"{st['fill_rate_pct']:.1f}% | {st['win_rate_pct']:.1f}% | {st['expectancy_pct']:+.3f}% | "
            f"{_fmt_pf(st['profit_factor'])} | ${st['net_pnl_5x_usdt']:+.2f} | ${st['max_drawdown_5x_usdt']:.2f} | "
            f"{st['sl_rate_pct']:.0f}% | {st['tp_rate_pct']:.0f}% | {st['timeout_rate_pct']:.0f}% | {st['avg_mae_confirmed_pct']:.2f}% |"
        )

    if analysis.get("horizon_comparison"):
        lines.extend([
            "",
            f"## 2. Олон хугацааны тогтвортой байдлын харьцуулалт (14d / 30d / 45d / 60d — {pmode})",
            "| Цонх | Өдөр | Eval | Filled | Fill% | Win% | Exp% | PF | 5x Net PnL | MaxDD 5x |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in analysis["horizon_comparison"]:
            lines.append(
                f"| {row['horizon_days']}d | {row['active_days']} | {row['evaluable']} | {row['filled']} | "
                f"{row['fill_rate_pct']:.1f}% | {row['win_rate_pct']:.1f}% | {row['expectancy_pct']:+.3f}% | "
                f"{_fmt_pf(row['profit_factor'])} | ${row['net_pnl_5x_usdt']:+.2f} | ${row['max_drawdown_5x_usdt']:.2f} |"
            )

    if analysis["by_setup_mode"]:
        lines.extend([
            "",
            "## 3. Setup × Mode задаргаа",
            "| Setup | Mode | Eval | Filled | Fill% | Win% | Exp% | PF | 5x Net PnL | MaxDD 5x |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for item in sorted(analysis["by_setup_mode"].values(), key=lambda x: (x["setup_name"], x["execution_mode"])):
            lines.append(
                f"| {item['setup_name']} | {item['execution_mode']} | {item['evaluable']} | {item['filled']} | "
                f"{item['fill_rate_pct']:.1f}% | {item['win_rate_pct']:.1f}% | {item['expectancy_pct']:+.3f}% | "
                f"{_fmt_pf(item['profit_factor'])} | ${item['net_pnl_5x_usdt']:+.2f} | ${item['max_drawdown_5x_usdt']:.2f} |"
            )

    mo = analysis.get("missed_opportunities", {})
    if mo:
        lines.extend(["", "## 4. Алдсан ашигтай боломжийн оношлогоо (Missed Profit Root-Cause)"])
        um = mo.get("unfilled_maker", {})
        lines.append(
            f"- **1) UNFILLED_MAKER → TAKER хос:** n={um.get('paired_unfilled_count', 0)} | "
            f"TAKER ашигтай: {um.get('taker_win_count', 0)} ({um.get('taker_win_rate_pct', 0.0):.1f}%) | "
            f"Алдсан цэвэр 5x PnL: `${um.get('missed_net_pnl_5x_usdt', 0.0):+.2f}`"
        )
        nt_cf = mo.get("no_trade_cf", {})
        lines.append(
            f"- **2) Entry Gate NO_TRADE Counterfactual:** нийт={nt_cf.get('total_no_trade', 0)} | "
            f"үнэлсэн={nt_cf.get('evaluated', 0)} | ашиг алдсан={nt_cf.get('missed_winners', 0)} | "
            f"алдагдлаас аварсан={nt_cf.get('saved_losers', 0)} | CF 5x PnL: `${nt_cf.get('net_counterfactual_5x_usdt', 0.0):+.2f}`"
        )
        for rk, rst in sorted(nt_cf.get("by_reason", {}).items()):
            lines.append(
                f"  - `{rk}`: n={rst['count']} | CF Win {rst['cf_win_rate_pct']:.0f}% | "
                f"CF 5x `${rst['cf_net_pnl_5x_usdt']:+.2f}` ({rst['verdict']})"
            )
        sh = mo.get("stop_hunt_sl", {})
        lines.append(
            f"- **3) Stop-Hunt / Хэт ойр SL (+30м шалгалт):** {sh.get('stop_hunt_count', 0)}/{sh.get('sl_evaluated', 0)} "
            f"({sh.get('stop_hunt_rate_pct', 0.0):.1f}%) SL цохиод эргэж TP хүрсэн | "
            f"медиан илүү зөрүү: `+{sh.get('median_overshoot_beyond_sl_pct', 0.0):.3f}%` | "
            f"тооцоолсон өртөг: `${sh.get('estimated_swing_cost_5x_usdt', 0.0):.2f}`"
        )
        et = mo.get("early_timeout", {})
        lines.append(
            f"- **4) Эрт TIMEOUT (+15м шалгалт):** {et.get('reached_tp_after_timeout', 0)}/{et.get('timeout_evaluated', 0)} "
            f"({et.get('early_timeout_rate_pct', 0.0):.1f}%) TIMEOUT-ын дараа TP хүрсэн | "
            f"алдсан нэмэлт 5x ашиг: `+${et.get('missed_extra_pnl_5x_usdt', 0.0):.2f}`"
        )
        sc_m = mo.get("scanner_missed_movers", {})
        lines.append(
            f"- **5) 06:00 Scanner алдсан том хөдөлгөөн:** {sc_m.get('days_with_bigger_non_primary', 0)}/{sc_m.get('days_analyzed', 0)} өдөр "
            f"({sc_m.get('missed_mover_rate_pct', 0.0):.1f}%) | дундаж зөрүү: `+{sc_m.get('avg_range_gap_pct', 0.0):.2f}%` | "
            f"шалтгаан: `{sc_m.get('exclusion_causes', {})}`"
        )

    ledger = analysis.get("loss_and_missed_ledger", [])
    if ledger:
        lines.extend([
            "",
            "## 5. Хамгийн их мөнгө алдсан ба боломж алдсан жагсаалт (Top Dollar Leaks)",
            "| № | Төрөл | Шалтгаан | Өртөг (5x USDT) | Дахин давтахгүй байх арга |",
            "| :---: | :---: | :--- | :---: | :--- |",
        ])
        for idx, item in enumerate(ledger, 1):
            lines.append(
                f"| {idx} | {item['kind']} | {item['label']} | `${item['impact_usdt']:.2f}` | {item['prevention']} |"
            )

    slice_titles = [
        ("ma_tag", "MA Context (`TREND_ALIGNED` vs `COUNTER_TREND`)"),
        ("direction", "Чиглэл (`LONG` vs `SHORT`)"),
        ("stretched", "Хөдөлгөөн сунасан эсэх (`STRETCHED` vs `NORMAL`)"),
        ("sl_group", "Stop Loss төрөл (`STRUCTURAL` vs `RISK_CAPPED` vs `FIXED`)"),
        ("btc1h", "BTC 1H дэглэм"),
        ("time_bucket", "Цагийн бүс (UB)"),
    ]
    lines.extend(["", f"## 6. Шүүлтүүрийн A/B шинжилгээ ({pmode})"])
    for key, title in slice_titles:
        grp_map = analysis["ab_slices"].get(key, {})
        if not grp_map:
            continue
        lines.extend([
            "",
            f"### {title}",
            "| Ангилал | Eval | Filled | Fill% | Win% | Exp% | 5x Net PnL | SL% |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for grp_name, st in sorted(grp_map.items()):
            lines.append(
                f"| {grp_name} | {st['evaluable']} | {st['filled']} | {st['fill_rate_pct']:.1f}% | "
                f"{st['win_rate_pct']:.1f}% | {st['expectancy_pct']:+.3f}% | ${st['net_pnl_5x_usdt']:+.2f} | {st['sl_rate_pct']:.0f}% |"
            )

    lines.extend(["", "## 7. Тоон үндэслэлтэй сайжруулалт ба давтагдалтаас сэргийлэх саналууд"])
    for i, rec in enumerate(analysis["recommendations"], 1):
        lines.append(f"{i}. **[{rec['priority']} | {rec['category']}] {rec['title']}** — {rec['detail']}")

    codes_str = ",".join(analysis.get("issue_codes", []))
    lines.append("")
    lines.append(f"<!-- ISSUE_CODES: {codes_str} -->")
    return "\n".join(lines) + "\n"


def format_telegram_review_message(analysis: dict[str, Any]) -> str:
    esc = html.escape
    meta = analysis["meta"]
    win_days = int(meta.get("window_days", _DEFAULT_WINDOW_DAYS))
    stage = meta.get("stage_label", f"{win_days}-Day Review")
    pmode = analysis["primary_mode"]
    lines = [
        f"<b>[{win_days}-DAY QUANT REVIEW | {esc(meta['start_date'])} .. {esc(meta['end_date'])}]</b>",
        f"<i>{esc(stage)}</i>",
        f"Өдөр: <b>{len(meta['eval_dates'])}</b> | A/B горим: <b>{esc(pmode)}</b> | Босго: n≥{analysis['min_sample_n']}",
        "",
    ]

    if analysis["overall_by_mode"]:
        lines.append("<b>Нийт дүн:</b>")
        for mode, st in analysis["overall_by_mode"].items():
            lines.append(
                f"• <b>{esc(mode)}</b>: Fill {st['filled']}/{st['evaluable']} ({st['fill_rate_pct']:.0f}%) · "
                f"Win <b>{st['win_rate_pct']:.1f}%</b> · Exp {st['expectancy_pct']:+.2f}% · "
                f"5x <b>${st['net_pnl_5x_usdt']:+.2f}</b> (PF {_fmt_pf(st['profit_factor'])}, DD ${st['max_drawdown_5x_usdt']:.0f})"
            )

    if analysis.get("horizon_comparison"):
        h_parts = [
            f"{r['horizon_days']}d: n={r['filled']} W{r['win_rate_pct']:.0f}% ({r['expectancy_pct']:+.2f}%, ${r['net_pnl_5x_usdt']:+.0f})"
            for r in analysis["horizon_comparison"]
            if r["filled"] > 0
        ]
        if h_parts:
            lines.append("")
            lines.append(f"<b>Тогтвортой байдал ({esc(pmode)}):</b>")
            for p in h_parts:
                lines.append(f"• {esc(p)}")

    ledger = analysis.get("loss_and_missed_ledger", [])
    if ledger:
        lines.append("")
        lines.append("<b>Алдсан ашиг ба гол алдагдлууд (Top Leaks):</b>")
        for item in ledger[:4]:
            tag = "💸" if item["kind"] == "REALIZED_LOSS" else "🎯"
            lines.append(
                f"{tag} <b>${item['impact_usdt']:.0f}</b> — {esc(item['label'])}\n"
                f"   ↳ <i>{esc(item['prevention'])}</i>"
            )

    mo = analysis.get("missed_opportunities", {})
    mo_bullets: list[str] = []
    um = mo.get("unfilled_maker", {})
    if um.get("paired_unfilled_count", 0) > 0:
        mo_bullets.append(
            f"Unfilled Maker: {um['taker_win_count']}/{um['paired_unfilled_count']} TAKER win (${um['missed_net_pnl_5x_usdt']:+.0f})"
        )
    sh = mo.get("stop_hunt_sl", {})
    if sh.get("sl_evaluated", 0) > 0:
        mo_bullets.append(
            f"Stop-Hunt SL: {sh['stop_hunt_count']}/{sh['sl_evaluated']} ({sh['stop_hunt_rate_pct']:.0f}%)"
        )
    et = mo.get("early_timeout", {})
    if et.get("timeout_evaluated", 0) > 0:
        mo_bullets.append(
            f"Early Timeout→TP: {et['reached_tp_after_timeout']}/{et['timeout_evaluated']} ({et['early_timeout_rate_pct']:.0f}%)"
        )
    nt_cf = mo.get("no_trade_cf", {})
    if nt_cf.get("evaluated", 0) > 0:
        mo_bullets.append(
            f"Gate NO_TRADE CF: {nt_cf['missed_winners']} win / {nt_cf['saved_losers']} saved (${nt_cf['net_counterfactual_5x_usdt']:+.0f})"
        )
    if mo_bullets:
        lines.append("")
        lines.append("<b>Боломж алдалтын үзүүлэлтүүд:</b>")
        for b in mo_bullets:
            lines.append(f"• {esc(b)}")

    lines.append("")
    lines.append("<b>Сайжруулалт ба давтагдалтаас сэргийлэх саналууд:</b>")
    prio_icon = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🔵", "HOLD": "⏳", "OK": "🟢", "INFO": "⚪"}
    for rec in analysis["recommendations"]:
        ic = prio_icon.get(rec["priority"], "•")
        lines.append(f"{ic} <b>{esc(rec['title'])}</b>\n   <i>{esc(rec['detail'])}</i>")

    return "\n".join(lines)


def run_periodic_reviews(
    as_of_date_str: str | None = None,
    horizons: str | list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
    min_sample_n_override: int | None = None,
    primary_mode: str = "MAKER",
    force: bool = False,
    notify_telegram: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate all configured rolling horizons (default: 14, 30, 45, 60 days).
    For each horizon that is due (or when force=True):
      - Analyzes realized losses + 5 missed-profit counterfactuals + recurring mistakes
      - Writes data/reports/periodic_review_{H}d_YYYY-MM-DD.md
      - Sends an HTML-escaped Telegram review card (when notify_telegram=True)
    """
    base_dir = base_dir if base_dir is not None else PROJECT_ROOT
    force_b = require_bool("force", force)
    notify_b = require_bool("notify_telegram", notify_telegram)
    as_of = _parse_iso_date(as_of_date_str, "as_of_date") if as_of_date_str else dt.datetime.now(UTC8).date()
    horizon_list = parse_horizons(horizons)
    override_n = (
        require_strict_int("min_sample_n_override", min_sample_n_override, min_val=1)
        if min_sample_n_override is not None
        else None
    )

    rep_dir = base_dir / "data" / "reports"
    due_horizons: list[tuple[int, str]] = []
    skipped: dict[int, str] = {}

    for h in horizon_list:
        should_run, reason = check_horizon_cadence(rep_dir, as_of, horizon_days=h, force=force_b)
        if should_run:
            due_horizons.append((h, reason))
        else:
            skipped[h] = reason
            print(f"[periodic_review | {as_of.isoformat()} | {h}d] {reason} -> skipped.")

    if not due_horizons:
        return {
            "as_of_date": as_of.isoformat(),
            "ran_horizons": [],
            "skipped": skipped,
            "results": {},
        }

    comparison = build_multi_horizon_comparison(base_dir, as_of, horizons=horizon_list, primary_mode=primary_mode)
    prior_issues = load_prior_issue_codes(rep_dir, as_of)
    cfg = load_config() if notify_b else None
    ensure_dir(rep_dir)

    results: dict[int, dict[str, Any]] = {}
    for h, reason in due_horizons:
        df, meta_info = load_window_dataset(base_dir, as_of, window_days=h)
        min_n = override_n if override_n is not None else default_min_sample_for_horizon(h)
        analysis = analyze_biweekly_performance(
            df,
            meta_info,
            primary_mode=primary_mode,
            min_sample_n=min_n,
            horizon_comparison=comparison,
            base_dir=base_dir,
            prior_issue_counts=prior_issues,
        )
        report_path = rep_dir / f"periodic_review_{h}d_{as_of.isoformat()}.md"
        report_path.write_text(render_markdown_report(analysis), encoding="utf-8")
        print(f"[periodic_review | {as_of.isoformat()} | {h}d] Saved report: {report_path} ({reason})")

        tg_sent = False
        if notify_b:
            tg_msg = format_telegram_review_message(analysis)
            tg_sent = send_telegram_message(tg_msg, cfg=cfg)

        results[h] = {
            "ran": True,
            "horizon_days": h,
            "reason": reason,
            "report_path": str(report_path),
            "telegram_sent": tg_sent,
            "analysis": analysis,
        }

    return {
        "as_of_date": as_of.isoformat(),
        "ran_horizons": [h for h, _ in due_horizons],
        "skipped": skipped,
        "results": results,
    }


def run_biweekly_review(
    as_of_date_str: str | None = None,
    window_days: int = _DEFAULT_WINDOW_DAYS,
    min_gap_days: int = _DEFAULT_MIN_GAP_DAYS,
    min_sample_n: int = _DEFAULT_MIN_SAMPLE_N,
    primary_mode: str = "MAKER",
    force: bool = False,
    notify_telegram: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Backward-compatible single-horizon runner (default 14d)."""
    base_dir = base_dir if base_dir is not None else PROJECT_ROOT
    force_b = require_bool("force", force)
    notify_b = require_bool("notify_telegram", notify_telegram)
    win_days = require_strict_int("window_days", window_days, min_val=1)
    min_gap = require_strict_int("min_gap_days", min_gap_days, min_val=1)
    min_n = require_strict_int("min_sample_n", min_sample_n, min_val=1)
    as_of = _parse_iso_date(as_of_date_str, "as_of_date") if as_of_date_str else dt.datetime.now(UTC8).date()

    rep_dir = base_dir / "data" / "reports"
    should_run, reason = check_horizon_cadence(rep_dir, as_of, horizon_days=min_gap, force=force_b)
    if not should_run:
        print(f"[biweekly_review | {as_of.isoformat()}] {reason} -> skipped.")
        return {"ran": False, "reason": reason, "report_path": None, "analysis": None}

    df, meta_info = load_window_dataset(base_dir, as_of, window_days=win_days)
    comparison = build_multi_horizon_comparison(base_dir, as_of, horizons=DEFAULT_HORIZONS, primary_mode=primary_mode)
    prior_issues = load_prior_issue_codes(rep_dir, as_of)
    analysis = analyze_biweekly_performance(
        df,
        meta_info,
        primary_mode=primary_mode,
        min_sample_n=min_n,
        horizon_comparison=comparison,
        base_dir=base_dir,
        prior_issue_counts=prior_issues,
    )

    ensure_dir(rep_dir)
    report_path = rep_dir / f"periodic_review_{win_days}d_{as_of.isoformat()}.md"
    report_path.write_text(render_markdown_report(analysis), encoding="utf-8")
    print(f"[biweekly_review | {as_of.isoformat()}] Saved report: {report_path} ({reason})")

    tg_sent = False
    if notify_b:
        cfg = load_config()
        tg_msg = format_telegram_review_message(analysis)
        tg_sent = send_telegram_message(tg_msg, cfg=cfg)

    return {
        "ran": True,
        "reason": reason,
        "report_path": str(report_path),
        "telegram_sent": tg_sent,
        "analysis": analysis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-horizon (14/30/45/60d) quantitative review & mistake-prevention advisor (read-only)."
    )
    parser.add_argument("--as-of", default=None, help="Review anchor date YYYY-MM-DD (default: today UTC+8)")
    parser.add_argument(
        "--horizons",
        default="14,30,45,60",
        help="Comma-separated rolling horizon days (default: 14,30,45,60)",
    )
    parser.add_argument(
        "--min-sample-n",
        type=int,
        default=None,
        help="Optional global override for min filled trades (default: 14d:15, 30d:25, 45d:35, 60d:45)",
    )
    parser.add_argument("--primary-mode", default="MAKER", choices=["MAKER", "TAKER"])
    parser.add_argument("--force", action="store_true", help="Bypass cadence gates and generate selected horizons now")
    parser.add_argument("--no-telegram", action="store_true", help="Do not send Telegram notification")
    args = parser.parse_args()

    try:
        run_periodic_reviews(
            as_of_date_str=args.as_of,
            horizons=args.horizons,
            min_sample_n_override=args.min_sample_n,
            primary_mode=args.primary_mode,
            force=args.force,
            notify_telegram=not args.no_telegram,
        )
    except Exception as exc:
        if not args.no_telegram:
            notify_error("biweekly_review", str(exc))
        raise


if __name__ == "__main__":
    main()
