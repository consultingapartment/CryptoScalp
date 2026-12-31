import html
import os
import time
from typing import Any

import pandas as pd
import requests

from common import load_config, logger

# ======================================================================
# MODULE 6: TELEGRAM NOTIFIER (v3.2.4 — GitHub Actions Ready)
# Reads TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (and optional TELEGRAM_THREAD_ID)
# from environment variables / GitHub Secrets. Never crashes pipeline if unset.
# ======================================================================

MAX_TG_LEN = 3950


def _split_message(text: str, max_len: int = MAX_TG_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + 1
        if cur and cur_len + add_len > max_len:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    cfg: dict[str, Any] | None = None,
) -> bool:
    cfg = cfg or load_config()
    tg_cfg = cfg.get("telegram", {})
    if not tg_cfg.get("enabled", True):
        return False

    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    thread_id = (os.environ.get("TELEGRAM_THREAD_ID") or "").strip()

    if not token or not chat_id:
        logger.info("Telegram skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    timeout = int(tg_cfg.get("timeout_sec", 15))
    chunks = _split_message(text)

    for chunk in chunks:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        if thread_id.isdigit():
            payload["message_thread_id"] = int(thread_id)

        sent = False
        for attempt in range(1, 4):
            try:
                r = requests.post(url, json=payload, timeout=timeout)
                if r.status_code == 429:
                    retry_after = 2
                    try:
                        retry_after = int(r.json().get("parameters", {}).get("retry_after", 2))
                    except Exception:
                        pass
                    time.sleep(min(retry_after, 15))
                    continue
                r.raise_for_status()
                sent = True
                break
            except Exception as exc:
                logger.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
                if attempt < 3:
                    time.sleep(attempt)
        if not sent:
            return False
    return True


def format_0600_snapshot_message(
    date_str: str,
    df_tradable: pd.DataFrame,
    scan_dur_ms: int,
    total_stage2: int,
) -> str:
    esc = html.escape
    if df_tradable is None or df_tradable.empty:
        return (
            f"<b>[06:00 SNAPSHOT | {esc(date_str)}]</b>\n"
            f"Төлөв: <b>NO-TRADE</b> (Шүүлтэд тэнцсэн койн 0 / Stage2: {total_stage2})\n"
            f"Хугацаа: {scan_dur_ms}ms"
        )

    lines = [
        f"<b>[06:00 SNAPSHOT | {esc(date_str)} UTC+8]</b>",
        f"Тэнцсэн: <b>{len(df_tradable)}/{total_stage2}</b> | Scan: {scan_dur_ms}ms",
        "",
    ]
    for _, r in df_tradable.iterrows():
        star = "⭐ " if bool(r.get("is_top_candidate", False)) else "• "
        sym = esc(str(r["symbol"]))
        rv = float(r.get("rv_1h_cc_pct", 0.0))
        score = float(r.get("activity_score_norm", 0.0))
        dep_k = float(r.get("std_min_side_depth_usdt", 0.0)) / 1000.0
        fr = float(r.get("last_funding_rate_pct", 0.0))
        f_int = int(r.get("funding_interval_h", 8))
        lines.append(
            f"{star}<b>#{int(r['rank'])} {sym}</b> | Score:{score:.2f} | 1hRV:{rv:.2f}% | "
            f"Depth:${dep_k:.0f}k | FR:{fr:+.3f}%({f_int}h)"
        )
    lines.append("\n<i>⭐ = Primary кандидат (07:00–09:45 сигнал хянах)</i>")
    return "\n".join(lines)


def notify_0600_snapshot(
    date_str: str,
    df_tradable: pd.DataFrame,
    scan_dur_ms: int,
    total_stage2: int,
    cfg: dict[str, Any] | None = None,
) -> bool:
    cfg = cfg or load_config()
    if (df_tradable is None or df_tradable.empty) and not cfg.get("telegram", {}).get("notify_on_empty_snapshot", True):
        return False
    msg = format_0600_snapshot_message(date_str, df_tradable, scan_dur_ms, total_stage2)
    return send_telegram_message(msg, cfg=cfg)


def format_signals_message(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    esc = html.escape
    # Group MAKER/TAKER emitted from the same trigger event into one clean card
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["symbol"]), str(rec["setup_name"]), int(rec["trigger_bar_open_ms"]))
        grouped.setdefault(key, []).append(rec)

    lines = ["<b>[PAPER SIGNAL ALERT]</b>"]
    for (sym, setup, _), recs in grouped.items():
        first = recs[0]
        dec = str(first.get("decision", "NO_TRADE"))
        icon = "🟢" if dec == "LONG" else ("🔴" if dec == "SHORT" else "⚪")
        lines.append("")
        lines.append(f"{icon} <b>{esc(sym)} — {esc(dec)}</b> ({esc(setup)})")
        lines.append(f"Цаг (UB): {esc(str(first.get('check_time_ub', '')))}")
        lines.append(
            f"Bid/Ask: {first.get('live_bid')} / {first.get('live_ask')} "
            f"(Spread: {first.get('live_spread_pct')}% | Depth: ${float(first.get('live_std_min_depth_10bps_usdt') or 0):,.0f})"
        )
        if dec in ("LONG", "SHORT"):
            for r in recs:
                lines.append(
                    f"  • <b>{esc(str(r['execution_mode']))}</b>: Entry={r.get('entry_price')} | "
                    f"TP={r.get('tp_price')} | SL={r.get('sl_price')}"
                )
        else:
            lines.append(f"Шалтгаан: <code>{esc(str(first.get('no_trade_reason', '')))}</code>")
        meta = str(first.get("signal_meta") or "").strip()
        if meta:
            lines.append(f"Meta: <code>{esc(meta)}</code>")
    return "\n".join(lines)


def notify_signals(records: list[dict[str, Any]], cfg: dict[str, Any] | None = None) -> bool:
    if not records:
        return False
    cfg = cfg or load_config()
    notify_no_trade = bool(cfg.get("telegram", {}).get("notify_on_no_trade_signals", True))
    filtered = [r for r in records if notify_no_trade or str(r.get("decision")) in ("LONG", "SHORT")]
    if not filtered:
        return False
    msg = format_signals_message(filtered)
    return send_telegram_message(msg, cfg=cfg)


def format_1005_report_message(
    date_str: str,
    report_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cum_df: pd.DataFrame | None = None,
) -> str:
    esc = html.escape
    lines = [f"<b>[10:05 DAILY REPORT | {esc(date_str)} UTC+8]</b>"]

    if report_df is None or report_df.empty:
        lines.append("Өнөөдрийн 06:00 snapshot хоосон байсан (NO-TRADE өдөр).")
    else:
        n_total = len(report_df)
        n_ok = int((~report_df["incomplete_data"].astype(bool)).sum()) if "incomplete_data" in report_df.columns else 0
        lines.append(f"Цуглуулсан койн: <b>{n_total}</b> | Бүрэн 1m+5m: <b>{n_ok}/{n_total}</b>")
        top_rep = report_df.head(5)
        for _, r in top_rep.iterrows():
            sym = esc(str(r["symbol"]))
            ret = r.get("sess_ret_pct")
            rng = r.get("sess_rng_pct")
            fr08 = r.get("fr_0800_pct")
            ret_s = f"{float(ret):+.2f}%" if pd.notna(ret) else "N/A"
            rng_s = f"{float(rng):.2f}%" if pd.notna(rng) else "N/A"
            fr_s = f"{float(fr08):+.3f}%" if pd.notna(fr08) else "N/A"
            lines.append(f"• <b>{sym}</b>: Ret {ret_s} | Rng {rng_s} | FR08 {fr_s} ({esc(str(r.get('data_status', '')))})")

    lines.append("")
    if eval_df is None or eval_df.empty:
        lines.append("Өнөөдрийн paper сигнал: <b>0</b>")
    else:
        att = eval_df[eval_df["decision"].isin(["LONG", "SHORT"])]
        filled = att[att["fn_filled"] == True] if not att.empty else pd.DataFrame()
        fn_pnl_sum = float(filled["fn_net_pnl_5x_usdt"].sum()) if (not filled.empty and "fn_net_pnl_5x_usdt" in filled.columns) else 0.0
        lines.append(
            f"Paper сигнал: <b>{len(eval_df)}</b> | Attempted: <b>{len(att)}</b> | "
            f"FN Filled: <b>{len(filled)}</b> | FN Net PnL: <b>${fn_pnl_sum:+.2f}</b>"
        )
        for _, tr in att.head(6).iterrows():
            sym = esc(str(tr["symbol"]))
            mode = esc(str(tr["execution_mode"]))
            st = esc(str(tr["exit_status"]))
            pnl_u = tr.get("net_unlevered_pct")
            pnl_s = f"{float(pnl_u):+.2f}%" if pd.notna(pnl_u) else "0.00%"
            lines.append(f"  • {sym} [{mode}] {esc(str(tr['decision']))}: {st} ({pnl_s})")

    if cum_df is not None and not cum_df.empty:
        lines.append("")
        lines.append("<b>Хуримтлагдсан дүн (All Days):</b>")
        for _, cr in cum_df.iterrows():
            lines.append(
                f"• {esc(str(cr['setup_name']))} [{esc(str(cr['execution_mode']))}]: "
                f"Att={int(cr['attempted'])} | Fill={float(cr['proxy_fill_rate_pct']):.1f}% | "
                f"Win={float(cr['win_rate_pct']):.1f}% | FN=${float(cr.get('fn_sum_pnl_5x_usdt', 0.0)):+.2f}"
            )
    return "\n".join(lines)


def notify_1005_report(
    date_str: str,
    report_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cum_df: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> bool:
    msg = format_1005_report_message(date_str, report_df, eval_df, cum_df)
    return send_telegram_message(msg, cfg=cfg)


def notify_error(stage: str, error_msg: str, cfg: dict[str, Any] | None = None) -> bool:
    esc = html.escape
    msg = (
        f"🚨 <b>[TRADING BOT ERROR | {esc(stage)}]</b>\n"
        f"<code>{esc(error_msg[:1500])}</code>"
    )
    return send_telegram_message(msg, cfg=cfg)
