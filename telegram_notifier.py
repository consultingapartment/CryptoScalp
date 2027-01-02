import html
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from common import load_config, logger

# ======================================================================
# MODULE 6: TELEGRAM NOTIFIER (v3.2.6 Stable — Audit-Hardened Decision Card)
# Reads TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (and optional TELEGRAM_THREAD_ID)
# from environment variables / GitHub Secrets. Never crashes pipeline if unset.
# All boolean configuration flags validated strictly via _require_bool(),
# and DataFrame/CSV boolean fields parsed safely via _parse_csv_bool().
# ======================================================================

MAX_TG_LEN = 3950


def _require_bool(name: str, value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_csv_bool(value: Any, default: bool = False) -> bool:
    """Safely parse boolean flags read from CSV/DataFrame (handles 'False'/'false'/'0'/NaN properly)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return default
    try:
        res = pd.isna(value)
        if isinstance(res, (bool, np.bool_)) and bool(res):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return bool(value) if np.isfinite(value) else default
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"true", "1", "yes", "y", "t"}:
            return True
        if s in {"false", "0", "no", "n", "f", ""}:
            return False
    return default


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


def _parse_meta_kv(signal_meta: str | None) -> dict[str, str]:
    kv: dict[str, str] = {}
    if not signal_meta:
        return kv
    for part in str(signal_meta).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    cfg: dict[str, Any] | None = None,
) -> bool:
    cfg = cfg or load_config()
    tg_cfg = cfg.get("telegram", {})
    if not _require_bool("telegram.enabled", tg_cfg.get("enabled", True)):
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
        star = "⭐ " if _parse_csv_bool(r.get("is_top_candidate", False)) else "• "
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
    tg_cfg = cfg.get("telegram", {})
    _require_bool("telegram.enabled", tg_cfg.get("enabled", True))
    notify_empty = _require_bool(
        "telegram.notify_on_empty_snapshot",
        tg_cfg.get("notify_on_empty_snapshot", True),
    )
    if (df_tradable is None or df_tradable.empty) and not notify_empty:
        return False
    msg = format_0600_snapshot_message(date_str, df_tradable, scan_dur_ms, total_stage2)
    return send_telegram_message(msg, cfg=cfg)


def format_signals_message(
    records: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> str:
    if not records:
        return ""
    esc = html.escape
    tg_cfg = (cfg or {}).get("telegram", {})
    risk_usd = float(tg_cfg.get("risk_usd_per_trade", 10.0))
    disp_lev = int(tg_cfg.get("display_leverage", 10))

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["symbol"]), str(rec["setup_name"]), int(rec["trigger_bar_open_ms"]))
        grouped.setdefault(key, []).append(rec)

    lines = ["<b>[PAPER SIGNAL ALERT]</b>"]
    for (sym, setup, _), recs in grouped.items():
        first = recs[0]
        dec = str(first.get("decision", "NO_TRADE"))
        icon = "🟢" if dec == "LONG" else ("🔴" if dec == "SHORT" else "⚪")
        meta = str(first.get("signal_meta") or "").strip()
        kv = _parse_meta_kv(meta)

        lines.append("")
        lines.append(f"{icon} <b>{esc(sym)} — {esc(dec)}</b> ({esc(setup)})")
        lines.append(f"Цаг (UB): {esc(str(first.get('check_time_ub', '')))}")

        if "move1h" in kv:
            move_lbl = "1ц доодоос" if dec == "LONG" else "1ц дээдээс"
            st_x = kv.get("stretch_x", "0")
            lines.append(
                f"Үнэ: {first.get('live_bid')} / {first.get('live_ask')} · "
                f"{move_lbl} {esc(kv['move1h'])} ({esc(st_x)}x RV)"
            )
            if kv.get("stretched") == "1":
                lines.append("🚩 <b>Хөдөлгөөн аль хэдийн сунасан — хөөж орох эрсдэлтэй!</b>")
            lines.append(
                f"Ликвид: Spread {first.get('live_spread_pct')}% | "
                f"Depth ${float(first.get('live_std_min_depth_10bps_usdt') or 0):,.0f}"
            )
        else:
            lines.append(
                f"Bid/Ask: {first.get('live_bid')} / {first.get('live_ask')} "
                f"(Spread: {first.get('live_spread_pct')}% | Depth: ${float(first.get('live_std_min_depth_10bps_usdt') or 0):,.0f})"
            )

        if "mtf" in kv:
            ma_tag = kv.get("ma_tag", "")
            mtf_score = kv.get("mtf_score", "")
            tag_icon = "🟢" if ma_tag == "TREND_ALIGNED" else ("🟡" if ma_tag == "COUNTER_TREND" else "⚪")
            lines.append(f"📊 <code>{esc(kv['mtf'])}</code> · {tag_icon} <b>{esc(ma_tag)}</b> ({esc(mtf_score)})")
            if ma_tag == "COUNTER_TREND":
                lines.append("💡 <i>Том цагийн эсрэг — хэмжээгээ 50% багасга эсвэл алгас</i>")

        if dec in ("LONG", "SHORT"):
            if "pb_zone" in kv:
                lines.append(
                    f"📐 <b>Pullback бүс (төлөвлөх):</b> <code>{esc(kv['pb_zone'])}</code> "
                    f"<i>(хүрэхгүй бол хөөхгүй)</i>"
                )
            for r in recs:
                lines.append(
                    f"  • <b>{esc(str(r['execution_mode']))}</b>: Entry={r.get('entry_price')} | "
                    f"TP={r.get('tp_price')} | SL={r.get('sl_price')}"
                )
            sl_pct = first.get("sl_pct")
            tp_pct = first.get("tp_pct")
            if sl_pct is not None and float(sl_pct) > 0:
                sl_f = float(sl_pct)
                tp_f = float(tp_pct) if tp_pct is not None else 0.0
                eff_risk = risk_usd * 0.5 if kv.get("ma_tag") == "COUNTER_TREND" else risk_usd
                pos_usd = eff_risk / (sl_f / 100.0)
                margin_usd = pos_usd / max(disp_lev, 1)
                sl_src = str(kv.get("sl_src", ""))
                if sl_src == "RISK_CAPPED_NOT_STRUCTURAL" or kv.get("sl_clamped") == "1":
                    raw_s = kv.get("raw_sl_pct", "?")
                    sl_src_lbl = f"⚠️ Risk-capped SL (swing {esc(raw_s)}-аас дотор)"
                elif sl_src.startswith("struct"):
                    sl_src_lbl = "Структурын SL"
                else:
                    sl_src_lbl = "Тогтмол SL"
                lines.append(
                    f"🛑 {sl_src_lbl} {sl_f:.2f}% (TP {tp_f:.2f}%) · "
                    f"<b>Risk ${eff_risk:.0f} → Позиц ${pos_usd:,.0f}</b> ({disp_lev}x маржин ${margin_usd:,.0f})"
                )
        else:
            lines.append(f"Шалтгаан: <code>{esc(str(first.get('no_trade_reason', '')))}</code>")

        if "paper_n" in kv:
            n_att = int(kv.get("paper_n", "0"))
            low_note = " — өгөгдөл бага" if kv.get("paper_low") == "1" else ""
            if n_att == 0:
                lines.append(f"📈 Paper ({esc(setup)}): n=0 — шинэ түүвэр (туршилтын шат)")
            else:
                lines.append(
                    f"📈 Paper ({esc(setup)}, n={n_att}): Fill {esc(kv.get('paper_fill', '0'))}% · "
                    f"Win {esc(kv.get('paper_win', '0'))}% · FN ${esc(kv.get('paper_pnl', '0'))}{low_note}"
                )

        if "cand_vol" in kv or "mkt_vol" in kv:
            vol_key = kv.get("cand_vol", kv.get("mkt_vol", "NA"))
            rv_val = kv.get("candidate_avg_rv", kv.get("mkt_rv", "0%"))
            vol_map = {"HIGH": "хэлбэлзэл өндөр", "MED": "хэлбэлзэл дунд", "LOW": "нам гүм", "NA": "тодорхойгүй"}
            btc_map = {"BULL": "BTC 1H↑", "BEAR": "BTC 1H↓", "NEUTRAL": "BTC 1H→", "NA": "BTC N/A"}
            v_txt = vol_map.get(vol_key, "тодорхойгүй")
            b_txt = btc_map.get(kv.get("btc1h", "NA"), "BTC N/A")
            lines.append(f"🌐 <i>Кандидатуудын дэглэм: {v_txt} (avg RV {esc(rv_val)}) · {b_txt}</i>")

        if meta:
            if "mtf" in kv:
                skip_keys = {
                    "ma_tag", "mtf", "mtf_score", "tf15", "ma5_pos", "ma5",
                    "pb_zone", "sl_src", "raw_sl_pct", "sl_clamped",
                    "move1h", "stretch_x", "stretched",
                    "paper_n", "paper_fill", "paper_win", "paper_pnl", "paper_low",
                    "cand_vol", "candidate_avg_rv", "mkt_vol", "mkt_rv", "btc1h",
                }
                short_parts = [
                    p.strip() for p in meta.split(";")
                    if "=" not in p or p.split("=", 1)[0].strip() not in skip_keys
                ]
                if short_parts:
                    lines.append(f"Meta: <code>{esc(';'.join(short_parts))}</code>")
            else:
                lines.append(f"Meta: <code>{esc(meta)}</code>")
    return "\n".join(lines)


def notify_signals(records: list[dict[str, Any]], cfg: dict[str, Any] | None = None) -> bool:
    if not records:
        return False
    cfg = cfg or load_config()
    tg_cfg = cfg.get("telegram", {})
    _require_bool("telegram.enabled", tg_cfg.get("enabled", True))
    notify_no_trade = _require_bool(
        "telegram.notify_on_no_trade_signals",
        tg_cfg.get("notify_on_no_trade_signals", False),
    )
    filtered = [r for r in records if notify_no_trade or str(r.get("decision")) in ("LONG", "SHORT")]
    if not filtered:
        return False
    msg = format_signals_message(filtered, cfg=cfg)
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
        if "incomplete_data" in report_df.columns:
            inc_mask = report_df["incomplete_data"].map(lambda v: _parse_csv_bool(v, default=False))
            n_ok = int((~inc_mask).sum())
        else:
            n_ok = 0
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
        if not att.empty and "fn_filled" in att.columns:
            filled_mask = att["fn_filled"].map(lambda v: _parse_csv_bool(v, default=False))
            filled = att[filled_mask]
        else:
            filled = pd.DataFrame()
        fn_pnl_sum = float(filled["fn_net_pnl_5x_usdt"].sum()) if (not filled.empty and "fn_net_pnl_5x_usdt" in filled.columns) else 0.0
        lines.append(
            f"Paper сигнал: <b>{len(eval_df)}</b> | Attempted: <b>{len(att)}</b> | "
            f"FN Filled: <b>{len(filled)}</b> | FN Net PnL: <b>${fn_pnl_sum:+.2f}</b>"
        )
        for _, tr in att.head(12).iterrows():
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
