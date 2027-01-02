import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import biweekly_review


def _write_day_files(base: Path, date_str: str, trades: list[dict]) -> None:
    sig_dir = base / "data" / "signals"
    rep_dir = base / "data" / "reports"
    sig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    sig_rows = []
    ev_rows = []
    for i, tr in enumerate(trades):
        trig_ms = tr.get("trigger_ms", 1798800000000 + i * 300_000)
        skey = f"{tr['symbol']}|{tr['setup_name']}|{trig_ms}|{tr['execution_mode']}"
        sig_rows.append({
            "signal_id": f"{date_str}_{i}",
            "signal_key": skey,
            "signal_date": date_str,
            "check_time_ub": f"{date_str} {tr.get('slot', '08:05:00')}",
            "signal_time_ms": tr.get("signal_time_ms", trig_ms),
            "execution_proxy_time_ms": tr.get("execution_proxy_time_ms", trig_ms),
            "symbol": tr["symbol"],
            "setup_name": tr["setup_name"],
            "requested_side": tr.get("requested_side", tr["decision"] if tr["decision"] in ("LONG", "SHORT") else "LONG"),
            "execution_mode": tr["execution_mode"],
            "decision": tr["decision"],
            "live_bid": tr.get("live_bid", 100.0),
            "live_ask": tr.get("live_ask", 100.02),
            "live_mid": tr.get("live_mid", 100.01),
            "tp_pct": tr.get("tp_pct", 1.0),
            "sl_pct": tr.get("sl_pct", 0.65),
            "planned_hold_min": tr.get("planned_hold_min", 20),
            "no_trade_reason": tr.get("no_trade_reason", ""),
            "signal_meta": tr.get("signal_meta", ""),
        })
        ev_rows.append({
            "signal_id": f"{date_str}_{i}",
            "signal_key": skey,
            "date": date_str,
            "symbol": tr["symbol"],
            "setup_name": tr["setup_name"],
            "execution_mode": tr["execution_mode"],
            "decision": tr["decision"],
            "signal_time_ms": tr.get("signal_time_ms", trig_ms),
            "execution_proxy_time_ms": tr.get("execution_proxy_time_ms", trig_ms),
            "exit_time_utc_ms": tr.get("exit_time_utc_ms", trig_ms + 300_000),
            "entry_price": tr.get("entry_price", 100.0),
            "tp_price": tr.get("tp_price", 101.0),
            "sl_price": tr.get("sl_price", 99.35),
            "planned_hold_min": tr.get("planned_hold_min", 20),
            "fill_status": tr.get("fill_status", "PROXY_FILLED" if tr.get("fn_filled", True) else "UNFILLED_MAKER"),
            "exit_status": tr.get("exit_status", "TP_PROXY_FILLED" if tr.get("net_unlevered_pct", 0) > 0 else "SL"),
            "fn_filled": tr.get("fn_filled", True),
            "ambiguous_fill_bar": tr.get("ambiguous_fill_bar", False),
            "mae_confirmed_pct": tr.get("mae_confirmed_pct", 0.25),
            "mae_pct": tr.get("mae_pct", 0.25),
            "net_unlevered_pct": tr.get("net_unlevered_pct", 0.8),
            "fn_net_pnl_5x_usdt": tr.get("fn_net_pnl_5x_usdt", 80.0),
        })

    pd.DataFrame(sig_rows).to_csv(sig_dir / f"paper_signals_{date_str}.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(rep_dir / f"eval_trades_{date_str}.csv", index=False)


def _write_1m_klines(base: Path, date_str: str, symbol: str, start_ms: int, bars_ohlc: list[tuple[float, float, float, float]]) -> None:
    k1_dir = base / "data" / "klines_1m"
    k1_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (o, h, l, c) in enumerate(bars_ohlc):
        om = start_ms + i * 60_000
        rows.append({
            "date": date_str,
            "symbol": symbol,
            "interval": "1m",
            "open_time_utc_ms": om,
            "close_time_utc_ms": om + 59_999,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume_usdt": 100_000.0,
        })
    fp = k1_dir / f"klines_1m_{date_str}.csv"
    df_new = pd.DataFrame(rows)
    if fp.exists():
        df_old = pd.read_csv(fp)
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(fp, index=False)


class TestBiweeklyReview(unittest.TestCase):
    def test_01_multi_horizon_cadence_14_30_45_60_days(self):
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "data" / "reports"
            rep.mkdir(parents=True)
            (rep / "eval_trades_2027-01-03.csv").write_text("a\n1\n", encoding="utf-8")

            for h in (14, 30, 45, 60):
                self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 1, 15), h)[0])

            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 1, 16), 14)[0])
            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 1, 16), 30)[0])
            (rep / "periodic_review_14d_2027-01-16.md").write_text("# 14d\n", encoding="utf-8")

            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 1, 30), 14)[0])
            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 1, 30), 30)[0])
            (rep / "periodic_review_14d_2027-01-30.md").write_text("# 14d\n", encoding="utf-8")

            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 2, 1), 14)[0])
            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 2, 1), 30)[0])
            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 2, 1), 45)[0])
            (rep / "periodic_review_30d_2027-02-01.md").write_text("# 30d\n", encoding="utf-8")

            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 2, 16), 45)[0])
            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 2, 16), 60)[0])
            (rep / "periodic_review_45d_2027-02-16.md").write_text("# 45d\n", encoding="utf-8")

            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 3, 3), 30)[0])
            self.assertTrue(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 3, 3), 60)[0])
            self.assertFalse(biweekly_review.check_horizon_cadence(rep, dt.date(2027, 3, 3), 45)[0])

            with self.assertRaises(ValueError):
                biweekly_review.check_horizon_cadence(rep, dt.date(2027, 3, 3), 14, force="false")

    def test_02_parse_horizons_and_scaled_min_sample_thresholds(self):
        self.assertEqual(biweekly_review.parse_horizons("60,14,45,30,14"), [14, 30, 45, 60])
        self.assertEqual(biweekly_review.default_min_sample_for_horizon(14), 15)
        self.assertEqual(biweekly_review.default_min_sample_for_horizon(30), 25)
        self.assertEqual(biweekly_review.default_min_sample_for_horizon(45), 35)
        self.assertEqual(biweekly_review.default_min_sample_for_horizon(60), 45)
        for bad in ("", "14,0", "14.5", "abc", [True]):
            with self.assertRaises(ValueError):
                biweekly_review.parse_horizons(bad)

    def test_03_low_sample_overfitting_guard_holds_config_changes(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            trades = [
                {
                    "symbol": "ZECUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "fn_filled": True,
                    "net_unlevered_pct": -0.60,
                    "fn_net_pnl_5x_usdt": -60.0,
                    "signal_meta": "ma_tag=COUNTER_TREND;stretched=1;sl_src=RISK_CAPPED_NOT_STRUCTURAL;btc1h=BEAR",
                }
                for _ in range(5)
            ]
            _write_day_files(base, "2027-01-10", trades)
            df, meta = biweekly_review.load_window_dataset(base, dt.date(2027, 1, 16), window_days=14)
            analysis = biweekly_review.analyze_biweekly_performance(df, meta, primary_mode="MAKER", min_sample_n=15)
            cats = [r["category"] for r in analysis["recommendations"]]
            self.assertIn("SAMPLE_SIZE", cats)
            self.assertNotIn("MA_FILTER", cats)

    def test_04_csv_string_false_and_no_maker_taker_double_counting(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _write_day_files(
                base,
                "2027-01-10",
                [
                    {
                        "symbol": "NEARUSDT",
                        "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                        "trigger_ms": 1798800000000,
                        "execution_mode": "MAKER",
                        "decision": "LONG",
                        "fn_filled": "False",
                        "fill_status": "UNFILLED_MAKER",
                        "exit_status": "UNFILLED_MAKER",
                        "net_unlevered_pct": 0.0,
                        "fn_net_pnl_5x_usdt": 0.0,
                        "signal_meta": "ma_tag=TREND_ALIGNED;stretched=0;sl_src=struct_5bar;btc1h=BULL",
                    },
                    {
                        "symbol": "NEARUSDT",
                        "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                        "trigger_ms": 1798800000000,
                        "execution_mode": "TAKER",
                        "decision": "LONG",
                        "fn_filled": "True",
                        "fill_status": "TAKER_FILLED",
                        "exit_status": "TP_PROXY_FILLED",
                        "net_unlevered_pct": 0.90,
                        "fn_net_pnl_5x_usdt": 90.0,
                        "signal_meta": "ma_tag=TREND_ALIGNED;stretched=0;sl_src=struct_5bar;btc1h=BULL",
                    },
                ],
            )
            df, meta = biweekly_review.load_window_dataset(base, dt.date(2027, 1, 16), window_days=14)
            analysis = biweekly_review.analyze_biweekly_performance(df, meta, primary_mode="MAKER", min_sample_n=15)
            self.assertEqual(analysis["overall_by_mode"]["MAKER"]["filled"], 0)
            self.assertEqual(analysis["overall_by_mode"]["TAKER"]["filled"], 1)
            self.assertEqual(analysis["ab_slices"]["ma_tag"]["TREND_ALIGNED"]["attempted"], 1)

    def test_05_missed_unfilled_maker_vs_taker_detected_and_ranked(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            trades = []
            for i in range(8):
                tms = 1798800000000 + i * 300_000
                trades.append({
                    "symbol": "ZECUSDT",
                    "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                    "trigger_ms": tms,
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "fn_filled": False,
                    "fill_status": "UNFILLED_MAKER",
                    "exit_status": "UNFILLED_MAKER",
                    "net_unlevered_pct": 0.0,
                    "fn_net_pnl_5x_usdt": 0.0,
                })
                trades.append({
                    "symbol": "ZECUSDT",
                    "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                    "trigger_ms": tms,
                    "execution_mode": "TAKER",
                    "decision": "LONG",
                    "fn_filled": True,
                    "fill_status": "TAKER_FILLED",
                    "exit_status": "TP_PROXY_FILLED",
                    "net_unlevered_pct": +0.80,
                    "fn_net_pnl_5x_usdt": +80.0,
                })
            _write_day_files(base, "2027-01-12", trades)
            df, meta = biweekly_review.load_window_dataset(base, dt.date(2027, 1, 16), window_days=14)
            analysis = biweekly_review.analyze_biweekly_performance(df, meta, primary_mode="MAKER", min_sample_n=15, base_dir=base)
            um = analysis["missed_opportunities"]["unfilled_maker"]
            self.assertEqual(um["paired_unfilled_count"], 8)
            self.assertEqual(um["taker_win_count"], 8)
            self.assertEqual(um["missed_net_pnl_5x_usdt"], 640.0)
            self.assertIn("MISSED_UNFILLED_MAKER", {r["category"] for r in analysis["recommendations"]})
            self.assertEqual(analysis["loss_and_missed_ledger"][0]["code"], "MISSED_UNFILLED_MAKER")

    def test_06_no_trade_counterfactual_separates_over_tight_vs_protective_gates(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            t0 = int(dt.datetime.fromisoformat("2027-01-12T08:00:00+08:00").timestamp() * 1000)
            _write_1m_klines(base, "2027-01-12", "GOODUSDT", t0, [(100.0, 101.5, 99.9, 101.2) for _ in range(25)])
            _write_1m_klines(base, "2027-01-12", "BADUSDT", t0, [(100.0, 100.1, 98.5, 98.7) for _ in range(25)])

            trades = []
            for i in range(8):
                trades.append({
                    "symbol": "GOODUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "trigger_ms": t0 + i * 60_000,
                    "signal_time_ms": t0 + i * 60_000,
                    "execution_proxy_time_ms": t0 + i * 60_000,
                    "execution_mode": "MAKER",
                    "decision": "NO_TRADE",
                    "requested_side": "LONG",
                    "fn_filled": False,
                    "fill_status": "NO_TRADE",
                    "exit_status": "NO_TRADE",
                    "no_trade_reason": "spread_high(0.06%)",
                    "tp_pct": 1.0,
                    "sl_pct": 0.65,
                })
            for i in range(8):
                trades.append({
                    "symbol": "BADUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "trigger_ms": t0 + i * 60_000,
                    "signal_time_ms": t0 + i * 60_000,
                    "execution_proxy_time_ms": t0 + i * 60_000,
                    "execution_mode": "MAKER",
                    "decision": "NO_TRADE",
                    "requested_side": "LONG",
                    "fn_filled": False,
                    "fill_status": "NO_TRADE",
                    "exit_status": "NO_TRADE",
                    "no_trade_reason": "std_depth_thin($20,000)",
                    "tp_pct": 1.0,
                    "sl_pct": 0.65,
                })
            _write_day_files(base, "2027-01-12", trades)
            df, meta = biweekly_review.load_window_dataset(base, dt.date(2027, 1, 16), window_days=14)
            analysis = biweekly_review.analyze_biweekly_performance(df, meta, primary_mode="MAKER", min_sample_n=15, base_dir=base)
            nt_cf = analysis["missed_opportunities"]["no_trade_cf"]
            self.assertEqual(nt_cf["by_reason"]["spread_high"]["verdict"], "TOO_STRICT_MISSED_PROFIT")
            self.assertEqual(nt_cf["by_reason"]["std_depth_thin"]["verdict"], "PROTECTIVE_SAVED_LOSS")
            self.assertIn("MISSED_OVER_TIGHT_GATE", {r["category"] for r in analysis["recommendations"]})

    def test_07_stop_hunt_sl_and_early_timeout_detected_from_post_exit_klines(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            t0 = int(dt.datetime.fromisoformat("2027-01-12T08:00:00+08:00").timestamp() * 1000)
            # bar[0] (t0): dips 0.15% below SL (99.35 -> 99.20); bar[1+] (t0+60s): rallies to TP (101.30 >= 101.0)
            bars = [(99.30, 99.40, 99.20, 99.35)] + [(99.50, 101.30, 99.45, 101.10) for _ in range(40)]
            _write_1m_klines(base, "2027-01-12", "ZECUSDT", t0, bars)

            trades = []
            # 10 SL exits closed at t0 - 1ms -> bar[0] at t0 is the very first post-SL bar!
            for i in range(10):
                trades.append({
                    "symbol": "ZECUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "trigger_ms": t0 - 300_000 + i * 1_000,
                    "exit_time_utc_ms": t0 - 1,
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "entry_price": 100.0,
                    "tp_price": 101.0,
                    "sl_price": 99.35,
                    "fn_filled": True,
                    "exit_status": "SL",
                    "net_unlevered_pct": -0.65,
                    "fn_net_pnl_5x_usdt": -65.0,
                })
            # 8 TIMEOUT exits closed at t0 + 59_999 -> bar[1] at t0 + 60_000 hits TP before SL=99.0!
            for i in range(8):
                trades.append({
                    "symbol": "ZECUSDT",
                    "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                    "trigger_ms": t0 - 600_000 + i * 1_000,
                    "exit_time_utc_ms": t0 + 59_999,
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "entry_price": 100.0,
                    "tp_price": 101.0,
                    "sl_price": 99.0,
                    "fn_filled": True,
                    "exit_status": "TIMEOUT",
                    "net_unlevered_pct": +0.10,
                    "fn_net_pnl_5x_usdt": +10.0,
                })
            _write_day_files(base, "2027-01-12", trades)
            df, meta = biweekly_review.load_window_dataset(base, dt.date(2027, 1, 16), window_days=14)
            analysis = biweekly_review.analyze_biweekly_performance(df, meta, primary_mode="MAKER", min_sample_n=15, base_dir=base)
            sh = analysis["missed_opportunities"]["stop_hunt_sl"]
            et = analysis["missed_opportunities"]["early_timeout"]
            self.assertEqual(sh["stop_hunt_count"], 10)
            self.assertEqual(sh["stop_hunt_rate_pct"], 100.0)
            self.assertAlmostEqual(sh["median_overshoot_beyond_sl_pct"], 0.15, places=2)
            self.assertEqual(et["reached_tp_after_timeout"], 8)
            self.assertEqual(et["early_timeout_rate_pct"], 100.0)
            cats = {r["category"] for r in analysis["recommendations"]}
            self.assertIn("STOP_HUNT_SL", cats)
            self.assertIn("EARLY_TIMEOUT", cats)

    def test_08_scanner_missed_movers_and_recurring_mistake_prevention_tag(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            rep_dir = base / "data" / "reports"
            snap_dir = base / "data" / "snapshots"
            rep_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            for day_i in range(8):
                d_str = (dt.date(2027, 1, 5) + dt.timedelta(days=day_i)).isoformat()
                pd.DataFrame([
                    {"date": d_str, "symbol": "PRIMUSDT", "top_candidate": True, "sess_rng_pct": 2.0},
                    {"date": d_str, "symbol": "ROCKETUSDT", "top_candidate": False, "sess_rng_pct": 6.0},
                ]).to_csv(rep_dir / f"report_{d_str}.csv", index=False)
                pd.DataFrame([
                    {"symbol": "ROCKETUSDT", "pos_in_range_pct": 95.0, "last_funding_rate_pct": 0.01},
                ]).to_csv(snap_dir / f"snapshot_{d_str}.csv", index=False)

            (rep_dir / "periodic_review_14d_2027-01-01.md").write_text(
                "# Old review\n<!-- ISSUE_CODES: SCANNER_MISSED_MOVERS -->\n",
                encoding="utf-8",
            )
            _write_day_files(base, "2027-01-12", [{
                "symbol": "PRIMUSDT", "setup_name": "MA_PULLBACK_REJECTION",
                "execution_mode": "MAKER", "decision": "LONG", "fn_filled": True,
                "net_unlevered_pct": 0.5, "fn_net_pnl_5x_usdt": 50.0,
            }])

            res = biweekly_review.run_periodic_reviews(
                as_of_date_str="2027-01-16",
                horizons="14",
                force=True,
                notify_telegram=False,
                base_dir=base,
            )
            analysis = res["results"][14]["analysis"]
            sc_m = analysis["missed_opportunities"]["scanner_missed_movers"]
            self.assertEqual(sc_m["days_with_bigger_non_primary"], 8)
            self.assertEqual(sc_m["exclusion_causes"]["primary_range_pos_gate"], 8)
            self.assertIn("SCANNER_MISSED_MOVERS", analysis["recurring_issue_codes"])
            rec_sc = next(r for r in analysis["recommendations"] if r["category"] == "SCANNER_MISSED_MOVERS")
            self.assertTrue(rec_sc["recurring"])
            self.assertEqual(rec_sc["priority"], "HIGH")
            self.assertIn("ДАВТАГДСАН", rec_sc["title"])
            md_txt = Path(res["results"][14]["report_path"]).read_text(encoding="utf-8")
            self.assertIn("<!-- ISSUE_CODES:", md_txt)
            self.assertIn("SCANNER_MISSED_MOVERS", md_txt)

    def test_09_regime_drift_and_60d_live_scaling_readiness(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            win_trades = [
                {
                    "symbol": "ZECUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "fn_filled": True,
                    "exit_status": "TP_PROXY_FILLED",
                    "net_unlevered_pct": +1.00,
                    "fn_net_pnl_5x_usdt": +100.0,
                    "signal_meta": "ma_tag=TREND_ALIGNED;stretched=0;sl_src=struct_5bar;btc1h=BULL",
                }
                for _ in range(50)
            ]
            lose_trades = [
                {
                    "symbol": "ZECUSDT",
                    "setup_name": "MA_PULLBACK_REJECTION",
                    "execution_mode": "MAKER",
                    "decision": "LONG",
                    "fn_filled": True,
                    "exit_status": "SL",
                    "net_unlevered_pct": -0.50,
                    "fn_net_pnl_5x_usdt": -50.0,
                    "signal_meta": "ma_tag=TREND_ALIGNED;stretched=0;sl_src=struct_5bar;btc1h=BULL",
                }
                for _ in range(12)
            ]
            _write_day_files(base, "2027-01-03", win_trades)
            _write_day_files(base, "2027-02-25", lose_trades)

            sent_msgs: list[str] = []
            with mock.patch.object(
                biweekly_review,
                "send_telegram_message",
                side_effect=lambda txt, cfg=None: (sent_msgs.append(txt), True)[1],
            ), mock.patch.object(biweekly_review, "load_config", return_value={"telegram": {"enabled": True}}):
                res = biweekly_review.run_periodic_reviews(
                    as_of_date_str="2027-03-03",
                    horizons="14,30,45,60",
                    force=False,
                    notify_telegram=True,
                    base_dir=base,
                )

            self.assertEqual(res["ran_horizons"], [14, 30, 45, 60])
            self.assertEqual(len(sent_msgs), 4)
            cats_60 = {r["category"] for r in res["results"][60]["analysis"]["recommendations"]}
            self.assertIn("REGIME_DRIFT", cats_60)
            self.assertIn("LIVE_SCALING_READY", cats_60)


if __name__ == "__main__":
    unittest.main()
