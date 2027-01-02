import datetime as dt
import inspect
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import ma_context
import pre_entry_gate
import signal_generator
import telegram_notifier


def _mk_bars(start_px: float, step: float, n: int, t0_ms: int, interval_ms: int = 300_000, buy_pct: float = 55.0):
    out = []
    px = start_px
    for i in range(n):
        o = px
        c = px + step
        h = max(o, c) + abs(step) * 0.4
        l = min(o, c) - abs(step) * 0.4
        ot = t0_ms + i * interval_ms
        ct = ot + interval_ms - 1
        vol = 100.0
        qvol = vol * c
        buy_base = vol * (buy_pct / 100.0)
        out.append([ot, o, h, l, c, vol, ct, qvol, 50, buy_base, qvol * (buy_pct / 100.0), "0"])
        px = c
    return out


class TestMaSignalIntegration(unittest.TestCase):
    def test_module_interface_signatures_locked(self):
        self.assertTrue(hasattr(ma_context, "DEFAULT_CUMULATIVE_SUMMARY_FILENAME"))
        self.assertIn("server_ms", inspect.signature(ma_context.evaluate_ma_context).parameters)
        self.assertIn("server_ms", inspect.signature(ma_context.compute_trade_plan).parameters)
        self.assertIn("server_ms", inspect.signature(ma_context.build_market_regime_tag).parameters)
        self.assertIn("filename", inspect.signature(ma_context.load_paper_track_record).parameters)
        gate_params = set(inspect.signature(pre_entry_gate.log_paper_signal).parameters.keys())
        for req in (
            "symbol",
            "side",
            "setup_name",
            "trigger_bar_open_ms",
            "strategy_signal_time_ms",
            "max_events_per_coin_per_day",
        ):
            self.assertIn(req, gate_params)
        self.assertIn("records", inspect.signature(telegram_notifier.format_signals_message).parameters)

    def test_dedup_continues_to_next_setup_and_fresh_decision_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "snapshots").mkdir(parents=True)
            (root / "data" / "signals").mkdir(parents=True)
            (root / "data" / "reports").mkdir(parents=True)
            pd.DataFrame([{"symbol": "ZECUSDT", "is_top_candidate": True, "rv_1h_cc_pct": 1.2}]).to_csv(
                root / "data" / "snapshots" / "snapshot_2027-01-03.csv", index=False
            )

            t_0805 = int(dt.datetime.fromisoformat("2027-01-03T08:05:10+08:00").timestamp() * 1000)
            t_first_5m = int(dt.datetime.fromisoformat("2027-01-03T08:00:00+08:00").timestamp() * 1000) - 119 * 300_000
            b5 = _mk_bars(1000.0, +0.5, 120, t_first_5m, 300_000, buy_pct=62.0)
            last_o = b5[-2][4]
            last_c = last_o * 1.008
            b5[-1] = [b5[-1][0], last_o, last_c * 1.0005, last_o, last_c, 250.0, b5[-1][6], 250.0 * last_c, 200, 160.0, 160.0 * last_c, "0"]

            t_15m_start = int(dt.datetime.fromisoformat("2027-01-03T07:45:00+08:00").timestamp() * 1000) - 39 * 900_000
            b15 = _mk_bars(990.0, +0.6, 40, t_15m_start, 900_000)
            t_1h_start = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000) - 39 * 3_600_000
            b1h = _mk_bars(980.0, +0.8, 40, t_1h_start, 3_600_000)
            t_4h_start = int(dt.datetime.fromisoformat("2027-01-03T04:00:00+08:00").timestamp() * 1000) - 39 * 14_400_000
            b4h = _mk_bars(950.0, +1.5, 40, t_4h_start, 14_400_000)

            time_calls = {"n": 0}

            def fake_get_json(path, params=None, cfg=None):
                if path == "/fapi/v1/time":
                    time_calls["n"] += 1
                    return {"serverTime": t_0805 + (0 if time_calls["n"] == 1 else 2500)}
                if path == "/fapi/v1/klines":
                    return {"5m": b5, "15m": b15, "1h": b1h, "4h": b4h}[params["interval"]]
                return []

            logged_calls = []

            def fake_log(**kw):
                logged_calls.append(kw)
                if kw["setup_name"] == "POST_0800_PRE_FUNDING_DRIFT_FADE":
                    return []
                return [{"symbol": kw["symbol"], "setup_name": kw["setup_name"], "decision": kw["side"], "trigger_bar_open_ms": kw["trigger_bar_open_ms"]}]

            test_cfg = {
                "signal_generator": {
                    "session_start_ub": "07:00",
                    "session_end_ub": "09:45",
                    "max_signals_per_coin_per_day": 3,
                    "execution_modes": ["MAKER", "TAKER"],
                    "default_tp_pct": 1.0,
                    "default_sl_pct": 0.65,
                    "default_hold_min": 20,
                    "default_fill_timeout_min": 5,
                    "ma_context": {"enabled": True, "hard_filter": False, "block_fade_against_strong_trend": False, "ma_type": "SMA"},
                    "trade_plan": {"use_structural_sl": True},
                    "post_0800_pre_funding_drift_fade": {"enabled": True, "min_pre30_abs_pct": 0.10, "max_pre30_abs_pct": 5.0},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": True, "start_ub": "07:05", "min_bar_log_ret_pct": 0.55, "min_vol_ratio": 1.5, "long_min_taker_buy_pct": 58.0, "short_max_taker_buy_pct": 42.0, "bb_period": 20, "bb_climax_std": 5.0},
                    "zscore_reversion": {"enabled": False},
                }
            }

            with mock.patch.object(signal_generator, "PROJECT_ROOT", root), \
                 mock.patch.object(signal_generator, "get_json", side_effect=fake_get_json), \
                 mock.patch.object(signal_generator, "load_config", return_value=test_cfg), \
                 mock.patch.object(signal_generator, "log_paper_signal", side_effect=fake_log), \
                 mock.patch.object(signal_generator, "notify_signals", return_value=True):
                emitted = signal_generator.run_signal_cycle(target_date="2027-01-03")

            self.assertEqual([c["setup_name"] for c in logged_calls], ["POST_0800_PRE_FUNDING_DRIFT_FADE", "INTRADAY_IMPULSE_MOMENTUM"])
            self.assertEqual(len(emitted), 1)
            self.assertEqual(logged_calls[-1]["strategy_signal_time_ms"], t_0805 + 2500)

    def test_fade_enforces_exact_calendar_date(self):
        t_yest = int(dt.datetime.fromisoformat("2027-01-02T07:30:00+08:00").timestamp() * 1000)
        bars_yest = _mk_bars(100.0, +0.2, 6, t_yest, 300_000)
        cfg = {"enabled": True, "min_pre30_abs_pct": 0.40, "max_pre30_abs_pct": 5.0}
        side_wrong_day, _, _ = signal_generator.evaluate_post_0800_drift_fade(bars_yest, "08:02", cfg, target_date="2027-01-03")
        self.assertIsNone(side_wrong_day)
        side_same_day, _, _ = signal_generator.evaluate_post_0800_drift_fade(bars_yest, "08:02", cfg, target_date="2027-01-02")
        self.assertEqual(side_same_day, "SHORT")

    def test_bollinger_and_duplicate_gap_fail_closed(self):
        self.assertTrue(math.isnan(ma_context.calc_bollinger_z(np.linspace(100, 110, 10), period=20)))
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 10, t0, 300_000)
        server_ms = bars[-1][6] + 1000

        dup_bars = list(bars) + [[bars[-1][0], 100.9, 102.0, 100.5, 101.5, 100.0, bars[-1][6], 10150.0]]
        gap_bars = bars[:5] + bars[6:]

        with mock.patch.object(signal_generator, "get_json", return_value=dup_bars):
            out, st = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 20, server_ms, {})
            self.assertEqual(out, [])
            self.assertTrue(st.startswith("INVALID_KLINES"))

        with mock.patch.object(signal_generator, "get_json", return_value=gap_bars):
            out2, st2 = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 20, server_ms, {})
            self.assertEqual(out2, [])
            self.assertTrue(st2.startswith("INVALID_KLINES"))

    def test_mtf_unavailable_sets_fail_closed_flag(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T00:00:00+08:00").timestamp() * 1000)
        b5 = _mk_bars(100.0, -0.1, 110, t0, 300_000)
        res = ma_context.evaluate_ma_context(b5, [], "LONG", server_ms=b5[-1][6] + 1000)
        self.assertFalse(res["ma_available"])
        self.assertEqual(res["ma_tag"], "MA_CONTEXT_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
