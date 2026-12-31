import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestMakerFillBarAndMidBarTiming(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_maker_fill_bar_high_cannot_fabricate_tp_win(self):
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.5, "high": 101.5, "low": 99.8, "close": 100.1},
        })
        sig = pd.Series({
            "signal_id": "M1", "signal_date": self.d, "signal_time_ms": int(k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "M", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertTrue(res["ambiguous_fill_bar"])
        self.assertEqual(res["exit_status"], "AMBIGUOUS_FILL_BAR")

    def test_mid_bar_maker_signal_tracks_wait_and_lower_upper_fill_bounds(self):
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            13: {"open": 100.2, "high": 100.5, "low": 99.8, "close": 100.3},  # 08:05 fills maker
            14: {"open": 100.3, "high": 101.3, "low": 100.2, "close": 101.1},  # 08:10 clean TP
        })
        # Signal fires 90 seconds into bar 12 (08:01:30) -> next eligible 5m bar is bar 13 (08:05:00, wait=210,000ms)
        t_bar12 = int(k5.iloc[12]["open_time_utc_ms"])
        t_sig = t_bar12 + 90_000
        sig = pd.Series({
            "signal_id": "M2", "signal_date": self.d, "signal_time_ms": t_sig,
            "symbol": "TESTUSDT", "setup_name": "M", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 10,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertTrue(res["maker_signal_mid_bar"])
        self.assertEqual(res["maker_wait_to_next_bar_ms"], 210_000)
        self.assertFalse(res["fill_time_is_exact"])
        self.assertEqual(res["fill_time_lower_ms"], int(k5.iloc[13]["open_time_utc_ms"]))
        self.assertEqual(res["fill_time_upper_ms"], int(k5.iloc[13]["close_time_utc_ms"]))
        self.assertTrue(res["fill_time_lower_ms"] < res["fill_time_proxy_ms"] < res["fill_time_upper_ms"])
        self.assertTrue(res["hold_time_ambiguous"])
        self.assertEqual(res["exit_status"], "TP_PROXY_FILLED")


if __name__ == "__main__":
    unittest.main()
