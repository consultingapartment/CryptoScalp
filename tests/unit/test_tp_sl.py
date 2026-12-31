import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import compute_sl_fill_price, evaluate_single_signal


class TestTpMakerProxyAndSlGap(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_sl_gap_and_overshoot(self):
        px, tag = compute_sl_fill_price("LONG", 99.0, 98.0, 98.5, 97.5, 0.25)
        self.assertEqual((px, tag), (98.0, "SL_GAP_THROUGH"))
        px2, tag2 = compute_sl_fill_price("LONG", 99.0, 99.5, 99.8, 98.0, 0.25)
        self.assertEqual(tag2, "SL")
        self.assertAlmostEqual(px2, 98.75, places=4)

    def test_tp_touch_only_partial_fill_then_timeout(self):
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1},
            13: {"open": 100.1, "high": 101.0, "low": 100.0, "close": 100.2},  # exact touch TP 101.0 -> 25% TP
        })
        sig = pd.Series({
            "signal_id": "TP1", "signal_date": self.d, "signal_time_ms": int(k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "TP_PART", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertEqual(res["exit_status"], "TP_PARTIAL_THEN_TIMEOUT")
        self.assertAlmostEqual(res["estimated_tp_fill_ratio"], 0.25, places=3)
        self.assertAlmostEqual(res["exit_price"], 100.4, places=4)
        self.assertAlmostEqual(res["sens_touch0p_est_tp_ratio"], 0.0, places=3)
        self.assertAlmostEqual(res["sens_touch25p_est_tp_ratio"], 0.25, places=3)
        self.assertAlmostEqual(res["sens_touch50p_est_tp_ratio"], 0.50, places=3)


if __name__ == "__main__":
    unittest.main()
