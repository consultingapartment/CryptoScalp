import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestIndependentFixedMarginAndDualRoi(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_3x_to_15x_distinct_fill_ratios_and_allocated_vs_deployed_roi(self):
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1, "volume_usdt": 100_000.0},
            13: {"open": 100.1, "high": 101.5, "low": 100.0, "close": 101.2, "volume_usdt": 500_000.0},
        })
        sig = pd.Series({
            "signal_id": "L1", "signal_date": self.d, "signal_time_ms": int(k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "LEV", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertAlmostEqual(res["fm_fill_ratio_3x"], 1.0, places=3)
        self.assertAlmostEqual(res["fm_fill_ratio_5x"], 1.0, places=3)
        self.assertAlmostEqual(res["fm_fill_ratio_10x"], 0.5, places=3)
        self.assertAlmostEqual(res["fm_fill_ratio_15x"], 0.3333, places=3)
        self.assertAlmostEqual(res["fm_roi_deployed_10x_pct"], res["fm_roi_allocated_10x_pct"] * 2.0, places=1)
        self.assertAlmostEqual(res["fn_roi_deployed_10x_pct"], res["fn_roi_allocated_10x_pct"] * 2.0, places=1)

    def test_fn_10k_unfilled_does_not_abort_fm_3k_5k_fills(self):
        # Bar 12 volume = $60,000 -> 5% cap = $3,000 fillable.
        # With min_maker_fill_ratio = 0.50:
        #   FN $10,000 -> 30% < 50% -> UNFILLED_MAKER!
        #   FM 3x ($3,000) -> 100% >= 50% -> FILLED!
        #   FM 5x ($5,000) ->  60% >= 50% -> PARTIAL FILL!
        #   FM 10x/15x -> < 50% -> UNFILLED!
        cfg_min50 = {**self.ev_cfg, "min_maker_fill_ratio": 0.50}
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1, "volume_usdt": 60_000.0},
            13: {"open": 100.1, "high": 101.5, "low": 100.0, "close": 101.2, "volume_usdt": 500_000.0},
        })
        sig = pd.Series({
            "signal_id": "L2", "signal_date": self.d, "signal_time_ms": int(k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "LEV", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), cfg_min50)
        self.assertFalse(res["fn_filled"])
        self.assertTrue(res["any_scenario_filled"])
        self.assertTrue(res["fm_filled_3x"])
        self.assertAlmostEqual(res["fm_fill_ratio_3x"], 1.0, places=3)
        self.assertGreater(res["fm_net_pnl_3x_usdt"], 0.0)
        self.assertTrue(res["fm_filled_5x"])
        self.assertAlmostEqual(res["fm_fill_ratio_5x"], 0.6, places=3)
        self.assertFalse(res["fm_filled_10x"])
        self.assertFalse(res["fm_filled_15x"])


if __name__ == "__main__":
    unittest.main()
