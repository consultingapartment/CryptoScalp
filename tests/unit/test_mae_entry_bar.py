import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestMaeConfirmedVsAmbiguousEntryBar(unittest.TestCase):
    def test_pre_fill_entry_bar_low_not_counted_as_confirmed_mae(self):
        d = "2026-12-31"
        # Bar 12 (Maker fill bar): low=99.2 (0.8% below entry 100.0, SL is 98.0 so doesn't stop out).
        # Bar 13 (post-fill bar): low=99.9 (only 0.1% below entry), high=101.5 -> hits TP!
        k5 = make_exact_session_bars(d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.2, "close": 100.1},
            13: {"open": 100.1, "high": 101.5, "low": 99.9, "close": 101.2},
        })
        t12 = int(k5.iloc[12]["open_time_utc_ms"])
        sig = pd.Series({
            "signal_id": "MAE1", "signal_date": d, "signal_time_ms": t12,
            "execution_proxy_time_ms": t12, "symbol": "TESTUSDT", "setup_name": "MAE",
            "execution_mode": "MAKER", "decision": "LONG",
            "entry_price": 100.0, "tp_price": 101.0, "sl_price": 98.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), load_config()["evaluator"])
        self.assertAlmostEqual(res["mae_ambiguous_bar_pct"], 0.8, places=3)
        self.assertAlmostEqual(res["mae_confirmed_pct"], 0.1, places=3)
        self.assertAlmostEqual(res["mae_pct"], 0.8, places=3)


if __name__ == "__main__":
    unittest.main()
