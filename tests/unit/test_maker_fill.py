import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_trade_evaluator import determine_maker_fill
from pre_entry_gate import compute_reference_prices


class TestMakerFillProxy(unittest.TestCase):
    def test_maker_taker_prices_and_fill_modes(self):
        self.assertEqual(compute_reference_prices("LONG", 99.5, 100.5), (99.5, 100.5))
        self.assertEqual(compute_reference_prices("SHORT", 99.5, 100.5), (100.5, 99.5))

        bars_full = pd.DataFrame([{"high": 100.5, "low": 99.4, "volume_usdt": 500_000.0}])
        self.assertEqual(determine_maker_fill("LONG", 99.5, bars_full, 5, 10_000.0, 0.05, 5)[:3], (0, "PROXY_FILLED", 1.0))

        bars_touch = pd.DataFrame([{"high": 100.5, "low": 99.5, "volume_usdt": 500_000.0}])
        self.assertEqual(determine_maker_fill("LONG", 99.5, bars_touch, 5, 10_000.0, 0.05, 5)[:3], (0, "PROXY_PARTIAL_FILL", 0.25))

        bars_miss = pd.DataFrame([{"high": 100.5, "low": 99.6, "volume_usdt": 500_000.0}])
        self.assertEqual(determine_maker_fill("LONG", 99.5, bars_miss, 5, 10_000.0, 0.05, 5)[:3], (None, "UNFILLED_MAKER", 0.0))


if __name__ == "__main__":
    unittest.main()
