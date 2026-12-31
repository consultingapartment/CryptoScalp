import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_trade_evaluator import classify_funding_cashflows_usdt


class TestFundingBoundaryAmbiguity(unittest.TestCase):
    def test_confirmed_interior_vs_boundary_ambiguous(self):
        f_df = pd.DataFrame([
            {"funding_time_utc_ms": 300_000, "funding_rate_pct": +0.10, "mark_price": 100.0},  # LONG pays -$10
            {"funding_time_utc_ms": 899_999, "funding_rate_pct": -0.20, "mark_price": 100.0},  # Favorable boundary +$20
        ])
        legs = [{"fraction": 1.0, "bar_open_ms": 600_000, "bar_close_ms": 899_999, "leg_type": "TIMEOUT"}]
        info = classify_funding_cashflows_usdt("LONG", 100.0, 100.0, 0, 299_999, legs, None, f_df)
        self.assertEqual(info["funding_boundary_status"], "FUNDING_BOUNDARY_AMBIGUOUS")
        self.assertEqual(info["confirmed_count"], 1)
        self.assertEqual(info["boundary_count"], 1)
        self.assertAlmostEqual(info["usd_excl_ambig"], -10.0, places=4)
        self.assertAlmostEqual(info["usd_incl_ambig"], +10.0, places=4)
        self.assertAlmostEqual(info["usd_conservative"], -10.0, places=4)


if __name__ == "__main__":
    unittest.main()
