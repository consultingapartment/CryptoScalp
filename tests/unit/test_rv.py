import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scan_0600 import add_normalized_scores, build_range_rv_union, compute_dual_realized_vol


class TestRealizedVolatilityAndContinuity(unittest.TestCase):
    def test_exact_12_returns_cc_and_oc_from_13_contiguous_bars(self):
        bars = [[0, 100.0, 150.0, 100.0, 150.0, 1000, 299999, 500000.0]]
        px = 150.0
        for i in range(1, 13):
            o = px * 1.001
            c = o * 1.005
            bars.append([i * 300_000, o, c * 1.001, o * 0.999, c, 1000, i * 300_000 + 299999, 300000.0])
            px = c

        res = compute_dual_realized_vol(bars)
        self.assertEqual(res["closed_bars_used_cc"], 12)
        self.assertEqual(res["closed_bars_used_oc"], 12)
        self.assertAlmostEqual(res["rv_1h_oc_pct"], np.sqrt(12 * (np.log(1.005) ** 2)) * 100.0, places=3)
        self.assertAlmostEqual(res["rv_1h_cc_pct"], np.sqrt(12 * (np.log(1.001 * 1.005) ** 2)) * 100.0, places=3)

    def test_missing_bar_gap_rejected(self):
        bars = [[i * 300_000, 100.0, 101.0, 99.0, 100.5, 1000, i * 300_000 + 299999, 300000.0] for i in range(13)]
        bars[6][0] += 300_000  # Introduce a 5m gap!
        self.assertEqual(compute_dual_realized_vol(bars), {})

    def test_union_and_renamed_15m_features(self):
        rows = [{"symbol": f"R{i}", "range_24h_pct": 100.0 - i, "rv_1h_cc_pct": 0.5} for i in range(30)]
        rows.append({"symbol": "WAKEUPUSDT", "range_24h_pct": 12.0, "rv_1h_cc_pct": 5.5})
        union = build_range_rv_union(rows, 25, 15, 40)
        self.assertLessEqual(len(union), 40)
        self.assertIn("WAKEUPUSDT", [x["symbol"] for x in union])

        df = pd.DataFrame([
            {"symbol": "A", "rv_1h_cc_pct": 1.0, "max_5m_range_15m_pct": 0.4, "abs_net_15m_move_pct": 0.2, "range_24h_pct": 100.0},
            {"symbol": "B", "rv_1h_cc_pct": 3.0, "max_5m_range_15m_pct": 1.8, "abs_net_15m_move_pct": 2.1, "range_24h_pct": 20.0},
        ])
        out = add_normalized_scores(df, {"rv_1h_cc": 0.40, "max_bar_range_15m": 0.25, "abs_net_15m_move": 0.15, "range_24h": 0.20})
        self.assertIn("norm_max_bar_range_15m", out.columns)
        self.assertIn("norm_abs_net_15m_move", out.columns)
        self.assertGreater(out.loc[out["symbol"] == "B", "activity_score_norm"].iloc[0],
                           out.loc[out["symbol"] == "A", "activity_score_norm"].iloc[0])


if __name__ == "__main__":
    unittest.main()
