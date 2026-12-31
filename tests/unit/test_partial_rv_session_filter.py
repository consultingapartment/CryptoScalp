import datetime as dt
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from collect_1005 import compute_partial_rv_contiguous_only


class TestPartialRvSessionWindowFilter(unittest.TestCase):
    def test_out_of_window_bars_0655_and_1000_excluded_from_partial_rv(self):
        d = "2026-12-31"
        t_0700 = int(dt.datetime.fromisoformat(f"{d}T07:00:00+08:00").timestamp() * 1000)
        t_1000 = int(dt.datetime.fromisoformat(f"{d}T10:00:00+08:00").timestamp() * 1000)

        # Two huge +20% bars OUTSIDE [07:00, 10:00) (06:55 and 10:00) + two clean +0.5% bars INSIDE
        df = pd.DataFrame([
            {"open_time_utc_ms": t_0700 - 300_000, "open": 100.0, "close": 120.0},  # 06:55 EXCLUDED
            {"open_time_utc_ms": t_0700,           "open": 100.0, "close": 100.5},  # 07:00 INCLUDED
            {"open_time_utc_ms": t_0700 + 300_000, "open": 100.5, "close": 101.0025},# 07:05 INCLUDED
            {"open_time_utc_ms": t_1000,           "open": 100.0, "close": 120.0},  # 10:00 EXCLUDED
        ])
        rv_p, gaps, excl = compute_partial_rv_contiguous_only(df, d, step_ms=300_000)
        self.assertEqual(excl, 2)
        self.assertEqual(gaps, 0)
        expected = np.sqrt(2 * (np.log(1.005) ** 2)) * 100.0
        self.assertAlmostEqual(rv_p, expected, places=3)


if __name__ == "__main__":
    unittest.main()
