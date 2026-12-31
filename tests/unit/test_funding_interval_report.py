import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_1005 import build_symbol_report_row
from helpers import make_exact_session_bars


class TestFundingIntervalBindingTo0800(unittest.TestCase):
    def test_fr_0800_interval_binds_to_0800_not_later_1000_switch(self):
        d = "2026-12-31"
        k5 = make_exact_session_bars(d, "5m").to_dict("records")
        k1 = make_exact_session_bars(d, "1m").to_dict("records")
        srow = pd.Series({"rank": 1, "symbol": "MAGMAUSDT", "is_top_candidate": True, "funding_interval_h": 4})

        # 08:00 settlement had 4.0h interval; 10:00 (outside [07:00, 10:00)) switched to 1.0h!
        f_rows = [
            {"funding_time_ub": f"{d} 04:00:00", "funding_rate_pct": 0.02, "actual_interval_h": 4.0, "in_0700_1000_window": False},
            {"funding_time_ub": f"{d} 08:00:00", "funding_rate_pct": -0.15, "actual_interval_h": 4.0, "in_0700_1000_window": True},
            {"funding_time_ub": f"{d} 10:00:00", "funding_rate_pct": -0.30, "actual_interval_h": 1.0, "in_0700_1000_window": False},
        ]
        rep = build_symbol_report_row(d, srow, k5, k1, f_rows, {"expected_5m_bars": 36, "expected_1m_bars": 180, "fetch_1m_klines": True})
        self.assertEqual(rep["fr_0800_interval_h"], 4.0)  # Strictly 08:00's 4.0h, NOT 10:00's 1.0h!
        self.assertEqual(rep["session_settlement_intervals_h"], "08:00=4.0")
        self.assertEqual(rep["latest_48h_interval_h"], 1.0)


if __name__ == "__main__":
    unittest.main()
