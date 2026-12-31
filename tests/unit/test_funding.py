import datetime as dt
import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from collect_1005 import is_in_session_funding_window
from paper_trade_evaluator import classify_funding_cashflows_usdt
from pre_entry_gate import is_funding_window_blocked


class TestFundingLogic(unittest.TestCase):
    def test_funding_gate_uses_hold_plus_buffer(self):
        self.assertTrue(is_funding_window_blocked(11.0, hold_min=10, buffer_min=1))
        self.assertFalse(is_funding_window_blocked(11.1, hold_min=10, buffer_min=1))

    def test_half_open_funding_window(self):
        d = "2026-12-31"
        ws = int(dt.datetime.fromisoformat(f"{d}T07:00:00+08:00").timestamp() * 1000)
        we = int(dt.datetime.fromisoformat(f"{d}T10:00:00+08:00").timestamp() * 1000)
        self.assertTrue(is_in_session_funding_window(ws, ws, we))
        self.assertFalse(is_in_session_funding_window(we, ws, we))

    def test_exact_usd_funding_cashflow_with_mark_price(self):
        f_df = pd.DataFrame([{"funding_time_utc_ms": 400_000, "funding_rate_pct": -0.50, "mark_price": 105.0}])
        legs = [{"fraction": 1.0, "bar_open_ms": 600_000, "bar_close_ms": 899_999, "leg_type": "TIMEOUT"}]
        res_l = classify_funding_cashflows_usdt("LONG", 100.0, 100.0, 0, 299_999, legs, None, f_df)
        res_s = classify_funding_cashflows_usdt("SHORT", 100.0, 100.0, 0, 299_999, legs, None, f_df)
        self.assertAlmostEqual(res_l["usd_excl_ambig"], +52.50, places=4)
        self.assertAlmostEqual(res_s["usd_excl_ambig"], -52.50, places=4)


if __name__ == "__main__":
    unittest.main()
