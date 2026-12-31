import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_entry_gate
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestQuoteLatencyClockOffsetAndExecutionTimestamp(unittest.TestCase):
    @patch("pre_entry_gate.measure_standard_depth")
    @patch("pre_entry_gate.get_json")
    def test_taker_execution_timestamp_matches_book_quote_not_delayed_server_time(self, mock_get, mock_depth):
        d = "2026-12-31"
        k1 = make_exact_session_bars(d, "1m", overrides={
            60: {"open": 100.0, "high": 101.5, "low": 99.8, "close": 100.5},
        })
        t_0800 = int(k1.iloc[60]["open_time_utc_ms"])
        mock_depth.return_value = {
            "std_min_side_depth_usdt": 100_000.0, "std_depth_band_fully_covered": True,
            "depth_event_time": t_0800 + 400, "depth_transaction_time": t_0800 + 400,
            "depth_last_update_id": 10, "depth_response_local_ms": t_0800 + 450,
            "depth_age_ms": 0, "depth_clock_skew_ms": 0, "depth_freshness_status": "FRESH", "depth_is_fresh": True,
        }
        mock_get.side_effect = [
            {"bidPrice": "99.98", "askPrice": "100.00", "time": t_0800},
            {"nextFundingTime": t_0800 + 3_600_000, "lastFundingRate": "0.0001"},
            {"serverTime": t_0800 + 650},
        ]
        gate = pre_entry_gate.check_live_entry_gate("TESTUSDT")
        self.assertTrue(gate["gate_passed"])
        self.assertEqual(gate["quote_exchange_time_ms"], t_0800)
        self.assertEqual(gate["signal_time_ms"], t_0800 + 650)
        self.assertEqual(gate["execution_proxy_time_ms"], t_0800)
        self.assertIsNotNone(gate["quote_received_local_ms"])
        self.assertIsNotNone(gate["quote_fetch_rtt_ms"])
        self.assertIsNotNone(gate["clock_offset_estimate_ms"])
        self.assertIsNone(gate["execution_time_actual_ms"])

        sig = pd.Series({
            **gate, "signal_id": "QT1", "setup_name": "QT", "execution_mode": "TAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 5, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), load_config()["evaluator"], sym_klines_1m=k1)
        self.assertEqual(res["fill_time_proxy_ms"], t_0800)
        self.assertFalse(res["ambiguous_fill_bar"])
        self.assertEqual(res["exit_status"], "TP_PROXY_FILLED")
        self.assertIsNone(res["execution_time_actual_ms"])
        self.assertEqual(res["clock_offset_estimate_ms"], gate["clock_offset_estimate_ms"])

    @patch("time.time")
    @patch("pre_entry_gate.measure_standard_depth")
    @patch("pre_entry_gate.get_json")
    def test_clock_offset_separates_5000ms_wall_clock_skew_from_transit_latency(
        self, mock_get, mock_depth, mock_time
    ):
        # Exchange time = 1,700,000,000,000 ms; local clock is deliberately +5,000 ms AHEAD!
        # True transit delay = 25 ms -> quote arrives at local time (ex + 5000 + 25).
        # /time req sent at (ex + 5090), resp received at (ex + 5110) -> midpoint = ex + 5100, serverTime = ex + 100.
        t_ex = 1_700_000_000_000
        mock_time.side_effect = [
            (t_ex + 5_025) / 1000.0,
            (t_ex + 5_090) / 1000.0,
            (t_ex + 5_110) / 1000.0,
        ]

        mock_depth.return_value = {
            "std_min_side_depth_usdt": 100_000.0, "std_depth_band_fully_covered": True,
            "depth_event_time": t_ex + 50, "depth_transaction_time": t_ex + 50,
            "depth_last_update_id": 1, "depth_response_local_ms": t_ex + 5_060,
            "depth_age_ms": 0, "depth_clock_skew_ms": 0, "depth_freshness_status": "FRESH", "depth_is_fresh": True,
        }
        mock_get.side_effect = [
            {"bidPrice": "100.0", "askPrice": "100.01", "time": t_ex},
            {"nextFundingTime": t_ex + 3_600_000, "lastFundingRate": "0.0001"},
            {"serverTime": t_ex + 100},
        ]
        gate = pre_entry_gate.check_live_entry_gate("TESTUSDT")
        # Raw exchange_to_local = +5025 ms (includes +5000ms clock skew!)
        self.assertEqual(gate["quote_exchange_to_local_ms"], 5025)
        # Midpoint local = t_ex + 5100, server = t_ex + 100 -> clock_offset = +5000.0 ms!
        self.assertAlmostEqual(gate["clock_offset_estimate_ms"], 5000.0, places=1)
        # Adjusted one-way transit estimate recovers true 25.0 ms!
        self.assertAlmostEqual(gate["quote_transit_adj_est_ms"], 25.0, places=1)


if __name__ == "__main__":
    unittest.main()
