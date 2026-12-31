import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common
import pre_entry_gate


class TestOrderBookFreshnessAndRetryErrors(unittest.TestCase):
    @patch("common.get_json")
    def test_missing_future_stale_and_fresh_timestamps(self, mock_get):
        # (1) Missing E & T -> UNVERIFIED_MISSING_TS, depth_is_fresh MUST BE False!
        mock_get.return_value = {"lastUpdateId": 1, "bids": [["99.95", "1000"], ["99.85", "1000"]], "asks": [["100.05", "1000"], ["100.15", "1000"]]}
        d_miss = common.measure_standard_depth("TESTUSDT", 100.0, 0.10, server_time_ms=10_000, max_book_age_ms=2000)
        self.assertFalse(d_miss["depth_is_fresh"])
        self.assertEqual(d_miss["depth_freshness_status"], "UNVERIFIED_MISSING_TS")

        # (2) Future T timestamp (T > server_time_ms) -> CLOCK_SKEW_FUTURE_TS, negative signed age, NOT clamped to 0!
        mock_get.return_value = {"lastUpdateId": 2, "E": 10_500, "T": 10_500, "bids": [["99.95", "1000"], ["99.85", "1000"]], "asks": [["100.05", "1000"], ["100.15", "1000"]]}
        d_fut = common.measure_standard_depth("TESTUSDT", 100.0, 0.10, server_time_ms=10_000, max_book_age_ms=2000)
        self.assertFalse(d_fut["depth_is_fresh"])
        self.assertEqual(d_fut["depth_freshness_status"], "CLOCK_SKEW_FUTURE_TS")
        self.assertEqual(d_fut["depth_age_ms"], -500)
        self.assertEqual(d_fut["depth_clock_skew_ms"], -500)

        # (3) Stale T (5000ms old) -> STALE, False
        mock_get.return_value = {"lastUpdateId": 3, "E": 5_000, "T": 5_000, "bids": [["99.95", "1000"], ["99.85", "1000"]], "asks": [["100.05", "1000"], ["100.15", "1000"]]}
        d_stale = common.measure_standard_depth("TESTUSDT", 100.0, 0.10, server_time_ms=10_000, max_book_age_ms=2000)
        self.assertFalse(d_stale["depth_is_fresh"])
        self.assertEqual(d_stale["depth_freshness_status"], "STALE")
        self.assertEqual(d_stale["depth_age_ms"], 5000)

        # (4) Fresh T (150ms old) -> FRESH, True
        mock_get.return_value = {"lastUpdateId": 4, "E": 9_850, "T": 9_850, "bids": [["99.95", "1000"], ["99.85", "1000"]], "asks": [["100.05", "1000"], ["100.15", "1000"]]}
        d_ok = common.measure_standard_depth("TESTUSDT", 100.0, 0.10, server_time_ms=10_000, max_book_age_ms=2000)
        self.assertTrue(d_ok["depth_is_fresh"])
        self.assertEqual(d_ok["depth_freshness_status"], "FRESH")

    @patch("common.time.sleep")
    @patch("common.requests.get")
    def test_get_json_preserves_http_429_and_418_error_details_on_final_retry(self, mock_req, mock_sleep):
        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "1"}, text='{"code":-1003,"msg":"Too many requests"}')
        mock_req.return_value = resp_429
        with self.assertRaises(RuntimeError) as ctx:
            common.get_json("/fapi/v1/time", cfg={"api": {"base_url": "https://fapi.binance.com", "timeout_sec": 5, "retries": 2}})
        self.assertIn("HTTP 429", str(ctx.exception))
        self.assertIn("Retry-After=1", str(ctx.exception))
        self.assertNotIn("None", str(ctx.exception))

    @patch("pre_entry_gate.measure_standard_depth")
    @patch("pre_entry_gate.get_json")
    def test_live_gate_rejects_missing_book_time_and_future_skew(self, mock_get, mock_depth):
        mock_depth.return_value = {
            "std_min_side_depth_usdt": 100_000.0, "std_depth_band_fully_covered": True,
            "depth_event_time": 9_900, "depth_transaction_time": 9_900,
            "depth_last_update_id": 1, "depth_response_local_ms": 10_000,
            "depth_age_ms": 100, "depth_clock_skew_ms": 0, "depth_freshness_status": "FRESH", "depth_is_fresh": True,
        }
        # Order of get_json calls in v3.2.1: bookTicker -> premiumIndex -> time (fetched AFTER)
        mock_get.side_effect = [
            {"bidPrice": "100.0", "askPrice": "100.02"},  # Missing 'time' key!
            {"nextFundingTime": 3_610_000, "lastFundingRate": "0.0001"},
            {"serverTime": 10_000},
        ]
        g = pre_entry_gate.check_live_entry_gate("TESTUSDT")
        self.assertFalse(g["gate_passed"])
        self.assertIn("book_ticker_unverified_missing_ts", g["no_trade_reason"])


if __name__ == "__main__":
    unittest.main()
