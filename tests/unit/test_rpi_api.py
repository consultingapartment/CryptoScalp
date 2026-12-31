import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common


class TestRpiApiContract(unittest.TestCase):
    @patch("common.get_json")
    def test_rpi_calls_exact_limit_1000_and_parses_band(self, mock_get):
        mock_get.return_value = {
            "bids": [["99.95", "100"], ["99.80", "500"]],  # 99.95 inside ±0.10% of 100.0; 99.80 outside
            "asks": [["100.05", "120"], ["100.25", "500"]], # 100.05 inside; 100.25 outside
        }
        res = common.measure_rpi_depth("BTCUSDT", mid_price=100.0, band_pct=0.10)
        # API Contract Assertion: MUST pass limit=1000 (NOT 50)
        mock_get.assert_called_once()
        call_args, call_kwargs = mock_get.call_args
        self.assertEqual(call_args[0], "/fapi/v1/rpiDepth")
        self.assertEqual(call_args[1]["limit"], 1000)

        self.assertTrue(res["rpi_available"])
        self.assertEqual(res["rpi_limit_used"], 1000)
        self.assertAlmostEqual(res["rpi_bid_depth_10bps_usdt"], 9995.0, places=2)
        self.assertAlmostEqual(res["rpi_ask_depth_10bps_usdt"], 12006.0, places=2)
        self.assertAlmostEqual(res["rpi_min_side_depth_usdt"], 9995.0, places=2)

    @patch("common.get_json")
    def test_rpi_error_logged_not_silently_dropped(self, mock_get):
        mock_get.side_effect = RuntimeError("HTTP 400 Invalid limit")
        res = common.measure_rpi_depth("BTCUSDT", mid_price=100.0, band_pct=0.10)
        self.assertFalse(res["rpi_available"])
        self.assertIn("HTTP 400", res["rpi_error"])


if __name__ == "__main__":
    unittest.main()
