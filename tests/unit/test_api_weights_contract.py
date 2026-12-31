import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collect_1005
from common import get_depth_ip_weight, get_klines_ip_weight, get_rpi_depth_ip_weight, load_config


class TestBinanceApiWeightContracts(unittest.TestCase):
    def test_official_klines_weight_tiers(self):
        # 1-99 -> 1 | 100-499 -> 2 | 500-1000 -> 5 | 1001-1500 -> 10
        self.assertEqual(get_klines_ip_weight(1), 1)
        self.assertEqual(get_klines_ip_weight(50), 1)
        self.assertEqual(get_klines_ip_weight(99), 1)
        self.assertEqual(get_klines_ip_weight(100), 2)
        self.assertEqual(get_klines_ip_weight(180), 2)  # 180 1m bars MUST be weight=2, NOT 1!
        self.assertEqual(get_klines_ip_weight(499), 2)
        self.assertEqual(get_klines_ip_weight(500), 5)
        self.assertEqual(get_klines_ip_weight(1000), 5)
        self.assertEqual(get_klines_ip_weight(1001), 10)
        self.assertEqual(get_klines_ip_weight(1500), 10)
        with self.assertRaises(ValueError):
            get_klines_ip_weight(0)
        with self.assertRaises(ValueError):
            get_klines_ip_weight(1501)

    def test_collector_uses_optimal_kline_limits_and_weights(self):
        lim_5m = collect_1005.get_window_kline_limit("5m")
        lim_1m = collect_1005.get_window_kline_limit("1m")
        self.assertEqual(lim_5m, 50)
        self.assertEqual(get_klines_ip_weight(lim_5m), 1)
        self.assertEqual(lim_1m, 180)
        self.assertEqual(get_klines_ip_weight(lim_1m), 2)

        # Verify actual HTTP query params sent by fetch_window_klines
        cfg = load_config()
        with patch("collect_1005.get_json", return_value=[]) as mock_get:
            collect_1005.fetch_window_klines("BTCUSDT", "2026-12-31", cfg, interval="5m")
            self.assertEqual(mock_get.call_args[0][1]["limit"], 50)
            collect_1005.fetch_window_klines("BTCUSDT", "2026-12-31", cfg, interval="1m")
            self.assertEqual(mock_get.call_args[0][1]["limit"], 180)

    def test_depth_and_rpi_weight_contracts(self):
        self.assertEqual(get_depth_ip_weight(50), 2)
        self.assertEqual(get_depth_ip_weight(500), 10)
        self.assertEqual(get_rpi_depth_ip_weight(1000), 20)
        with self.assertRaises(ValueError):
            get_rpi_depth_ip_weight(50)


if __name__ == "__main__":
    unittest.main()
