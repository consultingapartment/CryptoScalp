import datetime as dt
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common
from signal_generator import evaluate_post_0800_drift_fade


class TestGitHubCronResilienceAndProxy(unittest.TestCase):
    def _build_5m_klines(self, date_str: str = "2026-12-31"):
        # 12 bars from 07:20 to 08:15 UTC+8; 07:30 open=100.0 -> 07:55 close=101.0 (+1.0% drift -> SHORT fade)
        start_ms = int(dt.datetime.fromisoformat(f"{date_str}T07:20:00+08:00").timestamp() * 1000)
        bars = []
        for i in range(12):
            o_ms = start_ms + i * 300_000
            c_ms = o_ms + 299_999
            slot = dt.datetime.fromtimestamp(o_ms / 1000.0, tz=common.UTC8).strftime("%H:%M")
            o_px = 100.0
            c_px = 101.0 if slot == "07:55" else 100.2
            bars.append([o_ms, str(o_px), "101.2", "99.8", str(c_px), "1000", c_ms, "100000", 50, "500", "50000"])
        return bars

    def test_0800_fade_triggers_cleanly_even_with_7min_github_cron_delay(self):
        bars = self._build_5m_klines()
        rule_cfg = {
            "enabled": True, "fade_window_start_ub": "08:00", "fade_window_end_ub": "08:15",
            "min_pre30_abs_pct": 0.40, "max_pre30_abs_pct": 1.50,
        }
        # Cron runs late at 08:07 and again at 08:12 -> BOTH return exact same 07:55 trigger_bar_open_ms!
        side1, meta1, trig1 = evaluate_post_0800_drift_fade(bars, "08:07", rule_cfg)
        side2, meta2, trig2 = evaluate_post_0800_drift_fade(bars, "08:12", rule_cfg)
        self.assertEqual(side1, "SHORT")
        self.assertEqual(side2, "SHORT")
        self.assertEqual(trig1, trig2)  # Anchored to 07:55 bar -> SQLite deduplicates 100%!
        t_0755 = int(dt.datetime.fromisoformat("2026-12-31T07:55:00+08:00").timestamp() * 1000)
        self.assertEqual(trig1, t_0755)
        self.assertIn("pre30_pct=+1.000%", meta1)

        # Outside 08:00..08:15 window -> must NOT fire
        side_late, _, _ = evaluate_post_0800_drift_fade(bars, "08:20", rule_cfg)
        self.assertIsNone(side_late)

    @patch("common.requests.get")
    def test_http_451_geo_block_fails_fast_without_retrying(self, mock_get):
        mock_get.return_value = MagicMock(status_code=451, text="Service unavailable from a restricted location")
        with self.assertRaises(RuntimeError) as ctx:
            common.get_json("/fapi/v1/time", cfg={"api": {"base_url": "https://fapi.binance.com", "timeout_sec": 5, "retries": 3}})
        self.assertIn("HTTP 451 GEO_BLOCKED", str(ctx.exception))
        self.assertEqual(mock_get.call_count, 1)  # Fail-fast on first attempt!

    @patch("common.requests.get")
    def test_binance_proxy_and_base_url_env_passthrough(self, mock_get):
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {"serverTime": 123456}
        mock_get.return_value = mock_resp
        with patch.dict(os.environ, {
            "BINANCE_PROXY_URL": "http://user:pass@sg-proxy.example.com:8080",
            "BINANCE_BASE_URL": "https://fapi-alt.example.com",
        }, clear=False):
            out = common.get_json("/fapi/v1/time", cfg={"api": {"base_url": "https://fapi.binance.com", "timeout_sec": 5, "retries": 1}})
        self.assertEqual(out["serverTime"], 123456)
        call_args, call_kwargs = mock_get.call_args
        self.assertEqual(call_args[0], "https://fapi-alt.example.com/fapi/v1/time")
        self.assertEqual(call_kwargs["proxies"]["https"], "http://user:pass@sg-proxy.example.com:8080")


if __name__ == "__main__":
    unittest.main()
