import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import telegram_notifier as tg


class TestTelegramNotifier(unittest.TestCase):
    def test_skips_gracefully_when_env_vars_missing(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}, clear=False):
            self.assertFalse(tg.send_telegram_message("Hello"))

    @patch("telegram_notifier.requests.post")
    def test_sends_and_chunks_long_messages_with_html_escaping(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)
        long_text = "\n".join([f"Line {i}: <tag> & data" for i in range(400)])
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok123", "TELEGRAM_CHAT_ID": "99999"}, clear=False):
            ok = tg.send_telegram_message(long_text)
        self.assertTrue(ok)
        self.assertGreaterEqual(mock_post.call_count, 2)
        for call in mock_post.call_args_list:
            self.assertLessEqual(len(call.kwargs["json"]["text"]), tg.MAX_TG_LEN)

    def test_formatters_escape_html_and_group_maker_taker_events(self):
        snap_df = pd.DataFrame([{
            "rank": 1, "symbol": "BTCUSDT", "is_top_candidate": True,
            "rv_1h_cc_pct": 1.25, "activity_score_norm": 0.91,
            "std_min_side_depth_usdt": 180_000.0, "last_funding_rate_pct": -0.025,
            "funding_interval_h": 8,
        }])
        s_msg = tg.format_0600_snapshot_message("2026-12-31", snap_df, 1450, 32)
        self.assertIn("BTCUSDT", s_msg)
        self.assertIn("1/32", s_msg)

        recs = [
            {
                "symbol": "TESTUSDT", "setup_name": "POST_0800_PRE_FUNDING_DRIFT_FADE",
                "trigger_bar_open_ms": 1000, "decision": "LONG", "execution_mode": "MAKER",
                "check_time_ub": "2026-12-31 08:04:12", "live_bid": 10.0, "live_ask": 10.01,
                "live_spread_pct": 0.1, "live_std_min_depth_10bps_usdt": 90000.0,
                "entry_price": 10.0, "tp_price": 10.07, "sl_price": 9.955, "signal_meta": "pre30<0",
            },
            {
                "symbol": "TESTUSDT", "setup_name": "POST_0800_PRE_FUNDING_DRIFT_FADE",
                "trigger_bar_open_ms": 1000, "decision": "LONG", "execution_mode": "TAKER",
                "check_time_ub": "2026-12-31 08:04:12", "live_bid": 10.0, "live_ask": 10.01,
                "live_spread_pct": 0.1, "live_std_min_depth_10bps_usdt": 90000.0,
                "entry_price": 10.01, "tp_price": 10.08, "sl_price": 9.965, "signal_meta": "pre30<0",
            },
        ]
        sig_msg = tg.format_signals_message(recs)
        self.assertEqual(sig_msg.count("TESTUSDT — LONG"), 1)  # Grouped into 1 card!
        self.assertIn("MAKER", sig_msg)
        self.assertIn("TAKER", sig_msg)
        self.assertIn("pre30&lt;0", sig_msg)  # Escaped < cleanly!

        rep_df = pd.DataFrame([{
            "symbol": "BTCUSDT", "incomplete_data": False, "sess_ret_pct": 1.2,
            "sess_rng_pct": 2.4, "fr_0800_pct": 0.01, "data_status": "COMPLETE_1M_AND_5M",
        }])
        ev_df = pd.DataFrame([{
            "symbol": "BTCUSDT", "execution_mode": "MAKER", "decision": "LONG",
            "fn_filled": True, "exit_status": "TP_PROXY_FILLED",
            "net_unlevered_pct": 0.66, "fn_net_pnl_5x_usdt": 66.0,
        }])
        rep_msg = tg.format_1005_report_message("2026-12-31", rep_df, ev_df)
        self.assertIn("+$66.00", rep_msg.replace("$+66.00", "+$66.00"))

    @patch("telegram_notifier.time.sleep")
    @patch("telegram_notifier.requests.post")
    def test_retries_on_telegram_429_rate_limit(self, mock_post, mock_sleep):
        r429 = MagicMock(status_code=429)
        r429.json.return_value = {"parameters": {"retry_after": 1}}
        r200 = MagicMock(status_code=200)
        mock_post.side_effect = [r429, r200]
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}, clear=False):
            self.assertTrue(tg.send_telegram_message("Retry test"))
        self.assertEqual(mock_post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
