import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_1005 import build_symbol_report_row
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestIncomplete1mFallbackTo5m(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"
        self.k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1},   # 08:00 fills maker
            13: {"open": 100.1, "high": 101.5, "low": 100.0, "close": 101.2},  # 08:05 hits TP
        })
        self.sig = pd.Series({
            "signal_id": "FB1", "signal_date": self.d,
            "signal_time_ms": int(self.k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "FB", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })

    def test_12_of_180_1m_falls_back_to_complete_36_of_36_5m(self):
        k1_incomplete = make_exact_session_bars(self.d, "1m").iloc[:12].copy()
        res = evaluate_single_signal(self.sig, self.k5, pd.DataFrame(), self.ev_cfg, sym_klines_1m=k1_incomplete)
        self.assertEqual(res["eval_resolution"], "5m")
        self.assertEqual(res["data_fallback_note"], "fallback_5m_incomplete_1m")
        self.assertTrue(res["fn_filled"])
        self.assertEqual(res["exit_status"], "TP_PROXY_FILLED")

    def test_both_1m_and_5m_incomplete_returns_incomplete_kline_data(self):
        k1_bad = make_exact_session_bars(self.d, "1m").iloc[:12].copy()
        k5_bad = self.k5.iloc[:30].copy()
        res = evaluate_single_signal(self.sig, k5_bad, pd.DataFrame(), self.ev_cfg, sym_klines_1m=k1_bad)
        self.assertEqual(res["eval_resolution"], "NONE")
        self.assertEqual(res["fill_status"], "INCOMPLETE_KLINE_DATA")
        self.assertFalse(res["fn_filled"])

    def test_report_data_status_reflects_incomplete_1m_even_when_5m_complete(self):
        srow = pd.Series({"rank": 1, "symbol": "TESTUSDT", "is_top_candidate": True, "funding_interval_h": 8})
        k1_12 = make_exact_session_bars(self.d, "1m").iloc[:12].to_dict("records")
        rep = build_symbol_report_row(
            self.d, srow, self.k5.to_dict("records"), k1_12, [],
            {"expected_5m_bars": 36, "expected_1m_bars": 180, "fetch_1m_klines": True},
        )
        self.assertTrue(rep["incomplete_data"])
        self.assertEqual(rep["data_status"], "COMPLETE_5M_INCOMPLETE_1M")
        self.assertEqual(rep["recommended_eval_resolution"], "5m")


if __name__ == "__main__":
    unittest.main()
