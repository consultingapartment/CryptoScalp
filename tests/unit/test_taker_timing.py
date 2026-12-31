import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestStrictTakerIntrabarProtection(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"
        self.k1 = make_exact_session_bars(self.d, "1m", overrides={
            60: {"open": 100.0, "high": 101.5, "low": 99.8, "close": 100.4},  # 08:00 bar touches TP 101.0
        })
        self.t_0800 = int(self.k1.iloc[60]["open_time_utc_ms"])

    def _run_offset(self, offset_ms: int) -> dict:
        sig = pd.Series({
            "signal_id": f"TK_{offset_ms}", "signal_date": self.d,
            "signal_time_ms": self.t_0800 + offset_ms,
            "symbol": "TESTUSDT", "setup_name": "TK", "execution_mode": "TAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 5, "fill_timeout_min": 5,
        })
        return evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), self.ev_cfg, sym_klines_1m=self.k1)

    def test_exact_0ms_allows_clean_same_bar_tp(self):
        res = self._run_offset(0)
        self.assertEqual(res["fill_time_proxy_ms"], self.t_0800)
        self.assertFalse(res["ambiguous_fill_bar"])
        self.assertEqual(res["exit_status"], "TP_PROXY_FILLED")

    def test_1ms_4999ms_5001ms_all_flagged_ambiguous_on_same_bar_tp(self):
        for offset in (1, 4_999, 5_001):
            res = self._run_offset(offset)
            self.assertEqual(res["fill_time_proxy_ms"], self.t_0800 + offset)
            self.assertTrue(res["ambiguous_fill_bar"], f"Offset {offset}ms MUST flag AMBIGUOUS_FILL_BAR!")
            self.assertEqual(res["exit_status"], "AMBIGUOUS_FILL_BAR")
            self.assertTrue(res["hold_time_ambiguous"])


if __name__ == "__main__":
    unittest.main()
