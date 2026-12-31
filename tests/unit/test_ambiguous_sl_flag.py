import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestAmbiguousFillBarSlFlag(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_maker_fill_bar_sl_only_sets_ambiguous_fill_bar_true(self):
        # Bar 12: Maker LONG entry=100.0 fills (low=98.5 < 100.0) AND hits SL=99.0 (TP=101.0 NOT hit).
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 98.5, "close": 98.8},
        })
        t12 = int(k5.iloc[12]["open_time_utc_ms"])
        sig = pd.Series({
            "signal_id": "ASL1", "signal_date": self.d, "signal_time_ms": t12,
            "execution_proxy_time_ms": t12, "symbol": "TESTUSDT", "setup_name": "ASL",
            "execution_mode": "MAKER", "decision": "LONG",
            "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertTrue(res["ambiguous_fill_bar"])
        self.assertEqual(res["exit_status"], "AMBIGUOUS_FILL_BAR_SL")

    def test_mid_bar_taker_sl_only_sets_ambiguous_fill_bar_true(self):
        k1 = make_exact_session_bars(self.d, "1m", overrides={
            60: {"open": 100.2, "high": 100.3, "low": 98.5, "close": 98.9},
        })
        t_mid = int(k1.iloc[60]["open_time_utc_ms"]) + 500  # 500ms after bar open -> unknown intrabar order
        sig = pd.Series({
            "signal_id": "ASL2", "signal_date": self.d, "signal_time_ms": t_mid,
            "execution_proxy_time_ms": t_mid, "symbol": "TESTUSDT", "setup_name": "ASL",
            "execution_mode": "TAKER", "decision": "LONG",
            "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 5, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), self.ev_cfg, sym_klines_1m=k1)
        self.assertTrue(res["ambiguous_fill_bar"])
        self.assertEqual(res["exit_status"], "AMBIGUOUS_FILL_BAR_SL")


if __name__ == "__main__":
    unittest.main()
