import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestRealElapsedMakerFillTimeout(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_mid_bar_signal_never_fills_past_real_elapsed_timeout(self):
        # Audit example: Signal at 07:04:59, fill_timeout_min=5 -> real deadline = 07:09:59.
        # On 1m bars:
        #   07:05..07:08 (indices 5..8) have close <= 07:09:59 (strictly within deadline).
        #   07:09 (index 9) closes at 07:09:59.999 > 07:09:59.000 (straddles deadline).
        #   07:10 (index 10) opens at 07:10:00 >= 07:09:59 (MUST NEVER fill under any policy!).
        k1 = make_exact_session_bars(self.d, "1m", overrides={
            10: {"open": 100.0, "high": 100.2, "low": 99.0, "close": 99.5},  # 07:10 dips below entry, PAST deadline!
        })
        t_0704_59 = int(k1.iloc[4]["open_time_utc_ms"]) + 59_000
        sig = pd.Series({
            "signal_id": "MT1", "signal_date": self.d,
            "signal_time_ms": t_0704_59, "quote_exchange_time_ms": t_0704_59,
            "execution_proxy_time_ms": t_0704_59,
            "symbol": "TESTUSDT", "setup_name": "MT", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 99.5, "tp_price": 101.0, "sl_price": 98.5,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res_strict = evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), self.ev_cfg, sym_klines_1m=k1)
        self.assertFalse(res_strict["fn_filled"])
        self.assertEqual(res_strict["fill_status"], "UNFILLED_MAKER")

        # Even if 07:09 dips below entry, strict_within_deadline rejects straddling bar while flag_straddling_bar flags it
        k1_straddle = make_exact_session_bars(self.d, "1m", overrides={
            9: {"open": 100.0, "high": 100.2, "low": 99.0, "close": 99.6},  # 07:09 straddles 07:09:59
        })
        res_s = evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), self.ev_cfg, sym_klines_1m=k1_straddle)
        self.assertFalse(res_s["fn_filled"])
        self.assertEqual(res_s["maker_timeout_bound_label"], "STRICT_TIMEOUT_LOWER_BOUND")
        self.assertTrue(res_s["sens_timeout_straddle_filled"])
        self.assertTrue(res_s["sens_timeout_straddle_ambig"])

        cfg_flag = {**self.ev_cfg, "maker_timeout_policy": "flag_straddling_bar"}
        res_f = evaluate_single_signal(sig, pd.DataFrame(), pd.DataFrame(), cfg_flag, sym_klines_1m=k1_straddle)
        self.assertTrue(res_f["fn_filled"])
        self.assertTrue(res_f["fill_timeout_boundary_ambiguous"])
        self.assertGreater(res_f["fill_timeout_excess_ms"], 0)


if __name__ == "__main__":
    unittest.main()
