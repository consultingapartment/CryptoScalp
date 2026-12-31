import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_single_signal


class TestFundingRemainingQuantityAfterPartialTp(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = {**load_config()["evaluator"], "funding_boundary_policy": "exclude"}
        self.d = "2026-12-31"

    def test_50pct_partial_tp_before_settlement_applies_funding_only_to_remaining_50pct(self):
        # Bar 10 (07:50): Maker fills $10,000 LONG @ 100.0 (qty=100)
        # Bar 11 (07:55): High=101.2 > TP 101.0, vol=$100,000 -> 5% cap=$5,000 -> 50% TP closed BEFORE 08:00!
        # Bar 12 (08:00): Settlement at 08:00:00 with fr=+1.00%, mark_price=100.0
        # Bar 13 (08:05): Remaining 50% closes at Timeout (08:05 close)
        # Wait: 08:00:00 is strictly > Bar 11 close (07:59:59.999) AND strictly < Bar 13 open (08:05:00)!
        # So remaining 50% (qty=50, $5,000) is CONFIRMED open at 08:00:00 -> LONG pays -$50 (NOT -$100!).
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            10: {"open": 100.2, "high": 100.3, "low": 99.8, "close": 100.1, "volume_usdt": 1_000_000.0},
            11: {"open": 100.1, "high": 101.2, "low": 100.0, "close": 100.8, "volume_usdt": 100_000.0},  # 50% TP fill
            12: {"open": 100.8, "high": 100.9, "low": 100.5, "close": 100.6, "volume_usdt": 1_000_000.0},
            13: {"open": 100.6, "high": 100.7, "low": 100.4, "close": 100.5, "volume_usdt": 1_000_000.0},
        })
        t_0750 = int(k5.iloc[10]["open_time_utc_ms"])
        t_0800 = int(k5.iloc[12]["open_time_utc_ms"])

        f_df = pd.DataFrame([{"funding_time_utc_ms": t_0800, "funding_rate_pct": +1.00, "mark_price": 100.0}])
        sig = pd.Series({
            "signal_id": "FQ1", "signal_date": self.d, "signal_time_ms": t_0750,
            "symbol": "TESTUSDT", "setup_name": "FQ", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 98.0,
            "planned_hold_min": 20, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, f_df, self.ev_cfg)
        self.assertAlmostEqual(res["estimated_tp_fill_ratio"], 0.50, places=3)
        self.assertEqual(res["funding_boundary_status"], "CONFIRMED_OPEN")
        # Strictly -$50.00 on remaining 50%, NEVER -$100.00!
        self.assertAlmostEqual(res["fn_funding_excl_ambig_usdt"], -50.0, places=2)
        self.assertAlmostEqual(res["fn_funding_incl_ambig_usdt"], -50.0, places=2)

    def test_settlement_inside_partial_tp_bar_is_flagged_boundary_ambiguous(self):
        # Bar 10 (07:50): Maker fills $10,000 LONG @ 100.0
        # Bar 11 (07:55): No TP
        # Bar 12 (08:00): Settlement at 08:00:00 AND 50% partial TP happens INSIDE Bar 12!
        # Bar 13 (08:05): Remaining 50% closes at Timeout
        # -> Remaining 50% is CONFIRMED open (-$50), TP'd 50% is BOUNDARY AMBIGUOUS (-$50 extra -> incl=-$100)!
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            10: {"open": 100.2, "high": 100.3, "low": 99.8, "close": 100.1, "volume_usdt": 1_000_000.0},
            11: {"open": 100.1, "high": 100.5, "low": 100.0, "close": 100.4, "volume_usdt": 1_000_000.0},
            12: {"open": 100.4, "high": 101.2, "low": 100.3, "close": 100.8, "volume_usdt": 100_000.0},  # 50% TP INSIDE 08:00 bar
            13: {"open": 100.8, "high": 100.9, "low": 100.5, "close": 100.6, "volume_usdt": 1_000_000.0},
        })
        t_0750 = int(k5.iloc[10]["open_time_utc_ms"])
        t_0800 = int(k5.iloc[12]["open_time_utc_ms"])

        f_df = pd.DataFrame([{"funding_time_utc_ms": t_0800, "funding_rate_pct": +1.00, "mark_price": 100.0}])
        sig = pd.Series({
            "signal_id": "FQ2", "signal_date": self.d, "signal_time_ms": t_0750,
            "symbol": "TESTUSDT", "setup_name": "FQ", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 98.0,
            "planned_hold_min": 20, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, f_df, self.ev_cfg)
        self.assertEqual(res["funding_boundary_status"], "FUNDING_BOUNDARY_AMBIGUOUS")
        self.assertAlmostEqual(res["fn_funding_excl_ambig_usdt"], -50.0, places=2)
        self.assertAlmostEqual(res["fn_funding_incl_ambig_usdt"], -100.0, places=2)


if __name__ == "__main__":
    unittest.main()
