import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_day, evaluate_single_signal


class TestPnlAndSensitivity(unittest.TestCase):
    def setUp(self):
        self.ev_cfg = load_config()["evaluator"]
        self.d = "2026-12-31"

    def test_sensitivity_columns_1p_2p_5p_and_touch_sensitivity(self):
        k5 = make_exact_session_bars(self.d, "5m", overrides={
            12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1, "volume_usdt": 200_000.0},
            13: {"open": 100.1, "high": 101.5, "low": 100.0, "close": 101.2, "volume_usdt": 1_000_000.0},
        })
        sig = pd.Series({
            "signal_id": "S1", "signal_date": self.d, "signal_time_ms": int(k5.iloc[12]["open_time_utc_ms"]),
            "symbol": "TESTUSDT", "setup_name": "SENS", "execution_mode": "MAKER",
            "decision": "LONG", "entry_price": 100.0, "tp_price": 101.0, "sl_price": 99.0,
            "planned_hold_min": 10, "fill_timeout_min": 5,
        })
        res = evaluate_single_signal(sig, k5, pd.DataFrame(), self.ev_cfg)
        self.assertAlmostEqual(res["sens_cap1p_est_fill_ratio"], 0.2, places=3)
        self.assertAlmostEqual(res["sens_cap2p_est_fill_ratio"], 0.4, places=3)
        self.assertAlmostEqual(res["sens_cap5p_est_fill_ratio"], 1.0, places=3)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for sub in ("signals", "klines", "funding", "reports"):
                (base / "data" / sub).mkdir(parents=True)
            k5.to_csv(base / "data" / "klines" / f"klines_{self.d}.csv", index=False)
            pd.DataFrame([sig]).to_csv(base / "data" / "signals" / f"paper_signals_{self.d}.csv", index=False)
            evaluate_day(self.d, base_dir=base)
            cum = pd.read_csv(base / "data" / "reports" / "cumulative_strategy_summary.csv")
            self.assertIn("sens_cap1p_sum_fn_usdt", cum.columns)
            self.assertIn("sens_touch0p_sum_fn_usdt", cum.columns)
            self.assertIn("incomplete_kline_count", cum.columns)


if __name__ == "__main__":
    unittest.main()
