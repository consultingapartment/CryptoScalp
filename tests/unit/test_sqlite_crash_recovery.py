import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import make_exact_session_bars
from paper_trade_evaluator import evaluate_day
from pre_entry_gate import export_signals_csv_from_sqlite, log_paper_signals_from_gate


class TestSqliteCrashRecovery(unittest.TestCase):
    def test_crash_after_sqlite_commit_recovers_full_signals_into_csv_and_evaluator(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d = "2026-12-31"
            k5 = make_exact_session_bars(d, "5m", overrides={
                12: {"open": 100.2, "high": 100.4, "low": 99.8, "close": 100.1},
                13: {"open": 100.1, "high": 101.5, "low": 100.0, "close": 101.2},
            })
            (base / "data" / "klines").mkdir(parents=True)
            k5.to_csv(base / "data" / "klines" / f"klines_{d}.csv", index=False)

            t12 = int(k5.iloc[12]["open_time_utc_ms"])
            gate = {
                "signal_date": d, "check_time_ub": f"{d} 08:00:00",
                "signal_time_ms": t12, "quote_exchange_time_ms": t12,
                "quote_received_local_ms": t12 + 5, "execution_proxy_time_ms": t12,
                "symbol": "TESTUSDT", "live_bid": 100.0, "live_ask": 100.02, "live_mid": 100.01,
                "live_spread_pct": 0.02, "live_book_time_ms": t12, "live_book_response_local_ms": t12 + 5,
                "live_book_age_ms": 0, "live_book_clock_skew_ms": 0, "live_book_freshness_status": "FRESH", "live_book_is_fresh": True,
                "live_std_min_depth_10bps_usdt": 100_000.0, "live_std_depth_covered": True,
                "live_depth_event_time": t12, "live_depth_transaction_time": t12, "live_depth_last_update_id": 1,
                "live_depth_response_local_ms": t12 + 10, "live_depth_age_ms": 0, "live_depth_clock_skew_ms": 0,
                "live_depth_freshness_status": "FRESH", "live_depth_is_fresh": True,
                "live_rpi_available": False, "live_rpi_min_depth_10bps_usdt": None,
                "live_last_funding_rate_pct": 0.01, "mins_to_funding": 240.0,
                "funding_blocked": False, "gate_passed": True, "no_trade_reason": "",
            }

            # Simulate crash: SQLite commits, CSV export skipped (never written!)
            inserted = log_paper_signals_from_gate(
                gate, "LONG", "CRASH_TEST", t12,
                execution_modes=("MAKER", "TAKER"), tp_pct=1.0, sl_pct=1.0,
                export_csv=False, base_dir=base,
            )
            self.assertEqual(len(inserted), 2)
            csv_path = base / "data" / "signals" / f"paper_signals_{d}.csv"
            self.assertFalse(csv_path.exists())

            # Recovery 1: direct export rebuilds CSV with all 2 rows
            export_signals_csv_from_sqlite(d, base_dir=base)
            self.assertTrue(csv_path.exists())
            self.assertEqual(len(pd.read_csv(csv_path)), 2)

            # Recovery 2: delete CSV again, run evaluate_day() -> auto-recovers from SQLite and evaluates both!
            csv_path.unlink()
            eval_df = evaluate_day(d, base_dir=base)
            self.assertTrue(csv_path.exists())
            self.assertEqual(len(eval_df), 2)
            self.assertEqual(set(eval_df["execution_mode"]), {"MAKER", "TAKER"})


if __name__ == "__main__":
    unittest.main()
