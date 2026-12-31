import concurrent.futures
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pre_entry_gate import log_paper_signals_from_gate


class TestAtomicSqliteSignalDeduplication(unittest.TestCase):
    def test_concurrent_workers_produce_zero_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            gate = {
                "signal_date": "2026-12-31", "check_time_ub": "2026-12-31 08:00:02",
                "signal_time_ms": 1_798_675_202_000, "symbol": "MAGMAUSDT",
                "live_bid": 4.30, "live_ask": 4.302, "live_mid": 4.301, "live_spread_pct": 0.0465,
                "live_book_time_ms": 1_798_675_201_900, "live_book_response_local_ms": 1_798_675_202_000,
                "live_book_age_ms": 100, "live_book_clock_skew_ms": 0, "live_book_freshness_status": "FRESH", "live_book_is_fresh": True,
                "live_std_min_depth_10bps_usdt": 120_000.0, "live_std_depth_covered": True,
                "live_depth_event_time": 1_798_675_201_900, "live_depth_transaction_time": 1_798_675_201_900,
                "live_depth_last_update_id": 42, "live_depth_response_local_ms": 1_798_675_202_000,
                "live_depth_age_ms": 100, "live_depth_clock_skew_ms": 0, "live_depth_freshness_status": "FRESH", "live_depth_is_fresh": True,
                "live_rpi_available": False, "live_rpi_min_depth_10bps_usdt": None,
                "live_last_funding_rate_pct": 0.01, "mins_to_funding": 239.9,
                "funding_blocked": False, "gate_passed": True, "no_trade_reason": "",
            }
            bar_ms = 1_798_674_900_000

            def worker(i: int):
                g = {**gate, "signal_time_ms": gate["signal_time_ms"] + i * 100}
                return log_paper_signals_from_gate(
                    g, "LONG", "POST_0800_PRE_FUNDING_DRIFT_FADE", bar_ms,
                    execution_modes=("MAKER", "TAKER"), base_dir=base,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                results = list(ex.map(worker, range(6)))

            total_logged = sum(len(r) for r in results)
            self.assertEqual(total_logged, 2)  # Exactly 1 MAKER + 1 TAKER across 6 concurrent callers!
            df = pd.read_csv(base / "data" / "signals" / "paper_signals_2026-12-31.csv")
            self.assertEqual(len(df), 2)
            self.assertEqual(set(df["execution_mode"]), {"MAKER", "TAKER"})


if __name__ == "__main__":
    unittest.main()
