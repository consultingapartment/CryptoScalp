import concurrent.futures
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))
from pre_entry_gate import log_paper_signals_from_gate


def _run_single_trigger(base_dir: Path, bar_idx: int) -> int:
    bar_ms = 1_798_675_500_000 + bar_idx * 300_000
    gate = {
        "signal_date": "2026-12-31", "check_time_ub": "2026-12-31 08:05:00",
        "signal_time_ms": bar_ms, "quote_exchange_time_ms": bar_ms,
        "quote_received_local_ms": bar_ms + 5, "quote_fetch_rtt_ms": 12.5,
        "quote_exchange_to_local_ms": 5, "execution_proxy_time_ms": bar_ms,
        "execution_time_actual_ms": None,
        "symbol": "REDUSDT", "live_bid": 0.123, "live_ask": 0.12302, "live_mid": 0.12301,
        "live_spread_pct": 0.016, "live_book_time_ms": bar_ms, "live_book_response_local_ms": bar_ms + 5,
        "live_book_age_ms": 0, "live_book_clock_skew_ms": 0, "live_book_freshness_status": "FRESH", "live_book_is_fresh": True,
        "live_std_min_depth_10bps_usdt": 150_000.0, "live_std_depth_covered": True,
        "live_depth_event_time": bar_ms, "live_depth_transaction_time": bar_ms,
        "live_depth_last_update_id": 1, "live_depth_response_local_ms": bar_ms + 5,
        "live_depth_age_ms": 0, "live_depth_clock_skew_ms": 0, "live_depth_freshness_status": "FRESH", "live_depth_is_fresh": True,
        "live_rpi_available": False, "live_rpi_min_depth_10bps_usdt": None,
        "live_last_funding_rate_pct": 0.01, "mins_to_funding": 235.0,
        "funding_blocked": False, "gate_passed": True, "no_trade_reason": "",
    }
    res = log_paper_signals_from_gate(
        gate, "LONG", "INTRADAY_IMPULSE_MOMENTUM", bar_ms,
        execution_modes=("MAKER", "TAKER"),
        max_events_per_coin_per_day=2,
        base_dir=base_dir,
    )
    return len(res)


class TestConcurrentDailyCoinSignalCap(unittest.TestCase):
    def test_8_concurrent_threads_cannot_exceed_max_signals_per_coin_per_day(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(lambda i: _run_single_trigger(base, i), range(8)))
            df = pd.read_csv(base / "data" / "signals" / "paper_signals_2026-12-31.csv")
            self.assertEqual(df["trigger_bar_open_ms"].nunique(), 2)
            self.assertEqual(len(df), 4)
            self.assertEqual(set(df["execution_mode"]), {"MAKER", "TAKER"})

    def test_8_concurrent_os_processes_cannot_exceed_max_signals_per_coin_per_day(self):
        with tempfile.TemporaryDirectory() as td:
            procs = []
            for i in range(8):
                snippet = (
                    f"import sys; from pathlib import Path; "
                    f"sys.path.insert(0, {str(PROJECT_DIR)!r}); "
                    f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                    f"from test_concurrent_daily_cap import _run_single_trigger; "
                    f"_run_single_trigger(Path({td!r}), {i})"
                )
                procs.append(subprocess.Popen([sys.executable, "-c", snippet], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

            for p in procs:
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"Child process failed: {err}")

            df = pd.read_csv(Path(td) / "data" / "signals" / "paper_signals_2026-12-31.csv")
            self.assertEqual(df["trigger_bar_open_ms"].nunique(), 2)
            self.assertEqual(len(df), 4)
            self.assertEqual(set(df["execution_mode"]), {"MAKER", "TAKER"})


if __name__ == "__main__":
    unittest.main()
