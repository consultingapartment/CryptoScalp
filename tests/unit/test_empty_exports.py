import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_1005 import (
    build_symbol_report_row,
    compute_partial_rv_contiguous_only,
    compute_session_rv_3h,
    run_1005_collector,
)
from common import (
    FUNDING_COLUMNS, KLINE_COLUMNS, REPORT_COLUMNS, SNAPSHOT_COLUMNS,
    read_csv_safe, validate_exact_session_window, write_csv_with_headers,
)
from helpers import make_exact_session_bars


class TestExactSessionWindowDuplicatesAndEmptyExports(unittest.TestCase):
    def test_empty_snapshot_collector_writes_all_non_zero_header_csvs(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d = "2026-12-31"
            write_csv_with_headers(pd.DataFrame(), base / "data" / "snapshots" / f"snapshot_{d}.csv", SNAPSHOT_COLUMNS)
            run_1005_collector(target_date=d, base_dir=base)
            for rel, cols in [
                (f"data/klines/klines_{d}.csv", KLINE_COLUMNS),
                (f"data/klines_1m/klines_1m_{d}.csv", KLINE_COLUMNS),
                (f"data/funding/funding_{d}.csv", FUNDING_COLUMNS),
                (f"data/reports/report_{d}.csv", REPORT_COLUMNS),
            ]:
                p = base / rel
                self.assertGreater(p.stat().st_size, 0, f"0-byte CSV: {rel}")
                self.assertEqual(list(read_csv_safe(p).columns), cols)

    def test_duplicate_timestamp_37_rows_rejected_not_silently_dropped(self):
        d = "2026-12-31"
        k5 = make_exact_session_bars(d, "5m")
        # Append 37th row with DUPLICATE timestamp of bar 5 but DIFFERENT OHLC!
        dup_row = k5.iloc[5].copy()
        dup_row["close"] = 123.45
        k5_37 = pd.concat([k5, pd.DataFrame([dup_row])], ignore_index=True)

        self.assertFalse(validate_exact_session_window(k5_37, d, "5m"))
        self.assertTrue(math.isnan(compute_session_rv_3h(k5_37, d, "5m")))
        rv_p, gaps, _ = compute_partial_rv_contiguous_only(k5_37, d, step_ms=300_000)
        self.assertTrue(math.isnan(rv_p))
        self.assertEqual(gaps, -1)

    def test_exact_session_window_rejects_shifted_missing_or_extra_bars(self):
        d = "2026-12-31"
        k5 = make_exact_session_bars(d, "5m")
        self.assertTrue(validate_exact_session_window(k5, d, "5m"))

        # Shifted 06:55-09:50 (36 bars, wrong start time!) -> REJECTED
        k5_shifted = k5.copy()
        k5_shifted["open_time_utc_ms"] = k5_shifted["open_time_utc_ms"] - 300_000
        self.assertFalse(validate_exact_session_window(k5_shifted, d, "5m"))
        self.assertTrue(math.isnan(compute_session_rv_3h(k5_shifted, d, "5m")))

        # 07:05-10:00 (35 bars) -> REJECTED
        self.assertFalse(validate_exact_session_window(k5.iloc[1:], d, "5m"))

        # 37 bars (extra 10:00 bar) -> REJECTED
        extra = k5.iloc[-1].copy()
        extra["open_time_utc_ms"] += 300_000
        self.assertFalse(validate_exact_session_window(pd.concat([k5, pd.DataFrame([extra])], ignore_index=True), d, "5m"))

    def test_partial_rv_never_computes_return_across_gap(self):
        # Bar 0 at 07:00 (100->100), Bar 1 MISSING (07:05), Bar 2 at 07:10 opens at 200->200 (huge cross-gap jump!)
        # Contiguous-only partial RV MUST ignore 100->200 cross-gap jump and return 0.0% with gap_count=1!
        t0 = int(dt.datetime.fromisoformat("2026-12-31T07:00:00+08:00").timestamp() * 1000)
        k_gap = pd.DataFrame([
            {"open_time_utc_ms": t0, "open": 100.0, "close": 100.0},
            {"open_time_utc_ms": t0 + 600_000, "open": 200.0, "close": 200.0},
        ])
        rv_p, gaps, _ = compute_partial_rv_contiguous_only(k_gap, "2026-12-31", step_ms=300_000)
        self.assertEqual(gaps, 1)
        self.assertAlmostEqual(rv_p, 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
