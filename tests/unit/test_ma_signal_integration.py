import datetime as dt
import inspect
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import collect_1005
import common
import ma_context
import paper_trade_evaluator
import scan_0600
import pre_entry_gate
import signal_generator
import telegram_notifier


def _mk_bars(
    start_px: float,
    step: float,
    n: int,
    t0_ms: int,
    interval_ms: int = 300_000,
    buy_pct: float = 55.0,
):
    out = []
    px = start_px
    for i in range(n):
        o = px
        c = px + step
        h = max(o, c) + abs(step) * 0.4
        l = min(o, c) - abs(step) * 0.4
        ot = t0_ms + i * interval_ms
        ct = ot + interval_ms - 1
        vol = 100.0
        qvol = vol * c
        buy_base = vol * (buy_pct / 100.0)
        out.append([ot, o, h, l, c, vol, ct, qvol, 50, buy_base, qvol * (buy_pct / 100.0), "0"])
        px = c
    return out


def _mk_gate(symbol: str, bar_ms: int, date_str: str, passed: bool, reason: str = "") -> dict:
    gate = {col: None for col in common.SIGNAL_COLUMNS}
    gate.update(
        {
            "signal_date": date_str,
            "check_time_ub": f"{date_str} 08:05:10",
            "signal_time_ms": bar_ms,
            "quote_exchange_time_ms": bar_ms,
            "quote_received_local_ms": bar_ms + 5,
            "quote_fetch_rtt_ms": 12.0,
            "quote_exchange_to_local_ms": 5,
            "execution_proxy_time_ms": bar_ms,
            "execution_time_actual_ms": None,
            "symbol": symbol,
            "live_bid": 1000.0,
            "live_ask": 1000.1,
            "live_mid": 1000.05,
            "live_spread_pct": 0.01,
            "live_book_time_ms": bar_ms,
            "live_book_response_local_ms": bar_ms + 5,
            "live_book_age_ms": 0,
            "live_book_clock_skew_ms": 0,
            "live_book_freshness_status": "FRESH",
            "live_book_is_fresh": True,
            "live_std_min_depth_10bps_usdt": 150_000.0,
            "live_std_depth_covered": True,
            "live_depth_event_time": bar_ms,
            "live_depth_transaction_time": bar_ms,
            "live_depth_last_update_id": 1,
            "live_depth_response_local_ms": bar_ms + 5,
            "live_depth_age_ms": 0,
            "live_depth_clock_skew_ms": 0,
            "live_depth_freshness_status": "FRESH",
            "live_depth_is_fresh": True,
            "live_rpi_available": False,
            "live_rpi_min_depth_10bps_usdt": None,
            "live_last_funding_rate_pct": 0.01,
            "mins_to_funding": 235.0,
            "funding_blocked": False,
            "gate_passed": passed,
            "no_trade_reason": reason,
        }
    )
    return gate


class TestMaSignalIntegration(unittest.TestCase):
    def test_01_module_interface_signatures_locked(self):
        self.assertTrue(hasattr(ma_context, "DEFAULT_CUMULATIVE_SUMMARY_FILENAME"))
        self.assertTrue(hasattr(ma_context, "strict_int_ms"))
        self.assertTrue(hasattr(ma_context, "require_strict_int"))
        self.assertTrue(hasattr(ma_context, "require_bool"))
        self.assertTrue(hasattr(ma_context, "require_hhmm"))
        self.assertTrue(hasattr(signal_generator, "normalize_and_validate_signal_generator_config"))
        self.assertIn("server_ms", inspect.signature(ma_context.evaluate_ma_context).parameters)
        self.assertIn("server_ms", inspect.signature(ma_context.compute_trade_plan).parameters)
        self.assertIn("server_ms", inspect.signature(ma_context.build_market_regime_tag).parameters)
        self.assertIn("enforce_continuity", inspect.signature(ma_context.build_market_regime_tag).parameters)
        self.assertIn("enforce_continuity", inspect.signature(ma_context.validate_closed_klines).parameters)
        self.assertIn("filename", inspect.signature(ma_context.load_paper_track_record).parameters)
        gate_params = set(inspect.signature(pre_entry_gate.log_paper_signal).parameters.keys())
        for req in (
            "symbol",
            "side",
            "setup_name",
            "trigger_bar_open_ms",
            "strategy_signal_time_ms",
            "max_events_per_coin_per_day",
        ):
            self.assertIn(req, gate_params)
        self.assertIn("records", inspect.signature(telegram_notifier.format_signals_message).parameters)

    def test_02_pit_close_time_open_alignment_volume_and_schema(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 5, t0, 300_000)
        srv = bars[-1][6] + 1000

        ma_context.validate_closed_klines(bars, server_ms=srv, expected_interval_ms=300_000, min_fields=10)

        bad_close = [list(b) for b in bars]
        bad_close[-1][6] = bad_close[-1][0] + 60_000 - 1
        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(bad_close, server_ms=srv, expected_interval_ms=300_000, min_fields=10)

        bad_open = [list(b) for b in bars]
        bad_open[0][0] += 1000
        bad_open[0][6] += 1000
        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(bad_open, server_ms=srv, expected_interval_ms=300_000, min_fields=10)

        bad_vol = [list(b) for b in bars]
        bad_vol[-1][9] = bad_vol[-1][5] + 1.0
        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(bad_vol, server_ms=srv, expected_interval_ms=300_000, min_fields=10)

        trunc_raw = list(bars[:-1]) + [bars[-1][:8]]
        with mock.patch.object(signal_generator, "get_json", return_value=trunc_raw):
            out, st = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 10, srv, {})
            self.assertEqual(out, [])
            self.assertEqual(st, "INVALID_KLINE_SCHEMA")

    def test_03_fractional_and_bool_periods_rejected(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        b5 = _mk_bars(100.0, 0.1, 110, t0)
        for bad_p5 in ([9.8, 29, 99], [9, 29.5, 99], [True, 29, 99], [np.bool_(True), 29, 99], [29, 9, 99]):
            with self.assertRaises(ValueError):
                ma_context.evaluate_ma_context(b5, [], "LONG", ma_cfg={"periods_5m": bad_p5})
        with self.assertRaises(ValueError):
            ma_context.calc_ma(np.linspace(100, 110, 20), 9.5)
        with self.assertRaises(ValueError):
            ma_context.calc_ma(np.linspace(100, 110, 20), True)
        with self.assertRaises(ValueError):
            ma_context.get_tf_direction(b5, fast=9.2, slow=29)
        with self.assertRaises(ValueError):
            signal_generator.evaluate_ma_pullback_rejection(b5, "08:00", {"enabled": True, "periods": [9.8, 29, 99]})

    def test_04_fractional_nan_inf_timestamps_rejected(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 5, t0, 300_000)
        srv = bars[-1][6] + 1000
        for bad_ts in (float(t0) + 0.9, float("nan"), float("inf"), float("-inf"), -100, True, np.bool_(True), "1800000000000.5"):
            b_open = [list(b) for b in bars]
            b_open[0][0] = bad_ts
            with self.assertRaises(ValueError):
                ma_context.validate_closed_klines(b_open, server_ms=srv, expected_interval_ms=300_000)

            b_close = [list(b) for b in bars]
            b_close[-1][6] = bad_ts
            with self.assertRaises(ValueError):
                ma_context.validate_closed_klines(b_close, server_ms=srv, expected_interval_ms=300_000)

            with mock.patch.object(signal_generator, "get_json", return_value=b_close):
                out, st = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 10, srv, {})
                self.assertEqual(out, [])
                self.assertTrue(st.startswith("INVALID_KLINES"))

    def test_05_config_bounds_mtf_strict_sl_upper_bound_and_tp_overflow(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-02T22:00:00+08:00").timestamp() * 1000)
        b5 = _mk_bars(100.0, +0.1, 110, t0, 300_000)
        b15 = _mk_bars(100.0, +0.3, 35, t0, 900_000)
        b1h = _mk_bars(100.0, +0.5, 35, t0 - 35 * 3_600_000, 3_600_000)
        srv = max(b5[-1][6], b15[-1][6]) + 1000

        r_strict = ma_context.evaluate_ma_context(
            b5, b15, "LONG", ma_cfg={"require_htf_1h_4h": True}, closed_1h=b1h, closed_4h=[], server_ms=srv
        )
        self.assertFalse(r_strict["ma_available"])
        self.assertEqual(r_strict["ma_tag"], "MA_CONTEXT_UNAVAILABLE")

        with self.assertRaises(ValueError):
            ma_context.compute_trade_plan(b5, "LONG", 1.0, 0.5, plan_cfg={"max_sl_pct": 150.0}, server_ms=srv)
        with self.assertRaises(ValueError):
            ma_context.compute_trade_plan(b5, "LONG", 1.0, 100.0, server_ms=srv)
        with self.assertRaises(ValueError):
            ma_context.compute_trade_plan(b5, "LONG", 1.0, 0.5, plan_cfg={"sl_buffer_pct": 100.0}, server_ms=srv)
        with self.assertRaises(ValueError):
            ma_context.compute_trade_plan(
                b5, "LONG", 1.0, 0.5, plan_cfg={"min_sl_pct": 2.0, "max_sl_pct": 5.0, "rr_ratio": 1e308}, server_ms=srv
            )

    def test_06_strategy_threshold_nan_and_range_validation(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T00:00:00+08:00").timestamp() * 1000)
        b5 = _mk_bars(100.0, 0.1, 105, t0, 300_000)
        base_imp = {
            "enabled": True,
            "min_bar_log_ret_pct": 0.55,
            "min_vol_ratio": 1.5,
            "long_min_taker_buy_pct": 58.0,
            "short_max_taker_buy_pct": 42.0,
        }
        with self.assertRaises(ValueError):
            signal_generator.evaluate_impulse_momentum(b5, "08:10", {**base_imp, "bb_climax_std": float("nan")})
        with self.assertRaises(ValueError):
            signal_generator.evaluate_impulse_momentum(b5, "08:10", {**base_imp, "max_adverse_wick_ratio": 1.2})
        with self.assertRaises(ValueError):
            signal_generator.evaluate_impulse_momentum(b5, "08:10", {**base_imp, "long_min_taker_buy_pct": 105.0})
        with self.assertRaises(ValueError):
            signal_generator.evaluate_ma_pullback_rejection(b5, "08:10", {"enabled": True, "pullback_lookback_bars": 0})
        with self.assertRaises(ValueError):
            signal_generator.evaluate_zscore_reversion(b5, "08:10", {"enabled": True, "lookback_bars": 1, "z_threshold": 2.2})
        with self.assertRaises(ValueError):
            signal_generator.validate_signal_generator_config({"impulse_momentum": {**base_imp, "bb_climax_std": float("nan")}})
        self.assertTrue(math.isnan(ma_context.calc_bollinger_z(np.linspace(100, 110, 10), period=20)))

    def test_07_continuity_false_allows_gap_but_still_enforces_open_close_pit(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 10, t0, 300_000)
        gap_bars = bars[:4] + bars[5:]
        srv = gap_bars[-1][6] + 1000

        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(gap_bars, server_ms=srv, expected_interval_ms=300_000, enforce_continuity=True)

        ma_context.validate_closed_klines(gap_bars, server_ms=srv, expected_interval_ms=300_000, enforce_continuity=False)

        bad_close = [list(b) for b in gap_bars]
        bad_close[-1][6] = bad_close[-1][0] + 60_000 - 1
        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(bad_close, server_ms=srv, expected_interval_ms=300_000, enforce_continuity=False)

        bad_open = [list(b) for b in gap_bars]
        bad_open[0][0] += 500
        bad_open[0][6] += 500
        with self.assertRaises(ValueError):
            ma_context.validate_closed_klines(bad_open, server_ms=srv, expected_interval_ms=300_000, enforce_continuity=False)

    def test_08_negative_rv_excluded_and_pd_na_safe(self):
        snap = pd.DataFrame({"rv_1h_cc_pct": [1.0, -5.0, np.inf, -np.inf, np.nan]})
        tag = ma_context.build_market_regime_tag(snap, [])
        self.assertIn("candidate_avg_rv=1.00%", tag)

        self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": pd.NA}))
        self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": -1.5}))
        self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": None}))
        self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": "N/A"}))
        self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": True}))
        self.assertEqual(signal_generator._extract_finite_rv({"rv_1h_cc_pct": 1.25}), 1.25)

        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        b5 = _mk_bars(100.0, 0.1, 15, t0)
        self.assertEqual(ma_context.compute_trade_plan(b5, "LONG", 1.0, 0.5, rv_1h_pct=pd.NA)["stretch_x"], 0.0)
        self.assertEqual(ma_context.compute_trade_plan(b5, "LONG", 1.0, 0.5, rv_1h_pct=-2.5)["stretch_x"], 0.0)

    def test_09_unsupported_interval_rejected_without_api_call(self):
        with mock.patch.object(signal_generator, "get_json", return_value=[]) as mocked:
            out, st = signal_generator._fetch_validated_closed_klines("BTCUSDT", "unsupported", 20, 1_800_000_000_000, {})
        self.assertEqual(out, [])
        self.assertTrue(st.startswith("UNSUPPORTED_INTERVAL"))
        mocked.assert_not_called()

    def test_10_dynamic_kline_limit_scales_for_custom_zscore_bb_and_ma_periods(self):
        lim_z = signal_generator.compute_required_kline_limits(
            {
                "ma_context": {"enabled": False},
                "ma_pullback_rejection": {"enabled": False},
                "impulse_momentum": {"enabled": False},
                "zscore_reversion": {"enabled": True, "lookback_bars": 50, "z_threshold": 2.2},
            }
        )
        self.assertGreaterEqual(lim_z["5m"], 52)

        lim_bb = signal_generator.compute_required_kline_limits(
            {
                "ma_context": {"enabled": False},
                "ma_pullback_rejection": {"enabled": False},
                "impulse_momentum": {"enabled": True, "bb_period": 40, "bb_climax_std": 2.3},
                "zscore_reversion": {"enabled": False},
            }
        )
        self.assertGreaterEqual(lim_bb["5m"], 42)

        lim_ma_sma = signal_generator.compute_required_kline_limits(
            {
                "ma_context": {"enabled": True, "ma_type": "SMA", "periods_5m": [9, 29, 150], "periods_15m": [9, 80]},
                "ma_pullback_rejection": {"enabled": False},
                "impulse_momentum": {"enabled": False},
                "zscore_reversion": {"enabled": False},
            }
        )
        self.assertGreaterEqual(lim_ma_sma["5m"], 152)
        self.assertGreaterEqual(lim_ma_sma["15m"], 82)
        self.assertGreaterEqual(lim_ma_sma["1h"], 82)

        lim_pb_ema = signal_generator.compute_required_kline_limits(
            {
                "ma_context": {"enabled": False, "ma_type": "SMA"},
                "ma_pullback_rejection": {"enabled": True, "ma_type": "EMA", "periods": [9, 29, 150]},
                "impulse_momentum": {"enabled": False},
                "zscore_reversion": {"enabled": False},
            }
        )
        self.assertGreaterEqual(lim_pb_ema["5m"], 302)

    def test_11_ma_type_precedence_pullback_ema_when_ma_context_disabled(self):
        sg_cfg = {
            "ma_context": {"enabled": False, "ma_type": "SMA"},
            "ma_pullback_rejection": {"enabled": True, "ma_type": "EMA", "periods": [9, 29, 99]},
        }
        self.assertEqual(signal_generator.resolve_regime_ma_type(sg_cfg), "EMA")
        sg_cfg_ma_on = {
            "ma_context": {"enabled": True, "ma_type": "SMA"},
            "ma_pullback_rejection": {"enabled": True, "ma_type": "EMA", "periods": [9, 29, 99]},
        }
        self.assertEqual(signal_generator.resolve_regime_ma_type(sg_cfg_ma_on), "SMA")

    def test_12_real_pre_entry_gate_no_trade_dedup_and_cap_integration(self):
        # Daily cap counts unique trigger_bar_open_ms per symbol,
        # not the number of setup names or execution-mode rows.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = int(dt.datetime.fromisoformat("2027-01-03T08:00:00+08:00").timestamp() * 1000)
            t2 = t1 + 300_000
            t3 = t2 + 300_000

            with mock.patch.object(pre_entry_gate, "PROJECT_ROOT", root), \
                 mock.patch.object(common, "PROJECT_ROOT", root):
                with mock.patch.object(
                    pre_entry_gate,
                    "check_live_entry_gate",
                    return_value=_mk_gate("ZECUSDT", t1, "2027-01-03", passed=False, reason="spread_high(0.10%)"),
                ):
                    r1 = pre_entry_gate.log_paper_signal(
                        symbol="ZECUSDT",
                        side="SHORT",
                        setup_name="MA_PULLBACK_REJECTION",
                        trigger_bar_open_ms=t1,
                        execution_modes=("MAKER", "TAKER"),
                        tp_pct=1.0,
                        sl_pct=0.65,
                        hold_min=20,
                        fill_timeout_min=5,
                        strategy_signal_time_ms=t1 + 500,
                        max_events_per_coin_per_day=2,
                    )
                self.assertEqual(len(r1), 2)
                self.assertTrue(all(r["decision"] == "NO_TRADE" for r in r1))

                with mock.patch.object(
                    pre_entry_gate,
                    "check_live_entry_gate",
                    return_value=_mk_gate("ZECUSDT", t1, "2027-01-03", passed=True),
                ):
                    r2 = pre_entry_gate.log_paper_signal(
                        symbol="ZECUSDT",
                        side="LONG",
                        setup_name="INTRADAY_IMPULSE_MOMENTUM",
                        trigger_bar_open_ms=t1,
                        execution_modes=("MAKER", "TAKER"),
                        tp_pct=1.0,
                        sl_pct=0.65,
                        hold_min=20,
                        fill_timeout_min=5,
                        strategy_signal_time_ms=t1 + 1000,
                        max_events_per_coin_per_day=2,
                    )
                self.assertEqual(len(r2), 2)
                self.assertTrue(all(r["decision"] == "LONG" for r in r2))

                with mock.patch.object(
                    pre_entry_gate,
                    "check_live_entry_gate",
                    return_value=_mk_gate("ZECUSDT", t1, "2027-01-03", passed=True),
                ):
                    r1_dup = pre_entry_gate.log_paper_signal(
                        symbol="ZECUSDT",
                        side="SHORT",
                        setup_name="MA_PULLBACK_REJECTION",
                        trigger_bar_open_ms=t1,
                        execution_modes=("MAKER", "TAKER"),
                        strategy_signal_time_ms=t1 + 1500,
                        max_events_per_coin_per_day=2,
                    )
                self.assertEqual(r1_dup, [])

                with mock.patch.object(
                    pre_entry_gate,
                    "check_live_entry_gate",
                    return_value=_mk_gate("ZECUSDT", t2, "2027-01-03", passed=True),
                ):
                    r3 = pre_entry_gate.log_paper_signal(
                        symbol="ZECUSDT",
                        side="LONG",
                        setup_name="MEAN_REVERSION_ZSCORE",
                        trigger_bar_open_ms=t2,
                        execution_modes=("MAKER", "TAKER"),
                        strategy_signal_time_ms=t2 + 500,
                        max_events_per_coin_per_day=2,
                    )
                self.assertEqual(len(r3), 2)

                with mock.patch.object(
                    pre_entry_gate,
                    "check_live_entry_gate",
                    return_value=_mk_gate("ZECUSDT", t3, "2027-01-03", passed=True),
                ):
                    r4_cap = pre_entry_gate.log_paper_signal(
                        symbol="ZECUSDT",
                        side="LONG",
                        setup_name="INTRADAY_IMPULSE_MOMENTUM",
                        trigger_bar_open_ms=t3,
                        execution_modes=("MAKER", "TAKER"),
                        strategy_signal_time_ms=t3 + 500,
                        max_events_per_coin_per_day=2,
                    )
                self.assertEqual(r4_cap, [])

    def test_13_primary_only_regime_btc_independent_and_limit_enforced_mock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "snapshots").mkdir(parents=True)
            (root / "data" / "signals").mkdir(parents=True)
            (root / "data" / "reports").mkdir(parents=True)

            pd.DataFrame(
                [
                    {"symbol": "ZECUSDT", "is_top_candidate": True, "rv_1h_cc_pct": 0.80},
                    {"symbol": "DOGEUSDT", "is_top_candidate": False, "rv_1h_cc_pct": 5.00},
                    {"symbol": "NEGUSDT", "is_top_candidate": False, "rv_1h_cc_pct": -3.00},
                ]
            ).to_csv(root / "data" / "snapshots" / "snapshot_2027-01-03.csv", index=False)

            t_0805 = int(dt.datetime.fromisoformat("2027-01-03T08:05:10+08:00").timestamp() * 1000)
            t_first_5m = int(dt.datetime.fromisoformat("2027-01-03T08:00:00+08:00").timestamp() * 1000) - 119 * 300_000
            b5 = _mk_bars(1000.0, +0.5, 120, t_first_5m, 300_000, buy_pct=62.0)
            last_o = b5[-2][4]
            last_c = last_o * 1.008
            b5[-1] = [b5[-1][0], last_o, last_c * 1.0005, last_o, last_c, 250.0, b5[-1][6], 250.0 * last_c, 200, 160.0, 160.0 * last_c, "0"]
            t_1h_start = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000) - 39 * 3_600_000
            b1h_btc = _mk_bars(90000.0, +100.0, 40, t_1h_start, 3_600_000)

            requested_limits: dict[tuple[str, str], int] = {}

            def fake_get_json(path, params=None, cfg=None):
                if path == "/fapi/v1/time":
                    return {"serverTime": t_0805}
                if path == "/fapi/v1/klines":
                    lim = int(params["limit"])
                    requested_limits[(params["symbol"], params["interval"])] = lim
                    if params["symbol"] == "BTCUSDT" and params["interval"] == "1h":
                        return b1h_btc[-lim:]
                    if params["interval"] == "5m":
                        return b5[-lim:]
                return []

            gate_calls: list[tuple[str, int | None]] = []

            def fake_gate(symbol, hold_min=None, **kw):
                gate_calls.append((symbol, hold_min))
                passed = hold_min == 20
                return _mk_gate(symbol, t_0805, "2027-01-03", passed=passed, reason="" if passed else "spread_high")

            test_cfg = {
                "signal_generator": {
                    "session_start_ub": "07:00",
                    "session_end_ub": "09:45",
                    "max_signals_per_coin_per_day": 3,
                    "execution_modes": ["MAKER", "TAKER"],
                    "default_tp_pct": 1.0,
                    "default_sl_pct": 0.65,
                    "default_hold_min": 20,
                    "default_fill_timeout_min": 5,
                    "fetch_btc_1h_regime": True,
                    "market_regime_use_primary_only": True,
                    "ma_context": {"enabled": False, "ma_type": "SMA"},
                    "trade_plan": {"use_structural_sl": True},
                    "post_0800_pre_funding_drift_fade": {"enabled": True, "min_pre30_abs_pct": 0.10, "max_pre30_abs_pct": 5.0, "hold_min": 15},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": True, "start_ub": "07:05", "min_bar_log_ret_pct": 0.55, "min_vol_ratio": 1.5, "long_min_taker_buy_pct": 58.0, "short_max_taker_buy_pct": 42.0, "bb_period": 40, "bb_climax_std": 5.0, "hold_min": 20},
                    "zscore_reversion": {"enabled": False},
                },
                "pre_entry_gate": {"default_hold_min": 20, "default_fill_timeout_min": 5},
                "telegram": {"enabled": True, "notify_on_no_trade_signals": False},
            }

            sent_texts: list[str] = []
            with mock.patch.object(signal_generator, "PROJECT_ROOT", root), \
                 mock.patch.object(pre_entry_gate, "PROJECT_ROOT", root), \
                 mock.patch.object(common, "PROJECT_ROOT", root), \
                 mock.patch.object(signal_generator, "get_json", side_effect=fake_get_json), \
                 mock.patch.object(signal_generator, "load_config", return_value=test_cfg), \
                 mock.patch.object(pre_entry_gate, "load_config", return_value=test_cfg), \
                 mock.patch.object(pre_entry_gate, "check_live_entry_gate", side_effect=fake_gate), \
                 mock.patch.object(
                     telegram_notifier,
                     "send_telegram_message",
                     side_effect=lambda txt, **kw: (sent_texts.append(txt), True)[1],
                 ):
                emitted = signal_generator.run_signal_cycle(target_date="2027-01-03")

            self.assertGreaterEqual(requested_limits[("ZECUSDT", "5m")], 42)
            self.assertEqual(gate_calls, [("ZECUSDT", 15), ("ZECUSDT", 20)])

            csv_df = pd.read_csv(root / "data" / "signals" / "paper_signals_2027-01-03.csv")
            fade_decs = set(csv_df[csv_df["setup_name"] == "POST_0800_PRE_FUNDING_DRIFT_FADE"]["decision"])
            imp_decs = set(csv_df[csv_df["setup_name"] == "INTRADAY_IMPULSE_MOMENTUM"]["decision"])
            self.assertEqual(fade_decs, {"NO_TRADE"})
            self.assertEqual(imp_decs, {"LONG"})
            self.assertEqual(len(emitted), 4)

            self.assertEqual(len(sent_texts), 1)
            self.assertIn("INTRADAY_IMPULSE_MOMENTUM", sent_texts[0])
            self.assertNotIn("NO_TRADE", sent_texts[0])
            self.assertIn("avg RV 0.80%", sent_texts[0])
            self.assertIn("BTC 1H↑", sent_texts[0])

    def test_14_telegram_notify_signals_filters_no_trade_directly(self):
        mixed = [
            {
                "symbol": "ZECUSDT",
                "setup_name": "POST_0800_PRE_FUNDING_DRIFT_FADE",
                "trigger_bar_open_ms": 1_800_000_000_000,
                "execution_mode": "MAKER",
                "decision": "NO_TRADE",
                "no_trade_reason": "spread_high",
            },
            {
                "symbol": "ZECUSDT",
                "setup_name": "INTRADAY_IMPULSE_MOMENTUM",
                "trigger_bar_open_ms": 1_800_000_000_000,
                "execution_mode": "MAKER",
                "decision": "LONG",
                "live_bid": 1000.0,
                "live_ask": 1000.1,
                "live_spread_pct": 0.01,
                "live_std_min_depth_10bps_usdt": 200_000.0,
                "entry_price": 1000.0,
                "tp_price": 1010.0,
                "sl_price": 993.5,
                "tp_pct": 1.0,
                "sl_pct": 0.65,
                "signal_meta": "bar_ret=+0.80%",
            },
        ]
        sent: list[str] = []
        cfg_no_nt = {"telegram": {"enabled": True, "notify_on_no_trade_signals": False}}
        with mock.patch.object(
            telegram_notifier,
            "send_telegram_message",
            side_effect=lambda txt, **kw: (sent.append(txt), True)[1],
        ):
            ok_mixed = telegram_notifier.notify_signals(mixed, cfg=cfg_no_nt)
            ok_only_nt = telegram_notifier.notify_signals([mixed[0]], cfg=cfg_no_nt)
        self.assertTrue(ok_mixed)
        self.assertFalse(ok_only_nt)
        self.assertEqual(len(sent), 1)
        self.assertIn("INTRADAY_IMPULSE_MOMENTUM", sent[0])
        self.assertNotIn("NO_TRADE", sent[0])

    def test_15_fade_enforces_exact_calendar_date(self):
        t_yest = int(dt.datetime.fromisoformat("2027-01-02T07:30:00+08:00").timestamp() * 1000)
        bars_yest = _mk_bars(100.0, +0.2, 6, t_yest, 300_000)
        cfg = {"enabled": True, "min_pre30_abs_pct": 0.40, "max_pre30_abs_pct": 5.0}
        side_wrong_day, _, _ = signal_generator.evaluate_post_0800_drift_fade(bars_yest, "08:02", cfg, target_date="2027-01-03")
        self.assertIsNone(side_wrong_day)
        side_same_day, _, _ = signal_generator.evaluate_post_0800_drift_fade(bars_yest, "08:02", cfg, target_date="2027-01-02")
        self.assertEqual(side_same_day, "SHORT")

    def test_16_ema_5m_limit_exceeds_binance_cap_raises(self):
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 750], "periods_15m": [9, 29]},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ma_context": {"enabled": False},
                    "ma_pullback_rejection": {"enabled": True, "ma_type": "EMA", "periods": [9, 29, 750]},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ema_warmup_multiplier": 3.3,
                    "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 500], "periods_15m": [9, 29]},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )

    def test_17_ema_htf_limit_exceeds_binance_cap_raises(self):
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 99], "periods_15m": [9, 750]},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )
        lim = signal_generator.compute_required_kline_limits(
            {
                "ema_warmup_multiplier": 3.3,
                "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 99], "periods_15m": [9, 100]},
                "ma_pullback_rejection": {"enabled": False},
                "impulse_momentum": {"enabled": False},
                "zscore_reversion": {"enabled": False},
            }
        )
        self.assertEqual(lim["15m"], 332)
        self.assertEqual(lim["1h"], 332)
        self.assertEqual(lim["5m"], 329)

    def test_18_numpy_bool_rejected_in_rv_float_and_int_validators(self):
        for nb in (np.bool_(True), np.bool_(False)):
            self.assertIsNone(ma_context.parse_non_negative_rv(nb))
            self.assertIsNone(signal_generator._extract_finite_rv({"rv_1h_cc_pct": nb}))
            with self.assertRaises(ValueError):
                ma_context.require_finite_float("x", nb)
            with self.assertRaises(ValueError):
                ma_context.require_strict_int("p", nb)
        for missing in (None, pd.NA, float("nan")):
            with self.assertRaises(ValueError):
                ma_context.require_finite_float("x", missing)

    def test_19_per_strategy_hold_min_validation_and_config_normalization(self):
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"post_0800_pre_funding_drift_fade": {"enabled": True, "hold_min": 15.8}}
            )
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"impulse_momentum": {"enabled": True, "hold_min": np.bool_(True)}}
            )
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"ma_pullback_rejection": {"enabled": True, "sl_pct": 120.0}}
            )

        norm = signal_generator.normalize_and_validate_signal_generator_config(
            {
                "post_0800_pre_funding_drift_fade": {"enabled": True},
                "impulse_momentum": {"enabled": True},
            }
        )
        self.assertEqual(norm["default_hold_min"], 20)
        self.assertEqual(norm["post_0800_pre_funding_drift_fade"]["min_pre30_abs_pct"], 0.40)
        self.assertEqual(norm["post_0800_pre_funding_drift_fade"]["hold_min"], 20)
        self.assertEqual(norm["impulse_momentum"]["min_bar_log_ret_pct"], 0.55)
        self.assertEqual(norm["impulse_momentum"]["start_ub"], "07:05")

        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:30:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.15, 25, t0, 300_000)
        side_f, _, _ = signal_generator.evaluate_post_0800_drift_fade(bars, "08:02", {"enabled": True}, target_date="2027-01-03")
        self.assertEqual(side_f, "SHORT")
        side_i, _ = signal_generator.evaluate_impulse_momentum(bars, "08:10", {"enabled": True})
        self.assertIsNone(side_i)

    def test_20_string_and_non_bool_toggles_rejected(self):
        for bad_bool in ("false", "true", "0", "1", 0, 1, None):
            with self.assertRaises(ValueError):
                ma_context.require_bool("flag", bad_bool)
            with self.assertRaises(ValueError):
                signal_generator.normalize_and_validate_signal_generator_config({"ma_context": {"enabled": bad_bool}})
            with self.assertRaises(ValueError):
                signal_generator.normalize_and_validate_signal_generator_config({"fetch_btc_1h_regime": bad_bool})
            with self.assertRaises(ValueError):
                signal_generator.normalize_and_validate_signal_generator_config({"impulse_momentum": {"enabled": bad_bool}})
            with self.assertRaises(ValueError):
                telegram_notifier.send_telegram_message("ping", cfg={"telegram": {"enabled": bad_bool}})
            with self.assertRaises(ValueError):
                telegram_notifier.notify_0600_snapshot(
                    "2027-01-03",
                    pd.DataFrame(),
                    10,
                    0,
                    cfg={"telegram": {"enabled": True, "notify_on_empty_snapshot": bad_bool}},
                )
            with self.assertRaises(ValueError):
                telegram_notifier.notify_signals(
                    [{"symbol": "ZECUSDT", "setup_name": "FADE", "trigger_bar_open_ms": 1, "decision": "NO_TRADE"}],
                    cfg={"telegram": {"enabled": True, "notify_on_no_trade_signals": bad_bool}},
                )

        # Early-return paths must still validate telegram.enabled
        with self.assertRaises(ValueError):
            telegram_notifier.notify_0600_snapshot(
                "2027-01-03",
                pd.DataFrame(),
                10,
                0,
                cfg={"telegram": {"enabled": "false", "notify_on_empty_snapshot": False}},
            )
        with self.assertRaises(ValueError):
            telegram_notifier.notify_signals(
                [{"symbol": "ZECUSDT", "setup_name": "FADE", "trigger_bar_open_ms": 1, "decision": "NO_TRADE"}],
                cfg={"telegram": {"enabled": "false", "notify_on_no_trade_signals": False}},
            )

        # Safe CSV boolean parsing in telegram_notifier
        self.assertFalse(telegram_notifier._parse_csv_bool("False"))
        self.assertFalse(telegram_notifier._parse_csv_bool("0"))
        self.assertTrue(telegram_notifier._parse_csv_bool("True"))
        self.assertIs(ma_context.require_bool("ok", True), True)
        self.assertIs(ma_context.require_bool("ok", np.bool_(False)), False)

    def test_21_hhmm_format_and_order_validation(self):
        for bad_t in ("7:00", "07:00\n", "07:00\r\n", "07:00 ", "25:00", "08:60", "08:00:00", "bad", 800, None):
            with self.assertRaises(ValueError):
                ma_context.require_hhmm("t", bad_t)
            with self.assertRaises(ValueError):
                signal_generator.normalize_and_validate_signal_generator_config({"session_start_ub": bad_t})
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config({"session_start_ub": "10:00", "session_end_ub": "09:45"})
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config({"session_start_ub": "08:00", "session_end_ub": "08:00"})
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"post_0800_pre_funding_drift_fade": {"enabled": True, "fade_window_start_ub": "08:20", "fade_window_end_ub": "08:00"}}
            )
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config({"impulse_momentum": {"enabled": True, "start_ub": "7:05"}})
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config({"ma_pullback_rejection": {"enabled": True, "start_ub": "24:00"}})

    def test_22_hard_filter_setups_single_string_list_and_invalid(self):
        n1 = signal_generator.normalize_and_validate_signal_generator_config(
            {"ma_context": {"enabled": False, "hard_filter_setups": "INTRADAY_IMPULSE_MOMENTUM"}}
        )
        self.assertEqual(n1["ma_context"]["hard_filter_setups"], ["INTRADAY_IMPULSE_MOMENTUM"])
        n2 = signal_generator.normalize_and_validate_signal_generator_config(
            {"ma_context": {"enabled": False, "hard_filter_setups": ["MA_PULLBACK_REJECTION", "INTRADAY_IMPULSE_MOMENTUM"]}}
        )
        self.assertEqual(n2["ma_context"]["hard_filter_setups"], ["MA_PULLBACK_REJECTION", "INTRADAY_IMPULSE_MOMENTUM"])
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"ma_context": {"enabled": False, "hard_filter_setups": "UNKNOWN_SETUP"}}
            )
        with self.assertRaises(ValueError):
            signal_generator.normalize_and_validate_signal_generator_config(
                {"ma_context": {"enabled": False, "hard_filter_setups": 123}}
            )

    def test_23_ema_multiplier_overflow_and_exact_1500_vs_1501_boundary(self):
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ema_warmup_multiplier": 1e308,
                    "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 99], "periods_15m": [9, 29]},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )
        lim_1500 = signal_generator.compute_required_kline_limits(
            {
                "ema_warmup_multiplier": 2.0,
                "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 749], "periods_15m": [9, 749]},
                "ma_pullback_rejection": {"enabled": False},
                "impulse_momentum": {"enabled": False},
                "zscore_reversion": {"enabled": False},
            }
        )
        self.assertEqual(lim_1500["5m"], 1500)
        self.assertEqual(lim_1500["15m"], 1500)
        with self.assertRaises(ValueError):
            signal_generator.compute_required_kline_limits(
                {
                    "ema_warmup_multiplier": 1499.0 / 749.0,
                    "ma_context": {"enabled": True, "ma_type": "EMA", "periods_5m": [9, 29, 749], "periods_15m": [9, 29]},
                    "ma_pullback_rejection": {"enabled": False},
                    "impulse_momentum": {"enabled": False},
                    "zscore_reversion": {"enabled": False},
                }
            )

    def test_24_open_unclosed_bar_pit_misalignment_or_bad_close_time_rejected(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 6, t0, 300_000)
        srv = bars[5][0] + 60_000
        with mock.patch.object(signal_generator, "get_json", return_value=bars):
            out, st = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 10, srv, {})
            self.assertEqual(st, "OK")
            self.assertEqual(len(out), 5)

        bad_open_close = [list(b) for b in bars]
        bad_open_close[5][6] = bad_open_close[5][0] + 120_000 - 1
        with mock.patch.object(signal_generator, "get_json", return_value=bad_open_close):
            out2, st2 = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 10, srv, {})
            self.assertEqual(out2, [])
            self.assertTrue(st2.startswith("INVALID_KLINES"))

        bad_open_align = [list(b) for b in bars]
        bad_open_align[5][0] += 1000
        bad_open_align[5][6] += 1000
        with mock.patch.object(signal_generator, "get_json", return_value=bad_open_align):
            out3, st3 = signal_generator._fetch_validated_closed_klines("ZECUSDT", "5m", 10, srv, {})
            self.assertEqual(out3, [])
            self.assertTrue(st3.startswith("INVALID_KLINES"))

    def test_25_raw_gap_before_open_bar_rejected(self):
        # 07:00 (closed), 07:05 (closed), 07:15 (open) -> 07:10 missing right before open bar!
        t_0700 = int(dt.datetime.fromisoformat("2027-01-03T07:00:00+08:00").timestamp() * 1000)
        b_all = _mk_bars(100.0, 0.1, 4, t_0700, 300_000)  # 07:00, 07:05, 07:10, 07:15
        raw_missing_0710 = [b_all[0], b_all[1], b_all[3]]
        srv_0716 = b_all[3][0] + 60_000  # 07:15 is open, 07:00 & 07:05 are closed

        with mock.patch.object(signal_generator, "get_json", return_value=raw_missing_0710):
            out_strict, st_strict = signal_generator._fetch_validated_closed_klines(
                "ZECUSDT", "5m", 10, srv_0716, {}, enforce_continuity=True
            )
        self.assertEqual(out_strict, [])
        self.assertTrue(st_strict.startswith("INVALID_KLINES"))

        with mock.patch.object(signal_generator, "get_json", return_value=raw_missing_0710):
            out_relaxed, st_relaxed = signal_generator._fetch_validated_closed_klines(
                "ZECUSDT", "5m", 10, srv_0716, {}, enforce_continuity=False
            )
        self.assertEqual(st_relaxed, "OK")
        self.assertEqual(len(out_relaxed), 2)


    def test_26_repo_config_yaml_loads_and_validates_cleanly(self):
        cfg = common.load_config()
        for section in ("api", "scanner_0600", "signal_generator", "pre_entry_gate", "collector_1005", "evaluator", "telegram"):
            self.assertIn(section, cfg)
        sg = signal_generator.normalize_and_validate_signal_generator_config(cfg["signal_generator"])
        self.assertTrue(sg["ma_context"]["enabled"])
        self.assertTrue(sg["ma_pullback_rejection"]["enabled"])
        self.assertTrue(sg["impulse_momentum"]["enabled"])
        self.assertTrue(sg["post_0800_pre_funding_drift_fade"]["enabled"])
        self.assertEqual(sg["ma_context"]["periods_5m"], [9, 29, 99])
        self.assertEqual(sg["ma_context"]["periods_15m"], [9, 29])
        limits = signal_generator.compute_required_kline_limits(sg)
        self.assertGreaterEqual(limits["5m"], 102)
        self.assertFalse(
            telegram_notifier._require_bool("telegram.notify_on_no_trade_signals", cfg["telegram"]["notify_on_no_trade_signals"])
        )

    def test_27_scanner_depth_band_coverage_policy_and_strict_bool(self):
        uncovered_deep = {"std_min_side_depth_usdt": 120_000.0, "std_depth_band_fully_covered": False}
        covered_deep = {"std_min_side_depth_usdt": 120_000.0, "std_depth_band_fully_covered": True}
        thin_covered = {"std_min_side_depth_usdt": 20_000.0, "std_depth_band_fully_covered": True}

        # Strict coverage mode rejects uncovered book even if depth >= $50k
        self.assertFalse(scan_0600.evaluate_scanner_depth_gate(uncovered_deep, 50_000.0, require_full_band=True))
        self.assertTrue(scan_0600.evaluate_scanner_depth_gate(covered_deep, 50_000.0, require_full_band=True))
        # Default mode (matches pre_entry_gate.py): allows thick inner-band book >= $50k, rejects thin book
        self.assertTrue(scan_0600.evaluate_scanner_depth_gate(uncovered_deep, 50_000.0, require_full_band=False))
        self.assertFalse(scan_0600.evaluate_scanner_depth_gate(thin_covered, 50_000.0, require_full_band=False))
        # Non-bool require_full_band rejected
        with self.assertRaises(ValueError):
            scan_0600.evaluate_scanner_depth_gate(covered_deep, 50_000.0, require_full_band="false")

    def test_28_funding_cross_rejects_non_bool_before_api_call(self):
        for bad_bool in ("false", "true", "0", 1, None):
            with mock.patch.object(pre_entry_gate, "get_json") as mocked_get:
                with self.assertRaises(ValueError):
                    pre_entry_gate.check_live_entry_gate("BTCUSDT", allow_funding_cross=bad_bool)
                mocked_get.assert_not_called()
            with mock.patch.object(pre_entry_gate, "check_live_entry_gate") as mocked_gate:
                with self.assertRaises(ValueError):
                    pre_entry_gate.log_paper_signal("BTCUSDT", "LONG", allow_funding_cross=bad_bool)
                mocked_gate.assert_not_called()

    def test_29_evaluator_boolean_config_strict(self):
        d = "2027-01-03"
        t0 = int(dt.datetime.fromisoformat(f"{d}T07:00:00+08:00").timestamp() * 1000)
        rows = []
        for i in range(36):
            om = t0 + i * 300_000
            rows.append({
                "open_time_utc_ms": om,
                "close_time_utc_ms": om + 299_999,
                "open": 100.0,
                "high": 100.5,
                "low": 99.5,
                "close": 100.1,
                "volume_usdt": 1_000_000.0,
            })
        k5 = pd.DataFrame(rows)
        sig = pd.Series({
            "signal_id": "EVB1",
            "signal_date": d,
            "signal_time_ms": t0,
            "execution_proxy_time_ms": t0,
            "symbol": "TESTUSDT",
            "setup_name": "TEST",
            "execution_mode": "TAKER",
            "decision": "LONG",
            "entry_price": 100.0,
            "tp_price": 101.0,
            "sl_price": 99.0,
            "planned_hold_min": 10,
            "fill_timeout_min": 5,
        })
        base_ev = common.load_config()["evaluator"]
        for key in ("allow_touch_partial_fill", "tp_is_maker_limit", "require_exact_session_window", "conservative_sl_first"):
            with self.assertRaises(ValueError):
                paper_trade_evaluator.evaluate_single_signal(sig, k5, pd.DataFrame(), {**base_ev, key: "false"})

    def test_30_rpi_and_collector_boolean_config_strict(self):
        with self.assertRaises(ValueError):
            common.measure_rpi_depth("BTCUSDT", 100.0, cfg={"api": {"enable_rpi_depth": "false"}})
        srow = pd.Series({"rank": 1, "symbol": "BTCUSDT", "is_top_candidate": True, "funding_interval_h": 8})
        with self.assertRaises(ValueError):
            collect_1005.build_symbol_report_row("2027-01-03", srow, [], [], [], {"fetch_1m_klines": "false"})

    def test_31_scanner_rejects_invalid_ohlc_nan_and_misaligned_timestamps(self):
        t0 = int(dt.datetime.fromisoformat("2027-01-03T06:00:00+08:00").timestamp() * 1000)
        bars = _mk_bars(100.0, 0.1, 13, t0, 300_000)
        srv = bars[-1][6] + 1000
        # Valid bars succeed
        rv_ok = scan_0600.compute_dual_realized_vol(bars, server_ms=srv)
        self.assertIn("rv_1h_cc_pct", rv_ok)

        # NaN close -> rejected ({})
        bad_nan = [list(b) for b in bars]
        bad_nan[-1][4] = float("nan")
        self.assertEqual(scan_0600.compute_dual_realized_vol(bad_nan, server_ms=srv), {})

        # Inconsistent OHLC (high < close) -> rejected ({})
        bad_ohlc = [list(b) for b in bars]
        bad_ohlc[-1][2] = bad_ohlc[-1][4] - 0.5
        self.assertEqual(scan_0600.compute_dual_realized_vol(bad_ohlc, server_ms=srv), {})

        # Misaligned open_time -> rejected ({})
        bad_align = [list(b) for b in bars]
        bad_align[0][0] += 1000
        bad_align[0][6] += 1000
        self.assertEqual(scan_0600.compute_dual_realized_vol(bad_align, server_ms=srv), {})

        # Lookahead bar (close_time >= server_ms) -> rejected ({})
        self.assertEqual(scan_0600.compute_dual_realized_vol(bars, server_ms=bars[-1][6]), {})


if __name__ == "__main__":
    unittest.main()
