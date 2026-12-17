import importlib
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import data_manager
import durable_storage
import gamma_tracker
import indicators
import market_publication
import narrative_engine
import opportunities_engine
import options_engine
import update_data


class ForwardVolatilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}),
            patch.object(data_manager, "PROCESSED_DIR", data_manager.PROCESSED_DIR),
            patch("durable_storage.sync_cloud_to_local", return_value=0),
            patch("shutil.copyfile"),
        ):
            cls.api = importlib.import_module("api.index")

    def options_response(self, **back_overrides):
        front = {
            "Expiration": "2027-01-08", "DTE": 10, "ATM_IV": 40.0,
            "ATM_Strike": 100, "Call_Bid_IV": 45.0, "Call_Ask_IV": 46.0,
            "Call_Bid": 2.0, "Call_Ask": 2.1, "Call_Theta": -0.25,
        }
        back = {
            "Expiration": "2027-01-18", "DTE": 20, "ATM_IV": 35.0,
            "ATM_Strike": 105, "Call_Bid_IV": 34.0, "Call_Ask_IV": 35.0,
            "Call_Bid": 3.0, "Call_Ask": 4.0, "Call_Theta": -0.08,
            **back_overrides,
        }
        with (
            patch.object(options_engine, "fetch_term_structure", return_value=(pd.DataFrame([front, back]), 100, None)),
            patch.object(options_engine, "analyze_smile_and_skew", return_value=None),
            patch.object(options_engine, "compute_realized_volatilities", return_value={"HV_30_clean": 45, "HV_252": 45}),
            patch.object(options_engine, "compare_iv_to_realized_volatility", return_value={}),
        ):
            return self.api.api_options("SPY", None, None, None)

    def test_invalid_quotes_and_variance_do_not_rank(self):
        for marks, mid_status, quote_status in (
            ({"ATM_IV": 20, "Call_Ask_IV": 25}, "nonpositive_variance", "nonpositive_variance"),
            ({"Call_Ask_IV": 25}, "ok", "nonpositive_variance"),
            ({"Call_Ask_IV": None}, "ok", "missing_iv"),
            ({"Call_Ask": 0}, "ok", "missing_quotes"),
            ({"Call_Ask": 2.0}, "ok", "missing_quotes"),
        ):
            with self.subTest(marks=marks):
                response = self.options_response(**marks)
                pair = self.forward_pair(response)
                self.assertEqual((pair["mid_status"], pair["quote_status"]), (mid_status, quote_status))
                self.assertIsNone(pair["quote_iv"])
                self.assertEqual(response["rv_opportunities"], [])
                json.dumps(response, allow_nan=False)

    def test_ranked_pair_uses_the_same_calculation_as_manual_view(self):
        response = self.options_response()
        pair = self.forward_pair(response)
        ranked = response["rv_opportunities"][0]
        self.assertTrue(ranked["is_prime"])
        self.assertEqual(ranked["marks"], pair)
        self.assertNotIn("forward_pairs", response)
        self.assertAlmostEqual(pair["mid_iv"], ((35**2 * 20 - 40**2 * 10) / 10)**0.5, places=3)
        self.assertEqual(ranked["fwd_exec"], round(pair["quote_iv"], 1))

    def forward_pair(self, response):
        self.assertIn("forward_snapshot", response, response)
        return self.api.api_options_forward("SPY", self.api.ForwardPairRequest(
            snapshot=response["forward_snapshot"], front="2027-01-08", back="2027-01-18"))

    def test_expired_options_snapshot_requires_refresh(self):
        response = self.options_response()
        with patch.object(self.api.time, "time", return_value=self.api.time.time() + 301):
            result = self.forward_pair(response)
        self.assertEqual(result.status_code, 409)

    def test_paper_scenario_reprices_and_uses_intrinsic_at_expiry(self):
        request = dict(side="call", spot=100, strike=100, iv=30, dte=30, spot_change=5,
                       iv_change=0, elapsed=30)
        result = self.api.api_options_scenario("SPY", self.api.PaperOptionScenario(**request))
        self.assertEqual(result["scenario_value"], 5)
        self.assertEqual(result["remaining_days"], 0)
        request.update(spot_change=0, iv_change=0, elapsed=0)
        unchanged = self.api.api_options_scenario("SPY", self.api.PaperOptionScenario(**request))
        self.assertEqual(unchanged["change"], 0)

    def test_ratio_study_reports_both_legs_and_events(self):
        response = self.api.api_ratio("SPY_RSP")
        study = response["study"]
        self.assertEqual([leg["ticker"] for leg in study["legs"]], ["SPY", "RSP"])
        self.assertEqual(study["horizon"], 20)
        self.assertEqual(len(study["events"]), 3)
        self.assertTrue(any(event["sample_size"] > 0 for event in study["events"]))

    def test_provider_infinite_quotes_serialize_as_unavailable(self):
        expiry = (pd.Timestamp.now().normalize() + pd.Timedelta(days=21)).date().isoformat()
        quote = {"strike": 100.0, "bid": 2.0, "ask": 2.5, "volume": 10,
                 "openInterest": 500, "impliedVolatility": 0.31, "lastPrice": 2.25}
        chain = SimpleNamespace(calls=pd.DataFrame([quote]),
                                puts=pd.DataFrame([{**quote, "bid": float("inf"), "ask": float("nan")}]))
        ticker = SimpleNamespace(options=[expiry], fast_info=SimpleNamespace(last_price=100, previous_close=99),
                                 option_chain=lambda _: chain)
        options_engine.fetch_term_structure.clear()
        self.addCleanup(options_engine.fetch_term_structure.clear)
        with (
            patch.object(options_engine.yf, "Ticker", return_value=ticker),
            patch.object(options_engine, "compute_realized_volatilities", return_value={"HV_30_clean": 25, "HV_252": 25}),
            patch.object(options_engine, "compare_iv_to_realized_volatility", return_value={}),
            patch.object(options_engine, "analyze_smile_and_skew", return_value=None),
        ):
            response = self.api.api_options("SPY", None, None, None)
        self.assertIn("term_chains", response, response)
        self.assertEqual(response["term_chains"][0]["Call_Bid"], 2)
        self.assertIsNone(response["term_chains"][0]["Put_Bid"])
        self.assertIsNone(response["term_chains"][0]["Put_Ask"])
        json.dumps(response, allow_nan=False)

    def test_strict_quote_inversion_rejects_out_of_range_prices(self):
        price = options_engine.black_scholes_price(100, 100, 0.1, 0.25)
        self.assertAlmostEqual(options_engine.implied_vol_solver(price, 100, 100, 0.1, strict=True), 0.25)
        self.assertIsNone(options_engine.implied_vol_solver(100, 100, 100, 0.1, strict=True))


class VolatilityComparisonTests(unittest.TestCase):
    def test_constant_maturity_interpolates_total_variance_without_extrapolating(self):
        marks = options_engine.constant_maturity_iv([
            {"Expiration": "2027-01-20", "DTE": 20, "ATM_IV": 20},
            {"Expiration": "2027-02-09", "DTE": 40, "ATM_IV": 30},
            {"Expiration": "2027-03-01", "DTE": 60, "ATM_IV": 35},
        ])
        self.assertAlmostEqual(marks["30"]["iv"], ((20**2 * 20 + 30**2 * 40) / 2 / 30)**0.5, places=2)
        self.assertEqual(marks["60"]["iv"], 35)
        self.assertNotIn("90", marks)

    def test_scheduled_scan_records_session_iv_marks(self):
        def scan(*, save, iv_marks):
            self.assertFalse(save)
            iv_marks["SPY"] = {"30": {"iv": 23.5}}
            return {"scan_timestamp": 100, "scan_date": "2026-11-27"}

        with tempfile.TemporaryDirectory() as tmp, (
            patch.object(data_manager, "PROCESSED_DIR", tmp)
        ), patch.object(opportunities_engine, "OPPORTUNITIES_FILE", Path(tmp) / "opportunities.json"), patch.object(
            opportunities_engine, "scan_volatility_opportunities", side_effect=scan
        ), patch.object(update_data.time, "time", return_value=100), patch.object(
            gamma_tracker, "get_market_session_date", return_value="2026-11-27"
        ), patch.object(durable_storage, "get_blob_token", return_value=None):
            result = update_data.refresh_opportunities()
            saved = json.loads((Path(tmp) / "iv_history" / "2026-11-27.json").read_text(encoding="utf-8"))
        self.assertEqual(result["iv_mark_tickers"], 1)
        self.assertEqual(saved["marks"]["SPY"]["30"]["iv"], 23.5)

    def test_cold_term_requests_share_provider_work_and_retry_an_empty_result(self):
        expiry = (pd.Timestamp.now().normalize() + pd.Timedelta(days=21)).date().isoformat()
        quote = {"strike": 100.0, "bid": 2.0, "ask": 2.5, "volume": 10, "openInterest": 500,
                 "impliedVolatility": 0.31, "lastPrice": 2.25}
        frame = pd.DataFrame([quote])
        chain = SimpleNamespace(calls=frame, puts=frame)
        ticker = SimpleNamespace(options=[], fast_info=SimpleNamespace(last_price=100, previous_close=99))
        options_engine.fetch_term_structure.clear()
        self.addCleanup(options_engine.fetch_term_structure.clear)
        ready = Barrier(8)

        def cold_request():
            ready.wait(timeout=5)
            return options_engine.fetch_term_structure("SPY")[0]

        def option_chain(_):
            time.sleep(0.05)
            return chain

        with patch.object(options_engine.yf, "Ticker", return_value=ticker):
            self.assertTrue(options_engine.fetch_term_structure("SPY")[0].empty)
            ticker.options = [expiry]
            with patch.object(ticker, "option_chain", side_effect=option_chain, create=True) as provider:
                with ThreadPoolExecutor(max_workers=8) as executor:
                    requests = [executor.submit(cold_request) for _ in range(8)]
                    self.assertTrue(all(len(request.result(timeout=5)) == 1 for request in requests))
                provider.assert_called_once_with(expiry)

    def test_percentile_uses_realized_vol_and_preserves_alias(self):
        returns = pd.Series([(i % 11 - 5) * (i + 30) / 100_000 for i in range(300)])
        closes = 100 * (1 + returns).cumprod()
        rv = closes.pct_change().rolling(21).std().mul(252**0.5 * 100).tail(252)
        with patch.object(data_manager, "load_ticker_data", return_value=pd.DataFrame({"Close": closes})):
            stats = options_engine.compare_iv_to_realized_volatility("XYZ", 12)
        expected = round(float((rv < 12).mean() * 100), 1)
        self.assertEqual(stats["iv_vs_rv_percentile"], expected)
        self.assertEqual(stats["iv_percentile"], expected)
        self.assertEqual(stats["rv_sample_count"], 252)

    def test_missing_volatility_history_is_not_a_low_percentile_signal(self):
        with (
            patch.object(data_manager, "load_ticker_data", return_value=pd.DataFrame()),
            patch.object(options_engine.yf, "Ticker", return_value=SimpleNamespace(history=lambda **_: pd.DataFrame())),
        ):
            stats = options_engine.compare_iv_to_realized_volatility("XYZ", 12)
        self.assertIsNone(stats["iv_vs_rv_percentile"])
        self.assertIsNone(stats["rv_lookback_low"])

        term = pd.DataFrame([
            {"Expiration": "2027-01-08", "DTE": 10, "ATM_IV": 12, "Total_OI": 100},
            {"Expiration": "2027-04-08", "DTE": 100, "ATM_IV": 12, "Total_OI": 100},
        ])
        with (
            patch.object(opportunities_engine, "load_ticker_data", return_value=pd.DataFrame({"Close": [100]})),
            patch.object(opportunities_engine, "compute_realized_volatilities", return_value={"HV_30_clean": 20, "HV_252": 20}),
            patch.object(opportunities_engine, "fetch_term_structure", return_value=(term, 100, None)),
            patch.object(opportunities_engine, "compare_iv_to_realized_volatility", return_value=stats),
        ):
            _, rows = opportunities_engine._scan_single_ticker("XYZ")
        self.assertEqual(rows[0]["opportunity_type"], "relative_discount")
        self.assertIsNone(rows[0]["contract_iv_vs_rv_percentile"])


class GammaProvenanceTests(unittest.TestCase):
    def test_one_sided_chain_has_no_zero_gamma_marker_in_history(self):
        expiry = (pd.Timestamp.now().normalize() + pd.Timedelta(days=5)).date().isoformat()
        calls = pd.DataFrame([{"strike": 100, "openInterest": 60_000, "volume": 9, "impliedVolatility": 0.2}])
        ticker = SimpleNamespace(options=[expiry], fast_info=SimpleNamespace(last_price=100),
                                 option_chain=lambda _: SimpleNamespace(calls=calls, puts=pd.DataFrame()))
        with tempfile.TemporaryDirectory() as tmp, (
            patch.object(gamma_tracker, "get_history_filepath", return_value=str(Path(tmp) / "legacy.json"))
        ), patch.object(gamma_tracker, "get_blob_token", return_value=None), patch.object(
            options_engine, "_GAMMA_PROFILE_CACHE", {}
        ), patch.object(options_engine.yf, "Ticker", return_value=ticker), patch.object(
            options_engine, "compare_iv_to_realized_volatility", return_value={}
        ):
            profile = options_engine.compute_gamma_exposure_profile("SPY", force_refresh=True)
            self.assertGreater(profile["total_net_gex_billions"], 0)
            self.assertEqual(profile["zero_gamma_status"], "insufficient_data")
            self.assertIsNone(profile["zero_gamma_level"])
            self.assertIsNone(profile["closest_zero_gamma_strike"])
            self.assertTrue(gamma_tracker.record_gamma_snapshot("SPY", profile))
            self.assertIsNone(gamma_tracker.compute_gamma_shift("SPY")["zero_gamma_current"])
            self.assertEqual(gamma_tracker.generate_gamma_heatmap_matrix("SPY")["zero_gammas"], [None])
            self.assertIsNone(gamma_tracker.get_historical_oi_migration("SPY")["zero_gamma"])

    def test_zero_gamma_requires_a_sign_change(self):
        solve = options_engine._nearest_gamma_crossing
        self.assertIsNone(solve(lambda price: (price - 100) ** 2, 100))
        self.assertIsNone(solve(lambda _: 0.0, 100))
        self.assertAlmostEqual(solve(lambda price: (price - 81) * (price - 102.25), 100), 102.25, places=3)

    def test_concurrent_gamma_captures_preserve_both_tickers(self):
        profile = {"source": "yfinance_options_chain", "spot_price": 100, "call_wall": 105, "strikes": []}
        with tempfile.TemporaryDirectory() as tmp, (
            patch.object(gamma_tracker, "get_history_filepath", return_value=str(Path(tmp) / "legacy.json"))
        ), patch.object(gamma_tracker, "get_market_session_date", return_value="2027-01-08"), patch.object(
            gamma_tracker, "get_blob_token", return_value=None
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(lambda ticker: gamma_tracker.record_gamma_snapshot(ticker, profile), ["SPY", "QQQ"])), [True, True])
            self.assertEqual(set(gamma_tracker.load_gamma_history()), {"SPY", "QQQ"})

    def test_volume_proxy_stays_out_of_open_interest_and_persists_with_source(self):
        provider_date = (pd.Timestamp.now().normalize() + pd.Timedelta(days=5)).date().isoformat()
        calls = pd.DataFrame([{"strike": 100, "openInterest": 0, "volume": 61, "impliedVolatility": float("nan")}])
        puts = pd.DataFrame([{"strike": 100, "openInterest": 60, "volume": 999, "impliedVolatility": 0.2}])
        ticker = SimpleNamespace(
            options=[provider_date], fast_info=SimpleNamespace(last_price=100),
            option_chain=lambda _: SimpleNamespace(calls=calls, puts=puts),
        )
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / "gamma.json"
            history_path.write_text("{}", encoding="utf-8")
            with (
                patch.object(gamma_tracker, "get_history_filepath", return_value=str(history_path)),
                patch.object(gamma_tracker, "get_market_session_date", return_value="2027-01-08"),
                patch.object(gamma_tracker, "_HISTORY_CACHE", {}),
                patch.object(gamma_tracker, "load_ticker_data", return_value=pd.DataFrame()),
                patch.object(options_engine, "_GAMMA_PROFILE_CACHE", {}),
                patch.object(options_engine.yf, "Ticker", return_value=ticker),
                patch.object(options_engine, "compare_iv_to_realized_volatility", return_value={}),
                patch.object(gamma_tracker, "get_blob_token", return_value=None),
            ):
                profile = options_engine.compute_gamma_exposure_profile("XYZ", force_refresh=True)
                self.assertEqual(gamma_tracker.load_gamma_history("XYZ"), [])
                self.assertTrue(gamma_tracker.record_gamma_snapshot("XYZ", profile))
                saved = gamma_tracker.load_gamma_history("XYZ")[-1]

        self.assertEqual(profile["source"], "yfinance_options_chain")
        self.assertEqual(profile["volume_fallback_contracts"], 61)
        self.assertEqual(profile["estimated_iv_series"], 1)
        self.assertGreater(profile["strikes"][0]["call_gex"], 0)
        self.assertEqual(saved["source"], profile["source"])
        self.assertEqual(saved["strikes"]["100.00"]["call_oi"], 0)
        self.assertEqual(saved["strikes"]["100.00"]["call_volume_proxy"], 61)
        self.assertEqual(saved["strikes"]["100.00"]["put_oi"], 60)

    def test_seeded_and_legacy_history_have_distinct_provenance(self):
        dates = pd.bdate_range(end="2027-01-08", periods=7)
        prices = pd.DataFrame({"Date": dates, "Close": [100.0] * 7})
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / "gamma.json"
            legacy = {"LEGACY": [{"date": "2027-01-08", "timestamp": 1, "current_iv": 20}]}
            history_path.write_text(json.dumps(legacy), encoding="utf-8")
            with (
                patch.object(gamma_tracker, "get_history_filepath", return_value=str(history_path)),
                patch.object(gamma_tracker, "get_market_session_date", return_value="2027-01-08"),
                patch.object(gamma_tracker, "_HISTORY_CACHE", {}),
                patch.object(gamma_tracker, "load_ticker_data", return_value=prices),
            ):
                seeded = gamma_tracker.load_gamma_history("XYZ")
                self.assertTrue(seeded)
                self.assertTrue(all(row["source"] == "simulated_ohlcv" for row in seeded))
                self.assertEqual(gamma_tracker.load_gamma_history("LEGACY")[-1]["source"], "legacy_unverified")
                self.assertFalse(gamma_tracker.get_historical_oi_migration("XYZ")["has_data"])
                shift = gamma_tracker.compute_gamma_shift("XYZ")
                self.assertFalse(shift["has_comparable_previous"])
                self.assertIsNone(shift["net_gex_velocity_b"])
                delta = gamma_tracker.generate_gamma_heatmap_matrix("XYZ", mode="delta_gex")
                self.assertTrue(all(value is None for row in delta["z_matrix"] for value in row))


class MarketPublicationTests(unittest.TestCase):
    def test_atomic_write_retries_windows_file_sharing_denials(self):
        denied = PermissionError("Open reader")
        denied.winerror = 32
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pointer.json"
            path.write_bytes(b"old")
            replace = os.replace

            def replace_after_reader(source, target):
                if attempt.call_count < 3:
                    self.assertEqual(path.read_bytes(), b"old")
                    raise denied
                replace(source, target)

            with patch.object(durable_storage, "sleep"), patch.object(
                durable_storage.os, "replace", side_effect=replace_after_reader
            ) as attempt:
                durable_storage.write_atomic(path, b"new")
            self.assertEqual(attempt.call_count, 3)
            self.assertEqual(path.read_bytes(), b"new")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_missing_sector_data_has_no_market_narrative(self):
        with patch.object(narrative_engine, "load_ticker_data", return_value=pd.DataFrame()):
            result = narrative_engine.analyze_market_narrative()
        self.assertEqual(result["narrative_status"], "unavailable")
        self.assertEqual(result["risk_level"], "Unavailable")
        self.assertTrue(all(value is None for value in result["baskets_5d"].values()))

    @staticmethod
    def bars(dates, close):
        return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 100},
                            index=pd.to_datetime(dates))

    def test_rsi_handles_monotone_and_flat_series_and_wilder_seed(self):
        self.assertEqual(indicators.calculate_rsi(pd.Series(range(60))).iloc[-1], 100)
        self.assertEqual(indicators.calculate_rsi(pd.Series(range(60, 0, -1))).iloc[-1], 0)
        self.assertEqual(indicators.calculate_rsi(pd.Series([10] * 60)).iloc[-1], 50)
        rsi = indicators.calculate_rsi(pd.Series([10, 12, 11, 14, 12]), period=3)
        self.assertTrue(pd.isna(rsi.iloc[2]))
        self.assertAlmostEqual(rsi.iloc[3], 100 * 5 / 6)
        self.assertAlmostEqual(rsi.iloc[4], 100 * 5 / 9)

    def test_exchange_holiday_and_early_close(self):
        self.assertEqual(data_manager.last_completed_session(pd.Timestamp("2026-11-27 18:15Z")).date().isoformat(), "2026-11-25")
        self.assertEqual(data_manager.last_completed_session(pd.Timestamp("2026-11-27 18:25Z")).date().isoformat(), "2026-11-27")
        week = self.bars(["2026-11-25", "2026-11-30"], [100, 101])
        with self.assertRaisesRegex(ValueError, "missing"):
            data_manager.validate_daily_bars(data_manager.extract_yahoo_bars(week, "SPY"), pd.Timestamp("2026-11-30"))

    def test_validate_daily_bars_clamps_ulp_rounding_and_rejects_invalid_ohlcv(self):
        rounded = pd.DataFrame({
            "Date": pd.to_datetime(["2026-11-25"]),
            "Open": [100.0],
            "High": [100.0 * (1 - 1e-15)],
            "Low": [100.0 * (1 + 1e-15)],
            "Close": [100.0],
            "Volume": [100],
        })
        validated = data_manager.validate_daily_bars(rounded, pd.Timestamp("2026-11-25"))
        self.assertGreaterEqual(validated["High"].iloc[0], validated["Close"].iloc[0])
        self.assertLessEqual(validated["Low"].iloc[0], validated["Close"].iloc[0])

        invalid = rounded.assign(High=[99.0])
        with self.assertRaisesRegex(ValueError, "invalid OHLCV"):
            data_manager.validate_daily_bars(invalid, pd.Timestamp("2026-11-25"))

    def test_adjustment_revision_requires_full_rebuild_and_failed_gap_keeps_version(self):
        dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            market_publication, "get_blob_token", return_value=None
        ), patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp(dates[-1])):
            with patch.object(data_manager.yf, "download", return_value=self.bars(dates, [100, 100, 100, 100])):
                data_manager.sync_tickers_batch(["SPY"])
            previous = market_publication.read_publication(Path(tmp))
            with patch.object(data_manager.yf, "download", return_value=self.bars(dates[:3], [100, 100, 100])):
                result = data_manager.sync_tickers_batch(["SPY"])
            self.assertEqual(result[0]["status"], "error")
            self.assertEqual(market_publication.read_publication(Path(tmp))["snapshot_id"], previous["snapshot_id"])
            with patch.object(data_manager.yf, "download", side_effect=[
                self.bars(dates[2:], [50, 51]), self.bars(dates, [49, 50, 50, 51])
            ]) as provider:
                data_manager.sync_tickers_batch(["SPY"])
            self.assertEqual(provider.call_args.kwargs["period"], "max")
            self.assertEqual(data_manager.load_ticker_data("SPY")["Close"].tolist(), [49, 50, 50, 51])

    def test_cloud_conflict_leaves_current_local_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            with patch.object(market_publication, "get_blob_token", return_value=None):
                previous = market_publication.publish_market(runtime, {"spy_us_d.csv": b"old"}, {}, "2026-11-25", {})
            previous = {**previous, "etag": '"old"'}
            with patch.object(market_publication, "get_blob_token", return_value="configured"), patch.object(
                market_publication, "blob_put", side_effect=[{"url": "https://blob.test/new"}, None]
            ) as cloud:
                with self.assertRaisesRegex(OSError, "published first"):
                    market_publication.publish_market(runtime, {"spy_us_d.csv": b"new"}, {}, "2026-11-27", previous)
            self.assertEqual(cloud.call_args.kwargs["if_match"], '"old"')
            self.assertEqual(market_publication.read_publication(runtime)["snapshot_id"], previous["snapshot_id"])

    def test_opportunities_refresh_runs_live_scan_and_reports_current_freshness(self):
        with (
            patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}),
            patch.object(data_manager, "PROCESSED_DIR", data_manager.PROCESSED_DIR),
            patch("durable_storage.sync_cloud_to_local", return_value=0),
            patch("shutil.copyfile"),
        ):
            api = importlib.import_module("api.index")

        stale_ts = int(time.time()) - 100000
        cached_payload = {"scan_timestamp": stale_ts, "scan_date": "2026-11-25 13:11:49", "opportunities": [{"ticker": "SPY"}]}
        live_ts = int(time.time()) + 1
        live_payload = {"scan_timestamp": live_ts, "scan_date": "2026-12-02 17:20:00", "opportunities": [{"ticker": "QQQ"}]}

        with patch.object(opportunities_engine, "get_opportunities_data", return_value=cached_payload) as get_cached:
            res_cached = api.api_opportunities(refresh=False)
        get_cached.assert_called_once_with(force_refresh=False)
        self.assertEqual(res_cached["freshness"]["status"], "stale")
        self.assertEqual(res_cached["freshness"]["source"], "saved_scan")

        with patch.object(opportunities_engine, "scan_volatility_opportunities", return_value=live_payload) as scan_live:
            res_live = api.api_opportunities(refresh=True)
        scan_live.assert_called_once_with()
        self.assertEqual(res_live["freshness"]["status"], "current")
        self.assertEqual(res_live["freshness"]["source"], "live_scan")
        self.assertEqual(res_live["opportunities"], [{"ticker": "QQQ"}])

    def test_update_public_snapshot_replaces_stale_prices_and_overview(self):
        import update_data

        with tempfile.TemporaryDirectory() as tmp:
            public_dir = Path(tmp) / "public"
            public_dir.mkdir()
            stale = {
                "prices": {"SPY": [["2026-11-13", 100.0, 101.0, 99.0, 100.5, 1000.0]]},
                "gamma": {},
                "overview": {"assets": {"SPY": {"close": 100.5}}, "ratios": {}},
                "bias": {"groups": {"indexes": ["SPY"]}, "assets": []},
                "splitHistory": True,
                "opportunities": {},
            }
            (public_dir / "snapshot.js").write_text("window.deskSnapshot = " + json.dumps(stale) + ";", encoding="utf-8")
            bars = pd.DataFrame({
                "Date": pd.to_datetime(["2026-12-03", "2026-12-04"]),
                "Open": [720.0, 730.0],
                "High": [725.0, 735.0],
                "Low": [718.0, 728.0],
                "Close": [722.0, 734.0],
                "Volume": [1000000.0, 1200000.0],
            })
            fake_narrative = {"macro_assets": {}, "mag7": {}, "sectors": {}, "ratios": {}}
            with (
                patch.object(data_manager, "PROCESSED_DIR", tmp),
                patch.object(data_manager, "current_publication", return_value={"assets": {"SPY": {"source": "yfinance", "as_of": "2026-12-04"}}}),
                patch.object(data_manager, "load_ticker_data", return_value=bars),
                patch("narrative_engine.analyze_market_narrative", return_value=fake_narrative),
                patch("indicators.compute_all_metrics", return_value={"close": 734.0, "date": "2026-12-04", "drawdown_ath": -1.0, "pct_1d": 1.66, "pct_5d": 2.0, "pct_20d": 3.0, "tech_status": "Bullish"}),
                patch("confluence_engine.compute_all_confluences", return_value=[]),
            ):
                self.assertTrue(update_data.update_public_snapshot(public_dir))
            updated = json.loads((public_dir / "snapshot.js").read_text(encoding="utf-8").split("window.deskSnapshot = ", 1)[1].rstrip(";"))
            self.assertEqual(updated["prices"]["SPY"][-1][0], "2026-12-04")
            self.assertEqual(updated["overview"]["assets"]["SPY"]["close"], 734.0)
            self.assertEqual(updated["overview"]["assets"]["SPY"]["freshness"]["as_of"], "2026-12-04")

    def test_intraday_bar_syncs_and_overwrites_until_close(self):
        self.assertEqual(data_manager.latest_available_session(pd.Timestamp("2026-12-16 14:00Z")).date().isoformat(), "2026-12-15")
        self.assertEqual(data_manager.latest_available_session(pd.Timestamp("2026-12-16 15:00Z")).date().isoformat(), "2026-12-16")

        dates = ["2026-12-14", "2026-12-15", "2026-12-16"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            market_publication, "get_blob_token", return_value=None
        ):
            with patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-15")), patch.object(
                data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-16")
            ):
                with patch.object(data_manager.yf, "download", return_value=self.bars(dates, [598.0, 600.0, 601.0])):
                    res1 = data_manager.sync_tickers_batch(["SPY"])
                self.assertEqual(res1[0]["last_date"], "2026-12-16")
                pub1 = market_publication.read_publication(Path(tmp))
                self.assertTrue(pub1["assets"]["SPY"]["intraday"])
                self.assertEqual(data_manager.load_ticker_data("SPY")["Close"].iloc[-1], 601.0)

                with patch.object(data_manager.yf, "download", return_value=self.bars(dates[1:], [600.0, 603.5])) as dl:
                    res2 = data_manager.sync_tickers_batch(["SPY"])
                self.assertEqual(res2[0]["last_date"], "2026-12-16")
                self.assertNotIn("period", dl.call_args.kwargs)
                self.assertEqual(data_manager.load_ticker_data("SPY")["Close"].iloc[-1], 603.5)

            with patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-16")), patch.object(
                data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-16")
            ):
                with patch.object(data_manager.yf, "download", return_value=self.bars(dates[1:], [600.0, 604.0])):
                    data_manager.sync_tickers_batch(["SPY"])
                pub3 = market_publication.read_publication(Path(tmp))
                self.assertFalse(pub3["assets"]["SPY"]["intraday"])
                self.assertEqual(data_manager.load_ticker_data("SPY")["Close"].iloc[-1], 604.0)

    def test_nan_daily_bar_falls_back_to_5m_intraday_aggregation(self):
        dates = ["2026-12-15", "2026-12-16"]
        daily_with_nan = pd.DataFrame(
            {
                ("Open", "SPY"): [600.0, float("nan")],
                ("High", "SPY"): [602.0, float("nan")],
                ("Low", "SPY"): [599.0, float("nan")],
                ("Close", "SPY"): [601.0, float("nan")],
                ("Volume", "SPY"): [100000.0, 500000.0],
            },
            index=pd.to_datetime(dates),
        )
        daily_with_nan.columns = pd.MultiIndex.from_tuples(daily_with_nan.columns)

        intraday_5m = pd.DataFrame(
            {
                ("Open", "SPY"): [602.0, 603.0],
                ("High", "SPY"): [604.0, 606.0],
                ("Low", "SPY"): [601.5, 602.5],
                ("Close", "SPY"): [603.0, 605.0],
                ("Volume", "SPY"): [200000.0, 300000.0],
            },
            index=pd.to_datetime(["2026-12-16 09:30:00-05:00", "2026-12-16 15:55:00-05:00"]),
        )
        intraday_5m.columns = pd.MultiIndex.from_tuples(intraday_5m.columns)

        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            market_publication, "get_blob_token", return_value=None
        ), patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-16")), patch.object(
            data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-16")
        ), patch.object(data_manager.yf, "download", side_effect=[daily_with_nan, intraday_5m]):
            res = data_manager.sync_tickers_batch(["SPY"])

        self.assertEqual(res[0]["status"], "updated")
        self.assertEqual(res[0]["last_date"], "2026-12-16")
