import importlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import data_manager
import gamma_tracker
import indicators
import market_publication
import opportunities_engine
import options_engine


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

    def test_strict_quote_inversion_rejects_out_of_range_prices(self):
        price = options_engine.black_scholes_price(100, 100, 0.1, 0.25)
        self.assertAlmostEqual(options_engine.implied_vol_solver(price, 100, 100, 0.1, strict=True), 0.25)
        self.assertIsNone(options_engine.implied_vol_solver(100, 100, 100, 0.1, strict=True))


class VolatilityComparisonTests(unittest.TestCase):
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
