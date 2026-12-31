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
            "ATM_Strike": 100, "Call_Bid_IV": 39.0, "Call_Mid_IV": 40.0, "Call_Ask_IV": 41.0,
            "Call_Bid": 2.0, "Call_Ask": 2.1, "Call_Theta": -0.25,
        }
        back = {
            "Expiration": "2027-01-18", "DTE": 20, "ATM_IV": 35.0,
            "ATM_Strike": 100, "Call_Bid_IV": 31.0, "Call_Mid_IV": 32.0, "Call_Ask_IV": 33.0,
            "Call_Bid": 3.0, "Call_Ask": 4.0, "Call_Theta": -0.08,
            **back_overrides,
        }
        with (
            patch.object(options_engine, "fetch_term_structure", return_value=(pd.DataFrame([front, back]), 100, None)),
            patch.object(options_engine, "analyze_smile_and_skew", return_value=None),
            patch.object(options_engine, "compute_realized_volatilities", return_value={"HV_30_clean": 45, "HV_252": 45}),
            patch.object(options_engine, "volatility_history", return_value=pd.DataFrame({"Date": pd.bdate_range("2025-01-01", periods=300), "Close": [100 + i % 5 for i in range(300)]})),
        ):
            return self.api.api_options("SPY", None, None, None)

    def test_headline_uses_thirty_day_mark_instead_of_front_iv(self):
        result = self.options_response(DTE=30, ATM_IV=25.0)
        stats = result["iv_stats"]
        self.assertEqual(stats["iv_tenor_days"], 30)
        self.assertEqual(stats["current_iv"], 25.0)
        self.assertEqual(result["term_chains"][0]["ATM_IV"], 40)
        prices = pd.Series([100 + i % 5 for i in range(300)])
        realized = prices.pct_change().rolling(21).std() * 252 ** .5 * 100
        self.assertEqual(stats["latest_rv_21d"], round(realized.iloc[-1], 2))
        self.assertEqual(stats["iv_vs_rv_percentile"], round((realized.tail(252) < 25.0).mean() * 100, 1))

    def test_missing_or_inverted_month_never_substitutes_front(self):
        for days, iv in [(20, 35), (40, 5)]:
            result = self.options_response(DTE=days, ATM_IV=iv)
            self.assertIsNone(result["iv_stats"]["current_iv"])
            self.assertIsNone(result["iv_stats"]["iv_vs_rv_percentile"])
            self.assertIsNone(result["iv_hv_comparison"]["iv_30d"])

    def test_invalid_quotes_and_variance_do_not_rank(self):
        for marks, mid_status, quote_status in (
            ({"Call_Mid_IV": 20, "Call_Ask_IV": 25}, "nonpositive_variance", "nonpositive_variance"),
            ({"Call_Mid_IV": None}, "missing_iv", "ok"),
            ({"Call_Ask_IV": None}, "ok", "missing_iv"),
            ({"Call_Ask": 0}, "missing_quotes", "missing_quotes"),
            ({"Call_Ask": 2.0}, "missing_quotes", "missing_quotes"),
        ):
            with self.subTest(marks=marks):
                response = self.options_response(**marks)
                pair = self.forward_pair(response)
                self.assertEqual((pair["mid_status"], pair["quote_status"]), (mid_status, quote_status))
                if quote_status != "ok":
                    self.assertIsNone(pair["quote_iv"])
                if mid_status != "ok":
                    self.assertIsNone(pair["mid_iv"])
                self.assertEqual(response["rv_opportunities"], [])
                json.dumps(response, allow_nan=False)

    def test_provider_iv_cannot_change_mid_and_theta_is_signed(self):
        response = self.options_response(ATM_IV=90)
        pair = self.forward_pair(response)
        self.assertEqual(pair["mid_iv"], self.forward_pair(self.options_response())["mid_iv"])
        front = {"DTE": 10, "Call_Mid_IV": 40, "Call_Bid": 1, "Call_Ask": 2, "Call_Theta": .02}
        back = dict(front, DTE=20, Call_Theta=.01)
        self.assertAlmostEqual(self.api._forward_pair(front, back)["net_theta"], -.01)
        back["Call_Theta"] = .0201
        self.assertAlmostEqual(self.api._forward_pair(front, back)["net_theta"], .0001)

    def test_different_strikes_are_manual_only_for_prime(self):
        response = self.options_response(ATM_Strike=105)
        self.assertFalse(response["rv_opportunities"][0]["is_prime"])
        self.assertIsNotNone(self.forward_pair(response)["mid_iv"])

    def test_ranked_pair_uses_the_same_calculation_as_manual_view(self):
        response = self.options_response()
        pair = self.forward_pair(response)
        ranked = response["rv_opportunities"][0]
        self.assertTrue(ranked["is_prime"])
        self.assertEqual(ranked["marks"], pair)
        self.assertNotIn("forward_pairs", response)
        self.assertAlmostEqual(pair["mid_iv"], ((32**2 * 20 - 40**2 * 10) / 10)**0.5, places=3)
        self.assertEqual(ranked["fwd_exec"], round(pair["quote_iv"], 1))

    def forward_pair(self, response):
        self.assertIn("forward_snapshot", response, response)
        return self.api.api_options_forward("SPY", self.api.ForwardPairRequest(
            snapshot=response["forward_snapshot"], front="2027-01-08", back="2027-01-18"))

    def test_signed_pair_rechecks_clock_before_five_minute_timeout(self):
        now = int(time.time())
        rows = [dict(Expiration=date, Close_Epoch=now+delay, DTE=days, Call_Theta=theta,
                     Call_Bid=1., Call_Ask=2., Call_Mid_IV=20., Call_Bid_IV=19., Call_Ask_IV=21.)
                for date, delay, days, theta in [('2027-01-08', 3601, 0, -.2), ('2027-01-18', 864001, 10, -.1)]]
        for delay in (3601, 10):
            rows[0]['Close_Epoch'] = now + delay
            snapshot = self.api._sign_forward_snapshot('SPY', rows, now)
            with patch.object(self.api.time, 'time', return_value=now+11):
                result = self.forward_pair({'forward_snapshot': snapshot})
            if delay == 10:
                self.assertEqual(result.status_code, 409)
            else:
                self.assertIsNone(result['net_theta'])
                self.assertIsNotNone(result['mid_iv'])

    def test_expired_options_snapshot_requires_refresh(self):
        response = self.options_response()
        with patch.object(self.api.time, "time", return_value=self.api.time.time() + 301):
            result = self.forward_pair(response)
        self.assertEqual(result.status_code, 409)

    def test_paper_low_iv_and_fractional_expiry(self):
        def scenario(**changes):
            fields = dict(side="call", spot=100, strike=100, iv=.1, dte=30, spot_change=0,
                          iv_change=0, elapsed=0)
            fields.update(changes)
            return self.api.api_options_scenario("SPY", self.api.PaperOptionScenario(**fields))
        self.assertEqual(scenario()["initial_value"], .27)
        self.assertEqual(scenario(iv=20, iv_change=-19.9)["scenario_value"], .27)
        self.assertGreater(scenario(dte=.01, iv=20)["scenario_value"], 0)
        self.assertEqual(scenario(side="put", dte=.25, elapsed=.25, spot_change=-5)["scenario_value"], 5)
        self.assertEqual(scenario(elapsed=.5, dte=.25).status_code, 422)
        self.assertEqual(scenario(iv_change=-.1).status_code, 422)
        self.assertIsNone(scenario(elapsed=30, iv_change=-.1)["iv"])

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

    def test_complete_realized_windows(self):
        from options_engine import compute_realized_volatilities
        frame = pd.DataFrame({'Close': [100 + i % 7 for i in range(253)], 'High': 110., 'Low': 99.})
        for n in (10, 20, 30, 60, 252):
            for size in (n, n+1):
                marks = compute_realized_volatilities(frame.head(size))
                expected = round(float(frame.Close.head(size).pct_change().std()*252**.5*100), 2)
                self.assertEqual(marks[f'HV_{n}'], expected if size > n else None)
                self.assertEqual(marks['HV_1Y'], marks['HV_252'])
                self.assertEqual(marks['HV_30_clean'] is None, size < 31)
                self.assertEqual(marks['Parkinson_30'] is None, size < 30)
        self.assertTrue(all(v is None for v in compute_realized_volatilities().values()))
        frame.loc[240, 'Close'] = None
        frame.loc[251, 'Low'] = 0
        marks = compute_realized_volatilities(frame)
        self.assertIsNotNone(marks['HV_10'])
        for key in ('HV_20', 'HV_30_clean', 'HV_1Y', 'Parkinson_30'):
            self.assertIsNone(marks[key])

    def test_spread_requires_dated_history_and_both_marks(self):
        compare = self.api._iv_hv_comparison
        date = "2026-12-24"
        self.assertEqual(compare(13.07, 24.95, date)["spread_pp"], -11.88)
        self.assertEqual(compare(20, 20, date)["spread_pp"], 0)
        self.assertIsNone(compare(20, 0, date)["ratio"])
        for args in [(None, 20, date), (20, None, date), (20, 15, None)]:
            self.assertIsNone(compare(*args)["spread_pp"])
            self.assertIsNone(compare(*args)["ratio"])

    def test_supplied_history_is_authoritative(self):
        import options_engine
        with patch.object(options_engine.yf, 'Ticker') as provider:
            stats = options_engine.compare_iv_to_realized_volatility('XYZ', 15, df_history=pd.DataFrame({'Close': range(1,41)}))
            provider.assert_not_called()
        self.assertEqual(stats['rv_sample_count'], 19)
        self.assertIsNone(stats['iv_vs_rv_percentile'])

    def test_adjacent_term_marks(self):
        compare = self.api._term_comparison
        dates = ['2027-01-08', '2027-01-15', '2027-01-22']
        frame = pd.DataFrame(dict(Expiration=dates, ATM_IV=[11.2, 12.55, 12.55]))
        first = compare(frame, dates[0])
        self.assertEqual(first['term_slope'], 1.35)
        self.assertEqual(first['term_to'], dates[1])
        self.assertEqual(compare(frame, dates[1])['term_slope'], 0)
        self.assertIsNone(compare(frame, dates[2])['term_slope'])
        self.assertIsNone(compare(frame, 'missing')['term_slope'])
        for value in (None, float('inf'), 0, 10.25):
            frame.loc[1, 'ATM_IV'] = value
            self.assertEqual(compare(frame, dates[0])['term_slope'], -.95 if value == 10.25 else None)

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

    def test_options_refresh_uses_real_chain_timestamp_and_separate_price_history(self):
        expiry = "2027-01-08"
        fetched_at = "2026-12-23T01:02:03+00:00"
        term = pd.DataFrame([{"Expiration": expiry, "DTE": 16, "ATM_IV": 24.0,
                              "ATM_Strike": 100, "Call_Bid": 2.0, "Call_Ask": 2.2}])
        term.attrs["fetched_at"] = fetched_at
        history = pd.DataFrame({"Date": pd.to_datetime(["2026-12-21", "2026-12-22"]),
                                "Open": [100.0, 101.0], "High": [101.0, 102.0], "Low": [99.0, 100.0],
                                "Close": [100.0, 101.0], "Volume": [1000.0, 1100.0]})
        with (
            patch.object(self.api, "load_ticker_data", return_value=history),
            patch.object(options_engine, "fetch_term_structure", return_value=(term, 101, None)) as fetch,
            patch.object(options_engine, "analyze_smile_and_skew", return_value={"dte": 16, "exp_move": 5, "fetched_at": fetched_at}) as smile,
            patch.object(options_engine, "compute_realized_volatilities", return_value={"HV_30_clean": 20, "HV_252": 21}),
            patch.object(options_engine, "compare_iv_to_realized_volatility", return_value={}),
        ):
            response = self.api.api_options("SPY", None, None, expiry, refresh=True)
        self.assertTrue(fetch.call_args.kwargs["force_refresh"])
        self.assertTrue(smile.call_args.kwargs["force_refresh"])
        self.assertEqual(response["freshness"]["fetched_at"], fetched_at)
        self.assertEqual(response["smile"]["fetched_at"], fetched_at)
        self.assertEqual(response["price_history_as_of"], "2026-12-22")
        self.assertEqual([row[0] for row in response["price_history"]], ["2026-12-21", "2026-12-22"])

    def test_strict_quote_inversion_rejects_out_of_range_prices(self):
        price = options_engine.black_scholes_price(100, 100, 0.1, 0.25)
        self.assertAlmostEqual(options_engine.implied_vol_solver(price, 100, 100, 0.1, strict=True), 0.25)
        self.assertIsNone(options_engine.implied_vol_solver(100, 100, 100, 0.1, strict=True))


class OpportunitiesDeskTests(unittest.TestCase):
    def row(self, days=100, ratio=.9, spread=-.25, percentile=65):
        code, name = opportunities_engine._horizon(days)
        return dict(ticker='XYZ', dte=days, horizon_code=code, horizon=name, expiration=str(days),
                    total_oi=70, front_dte=7, front_iv=20, atm_iv=20+spread, term_spread=spread,
                    ratio_clean=ratio, front_iv_vs_rv_percentile=5, contract_iv_vs_rv_percentile=percentile)

    def test_all_horizon_boundaries(self):
        for days, expected in [(59,None),(60,'3M'),(125,'3M'),(126,'6M'),(139,'6M'),
                               (235,'6M'),(236,'LONG'),(240,'LONG'),(364,'LONG'),(365,'LEAP')]:
            self.assertEqual(opportunities_engine._horizon(days)[0], expected)

    def test_no_unqualified_cards_or_front_only_signals(self):
        rows = [self.row(ratio=1.78, spread=-.7), self.row(365, 1.02, 3, None)]
        summary = opportunities_engine._summarize(rows, {'XYZ': {'score': 19}})
        self.assertEqual(summary['inverted_count'], 1)
        self.assertEqual(summary['low_vol_count'], 0)
        self.assertEqual(summary['double_edge_count'], 0)
        for card in ('prime_calendar','prime_leap','prime_confluence'):
            self.assertIsNone(summary['actionable_cards'][card])

    def test_exact_thresholds_and_macro_curve(self):
        rows = [self.row(90, .9999, -4, 50), self.row(365,.98,4,50.1)]
        summary = opportunities_engine._summarize(rows, {})
        cards = summary['actionable_cards']
        self.assertEqual(summary['double_edge_count'], 1)
        self.assertEqual(cards['prime_calendar']['dte'], 90)
        self.assertEqual(cards['prime_leap']['dte'], 365)
        self.assertEqual(cards['macro_term_state']['inverted_count'], 0)
        self.assertEqual(cards['macro_term_state']['avg_front_skew'], 0)
        self.assertEqual(summary['inverted_count'], 1)
        self.assertEqual(opportunities_engine._category(1,50,0)['opportunity_type'], 'low_vol')

    def test_unused_front_is_not_ranked_against_itself(self):
        stats = dict(iv_vs_rv_percentile=60, iv_vs_rv_range_position=55)
        frame = pd.DataFrame([dict(Expiration=str(i), DTE=i, ATM_IV=19.99, Total_OI=100)
                              for i in (126, 62, 365, 126, 236)])
        with (patch.object(opportunities_engine,'load_ticker_data',return_value=pd.DataFrame({'Close':[100]})),
              patch.object(opportunities_engine,'volatility_history',side_effect=lambda h,s:h),
              patch.object(opportunities_engine,'compute_realized_volatilities',return_value={'HV_30_clean':20, 'HV_252':None}),
              patch.object(opportunities_engine,'compare_iv_to_realized_volatility',return_value=stats),
              patch.object(opportunities_engine,'fetch_term_structure',return_value=(frame,100,None))):
            _, rows = opportunities_engine._scan_single_ticker('XYZ')
        self.assertEqual([r['dte'] for r in rows], [126,236,365])
        for row in rows:
            self.assertIsNone(row['hv_1y'])
            self.assertIsNone(row['vrp_1y'])
            self.assertLess(row['ratio_clean'], 1)
            self.assertEqual(row['front_dte'], 62)
            self.assertEqual(row['term_spread'], 0)
        json.dumps(rows, allow_nan=False)

    def test_saved_scan_preserves_dates_and_contract_percentiles(self):
        row = self.row(250, 1.78, -.7, 78)
        row.update(horizon_code='LEAP',opportunity_type='double_edge')
        old = dict(scan_timestamp=1234567890, opportunities=[row])
        new = opportunities_engine.reviewed_scan(old)
        self.assertEqual(new['scan_timestamp'], old['scan_timestamp'])
        self.assertEqual(new['opportunities'][0]['horizon_code'], 'LONG')
        self.assertEqual(old['opportunities'][0]['horizon_code'], 'LEAP')
        self.assertEqual(new['double_edge_count'],0)
        self.assertIsNone(new['actionable_cards']['prime_calendar'])
        self.assertEqual(opportunities_engine.reviewed_scan(new),new)

    def test_partial_failure_is_not_an_empty_scan(self):
        for count in (0,1,2):
            result = dict(rules_version=2, opportunities=[], universe_count=2, scanned_count=count)
            self.assertEqual(opportunities_engine.complete_empty_scan(result),count==2)
        self.assertFalse(opportunities_engine.complete_empty_scan({}))


class VolatilityComparisonTests(unittest.TestCase):
    def test_manual_options_refresh_bypasses_cache_and_keeps_retrieval_timestamp(self):
        expiry = (pd.Timestamp.now(tz="America/New_York").normalize() + pd.Timedelta(days=21)).date().isoformat()
        quote = {"strike": 100.0, "bid": 2.0, "ask": 2.5, "volume": 10, "openInterest": 500,
                 "impliedVolatility": 0.31, "lastPrice": 2.25}
        first = pd.DataFrame([quote])
        second = pd.DataFrame([{**quote, "bid": 3.0, "ask": 3.5, "impliedVolatility": 0.42}])
        ticker = SimpleNamespace(options=[expiry], fast_info=SimpleNamespace(last_price=100, previous_close=99))
        options_engine.fetch_term_structure.clear()
        self.addCleanup(options_engine.fetch_term_structure.clear)
        with patch.object(options_engine.yf, "Ticker", return_value=ticker), patch.object(
            ticker, "option_chain", side_effect=[SimpleNamespace(calls=first, puts=first), SimpleNamespace(calls=second, puts=second)], create=True
        ) as provider:
            original = options_engine.fetch_term_structure("SPY")[0]
            cached = options_engine.fetch_term_structure("SPY")[0]
            refreshed = options_engine.fetch_term_structure("SPY", force_refresh=True)[0]
            self.assertEqual(provider.call_count, 2)
        self.assertEqual(original.attrs["fetched_at"], cached.attrs["fetched_at"])
        self.assertNotEqual(original.attrs["fetched_at"], refreshed.attrs["fetched_at"])
        self.assertEqual(refreshed.iloc[0]["Call_Bid"], 3.0)
        self.assertGreater(refreshed.iloc[0]["ATM_IV"], original.iloc[0]["ATM_IV"])
        self.assertAlmostEqual(refreshed.iloc[0]["ATM_Quote_Details"]["call"]["provider_iv_pct"], 42.0)
        self.assertAlmostEqual(refreshed.iloc[0]["Call_IV"], refreshed.iloc[0]["Call_Mid_IV"], places=2)
        self.assertAlmostEqual(refreshed.iloc[0]["ATM_IV"], (refreshed.iloc[0]["Call_IV"] + refreshed.iloc[0]["Put_IV"])/2, delta=.01)

    def test_variance_declines_at_and_between_exact_marks(self):
        def marks(*pairs):
            rows = [{"Expiration": str(day), "DTE": day, "ATM_IV": iv} for day, iv in pairs]
            return options_engine.constant_maturity_iv(rows, include_intervals=True)

        curve, issues = marks((30, 10), (20, 90), (60, 20))
        self.assertEqual(curve["30"]["iv"], 10)
        self.assertTrue(curve["30"]["variance_warning"])
        self.assertFalse(curve["60"]["variance_warning"])
        self.assertEqual(len(issues), 1)
        self.assertEqual((issues[0]["lower_days"], issues[0]["upper_days"]), (20, 30))
        curve, issues = marks((20, 90), (40, 10))
        self.assertNotIn("30", curve)
        self.assertEqual(len(issues), 1)
        curve, issues = marks((30, 25), (40, 28), (50, 20), (60, 24))
        self.assertEqual(len(issues), 1)
        self.assertEqual(set(curve), {"30", "60"})
        for back in (20, 30/2**.5):
            curve, issues = marks((30, 30 if back > 20 else 25), (60, back))
            self.assertEqual(issues, [])
            self.assertFalse(curve["30"]["variance_warning"])

    def test_constant_maturity_interpolates_total_variance_without_extrapolating(self):
        marks = options_engine.constant_maturity_iv([
            {"Expiration": "2027-01-20", "DTE": 20, "ATM_IV": 20},
            {"Expiration": "2027-02-09", "DTE": 40, "ATM_IV": 30},
            {"Expiration": "2027-03-01", "DTE": 60, "ATM_IV": 35},
        ])
        self.assertAlmostEqual(marks["30"]["iv"], ((20**2 * 20 + 30**2 * 40) / 2 / 30)**0.5, places=2)
        self.assertEqual(marks["60"]["iv"], 35)
        self.assertNotIn("90", marks)

    def test_long_dated_iv_requires_surrounding_expirations(self):
        rows = [{"DTE": days, "ATM_IV": 20, "Expiration": str(days)} for days in (100, 120, 210, 400)]
        marks = options_engine.constant_maturity_iv(rows)
        self.assertEqual(set(marks), {"120", "180", "360"})
        self.assertEqual(marks["120"]["upper_expiry"], "120")
        self.assertEqual(marks["180"]["lower_expiry"], "120")
        self.assertEqual(marks["360"]["iv"], 20)
        self.assertNotIn("360", options_engine.constant_maturity_iv(rows[:-1]))

    def test_scheduled_scan_records_session_iv_marks(self):
        def scan(*, save, iv_marks, force_refresh, allow_cached_fallback):
            self.assertFalse(save)
            self.assertTrue(force_refresh)
            self.assertFalse(allow_cached_fallback)
            iv_marks["SPY"] = {"30": {"iv": 23.5}}
            return {"scan_timestamp": 100, "scan_date": "2026-11-27", "opportunities": [{"ticker": "SPY"}]}

        with tempfile.TemporaryDirectory() as tmp, (
            patch.object(data_manager, "PROCESSED_DIR", tmp)
        ), patch.object(update_data, "restore_market"), patch.object(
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
            patch.object(opportunities_engine, "volatility_history", side_effect=lambda frame, symbol: frame),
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
    def test_ratio_rotations_use_matched_leg_sessions_for_every_panel(self):
        api = importlib.import_module("api.index")
        dates = data_manager.equity_calendar().sessions_in_range(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-22"))
        histories = {ticker: self.bars(dates, [base + i * step for i in range(len(dates))]).rename_axis("Date").reset_index()
                     for ticker, base, step in [("SPY", 600, 2), ("RSP", 180, .4), ("QQQ", 500, 1.6), ("IWM", 210, .3)]}
        histories["RSP"] = histories["RSP"].iloc[:-1]
        assets = {ticker: {"source": "yfinance"} for ticker in histories}
        with patch.object(api, "load_ticker_data", side_effect=histories.__getitem__) as load, patch.object(
            data_manager, "current_publication", return_value={"snapshot_id": "test", "assets": assets}
        ), patch.object(data_manager, "last_completed_session", return_value=dates[-1]), patch.object(
            data_manager, "latest_available_session", return_value=dates[-1]
        ):
            response = api.api_ratio_rotations()["ratios"]
        self.assertEqual(load.call_count, 4)
        self.assertEqual(set(response), {"SPY/RSP", "QQQ/RSP", "IWM/QQQ"})
        self.assertEqual(response["SPY/RSP"]["freshness"]["as_of"], dates[-2].date().isoformat())
        self.assertEqual(response["QQQ/RSP"]["freshness"]["lagging_tickers"], ["RSP"])
        self.assertEqual(response["IWM/QQQ"]["freshness"]["status"], "current")
        for pair, item in response.items():
            self.assertEqual(item["dates"][-1], item["freshness"]["as_of"])
            self.assertEqual(item["close"][-1], item["summary"]["current"])
            self.assertEqual(item["freshness"]["snapshot_id"], "test")
            self.assertEqual([leg["ticker"] for leg in item["study"]["legs"]], pair.split("/"))

    def test_ratio_refresh_updates_all_four_underlying_benchmarks(self):
        tickers = ["SPY", "RSP", "QQQ", "IWM"]
        rows = [{"ticker": ticker, "status": "updated", "last_date": "2026-12-22"} for ticker in tickers]
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            update_data, "restore_market"
        ), patch.object(data_manager, "current_publication", return_value={}), patch.object(
            data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-22")
        ), patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-22")), patch.object(
            data_manager, "sync_tickers_batch", return_value=rows
        ) as sync:
            response = update_data.refresh_ratios()
        sync.assert_called_once_with(tickers)
        self.assertEqual(response["updated_count"], 4)
        self.assertEqual(response["last_date"], "2026-12-22")

    @patch("api.index._mag7_session_prices", side_effect=ValueError("offline"))
    def test_mag7_excludes_partial_and_invalid_closes_from_shared_returns(self, fallback):
        api = importlib.import_module("api.index")
        dates = pd.bdate_range("2026-12-14", periods=7)
        frame = self.bars(dates, [100., 101., 102., 103., 104., 105., 106.]).rename_axis("Date").reset_index()
        benchmark = frame.copy()
        benchmark.loc[2, "Close"] = 0
        assets = {"QQQ": {"intraday": True, "as_of": dates[-2].date().isoformat()}}
        with patch.object(api, "load_ticker_data", side_effect=lambda t: benchmark if t == "QQQ" else frame), patch.object(
            data_manager, "current_publication", return_value={"assets": assets}
        ), patch.object(data_manager, "last_completed_session", return_value=dates[-2]), patch.object(
            data_manager, "latest_available_session", return_value=dates[-1]
        ), patch.object(api, "compute_all_metrics", return_value={}) as metrics:
            result = api.api_mag7_flow()
        expected = [100., 101., 103., 104.]
        for rows in result["history"].values():
            self.assertEqual([r["close"] for r in rows], expected)
        for call in metrics.call_args_list:
            self.assertEqual(call.args[0]["Close"].tolist(), expected)

    @patch("api.index._mag7_session_prices", side_effect=ValueError("offline"))
    def test_mag7_flow_aligns_diagnostics_and_benchmark_to_latest_shared_session(self, fallback):
        api = importlib.import_module("api.index")
        dates = ["2026-12-18", "2026-12-21", "2026-12-22"]
        history = self.bars(dates, [100.0, 101.0, 102.0]).rename_axis("Date").reset_index()
        assets = {ticker: {"source": "yfinance", "as_of": dates[-1]} for ticker in data_manager.MAG_7 + ["QQQ"]}
        assets["QQQ"]["as_of"] = dates[-2]

        def load(ticker):
            return history.iloc[:-1] if ticker == "QQQ" else history

        def metrics(frame, **kwargs):
            return {"date": frame["Date"].iloc[-1].date().isoformat(), "close": frame["Close"].iloc[-1]}

        with patch.object(api, "load_ticker_data", side_effect=load), patch.object(api, "compute_all_metrics", side_effect=metrics), patch.object(
            data_manager, "current_publication", return_value={"snapshot_id": "test", "assets": assets}
        ), patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp(dates[-1])), patch.object(
            data_manager, "latest_available_session", return_value=pd.Timestamp(dates[-1])
        ):
            response = api.api_mag7_flow()
        self.assertEqual(response["freshness"]["as_of"], dates[-2])
        self.assertEqual(response["freshness"]["status"], "stale")
        self.assertEqual(response["freshness"]["lagging_tickers"], ["QQQ"])
        self.assertEqual(response["freshness"]["snapshot_id"], "test")
        self.assertEqual({m["date"] for m in response["metrics"].values()}, {dates[-2]})
        self.assertEqual({rows[-1]["date"] for rows in response["history"].values()}, {dates[-2]})
        self.assertTrue(all(len(rows) == 2 for rows in response["history"].values()))

    def test_mag7_refresh_publishes_seven_stocks_and_qqq_together(self):
        tickers = data_manager.MAG_7 + ["QQQ"]
        rows = [{"ticker": ticker, "status": "updated", "last_date": "2026-12-22"} for ticker in tickers]
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            update_data, "restore_market"
        ), patch.object(data_manager, "current_publication", return_value={}), patch.object(
            data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-22")
        ), patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-22")), patch.object(
            data_manager, "sync_tickers_batch", return_value=rows
        ) as sync:
            response = update_data.refresh_mag7()
        sync.assert_called_once_with(tickers)
        self.assertEqual(response["updated_count"], 8)
        self.assertEqual(response["last_date"], "2026-12-22")

    def test_hosted_market_refresh_cannot_report_local_only_publication(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"VERCEL": "1"}), patch.object(
            market_publication, "get_blob_token", return_value=None
        ):
            with self.assertRaisesRegex(OSError, "Durable market storage"):
                market_publication.publish_market(Path(tmp), {"spy_us_d.csv": b"data"}, {}, "2026-12-22", {})
            self.assertFalse(market_publication.read_publication(Path(tmp)))

    def test_default_market_refresh_includes_all_supported_tickers(self):
        dates = ["2026-12-21", "2026-12-22"]
        download = pd.concat({
            "SPY": self.bars(dates, [700, 705]),
            "MU": self.bars(dates, [770, 780]),
        }, axis=1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            data_manager, "RAW_CSV_DIR", tmp
        ), patch.object(market_publication, "get_blob_token", return_value=None), patch.object(
            data_manager, "MAG_7", []
        ), patch.object(data_manager, "INDEXES", ["SPY"]), patch.object(data_manager, "SECTORS", []), patch.object(
            data_manager, "MACRO_ASSETS", []
        ), patch.object(data_manager, "get_available_tickers", return_value=["SPY", "MU", "SPY_RSP"]), patch.object(
            data_manager, "last_completed_session", return_value=pd.Timestamp(dates[-1])
        ), patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp(dates[-1])), patch.object(
            data_manager.yf, "download", return_value=download
        ):
            result = data_manager.sync_tickers_batch()
            self.assertEqual({row["ticker"] for row in result if row["status"] == "updated"}, {"SPY", "MU"})
            self.assertEqual(data_manager.load_ticker_data("MU")["Close"].iloc[-1], 780)

    def test_ticker_payload_reports_its_own_freshness_and_aligned_ohlc(self):
        api = importlib.import_module("api.index")
        frame = self.bars(["2026-12-10", "2026-12-11"], [700, 705]).rename_axis("Date").reset_index()
        with patch.object(api, "load_ticker_data", return_value=frame), patch.object(
            api, "compute_all_metrics", return_value={"date": "2026-12-11", "close": 705}
        ), patch.object(gamma_tracker, "load_gamma_history", return_value=[]), patch.object(
            options_engine, "get_straddle_expected_moves", return_value=None
        ), patch.object(data_manager, "current_publication", return_value={"assets": {"SPY": {"source": "yfinance"}}, "snapshot_id": "test"}), patch.object(
            data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-22")
        ), patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-22")):
            payload = api.api_ticker("SPY", horizon="1 Year", include_ohlc=True)
        self.assertEqual(payload["freshness"]["status"], "stale")
        self.assertTrue(payload["freshness"]["refresh_needed"])
        self.assertEqual(payload["freshness"]["as_of"], payload["dates"][-1])
        self.assertEqual(payload["ohlc_rows"][-1][0], payload["metrics"]["date"])
        self.assertEqual(payload["ohlc_rows"][-1][4], payload["close"][-1])

    def test_single_ticker_refresh_fetches_only_requested_symbol(self):
        frame = self.bars(["2026-12-22"], [780]).rename_axis("Date").reset_index()
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            update_data, "restore_market"
        ), patch.object(data_manager, "load_ticker_data", return_value=frame), patch.object(
            data_manager, "current_publication", return_value={}
        ), patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-22")), patch.object(
            data_manager, "latest_available_session", return_value=pd.Timestamp("2026-12-22")
        ), patch.object(data_manager, "sync_tickers_batch", return_value=[{"ticker": "MU", "status": "updated", "last_date": "2026-12-22"}]) as sync:
            self.assertEqual(update_data.refresh_ticker("MU", force=False)["last_date"], "2026-12-22")
            sync.assert_not_called()
            self.assertEqual(update_data.refresh_ticker("MU")["last_date"], "2026-12-22")
            sync.assert_called_once_with(["MU"])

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

    def test_legacy_holidays_do_not_reject_a_current_complete_history(self):
        dates = ["1969-12-24", "1969-12-26", "1970-01-02", "1970-01-05", "1970-01-06"]
        bars = data_manager.extract_yahoo_bars(self.bars(dates, [100, 101, 102, 103, 104]), "BA")
        validated = data_manager.validate_daily_bars(bars, pd.Timestamp("1970-01-06"))
        self.assertEqual(validated["Date"].tolist(), list(pd.to_datetime(dates)))
        with self.assertRaisesRegex(ValueError, "missing"):
            data_manager.validate_daily_bars(bars[bars.Date != pd.Timestamp("1970-01-05")], pd.Timestamp("1970-01-06"))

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

        with patch.object(update_data, "refresh_opportunities", return_value={"payload": live_payload}) as scan_live:
            res_live = api.api_opportunities(refresh=True)
        scan_live.assert_called_once_with(include_payload=True)
        self.assertEqual(res_live["freshness"]["status"], "current")
        self.assertEqual(res_live["freshness"]["source"], "live_scan")
        self.assertEqual(res_live["opportunities"], [{"ticker": "QQQ"}])

    def test_opportunities_scan_persists_to_shared_storage_and_is_restored_by_a_new_worker(self):
        old = {"scan_timestamp": 50, "opportunities": [{"ticker": "SPY"}]}
        current = {"scan_timestamp": 100, "completed_timestamp": 105, "scan_date": "2026-12-22", "opportunities": [{"ticker": "QQQ"}]}
        blob = {"pathname": "opportunities.json", "url": "https://blob.test/opportunities.json"}
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other, patch.object(
            data_manager, "PROCESSED_DIR", tmp
        ), patch.object(update_data, "restore_market"), patch.object(update_data.time, "time", return_value=100), patch.object(
            opportunities_engine, "scan_volatility_opportunities", return_value=current
        ) as scan, patch.object(durable_storage, "get_blob_token", return_value="configured"), patch.object(
            durable_storage, "blob_list", return_value=[blob]
        ), patch.object(durable_storage, "blob_get", return_value=(json.dumps(old).encode(), '"previous"')) as download, patch.object(
            durable_storage, "blob_put", return_value={"url": blob["url"]}
        ) as upload:
            result = update_data.refresh_opportunities(include_payload=True)
            scan.assert_called_once_with(save=False, iv_marks={}, force_refresh=True, allow_cached_fallback=False)
            self.assertEqual(upload.call_args.args[0], "opportunities.json")
            self.assertEqual(upload.call_args.kwargs, {"overwrite": True, "if_match": '"previous"'})
            persisted = upload.call_args.args[1]
            self.assertEqual(result["payload"]["publication"]["storage"], "vercel_blob")
            self.assertEqual(json.loads((Path(tmp) / "opportunities.json").read_bytes()), json.loads(persisted))
            (Path(other) / "opportunities.json").write_text(json.dumps(old), encoding="utf-8")
            download.return_value = persisted
            with patch.dict(durable_storage._restore_checks, {"opportunities.json": float("inf")}):
                durable_storage.restore_auxiliary(Path(other), "opportunities.json", force=True)
            self.assertEqual(json.loads((Path(other) / "opportunities.json").read_bytes()), json.loads(persisted))

    def test_failed_opportunities_scan_keeps_published_scan(self):
        old = {"scan_timestamp": 10, "opportunities": [{"ticker": "SPY"}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            update_data, "restore_market"
        ), patch.object(update_data.time, "time", return_value=100), patch.object(durable_storage, "get_blob_token", return_value=None), patch.object(
            opportunities_engine, "scan_volatility_opportunities", return_value={"scan_timestamp": 100, "opportunities": []}
        ):
            target = Path(tmp) / "opportunities.json"
            target.write_text(json.dumps(old), encoding="utf-8")
            with self.assertRaisesRegex(OSError, "No new opportunities scan"):
                update_data.refresh_opportunities()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), old)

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

    def test_incremental_refresh_retains_validated_close_omitted_by_provider(self):
        dates = ["2026-12-21", "2026-12-22", "2026-12-23"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(data_manager, "PROCESSED_DIR", tmp), patch.object(
            market_publication, "get_blob_token", return_value=None
        ), patch.object(data_manager, "last_completed_session", return_value=pd.Timestamp(dates[1])):
            with patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp(dates[1])), patch.object(
                data_manager.yf, "download", return_value=self.bars(dates[:2], [100, 101])
            ):
                self.assertEqual(data_manager.sync_tickers_batch(["SPY"])[0]["status"], "updated")
            with patch.object(data_manager, "latest_available_session", return_value=pd.Timestamp(dates[2])), patch.object(
                data_manager.yf, "download", return_value=self.bars([dates[0], dates[2]], [100, 102])
            ):
                result = data_manager.sync_tickers_batch(["SPY"])
            self.assertEqual(result[0]["status"], "updated")
            self.assertEqual(data_manager.load_ticker_data("SPY")["Close"].tolist(), [100, 101, 102])
            self.assertTrue(market_publication.read_publication(Path(tmp))["assets"]["SPY"]["intraday"])
