"""Offline regression coverage for inversion and every pricing-page caller."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import options_engine as engine


def reference_price(spot, strike, time, sigma, rate, yield_, call):
    """Discounted forward formula, independent of the dashboard pricing functions."""
    forward = spot * math.exp((rate - yield_) * time)
    width = sigma * math.sqrt(time)
    d1 = math.log(forward / strike) / width + width / 2
    sign = 1 if call else -1
    n1 = math.erfc(-sign * d1 / math.sqrt(2)) / 2
    n2 = math.erfc(-sign * (d1 - width) / math.sqrt(2)) / 2
    return math.exp(-rate * time) * sign * (forward * n1 - strike * n2)


class SolverTests(unittest.TestCase):
    def test_audit_grid_for_both_entry_modes(self):
        count = 0
        for strike in (80, 90, 95, 100, 105, 110, 120):
            for days in (1, 3, 7, 30, 90, 365, 730):
                t = days / 365.25
                for vol in (.05, .08, .12, .20, .45, .90, 1.55, 2.50):
                    for call in (True, False):
                        price = reference_price(100, strike, t, vol, .045, .012, call)
                        intrinsic = max(0, (1 if call else -1) *
                                        (100 * math.exp(-.012 * t) - strike * math.exp(-.045 * t)))
                        if price - intrinsic < .01:
                            continue
                        count += 1
                        for strict in (False, True):
                            with self.subTest(strike=strike, days=days, vol=vol, call=call, strict=strict):
                                result = engine.implied_vol_solver(price, 100, strike, t, .045, .012, call, strict)
                                self.assertIsNotNone(result)
                                self.assertAlmostEqual(result, vol, delta=1e-8)
        self.assertEqual(count, 554)

    def test_bad_inputs_and_unsupported_prices_have_no_iv(self):
        solve = engine.implied_vol_solver
        for strict in (False, True):
            for i in range(6):
                for bad in (None, math.nan, math.inf, -math.inf, 'invalid', 10**600):
                    args = [4, 100, 100, .25, .045, .012]
                    args[i] = bad
                    self.assertIsNone(solve(*args, strict=strict))
            for i in range(4):
                for bad in (0, -1):
                    args = [4, 100, 100, .25]
                    args[i] = bad
                    self.assertIsNone(solve(*args, strict=strict))
            for call in (True, False):
                for price in (100, 120, 1e-30):
                    self.assertIsNone(solve(price, 100, 100, .25, is_call=call, strict=strict))
                for vol in (.03, .04, 3., 3.01):
                    price = reference_price(100, 100, .25, vol, -.01, .03, call)
                    result = solve(price, 100, 100, .25, -.01, .03, call, strict)
                    if .04 <= vol <= 3.:
                        self.assertAlmostEqual(result, vol, places=9)
                    else:
                        self.assertIsNone(result)
                strike = 85 if call else 115
                self.assertIsNone(solve(.01, 100, strike, 1/365.25, is_call=call, strict=strict))

    def test_tiny_vega_cannot_be_rounded_to_a_supported_volatility(self):
        self.assertIsNone(engine.implied_vol_solver(
            5.80162650355213e-14, 12.014574878541456, 8.543667530620564,
            .0002281143141090571, .10392783476591913, .06983746382608061, False))


class ScenarioStressTests(unittest.TestCase):
    def test_short_time_and_low_volatility(self):
        for days in (1/1440, .036, .037, 1, 30, 365, 731):
            for sigma in (.000001, .00099, .001, .00101, .2, 1, 5.5):
                for spot in (.01, 50, 99.999, 100, 100.001, 150, 1e9):
                    for call in (True, False):
                        t = days / 365.25
                        ref = reference_price(spot, 100, t, sigma, .045, .012, call)
                        price = engine.black_scholes_price(spot, 100, t, sigma, q=.012, is_call=call)
                        self.assertAlmostEqual(price, ref, delta=.00001)
                        self.assertGreaterEqual(price, 0)


class ChainInversionTests(unittest.TestCase):
    def setUp(self):
        self.expiry = "2026-12-28"
        clock = unittest.mock.patch.object(engine, "_valuation_time", return_value=pd.Timestamp("2026-11-28 16:00", tz="America/New_York"))
        clock.start()
        self.addCleanup(clock.stop)
        self.chain = SimpleNamespace(calls=self.frame(True), puts=self.frame(False))
        ticker = SimpleNamespace(options=[self.expiry], option_chain=lambda exp: self.chain,
                                 fast_info=SimpleNamespace(last_price=100., previous_close=100.))
        for context in (patch.object(engine.yf, 'Ticker', return_value=ticker),
                        patch.object(engine, 'get_next_earnings_date', return_value=None)):
            context.start()
            self.addCleanup(context.stop)
        self.addCleanup(engine.fetch_term_structure.clear)
        self.addCleanup(engine.analyze_smile_and_skew.clear)

    def frame(self, call):
        rows = []
        for k in range(80, 121):
            price = reference_price(100, k, 30/365.25, .23, .045, .012, call)
            rows.append(dict(strike=k, bid=max(.01, price-.005), ask=max(.02, price+.005),
                             lastPrice=price, impliedVolatility=.23, volume=100, openInterest=50))
        return pd.DataFrame(rows).set_index('strike', drop=False).rename_axis('row')

    def smile(self, side='Buy'):
        result = engine.analyze_smile_and_skew('SPY', self.expiry, 100, direction='Call',
                                               side=side, force_refresh=True)
        self.assertIsNotNone(result)
        return result

    def test_invalid_books_never_use_last_trade_as_a_quote(self):
        for bid, ask in [(0, 2), (1, 0), (2, 1), (None, 1), (1, math.inf), ('bad', 2), (-1, 2)]:
            with self.subTest(bid=bid, ask=ask):
                self.chain.calls = self.frame(True).assign(bid=bid, ask=ask)
                self.assertEqual(engine._usable_quote(self.chain.calls.iloc[0]), (None, None))
                for side in ('Buy', 'Sell'):
                    result = self.smile(side)
                    self.assertTrue(result['calls'].empty)
                    self.assertTrue(result['top_strikes'].empty)
                row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
                self.assertTrue(pd.isna(row.Call_Mid))

    def test_wide_books_never_reenter_rankings(self):
        for bid, ask in [(0.80, 1.20), (.03, .05), (.8249, 1.1751)]:
            self.chain.calls = self.frame(True).assign(bid=bid, ask=ask)
            for side in ('Buy', 'Sell'):
                result = self.smile(side)
                self.assertFalse(result['calls'].empty)
                self.assertTrue(result['top_strikes'].empty)

    def test_ambiguous_and_far_strikes(self):
        wing = pd.DataFrame(dict(strike=[98, 99, 100], Est_Delta=[-.25, -.23, -.25], IV_Pct=[18,20,22]))
        self.assertIsNone(engine._delta_marker(wing, -.25))
        self.chain.calls = self.frame(True).loc[80:96]
        self.chain.puts = self.frame(False).loc[104:120]
        self.assertIsNone(engine.analyze_smile_and_skew('SPY', self.expiry, 100, force_refresh=True))
        self.assertTrue(engine.fetch_term_structure('SPY', force_refresh=True)[0].empty)

    def test_quote_midpoint_survives_provider_disagreement(self):
        for iv in (.05, .25, 1.55):
            price = reference_price(100, 100, 30/365.25, iv, .045, .012, True)
            self.chain.calls.loc[100, ['bid','ask','impliedVolatility']] = [price-.005, price+.005, .315]
            result = self.smile()
            self.assertAlmostEqual(result['calls'].loc[100, 'IV_Pct'], iv*100, places=6)
            self.assertAlmostEqual(result['calls'].loc[100, 'Provider_IV_Pct'], 31.5)

    def test_final_minutes_have_nonzero_local_greeks(self):
        t = 15 / (1440*365.25)
        def value(spot, years):
            return reference_price(spot, 100, years, .2, .045, .012, True)
        theta = (value(100, t-1e-8)-value(100, t+1e-8))/(2e-8*365.25)
        gamma = (value(100.001,t)-2*value(100,t)+value(99.999,t))/1e-6
        self.assertAlmostEqual(engine.black_scholes_theta(100,100,t,.2,q=.012),theta,places=5)
        self.assertAlmostEqual(engine.black_scholes_gamma(100,100,t,.2,q=.012),gamma,places=4)

    def test_delta_brackets(self):
        for sign in (1, -1):
            for target in (.10, .25):
                def marker(left, right):
                    frame = pd.DataFrame(dict(strike=[102, 100], IV_Pct=[20, 24],
                                              Est_Delta=[sign * target - right, sign * target + left]))
                    return engine._delta_marker(frame, sign * target)
                self.assertEqual(marker(.05, .05), {'strike': 101., 'IV_Pct': 22.})
                self.assertEqual(marker(0, .2)['strike'], 100.)
                self.assertIsNone(marker(.06, .05))
                self.assertIsNone(marker(-.01, .04))

    def test_sparse_smile_has_no_invented_metrics(self):
        self.chain.calls = self.frame(True).loc[100:102]
        self.chain.puts = self.frame(False).loc[98:100]
        result = self.smile()
        for field in ('skew_25d', 'fly_25d', 'skew_10d', 'skew_slope'):
            self.assertIsNone(result['metrics'][field])
        self.assertEqual(result['metrics']['atm_iv'], 23.)

    def test_term_and_smile_share_atm(self):
        for missing in ('call', 'put', 'both', 'neither'):
            self.chain.calls = self.frame(True).assign(impliedVolatility=.2167)
            self.chain.puts = self.frame(False).assign(impliedVolatility=.2561)
            if missing in ('call', 'both'):
                self.chain.calls.loc[100, 'bid'] = 0
            if missing in ('put', 'both'):
                self.chain.puts.loc[100, 'ask'] = 0
            row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
            smile = self.smile()['metrics']
            self.assertEqual(row.ATM_Strike, smile['atm_strike'])
            self.assertEqual(row.ATM_IV, smile['atm_iv'])
            self.assertEqual(row.ATM_IV, 23.)
            if missing == 'neither':
                self.assertAlmostEqual(row.ATM_Quote_Details['put']['provider_iv_pct'], 25.61)
            self.assertEqual(row.ATM_Strike, 99 if missing == 'both' else 100)
            if missing == 'call':
                self.assertTrue(pd.isna(row.Call_Bid))
                self.assertTrue(pd.isna(row.Call_IV))
            if missing == 'put':
                self.assertTrue(pd.isna(row.Put_Bid))

    def test_expected_move_price_bounds(self):
        self.assertEqual(engine._expiry_move(100, 200, 1), (200, 200, 0, 300))
        self.assertEqual(engine._expiry_move(10, 20, 0), (0, 0, 10, 10))
        self.assertEqual(engine._expiry_move(.10, 20, 1/365.25), (0, 1.05, .1, .1))
        for days in (1/1440, 1/24, 1, 30, 365.25, 730):
            for price in (.15, 10, 740.23, 10000):
                for iv in (4, 20, 75, 150):
                    move, pct, low, high = engine._expiry_move(price, iv, days/365.25)
                    self.assertEqual(move, round(price*(iv/100*math.sqrt(days/365.25)), 2))
                    self.assertGreaterEqual(low, 0)
                    self.assertAlmostEqual(high, round(price+move, 2))
                    self.assertAlmostEqual(low, max(0, round(price-move, 2)))

    def test_estimated_clock_and_final_hour(self):
        close = pd.Timestamp(self.expiry + ' 16:00', tz='America/New_York')
        with patch.object(engine, '_equity_calendar', side_effect=RuntimeError('offline')), patch('builtins.print'):
            self.assertEqual(engine._expiry_days(self.expiry, close-pd.Timedelta(hours=2)), 0)
            self.assertEqual(engine._expiry_days('2026-12-27', close-pd.Timedelta(days=3)), 0)
            self.assertEqual(engine._clock_basis(), 'Estimated US equity close')
        with patch.object(engine, '_valuation_time', return_value=close-pd.Timedelta(minutes=15)):
            price = reference_price(100, 100, 15/(1440*365.25), .2, .045, .012, True)
            self.chain.calls.loc[100, ['bid','ask']] = [price-.005,price+.005]
            row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
            self.assertAlmostEqual(row.Call_Mid_IV, 20., places=5)
            self.assertTrue(pd.isna(row.Call_Theta))

    def test_cached_contract_rechecks_hour_and_close_without_refresh(self):
        close = pd.Timestamp(self.expiry + ' 16:00', tz='America/New_York')
        for call, frame in [(True, self.chain.calls), (False, self.chain.puts)]:
            price = reference_price(100,100,61/(1440*365.25),.23,.045,.012,call)
            frame.loc[100, ['bid','ask']] = [price-.002,price+.002]
        def cached(minutes):
            with patch.object(engine, '_valuation_time', return_value=close-pd.Timedelta(minutes=minutes)):
                return (engine.fetch_term_structure('SPY')[0],
                        engine.analyze_smile_and_skew('SPY', self.expiry, 100))
        before, smile = cached(61)
        self.assertTrue(math.isfinite(before.iloc[0].Call_Theta))
        self.assertIsNotNone(smile)
        final, updated = cached(60)
        self.assertTrue(pd.isna(final.iloc[0].Call_Theta))
        self.assertIsNot(updated, smile)
        self.assertIs(final, cached(59.5)[0])
        after, expired = cached(-1/60)
        self.assertTrue(after.empty)
        self.assertIsNone(expired)

    def test_empty_provider_side_and_minimum_curve_support(self):
        self.chain.calls = self.frame(True).loc[[100,101]]
        self.chain.puts = pd.DataFrame()
        row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
        self.assertEqual(row.ATM_Strike,100)
        self.assertTrue(pd.isna(row.Put_IV))
        smile = self.smile()
        self.assertGreaterEqual(len(smile['otm_call_curve']['iv']), 2)
        self.assertFalse(smile['otm_put_curve']['iv'])
        self.assertFalse(smile['strike_iv']['puts'])

    def test_sparse_observations_survive_without_fitted_wings(self):
        for calls, puts in [([99], []), ([], [101]), ([100], [100]), ([98,99],[101,102])]:
            self.chain.calls = self.frame(True).loc[calls]
            self.chain.puts = self.frame(False).loc[puts]
            term = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
            smile = self.smile()
            self.assertEqual(term.ATM_Strike, smile['metrics']['atm_strike'])
            self.assertEqual(len(smile['strike_iv']['calls']), len(calls))
            self.assertEqual(len(smile['strike_iv']['puts']), len(puts))
            self.assertEqual(smile['otm_call_curve']['iv'], [])
            self.assertEqual(smile['otm_put_curve']['iv'], [])
            self.assertIsNone(smile['metrics']['skew_25d'])
            self.assertTrue(smile['top_strikes'].empty)

    def test_expiry_hour_move_and_cutoff(self):
        close = pd.Timestamp(self.expiry + ' 16:00', tz='America/New_York')
        # Reprice the synthetic book at the tested clock, including the one-hour case.
        for call, frame in [(True, self.chain.calls), (False, self.chain.puts)]:
            px = reference_price(100, 100, 1/(24*365.25), .23, .045, .012, call)
            frame.loc[100, ['bid', 'ask']] = [px-.005, px+.005]
        with unittest.mock.patch.object(engine, '_valuation_time', return_value=close - pd.Timedelta(hours=1)):
            row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
            self.assertEqual(row.DTE, 0)
            self.assertAlmostEqual(row.Remaining_Days, 1/24)
            self.assertEqual(row.Expected_Move, round(100 * .23 / math.sqrt(24 * 365.25), 2))
            self.assertEqual(self.smile()['dte'], 0)
        with unittest.mock.patch.object(engine, '_valuation_time', return_value=close):
            self.assertTrue(engine.fetch_term_structure('SPY', force_refresh=True)[0].empty)
            self.assertIsNone(engine.analyze_smile_and_skew('SPY', self.expiry, 100, force_refresh=True))

    def test_session_clock(self):
        for exp, hour in [('2026-11-27', 13), ('2026-12-28', 16)]:
            close = pd.Timestamp(exp, tz='America/New_York') + pd.Timedelta(hours=hour)
            for minutes in (390, 60, 1, 0, -1):
                now = close - pd.Timedelta(minutes=minutes)
                self.assertAlmostEqual(engine._expiry_days(exp, now), max(minutes, 0)/1440)
        friday = pd.Timestamp('2026-03-06 16:00', tz='America/New_York')
        self.assertAlmostEqual(engine._expiry_days('2026-03-09', friday), 71/24)

    def test_call_midpoint_inverts_half_cent_before_rounding(self):
        self.chain.calls.loc[100, ['bid','ask','impliedVolatility']] = [2.10, 3.01, .45]
        row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
        price = reference_price(100, 100, 30/365.25, row.Call_Mid_IV/100, .045, .012, True)
        self.assertAlmostEqual(price, 2.555, places=6)
        self.assertLess(row.Call_Bid_IV, row.Call_Mid_IV)
        self.assertLess(row.Call_Mid_IV, row.Call_Ask_IV)

    def test_last_price_inversion_agrees_with_quote_assumptions(self):
        self.chain.calls.loc[100, 'impliedVolatility'] = 0.
        self.chain.puts.loc[100, 'impliedVolatility'] = float('nan')
        row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
        self.assertEqual((row.Call_IV, row.Put_IV), (23., 23.))
        self.assertLess(row.Call_Bid_IV, 23.)
        self.assertGreater(row.Call_Ask_IV, 23.)
        self.assertEqual(self.smile()['metrics']['atm_iv'], 23.)

    def test_bad_last_trade_does_not_override_valid_midpoint(self):
        self.chain.calls.loc[100, ['impliedVolatility', 'lastPrice']] = [0., 120.]
        row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
        self.assertEqual(row.Call_IV, 23.)
        self.assertEqual(row.ATM_IV, 23.)
        out = self.smile()
        self.assertEqual(out['structural_markers']['atm']['call_iv'], 23.)
        self.assertEqual(out['structural_markers']['atm']['put_iv'], 23.)
        self.assertIn(101, out['calls'].strike.values)

    def test_bad_execution_quotes_cannot_rank_or_break_the_chart(self):
        for side in ('Buy', 'Sell'):
            self.chain.calls[['bid', 'ask']] = [120., 121.]
            result = self.smile(side)
            self.assertTrue(result['calls'].empty)
            self.assertTrue(result['calls']['Ask_IV_Pct'].isna().all())
            self.assertTrue(result['calls']['Bid_IV_Pct'].isna().all())
            self.assertEqual(result['metrics']['atm_iv'], 23.)
            self.assertTrue(result['top_strikes'].empty)
            self.chain.calls = self.frame(True)
            self.chain.calls.loc[102,['bid','ask']] = [120.,121.]
            picks = self.smile(side)['top_strikes']
            self.assertFalse(picks.empty)
            self.assertNotIn(102, picks.strike.values)

    def test_rejected_side_preserves_the_other_side_without_ranking_missing_quotes(self):
        for side in ('calls', 'puts'):
            self.chain.calls = self.frame(True)
            self.chain.puts = self.frame(False)
            frame = getattr(self.chain, side)
            frame['impliedVolatility'] = 0.
            frame['lastPrice'] = 120.
            frame[['bid', 'ask']] = [119., 121.]
            result = self.smile()
            self.assertTrue(result[side].empty)
            self.assertEqual(result['metrics']['atm_iv'], 23.)
            if side == 'calls':
                self.assertTrue(result['top_strikes'].empty)
                self.assertTrue(self.smile('Sell')['top_strikes'].empty)

    def test_impossible_quotes_on_both_sides_do_not_create_a_smile(self):
        for frame in (self.chain.calls, self.chain.puts):
            frame['impliedVolatility'] = 0.
            frame['lastPrice'] = 120.
            frame[['bid', 'ask']] = [119., 121.]
        self.assertIsNone(engine.analyze_smile_and_skew('SPY', self.expiry, 100, force_refresh=True))
        self.assertTrue(engine.fetch_term_structure('SPY', force_refresh=True)[0].empty)

    def test_invalid_quote_cannot_supply_a_call_mark_or_price_forward(self):
        self.chain.calls.loc[100, ['bid', 'ask']] = [120., 121.]
        row = engine.fetch_term_structure('SPY', force_refresh=True)[0].iloc[0]
        self.assertEqual(row.ATM_IV, 23.)
        self.assertTrue(pd.isna(row.Call_Bid_IV))
        self.assertTrue(pd.isna(row.Call_Ask_IV))
        value, _ = engine.compute_forward_iv(30, 60, row.Call_Bid_IV, 30.)
        self.assertIsNone(value)

    def test_missing_bid_iv_does_not_erase_valid_ask_iv(self):
        self.chain.calls.loc[90, ['bid', 'ask']] = [9.8, 11.0]
        row = self.smile()['calls'].loc[90]
        self.assertTrue(pd.isna(row.Bid_IV_Pct))
        self.assertTrue(math.isfinite(row.Ask_IV_Pct))

    def test_constant_term_curve_on_implied_last_prices(self):
        for frame in (self.chain.calls, self.chain.puts):
            frame['impliedVolatility'] = 0.
        result = self.smile()
        for side in ('calls', 'puts'):
            self.assertTrue((result[side]['IV_Pct'] - 23.).abs().max() < 1e-6)
