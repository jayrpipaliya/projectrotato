"""Regression checks for the seven-factor matrix and its point-in-time study."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import confluence_engine as engine
from indicators import compute_all_metrics, find_historical_edge


def bars(count=520):
    rng = np.random.default_rng(8)
    price = 100 * np.exp(rng.normal(.0004, .012, count).cumsum())
    return pd.DataFrame(dict(Date=pd.bdate_range('2020-01-01', periods=count),
                             Open=price, High=price+1, Low=price-1, Close=price,
                             Volume=rng.integers(1000, 2000, count)))


class BiasMatrixTests(unittest.TestCase):
    def setUp(self):
        self.df = bars()
        self.spy = self.df.copy()
        self.spy['Close'] = np.linspace(110, 125, len(self.df))

    def score(self, df=None, spy=None):
        return engine.compute_confluence_score('XYZ', prices=self.df if df is None else df,
                                               benchmark=self.spy if spy is None else spy)

    def test_partial_bar_and_published_intraday_bar(self):
        cutoff = self.df.Date.iloc[-2]
        expected = self.score(self.df.iloc[:-1])
        for intraday in (True, False):
            limit = self.df.Date.iloc[-1] if intraday else cutoff
            manifest = {'assets': {'XYZ': {'intraday':intraday, 'as_of':self.df.Date.iloc[-1].date().isoformat()}}}
            with (patch.object(engine, '_closed_through', return_value=limit),
                  patch.object(engine, 'current_publication', return_value=manifest),
                  patch.object(engine, 'load_ticker_data', return_value=self.df.iloc[::-1])):
                result = engine.compute_confluence_score('XYZ',benchmark=self.spy)
            self.assertEqual(result['score'], expected['score'])
            self.assertEqual(result['metrics']['date'], cutoff.date().isoformat())

    def test_low_volume_rally_and_missing_volume(self):
        df = self.df.copy()
        df.loc[df.index[-1],'Volume'] = 100
        df.loc[df.index[-1],'Close'] = df.Close.iloc[-6]*1.01
        df.loc[df.index[-35],'Close'] = df.Close.max()*1.25
        self.assertEqual(int(self.score(df)['checklist'][2]['points']),-15)
        df.loc[df.index[-1],'Volume'] = 0
        row = self.score(df)
        self.assertIsNone(row['metrics']['rvol'])
        self.assertEqual(int(row['checklist'][2]['points']),0)

    def test_stale_or_misaligned_benchmark_is_neutral(self):
        df = self.df.copy()
        df.loc[df.index[-1],'Close'] = df.Close.iloc[-6]*1.15
        self.assertEqual(int(self.score(df)['checklist'][5]['points']),15)
        for spy in (self.spy.iloc[:-1], self.spy.drop(self.spy.index[-3]),self.spy.iloc[:0]):
            self.assertEqual(int(self.score(df,spy)['checklist'][5]['points']),0)

    def test_duplicate_row_and_short_warmup(self):
        ordered = engine._closed_prices(pd.concat([self.df,self.df.tail(1)]),self.df.Date.iloc[-1])
        self.assertEqual(len(ordered), len(self.df))
        self.assertEqual(int(self.score(ordered.iloc[:199])['checklist'][0]['points']),0)
        self.assertEqual(self.score(ordered.iloc[:64]),{})

    def test_exact_sample_window_and_endpoints(self):
        # All closes match. The last completed window starts at index 249 and ends at 269.
        df = pd.DataFrame(dict(Close=np.arange(270,dtype=float)+100, RSI=80., Drawdown_ATH=0.,
                               EMA50=100.,ATR20=1.,EMA20=100.,ATR_Stretch=2.1))
        edge = find_historical_edge(df,0,80,2.1,1,True,bias_sample=True)
        self.assertEqual(edge['sample_size'],11)
        self.assertEqual(edge['win_rate_20d'],100.)
        self.assertAlmostEqual(edge['median_return_20d'],100*20/249)
        self.assertEqual(edge['comparison']['analogue']['sample_size'],11)
        self.assertEqual(edge['comparison']['baseline']['sample_size'],11)

    def test_no_match_or_small_sample_does_not_contribute(self):
        metrics = compute_all_metrics(self.df)
        for n,matched,points in [(20,False,0),(9,True,0),(10,True,20)]:
            metrics['edge_match'] = dict(sample_size=n,matches_current=matched,win_rate_20d=80.,median_return_20d=2.)
            with patch.object(engine, 'compute_all_metrics', return_value=metrics):
                result = self.score()
            self.assertEqual(int(result['checklist'][-1]['points']),points)

    def test_five_year_study_uses_only_future_outcomes_after_each_signal(self):
        prices=self.df
        with (patch.object(engine,'_closed_through',return_value=prices.Date.iloc[-1]),
              patch.object(engine,'current_publication',return_value={}),
              patch.object(engine,'load_ticker_data',side_effect=lambda t:self.spy if t=='SPY' else prices)):
            study=engine.study_confluence('XYZ')
        self.assertEqual(study['current_score'],self.score()['score'])
        self.assertEqual(study['score_change'],self.score()['score']-self.score(prices.iloc[:-1])['score'])
        self.assertEqual(study['raw_change'],sum(c['current']-c['previous'] for c in study['changes']))
        expected = [prices.Close.iloc[i+20]/prices.Close.iloc[i]-1 for i in range(499,248,-20)]
        self.assertEqual(study['baseline']['sample_size'],len(expected))
        self.assertEqual(sum(b['sample_size'] for b in study['bands']),len(expected))
        self.assertAlmostEqual(study['baseline']['median_return'],round(100*float(np.median(expected)),2))

    def test_scores_reconcile_before_and_after_capping(self):
        for i in (65,100,199,200,249,250,251,350,480,520):
            item=self.score(self.df.iloc[:i])
            pts=[int(row['points']) for row in item['checklist']]
            self.assertEqual(len(pts),7)
            self.assertEqual(item['raw_score'],sum(pts))
            self.assertEqual(item['score'],max(-100,min(100,sum(pts))))
            self.assertEqual(item['bull_count'],sum(x>0 for x in pts))
            self.assertEqual(item['bear_count'],sum(x<0 for x in pts))
