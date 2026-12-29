import unittest
from unittest.mock import patch

from api import index as api


def quote(symbol, cap, eps=2):
    return dict(symbol=symbol, marketCap=cap, regularMarketPrice=50,
                epsTrailingTwelveMonths=eps, regularMarketChangePercent=25,
                fiftyTwoWeekChangePercent=-20, regularMarketTime=1798491601)


@patch.dict(api._CACHE, {}, clear=True)
class LeaderTests(unittest.TestCase):
    def test_order_and_company_identity(self):
        quotes = [dict(quote("AAA", 20), shortName="Example Corp"),
                  dict(quote("BBB", 80), shortName="Example Group"),
                  quote("GOOG", 90), quote("GOOGL", 70)]
        with patch("yfinance.screen", return_value={"quotes": quotes}):
            rows = api.api_market_cap_leaders()["leaders"]
        self.assertEqual([r["symbol"] for r in rows if not r["secondary_class"]], ["BBB", "GOOGL", "AAA"])

    def test_estimates_and_cached_timestamp(self):
        with patch("yfinance.screen", return_value={"quotes": [quote("ABC", 100), quote("DEF", 90, -2), quote("XYZ", 50, 0)]}):
            result = api.api_market_cap_leaders()
        rows = result["leaders"]
        self.assertEqual([r["implied_earnings"] for r in rows], [4, -3.6, 0])
        self.assertEqual(rows[0]["mcap_gain_1d"], 20)
        self.assertEqual(rows[0]["mcap_gain_52w"], -25)
        self.assertTrue(rows[0]["quoted_at"].startswith("2026-12-28"))
        with patch("yfinance.screen", side_effect=ValueError()):
            cached = api.api_market_cap_leaders(force=True)
        self.assertTrue(cached["stale"])
        self.assertEqual(cached["fetched_at"], result["fetched_at"])
