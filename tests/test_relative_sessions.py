import json
import unittest
from unittest.mock import patch

import pandas as pd
import app


class RelativeTradingTests(unittest.TestCase):
    def test_share_aliases_and_incomplete_saved_bars(self):
        frame = pd.DataFrame({"Date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]),
                              "Close": [100, 101, 125, 145]})
        assets = {"BRK-B": {"intraday": True, "as_of": "2026-12-28"}}
        with patch.object(app, "load_ticker_data", return_value=frame), patch.object(
            app.data_manager, "current_publication", return_value={"assets": assets}
        ), patch.object(app.data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-28")):
            data = json.loads(app.relative_trading("brk.b", "SPY").body)
            self.assertEqual(data["left"], "BRK-B")
            self.assertEqual(data["histories"]["BRK-B"]["rows"][-1][0], "2026-12-24")
            self.assertEqual(data["histories"]["SPY"]["rows"][-1][0], "2026-12-28")
            self.assertEqual(data["sessions"], ["2026-12-23", "2026-12-24", "2026-12-28"])

    def test_provider_today_is_excluded(self):
        frame = pd.DataFrame({"Date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"]),
                              "Close": [100, 101, 125]})
        with patch.object(app, "load_ticker_data", return_value=pd.DataFrame()), patch.object(
            app.data_manager.yf, "download", return_value=frame
        ) as download, patch.object(app.data_manager, "extract_yahoo_bars", return_value=frame), patch.object(
            app.data_manager, "last_completed_session", return_value=pd.Timestamp("2026-12-24")
        ):
            data = json.loads(app.relative_trading("BF.B", "BF-B").body)
            self.assertEqual(data["histories"]["BF-B"]["rows"][-1][0], "2026-12-24")
            download.assert_called_once()
