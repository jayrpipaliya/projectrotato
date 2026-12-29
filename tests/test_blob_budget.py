import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import durable_storage as storage
import market_publication as market


class BlobBudgetTests(unittest.TestCase):
    @patch("durable_storage.get_blob_token", return_value="vercel_blob_rw_Example123_secret")
    @patch("durable_storage.blob_list", side_effect=AssertionError("unexpected list"))
    def test_known_paths_avoid_listing(self, listing, token):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(market, "get_blob_token", token), patch.object(market, "blob_get", return_value=None) as read:
                market.restore_market(root)
                market.restore_market(root)
                read.assert_called_once_with("https://example123.private.blob.vercel-storage.com/market/current.json", with_etag=True)
            with patch.object(storage, "_restore_checks", {}), patch.object(storage, "blob_get", return_value=None) as read:
                storage.restore_auxiliary(root, "opportunities.json")
                storage.restore_auxiliary(root, "opportunities.json")
                self.assertEqual(read.call_count, 1)
                storage.restore_auxiliary(root, "gamma/SPY/")
                storage.restore_auxiliary(root, "gamma/SPY/")
                self.assertEqual(read.call_count, 9)
            listing.assert_not_called()

    def test_unchanged_bundle_skips_both_uploads(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(market, "get_blob_token", return_value="configured"), patch.object(
            market, "blob_put", side_effect=[{"url": "https://example.test/data"}, {"etag": "v1"}]
        ) as put:
            root = Path(temp)
            files = {"spy_us_d.csv": b"close"}
            previous = market.publish_market(root, files, {}, "2026-12-28", {})
            self.assertEqual(market.publish_market(root, files, {}, "2026-12-28", previous), previous)
            self.assertEqual(put.call_count, 2)
