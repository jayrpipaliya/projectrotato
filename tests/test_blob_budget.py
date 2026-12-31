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

    def test_unchanged_files_skip_uploads(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(market, "get_blob_token", return_value="configured"), patch.object(
            market, "blob_put", side_effect=[{"url": "https://example.test/data"}, {"etag": "v1"}]
        ) as put:
            root = Path(temp)
            files = {"spy_us_d.csv": b"close"}
            previous = market.publish_market(root, files, {}, "2026-12-28", {})
            self.assertEqual(market.publish_market(root, files, {}, "2026-12-28", previous), previous)
            self.assertEqual(put.call_count, 2)

    def test_lazy_restore_and_partial_publication(self):
        objects = {}
        reads = []

        def upload(key, content, *args, **kwargs):
            objects[key] = content
            return {"url": "https://storage.test/" + key, "etag": "tag"}

        def fetch(url, **kwargs):
            key = url.split("storage.test/")[1]
            reads.append(key)
            if "byte_range" in kwargs:
                offset, size = kwargs["byte_range"]
                return objects[key][offset:offset + size]
            return (objects[key], "tag") if kwargs.get("with_etag") else objects[key]

        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "get_blob_token", return_value="token"), patch.object(
            market, "blob_lookup", side_effect=lambda name: {"url": "https://storage.test/" + name}
        ), patch.object(market, "blob_put", side_effect=upload) as put, patch.object(market, "blob_get", side_effect=fetch):
            writer, reader = Path(tmp) / "writer", Path(tmp) / "reader"
            files = {"spy_us_d.csv": b"spy", "qqq_us_d.csv": b"qqq"}
            first = market.publish_market(writer, files, {}, "2026-12-28", {})
            market.restore_market(reader, force=True)
            self.assertEqual(reads, ["market/current.json"])
            pinned = market.read_publication(reader)
            for _ in range(2):
                self.assertEqual(market.history_path(reader, pinned, "spy_us_d.csv").read_bytes(), b"spy")
            self.assertEqual(len(reads), 2)
            self.assertTrue(reads[-1].endswith(".pack"))
            self.assertEqual(put.call_count, 2)
            put.reset_mock()
            second = market.publish_market(writer, {"qqq_us_d.csv": b"updated"}, {}, "2026-12-29", first)
            self.assertEqual(put.call_count, 2)
            self.assertEqual(second["files"]["spy_us_d.csv"], first["files"]["spy_us_d.csv"])
            market.restore_market(reader, force=True)
            new = market.read_publication(reader)
            self.assertEqual(market.history_path(reader, new, "qqq_us_d.csv").read_bytes(), b"updated")
            self.assertEqual(market.history_path(reader, pinned, "qqq_us_d.csv").read_bytes(), b"qqq")
            self.assertEqual(market.history_path(reader, new, "spy_us_d.csv").read_bytes(), b"spy")
            self.assertEqual(len(reads), 5)

    def test_corrupt_download_is_never_cached(self):
        manifest = {"files": {"spy_us_d.csv": {"version": "a" * 32, "sha256": "b" * 64}}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "blob_lookup", return_value={"url": "mock"}), patch.object(
            market, "blob_get", return_value=market.gzip.compress(b"wrong")
        ):
            with self.assertRaisesRegex(OSError, "checksum"):
                market.history_path(Path(tmp), manifest, "spy_us_d.csv")
            self.assertFalse(list(Path(tmp).rglob("*.csv")))

    def test_range_response_rejects_full_object_before_reading(self):
        with patch.object(storage, "get_blob_token", return_value="configured"), patch.object(
            storage.urllib.request, "urlopen"
        ) as remote, patch.object(storage.logger, "warning"):
            response = remote.return_value.__enter__.return_value
            response.status = 200
            self.assertIsNone(storage.blob_get("https://example.test/pack", byte_range=(10, 3)))
            response.read.assert_not_called()
            response.status = 206
            response.headers = {"Content-Range": "bytes 10-12/5000"}
            response.read.return_value = b"abc"
            self.assertEqual(storage.blob_get("https://example.test/pack", byte_range=(10, 3)), b"abc")
            self.assertEqual(remote.call_args.args[0].get_header("Range"), "bytes=10-12")

    def test_legacy_gzip_entries_still_load(self):
        original = b"previous history"
        entry = {"version": "a" * 32, "sha256": market.hashlib.sha256(original).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "blob_lookup", return_value={"url": "mock"}), patch.object(
            market, "blob_get", return_value=market.gzip.compress(original)
        ) as fetch:
            path = market.history_path(Path(tmp), {"files": {"spy_us_d.csv": entry}}, "spy_us_d.csv")
            self.assertEqual(path.read_bytes(), original)
            fetch.assert_called_once_with("mock")

    def test_public_cache_skips_manual_refresh_and_errors(self):
        import app
        from fastapi.testclient import TestClient
        from fastapi.responses import JSONResponse

        with patch.object(app, "restore_market"):
            client = TestClient(app.app)
            endpoint = next(route for route in app.app.routes if route.path == "/api/mag7-flow")
            with patch.object(endpoint.dependant, "call", return_value={"ok": True}) as handler:
                header = "Vercel-CDN-Cache-Control"
                self.assertEqual(client.get("/api/mag7-flow").headers[header], "public, max-age=120")
                for query in ("?force=true", "?refresh=1"):
                    self.assertNotIn(header, client.get("/api/mag7-flow" + query).headers)
                handler.return_value = JSONResponse({"error": "offline"}, status_code=503)
                self.assertNotIn(header, client.get("/api/mag7-flow").headers)

    def test_full_refresh_has_two_writes_and_failed_pack_preserves_pointer(self):
        files = {f"asset{i}_us_d.csv": str(i).encode() for i in range(60)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "get_blob_token", return_value="token"), patch.object(
            market, "blob_put", side_effect=[{"url": "https://storage.test/prices"}, {"etag": "v1"}, None]
        ) as put:
            root = Path(tmp)
            first = market.publish_market(root, files, {}, "2026-12-28", {})
            self.assertEqual(put.call_count, 2)
            self.assertEqual(len(first["files"]), 60)
            with self.assertRaises(OSError):
                market.publish_market(root, {"asset1_us_d.csv": b"changed"}, {}, "2026-12-29", first)
            self.assertEqual(put.call_count, 3)
            self.assertEqual(market.read_publication(root), first)
