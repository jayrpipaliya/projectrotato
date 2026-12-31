"""Versioned market data published through one atomic pointer."""

import gzip
import hashlib
import io
import json
import lzma
import os
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from durable_storage import blob_get, blob_lookup, blob_put, get_blob_token, write_atomic


_restore_lock = Lock()
_restore_checks = {}
_manifest_key = "market/current.json"


def read_publication(runtime: Path):
    try:
        manifest = json.loads((runtime / "market_current.json").read_text(encoding="utf-8"))
        if re.fullmatch(r"[a-f0-9]{32}", manifest["snapshot_id"]):
            return manifest
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def publication_dir(runtime: Path, snapshot_id: str):
    return runtime / "market_versions" / snapshot_id


_file_locks = [Lock() for _ in range(32)]


def _pack_key(version):
    return f"market/versions/{version}.pack"


def _object_key(version, name):
    return f"market/versions/{version}/{name}.gz"


def _valid_entry(name, entry):
    if not isinstance(entry, dict):
        return False
    if "offset" in entry or "size" in entry:
        if (type(entry.get("offset")) is not int or type(entry.get("size")) is not int
                or entry["offset"] < 0 or not 0 < entry["size"] <= 32 * 1024 * 1024):
            return False
    return (re.fullmatch(r"[a-z0-9_.-]+\.csv", name)
            and re.fullmatch(r"[a-f0-9]{32}", entry.get("version", ""))
            and re.fullmatch(r"[a-f0-9]{64}", entry.get("sha256", "")))


def history_path(runtime, manifest, name):
    """Resolve one pinned history, sharing immutable local files across snapshots."""
    entry = manifest.get("files", {}).get(name)
    if entry is None:
        return publication_dir(runtime, manifest["snapshot_id"]) / name
    if not _valid_entry(name, entry):
        raise OSError("Invalid history reference")
    path = publication_dir(runtime, entry["version"]) / name
    with _file_locks[hash(path) % len(_file_locks)]:
        if path.is_file():
            return path
        if "offset" in entry:
            obj = blob_lookup(_pack_key(entry["version"]))
            compressed = blob_get(obj["url"], byte_range=(entry["offset"], entry["size"])) if obj else None
        else:
            # Existing individual gzip objects remain readable after a partial refresh.
            obj = blob_lookup(_object_key(entry["version"], name))
            compressed = blob_get(obj["url"]) if obj else None
        if not compressed:
            raise OSError(f"Unable to retrieve published history for {name}")
        try:
            content = lzma.decompress(compressed) if "offset" in entry else gzip.decompress(compressed)
        except (EOFError, OSError, lzma.LZMAError) as exc:
            raise OSError(f"Incomplete history for {name}") from exc
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise OSError(f"History checksum failed for {name}")
        write_atomic(path, content)
    return path


def publish_market(runtime: Path, files: dict[str, bytes], assets: dict, session: str, previous: dict):
    blob_token = get_blob_token()
    if os.environ.get("VERCEL") and not blob_token:
        raise OSError("Durable market storage is not configured")
    snapshot_id = uuid4().hex
    # A partial refresh inherits the other tickers without downloading them.
    if blob_token and previous.get("files") and not previous.get("etag"):
        raise OSError("Refresh the market pointer before publishing without a version tag")
    entries = dict(previous.get("files", {}))
    changed = []
    for name, content in files.items():
        digest = hashlib.sha256(content).hexdigest()
        old = entries.get(name)
        if old and old["sha256"] == digest:
            existing = publication_dir(runtime, old["version"]) / name
            if existing.is_file() or (blob_token and previous.get("etag")):
                continue
        entry = {"version": snapshot_id, "sha256": digest}
        if not _valid_entry(name, entry):
            raise ValueError("Invalid market file name")
        write_atomic(publication_dir(runtime, snapshot_id) / name, content)
        changed.append(name)
        entries[name] = entry
    if blob_token and changed:
        # Each member is independently compressed, so a reader fetches a single range.
        pack = bytearray()
        for name in sorted(changed):
            compressed = lzma.compress(files[name], preset=5)
            entries[name].update(offset=len(pack), size=len(compressed))
            pack.extend(compressed)
        uploaded = blob_put(_pack_key(snapshot_id), bytes(pack), overwrite=False)
        if not uploaded or not uploaded.get("url"):
            raise OSError("Could not upload the completed market snapshot")
    if (entries and entries == previous.get("files") and previous.get("assets") == assets
            and previous.get("as_of") == session and (not blob_token or previous.get("etag"))):
        return previous
    manifest = {
        "snapshot_id": snapshot_id,
        "as_of": session,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "assets": assets,
        "files": entries,
    }
    if blob_token:
        etag = previous.get("etag")
        pointer = blob_put(_manifest_key, json.dumps(manifest), "application/json",
                           overwrite=bool(etag), if_match=etag)
        if not pointer:
            raise OSError("Market pointer publication failed or another refresh published first")
        manifest["etag"] = pointer.get("etag")
    write_atomic(runtime / "market_current.json", json.dumps(manifest).encode("utf-8"))
    return manifest


def restore_market(runtime: Path, *, force=False):
    """Refresh the local snapshot at most once per worker every two minutes."""
    if not get_blob_token():
        return
    with _restore_lock:
        now = time.monotonic()
        if not force and now < _restore_checks.get(runtime, 0):
            return
        _restore_checks[runtime] = now + 120
        try:
            pointer = blob_lookup(_manifest_key)
            if not pointer:
                return
            current = read_publication(runtime)
            options = {"with_etag": True}
            if current.get("etag") and not force:
                options["if_none_match"] = current["etag"]
            content, etag = blob_get(pointer["url"], **options) or (b"{}", None)
            manifest = json.loads(content)
            snapshot_id = manifest.get("snapshot_id", "")
            if not re.fullmatch(r"[a-f0-9]{32}", snapshot_id) or manifest.get("published_at", "") < current.get("published_at", ""):
                return
            manifest["etag"] = etag
            if snapshot_id == current.get("snapshot_id"):
                if etag != current.get("etag"):
                    write_atomic(runtime / "market_current.json", json.dumps(manifest).encode("utf-8"))
                return
            if "files" in manifest:
                entries = manifest["files"]
                if not isinstance(entries, dict) or not entries or not all(
                    _valid_entry(name, entry) for name, entry in entries.items()
                ):
                    return
                write_atomic(runtime / "market_current.json", json.dumps(manifest).encode("utf-8"))
                return
            # Older publications use a single ZIP until the next successful refresh.
            pointer_origin = urlsplit(pointer["url"])
            bundle_origin = urlsplit(manifest["bundle_url"])
            if bundle_origin.scheme != "https" or bundle_origin.netloc != pointer_origin.netloc:
                return
            bundle = blob_get(manifest["bundle_url"])
            if not bundle:
                return
            with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
                names = archive.namelist()
                if not names or any(not re.fullmatch(r"[a-z0-9_.\-]+\.csv", name) for name in names):
                    return
                for name in names:
                    write_atomic(publication_dir(runtime, snapshot_id) / name, archive.read(name))
            write_atomic(runtime / "market_current.json", json.dumps(manifest).encode("utf-8"))
        except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
            # A failed restore leaves the complete local version available.
            return
