"""Versioned market data published through one atomic pointer."""

import hashlib
import io
import json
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


def publish_market(runtime: Path, files: dict[str, bytes], assets: dict, session: str, previous: dict):
    blob_token = get_blob_token()
    if os.environ.get("VERCEL") and not blob_token:
        raise OSError("Durable market storage is not configured")
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    fingerprint = digest.hexdigest()
    if (previous.get("content_hash") == fingerprint and previous.get("assets") == assets
            and previous.get("as_of") == session and (not blob_token or previous.get("etag"))
            and all((publication_dir(runtime, previous["snapshot_id"]) / name).is_file() for name in files)):
        return previous
    snapshot_id = uuid4().hex
    manifest = {
        "snapshot_id": snapshot_id,
        "content_hash": fingerprint,
        "as_of": session,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "assets": assets,
    }
    directory = publication_dir(runtime, snapshot_id)
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
            write_atomic(directory / name, content)
    if blob_token:
        uploaded = blob_put(f"market/versions/{snapshot_id}.zip", bundle.getvalue(), "application/zip")
        if not uploaded or not uploaded.get("url"):
            raise OSError("Could not upload the completed market snapshot")
        manifest["bundle_url"] = uploaded["url"]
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
            content, etag = blob_get(pointer["url"], with_etag=True) or (b"{}", None)
            manifest = json.loads(content)
            snapshot_id = manifest.get("snapshot_id", "")
            current = read_publication(runtime)
            if not re.fullmatch(r"[a-f0-9]{32}", snapshot_id) or manifest.get("published_at", "") < current.get("published_at", ""):
                return
            manifest["etag"] = etag
            if snapshot_id == current.get("snapshot_id"):
                if etag != current.get("etag"):
                    write_atomic(runtime / "market_current.json", json.dumps(manifest).encode("utf-8"))
                return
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
        except (KeyError, OSError, ValueError, zipfile.BadZipFile):
            # A failed restore leaves the complete local version available.
            return
