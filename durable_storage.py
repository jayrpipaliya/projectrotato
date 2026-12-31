"""Durable cloud storage for Half Past Nine (Vercel Blob / local fallback)."""
import os
import json
import logging
import re
import tempfile
from datetime import datetime
from threading import Lock
from time import monotonic, sleep
import urllib.request
import urllib.parse
from pathlib import Path

logger = logging.getLogger("double_edge.storage")
BLOB_ENDPOINT = "https://blob.vercel-storage.com"
_restore_checks = {}
_restore_lock = Lock()


def write_atomic(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(content)
        # Windows can briefly deny a rename while another process is reading the old file.
        for delay in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5):
            try:
                os.replace(temporary.name, path)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33}:
                    raise
                sleep(delay)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def get_blob_token():
    return os.environ.get("BLOB_READ_WRITE_TOKEN")


def blob_store_id():
    match = re.fullmatch(r"vercel_blob_rw_([A-Za-z0-9]+)_.+", get_blob_token() or "")
    return match.group(1).lower() if match else None


def blob_lookup(pathname):
    """Read fixed private paths directly. Older opaque credentials need discovery."""
    token = get_blob_token()
    if not token:
        return None
    store = blob_store_id()
    if store:
        return {"pathname": pathname, "url": f"https://{store}.private.blob.vercel-storage.com/{pathname}"}
    return next((row for row in blob_list(pathname) if row.get("pathname") == pathname), None)


def blob_list(prefix=""):
    token = get_blob_token()
    if not token:
        return []
    url = BLOB_ENDPOINT
    if prefix:
        url += f"?prefix={urllib.parse.quote(prefix)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data.get("blobs", [])
    except Exception as e:
        logger.warning(f"[Storage] Failed to list blobs: {e}")
        return []


def blob_put(pathname, content, content_type="application/octet-stream", *, overwrite=True, if_match=None):
    token = get_blob_token()
    if not token:
        return None
    url = f"{BLOB_ENDPOINT}/{pathname}"
    if isinstance(content, str):
        content = content.encode("utf-8")
    req = urllib.request.Request(
        url,
        data=content,
        headers={
            "Authorization": f"Bearer {token}",
            "x-vercel-blob-access": "private",
            "x-add-random-suffix": "0",
            "x-allow-overwrite": "1" if overwrite else "0",
            "Content-Type": content_type,
        },
        method="PUT",
    )
    if if_match:
        req.add_header("x-if-match", if_match)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        logger.warning(f"[Storage] Failed to put blob {pathname}: {e}")
        return None


def blob_get(download_url, *, with_etag=False, allow_missing=False, byte_range=None, if_none_match=None):
    token = get_blob_token()
    if not token:
        return None
    req = urllib.request.Request(download_url, headers={"Authorization": f"Bearer {token}"})
    if if_none_match:
        req.add_header("If-None-Match", if_none_match)
    if byte_range is not None:
        offset, size = byte_range
        req.add_header("Range", f"bytes={offset}-{offset + size - 1}")
        req.add_header("Accept-Encoding", "identity")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if byte_range is not None:
                expected = f"bytes {offset}-{offset + size - 1}/"
                if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(expected):
                    raise OSError("Storage did not honor the requested byte range")
                content = resp.read(size + 1)
                if len(content) != size:
                    raise OSError("Incomplete market file range")
            else:
                content = resp.read()
            return (content, resp.headers.get("ETag")) if with_etag else content
    except Exception as e:
        if if_none_match and getattr(e, "code", None) == 304:
            return None
        if allow_missing and getattr(e, "code", None) == 404:
            return b"", None
        logger.warning(f"[Storage] Failed to get blob {download_url}: {e}")
        return None


def sync_cloud_to_local(runtime_dir: Path, raw_dir: Path = None):
    """Restore persisted files from Vercel Blob on startup/cold start."""
    token = get_blob_token()
    if not token:
        return 0
    blobs = blob_list()
    restored = 0
    for b in blobs:
        pathname = b.get("pathname", "")
        url = b.get("url", "")
        if not pathname or not url:
            continue
        try:
            target = None
            if pathname in ("gamma_history.json", "opportunities.json", "spy_rsp.csv", "qqq_rsp.csv", "iwm_qqq.csv"):
                target = runtime_dir / pathname
            elif re.fullmatch(r"gamma/[A-Z0-9.\-]{1,15}/\d{4}-\d{2}-\d{2}\.json", pathname):
                target = runtime_dir / pathname
            elif raw_dir and re.fullmatch(r"[a-z0-9.\-]+_us_d\.csv", pathname):
                target = raw_dir / pathname

            if target:
                content = blob_get(url)
                if content:
                    write_atomic(target, content)
                    restored += 1
        except Exception as e:
            logger.warning(f"[Storage] Error restoring {pathname}: {e}")
    return restored


def persist_file_to_cloud(local_path: Path, cloud_pathname: str = None):
    """Upload a local file to durable cloud storage."""
    token = get_blob_token()
    if not token or not local_path.is_file():
        return False
    cloud_name = cloud_pathname or local_path.name
    content_type = "application/json" if cloud_name.endswith(".json") else "text/csv"
    try:
        data = local_path.read_bytes()
        res = blob_put(cloud_name, data, content_type)
        return bool(res)
    except Exception as e:
        logger.warning(f"[Storage] Error persisting {local_path}: {e}")
        return False


def persist_gamma_history(runtime_dir: Path):
    """Upload latest gamma_history.json to durable cloud storage."""
    gamma_file = runtime_dir / "gamma_history.json"
    if gamma_file.is_file():
        return persist_file_to_cloud(gamma_file, "gamma_history.json")
    return False


def restore_auxiliary(runtime_dir: Path, prefix: str, *, force=False):
    if not get_blob_token():
        return
    with _restore_lock:
        now = monotonic()
        if not force and now < _restore_checks.get(prefix, 0):
            return
        _restore_checks[prefix] = now + (21600 if prefix.startswith("gamma/") else 300)
    if prefix == "opportunities.json":
        item = blob_lookup(prefix)
        rows = [item] if item else []
    elif re.fullmatch(r"gamma/[A-Z0-9.\-]{1,15}/", prefix) and blob_store_id():
        from datetime import timedelta
        from gamma_tracker import get_market_session_date
        session = datetime.fromisoformat(get_market_session_date()).date()
        rows = [blob_lookup(f"{prefix}{session - timedelta(days=day)}.json") for day in range(8)]
    else:
        rows = blob_list(prefix)
    for row in rows:
        if not row:
            continue
        name = row.get("pathname", "")
        if name != "opportunities.json" and not re.fullmatch(r"gamma/[A-Z0-9.\-]{1,15}/\d{4}-\d{2}-\d{2}\.json", name):
            continue
        if not name.startswith(prefix) or any(part in (".", "..") for part in name.split("/")):
            continue
        target = runtime_dir / name
        if name.startswith("gamma/") and target.exists() and row.get("uploadedAt"):
            try:
                if datetime.fromisoformat(row["uploadedAt"]).timestamp() <= target.stat().st_mtime:
                    continue
            except (OSError, ValueError):
                pass
        content = blob_get(row["url"]) if row.get("url") else None
        if not content:
            continue
        try:
            if name == "opportunities.json":
                incoming = json.loads(content)
                if not incoming.get("opportunities") or not incoming.get("scan_timestamp"):
                    continue
                try:
                    previous = json.loads(target.read_bytes()) if target.exists() else {}
                except (OSError, ValueError):
                    previous = {}
                if previous.get("opportunities") and incoming["scan_timestamp"] <= previous.get("scan_timestamp", 0):
                    continue
            write_atomic(target, content)
        except (KeyError, OSError, ValueError):
            logger.warning("Could not restore %s", name)
