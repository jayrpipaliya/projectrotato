"""Controlled publishing jobs for the dashboard and local command-line runner."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import data_manager
import durable_storage
from market_publication import restore_market


@contextmanager
def refresh_lock(name):
    runtime = Path(data_manager.PROCESSED_DIR)
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / f"{name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("A refresh is already running.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A refresh is already running.") from exc
        yield


def refresh_dashboard(tickers=None):
    from gamma_tracker import record_gamma_snapshot
    from options_engine import compute_gamma_exposure_profile

    with refresh_lock("market-refresh"):
        restore_market(Path(data_manager.PROCESSED_DIR), force=True)
        rows = data_manager.sync_tickers_batch(tickers)
        published = [row for row in rows if row.get("status") == "updated"]
        gamma_saved = []
        warnings = [f"{row.get('ticker', 'Refresh')}: {row['error']}" for row in rows if "error" in row]
        for ticker in ("SPY", "QQQ", "IWM"):
            try:
                profile = compute_gamma_exposure_profile(ticker, force_refresh=True)
                if record_gamma_snapshot(ticker, profile):
                    gamma_saved.append(ticker)
                else:
                    warnings.append(f"{ticker}: gamma snapshot unavailable or persistence failed")
            except Exception:
                warnings.append(f"{ticker}: gamma capture failed")
        return {
            "message": f"Published {len(published)} validated price histories and saved {len(gamma_saved)} gamma snapshots.",
            "updated_count": len(published),
            "last_date": max((row["last_date"] for row in published), default=None),
            "gamma_saved": gamma_saved,
            "warnings": warnings,
        }


def refresh_opportunities():
    from opportunities_engine import OPPORTUNITIES_FILE, scan_volatility_opportunities

    with refresh_lock("opportunities-refresh"):
        started = int(time.time())
        marks = {}
        result = scan_volatility_opportunities(save=False, iv_marks=marks)
        if marks:
            from gamma_tracker import get_market_session_date

            session = get_market_session_date()
            key = f"iv_history/{session}.json"
            mark_content = json.dumps({
                "session": session, "source": "yfinance_atm_iv", "captured_at": started, "marks": marks
            }, allow_nan=False).encode("utf-8")
            if durable_storage.get_blob_token() and not durable_storage.blob_put(key, mark_content, "application/json"):
                raise OSError("Could not publish constant-maturity IV marks")
            durable_storage.write_atomic(Path(data_manager.PROCESSED_DIR) / key, mark_content)
        if result.get("scan_timestamp", 0) < started:
            raise OSError("No new opportunities scan was available")
        content = json.dumps(result, allow_nan=False).encode("utf-8")
        if durable_storage.get_blob_token() and not durable_storage.blob_put("opportunities.json", content, "application/json"):
            raise OSError("Could not publish opportunities scan")
        durable_storage.write_atomic(OPPORTUNITIES_FILE, content)
        return {"message": "Opportunities scan finished.", "as_of": result.get("scan_date"), "iv_mark_tickers": len(marks)}


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    data_manager.PROCESSED_DIR = str(Path(__file__).resolve().parent / ".runtime")
    print(json.dumps(refresh_dashboard(), indent=2))
