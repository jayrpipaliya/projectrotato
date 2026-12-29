"""Controlled publishing jobs for the dashboard and local command-line runner."""

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import data_manager
import durable_storage
from market_publication import read_publication, restore_market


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


def refresh_ticker(ticker, *, force=True):
    """Refresh just the selected price history through the same atomic publisher."""
    runtime = Path(data_manager.PROCESSED_DIR)
    with refresh_lock("market-refresh"):
        restore_market(runtime, force=True)
        frame = data_manager.load_ticker_data(ticker)
        origin = data_manager.current_publication().get("assets", {}).get(ticker, {})
        completed = data_manager.last_completed_session()
        target = data_manager.latest_available_session()
        if not force and not frame.empty:
            last = frame["Date"].iloc[-1]
            if last >= target and not (origin.get("intraday") and last <= completed):
                return {"message": f"{ticker} is already current.", "last_date": last.date().isoformat()}
        result = data_manager.sync_tickers_batch([ticker])[0]
        if result.get("status") != "updated":
            raise ValueError(result.get("error", "Provider did not return updated data"))
        return {"message": f"{ticker} history updated.", "last_date": result["last_date"]}


def refresh_price_group(tickers, label, *, force=True):
    """Publish a group of related price histories together."""
    with refresh_lock("market-refresh"):
        restore_market(Path(data_manager.PROCESSED_DIR), force=True)
        target = data_manager.latest_available_session()
        completed = data_manager.last_completed_session()
        assets = data_manager.current_publication().get("assets", {})
        if not force and all(
            ticker in assets and assets[ticker].get("as_of", "") >= target.date().isoformat() and
            not (assets[ticker].get("intraday") and assets[ticker]["as_of"] <= completed.date().isoformat())
            for ticker in tickers
        ):
            return {"message": f"{label} price histories are already current.", "last_date": target.date().isoformat()}
        rows = data_manager.sync_tickers_batch(tickers)
        published = [row for row in rows if row.get("status") == "updated"]
        warnings = [f"{row['ticker']}: {row['error']}" for row in rows if "error" in row]
        if not published:
            raise ValueError(f"No updated {label} price histories were available")
        return {"message": f"Updated {len(published)} of {len(tickers)} price histories.",
                "updated_count": len(published), "warnings": warnings,
                "last_date": min(row["last_date"] for row in published)}


def refresh_mag7(*, force=True):
    return refresh_price_group(data_manager.MAG_7 + ["QQQ"], "Magnificent 7 and QQQ", force=force)


def refresh_ratios(*, force=True):
    tickers = list(dict.fromkeys(ticker for pair in data_manager.SYNTHETIC_RATIO_PAIRS.values() for ticker in pair))
    return refresh_price_group(tickers, "ratio benchmark", force=force)


def refresh_opportunities(*, include_payload=False):
    from opportunities_engine import _opportunities_file, scan_volatility_opportunities, complete_empty_scan

    with refresh_lock("opportunities-refresh"):
        runtime = Path(data_manager.PROCESSED_DIR)
        restore_market(runtime, force=True)
        blob_token = durable_storage.get_blob_token()
        if os.environ.get("VERCEL") and not blob_token:
            raise OSError("Durable opportunities storage is not configured")
        previous_blob = None
        previous_etag = None
        previous_timestamp = 0
        if blob_token:
            previous_blob = durable_storage.blob_lookup("opportunities.json")
            if previous_blob:
                previous = durable_storage.blob_get(previous_blob["url"], with_etag=True, allow_missing=True)
                if previous == (b"", None):
                    previous_blob = None
                elif not previous or not previous[1]:
                    raise OSError("Could not read the previous opportunities publication")
                else:
                    previous_timestamp = json.loads(previous[0]).get("scan_timestamp", 0)
                    previous_etag = previous[1]
        started = int(time.time())
        marks = {}
        context = data_manager.market_read_version.set(read_publication(runtime))
        try:
            result = scan_volatility_opportunities(save=False, iv_marks=marks, force_refresh=True, allow_cached_fallback=False)
        finally:
            data_manager.market_read_version.reset(context)
        if (not isinstance(result, dict) or not (result.get("opportunities") or complete_empty_scan(result))
                or result.get("scan_timestamp", 0) < started or result["scan_timestamp"] <= previous_timestamp):
            raise OSError("No new opportunities scan was available")
        result["publication"] = {"storage": "vercel_blob" if blob_token else "local", "published_at": datetime.now(timezone.utc).isoformat()}
        content = json.dumps(result, allow_nan=False).encode("utf-8")
        if blob_token and not durable_storage.blob_put("opportunities.json", content, "application/json",
                                                     overwrite=bool(previous_blob), if_match=previous_etag):
            raise OSError("Opportunities publication failed or another scan published first")
        warnings = []
        try:
            durable_storage.write_atomic(_opportunities_file(), content)
        except OSError:
            if not blob_token:
                raise
            warnings.append("The local scan cache could not be written. The shared publication is available.")
        saved_marks = 0
        if marks:
            from gamma_tracker import get_market_session_date

            session = get_market_session_date()
            key = f"iv_history/{session}.json"
            mark_content = json.dumps({
                "session": session, "source": "yfinance_atm_iv", "captured_at": started, "marks": marks
            }, allow_nan=False).encode("utf-8")
            if blob_token and not durable_storage.blob_put(key, mark_content, "application/json"):
                warnings.append("Constant-maturity IV marks could not be published.")
            else:
                try:
                    durable_storage.write_atomic(runtime / key, mark_content)
                    saved_marks = len(marks)
                except OSError:
                    warnings.append("The local constant-maturity IV cache could not be written.")
                    if blob_token:
                        saved_marks = len(marks)
        response = {"message": "Opportunities scan published.", "as_of": result.get("scan_date"),
                    "iv_mark_tickers": saved_marks, "warnings": warnings}
        if include_payload:
            response["payload"] = result
        return response


def _overview_asset_entry(metrics: dict, origin: dict) -> dict | None:
    close = metrics.get("close")
    if close is None or not isinstance(close, (int, float)):
        return None
    entry = {
        "close": float(close),
        "drawdown": metrics.get("drawdown_ath"),
        "day": metrics.get("pct_1d"),
        "week": metrics.get("pct_5d"),
        "month": metrics.get("pct_20d"),
        "status": metrics.get("tech_status") or "Neutral / Consolidation",
    }
    if origin:
        entry["freshness"] = {
            "source": origin.get("source", "legacy_csv"),
            "as_of": metrics.get("date") or origin.get("as_of"),
            "status": "intraday" if origin.get("intraday") else ("current" if origin.get("source") == "yfinance" else "saved"),
        }
    return entry


def update_public_snapshot(public_dir: Path | None = None) -> bool:
    """Update public/snapshot.js with the latest loaded market data so static fallback stays current."""
    if os.environ.get("VERCEL"):
        return False
    target_dir = public_dir or (Path(__file__).resolve().parent / "public")
    snapshot_path = target_dir / "snapshot.js"
    if not snapshot_path.is_file():
        return False

    try:
        raw_text = snapshot_path.read_text(encoding="utf-8")
        prefix = "window.deskSnapshot = "
        if not raw_text.startswith(prefix):
            return False
        snapshot = json.loads(raw_text[len(prefix):].rstrip("; \r\n"))
    except Exception:
        return False

    from confluence_engine import compute_all_confluences
    from indicators import compute_all_metrics
    from narrative_engine import analyze_market_narrative

    manifest = data_manager.current_publication()
    manifest_assets = manifest.get("assets", {})

    # 1. Update prices (last 520 OHLCV bars per ticker)
    prices = snapshot.get("prices", {})
    for ticker in list(prices.keys()):
        frame = data_manager.load_ticker_data(ticker)
        if frame.empty or "Date" not in frame.columns:
            continue
        rows = []
        for row in frame[["Date", "Open", "High", "Low", "Close", "Volume"]].tail(520).itertuples(index=False, name=None):
            date_val, *vals = row
            try:
                fvals = [float(v) for v in vals]
            except (TypeError, ValueError):
                continue
            if all(v == v and abs(v) != float("inf") for v in fvals):
                date_str = date_val.strftime("%Y-%m-%d") if hasattr(date_val, "strftime") else str(date_val).split()[0]
                rows.append([date_str, *fvals])
        if rows:
            existing_last = prices[ticker][-1][0] if prices.get(ticker) else ""
            if rows[-1][0] >= existing_last:
                prices[ticker] = rows
    snapshot["prices"] = prices

    # 2. Update overview assets & ratios
    market_data = analyze_market_narrative()
    overview = snapshot.get("overview", {"assets": {}, "ratios": {}})
    assets_out = dict(overview.get("assets", {}))
    for ticker in ("SPY", "QQQ", "IWM"):
        df_idx = data_manager.load_ticker_data(ticker)
        if not df_idx.empty:
            entry = _overview_asset_entry(compute_all_metrics(df_idx), manifest_assets.get(ticker, {}))
            if entry:
                assets_out[ticker] = entry
    for group_key in ("macro_assets", "mag7", "sectors"):
        for ticker, metrics in (market_data.get(group_key) or {}).items():
            entry = _overview_asset_entry(metrics, manifest_assets.get(ticker, {}))
            if entry:
                assets_out[ticker] = entry
    ratios_out = dict(overview.get("ratios", {}))
    for key, ratio_metrics in (market_data.get("ratios") or {}).items():
        if isinstance(ratio_metrics, dict) and isinstance(ratio_metrics.get("current"), (int, float)):
            ratios_out[key.replace("_", "/")] = {
                "close": float(ratio_metrics["current"]),
                "z": ratio_metrics.get("z_score_50d"),
                "week": ratio_metrics.get("pct_5d"),
                "state": ratio_metrics.get("actionable_state"),
                "action": ratio_metrics.get("action_text"),
            }
    snapshot["overview"] = {"assets": assets_out, "ratios": ratios_out}

    # 3. Update gamma history if present in PROCESSED_DIR
    runtime_dir = Path(data_manager.PROCESSED_DIR)
    gamma_file = runtime_dir / "gamma_history.json"
    if gamma_file.is_file():
        try:
            gamma_data = json.loads(gamma_file.read_text(encoding="utf-8"))
            if isinstance(gamma_data, dict) and gamma_data:
                snapshot["gamma"] = gamma_data
        except Exception:
            pass

    # 4. Update bias assets
    try:
        universe = data_manager.MAG_7 + data_manager.INDEXES + data_manager.SECTORS + data_manager.MACRO_ASSETS
        bias_assets = compute_all_confluences(universe)
        if bias_assets:
            snapshot.setdefault("bias", {})["assets"] = bias_assets
    except Exception:
        pass

    # 5. Update opportunities if present in PROCESSED_DIR
    opp_file = runtime_dir / "opportunities.json"
    if opp_file.is_file():
        try:
            opp_data = json.loads(opp_file.read_text(encoding="utf-8"))
            if isinstance(opp_data, dict) and opp_data.get("scan_date"):
                snapshot["opportunities"] = opp_data
        except Exception:
            pass

    sanitized = json.loads(
        json.dumps(snapshot, default=lambda x: float(x) if hasattr(x, "__float__") else str(x)),
        parse_constant=lambda _: None,
    )
    payload = (prefix + json.dumps(sanitized, allow_nan=False) + ";").encode("utf-8")
    durable_storage.write_atomic(snapshot_path, payload)
    return True


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    data_manager.PROCESSED_DIR = str(Path(__file__).resolve().parent / ".runtime")
    print(json.dumps(refresh_dashboard(), indent=2))
