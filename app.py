"""Reuse the original dashboard's market endpoints in the redesigned preview with durable cloud storage."""
import hmac
import math
import os
import re
import sys
import shutil
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv

load_dotenv()

HERE = Path(__file__).resolve().parent
STAGED = (HERE / "legacy_dashboard" / "index.py").is_file()
ROOT = HERE if (STAGED or (HERE / "api" / "index.py").is_file()) else HERE.parents[1]
sys.path.insert(0, str(ROOT))

import data_manager
import durable_storage
from market_publication import read_publication, restore_market

# Keep generated ratios and gamma history in isolated runtime directory.
runtime = Path('/tmp/double-edge-preview') if os.environ.get('VERCEL') else HERE / '.runtime'
runtime.mkdir(parents=True, exist_ok=True)
raw_writable = Path('/tmp/raw_csv') if os.environ.get('VERCEL') else ROOT / 'raw_csv'
raw_writable.mkdir(parents=True, exist_ok=True)

for filename in ('gamma_history.json', 'opportunities.json', 'spy_rsp.csv', 'qqq_rsp.csv', 'iwm_qqq.csv'):
    source, target = ROOT / 'processed_data' / filename, runtime / filename
    if source.is_file() and (not target.exists() or source.stat().st_mtime > target.stat().st_mtime):
        shutil.copyfile(source, target)
bundled_pub = read_publication(ROOT / 'processed_data')
runtime_pub = read_publication(runtime)
if bundled_pub and (not runtime_pub or bundled_pub.get('published_at', '') > runtime_pub.get('published_at', '')):
    bundled_ver_dir = ROOT / 'processed_data' / 'market_versions' / bundled_pub['snapshot_id']
    runtime_ver_dir = runtime / 'market_versions' / bundled_pub['snapshot_id']
    if bundled_ver_dir.is_dir():
        shutil.copytree(bundled_ver_dir, runtime_ver_dir, dirs_exist_ok=True)
        shutil.copyfile(ROOT / 'processed_data' / 'market_current.json', runtime / 'market_current.json')
data_manager.PROCESSED_DIR = str(runtime)

if STAGED:
    from legacy_dashboard import index as legacy
else:
    from api import index as legacy
from data_manager import load_ticker_data

app = FastAPI(title="Half Past Nine Preview API")


# These public analytics have no user-specific state. Live options and manual
# refreshes must always run on the origin.
SHARED_ANALYTICS = {"/api/market-data", "/api/confluence", "/api/mag7-flow", "/api/ratio-rotations"}


@app.middleware("http")
async def pin_market_publication(request: Request, call_next):
    if request.method != "GET" or not request.url.path.startswith("/api/") or request.url.path.startswith("/api/cron/") or request.url.path in {"/api/market-clock", "/api/market-cap-leaders"}:
        return await call_next(request)
    await run_in_threadpool(restore_market, runtime)
    if request.url.path == "/api/opportunities":
        await run_in_threadpool(durable_storage.restore_auxiliary, runtime, "opportunities.json")
    elif gamma_route := re.match(r"^/api/gamma/([A-Za-z0-9.\-]{1,15})(?:/|$)", request.url.path):
        await run_in_threadpool(durable_storage.restore_auxiliary, runtime, f"gamma/{gamma_route[1].upper()}/")
    context = data_manager.market_read_version.set(read_publication(runtime))
    try:
        response = await call_next(request)
        if (request.url.path in SHARED_ANALYTICS and response.status_code == 200
                and "force" not in request.query_params and "refresh" not in request.query_params
                and "authorization" not in request.headers and "set-cookie" not in response.headers
                and "cache-control" not in response.headers):
            response.headers["Vercel-CDN-Cache-Control"] = "public, max-age=120"
            response.headers["Cache-Control"] = "public, max-age=0, must-revalidate"
        return response
    finally:
        data_manager.market_read_version.reset(context)


READ_PATHS = {
    "/api/market-data", "/api/mag7-flow", "/api/confluence", "/api/confluence/{ticker}/study", "/api/ratio/{ratio_name}", "/api/ratio-rotations",
    "/api/market-cap-leaders",
    "/api/ticker/{ticker}", "/api/gamma/{ticker}", "/api/gamma/{ticker}/shift",
    "/api/gamma/{ticker}/heatmap", "/api/gamma/{ticker}/oi-history",
    "/api/gamma/{ticker}/history",
    "/api/options/{ticker}", "/api/options/{ticker}/smile",
    "/api/opportunities",
}
for route in legacy.app.routes:
    if route.path in READ_PATHS and getattr(route, "methods", None) == {"GET"}:
        app.add_api_route(route.path, route.endpoint, methods=["GET"])
app.add_api_route("/api/options/{ticker}/forward", legacy.api_options_forward, methods=["POST"])
app.add_api_route("/api/options/{ticker}/scenario", legacy.api_options_scenario, methods=["POST"])


@app.get("/api/market-clock")
def market_clock():
    import pandas as pd

    calendar = data_manager.equity_calendar()
    now = pd.Timestamp.now(tz="UTC")
    session = calendar.date_to_session(now.tz_convert("America/New_York").date(), direction="next")
    if calendar.session_open(session) <= now:
        session = calendar.next_session(session)
    openings = [calendar.session_open(day).isoformat() for day in (session, calendar.next_session(session))]
    return JSONResponse({"now": now.isoformat(), "openings": openings}, headers={"Cache-Control": "no-store"})


@app.get("/api/preview/history/{ticker}")
def history(ticker: str):
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", ticker):
        return JSONResponse({"error": "Invalid ticker."}, status_code=400)
    frame = load_ticker_data(ticker)
    if frame.empty:
        return JSONResponse({"error": "No OHLC data for this ticker."}, status_code=404)
    columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    rows = []
    for date, *values in frame[columns].tail(520).itertuples(index=False, name=None):
        if all(math.isfinite(float(value)) for value in values):
            rows.append([date.strftime("%Y-%m-%d"), *map(float, values)])
    return {"ticker": ticker, "rows": rows}



@app.get("/api/relative-trading")
def relative_trading(left: str, right: str):
    """Return two daily close histories from the pinned market publication, or Yahoo for new symbols."""
    import pandas as pd

    aliases = {"BRK.B": "BRK-B", "BRK.A": "BRK-A", "BF.B": "BF-B", "BF.A": "BF-A"}
    symbols = [value.strip().upper() for value in (left, right)]
    tickers = [aliases.get(symbol, symbol) for symbol in symbols]
    if any(not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", ticker) for ticker in tickers):
        return JSONResponse({"error": "Enter valid stock or ETF symbols."}, status_code=400)
    completed = pd.Timestamp(data_manager.last_completed_session()).tz_localize(None).normalize()
    assets = data_manager.current_publication().get("assets", {})
    histories = {}
    for ticker in dict.fromkeys(tickers):
        frame = load_ticker_data(ticker)
        source = "Market desk history"
        if frame.empty:
            try:
                # Do not modify the shared market publication for an ad-hoc comparison.
                download = data_manager.yf.download(ticker, period="3y", interval="1d", auto_adjust=True,
                                                    progress=False, threads=False, timeout=12)
                frame = data_manager.extract_yahoo_bars(download, ticker)
                source = "Yahoo Finance (adjusted)"
            except Exception:
                return JSONResponse({"error": f"No daily history available for {ticker}."}, status_code=404)
        if not {"Date", "Close"}.issubset(frame.columns):
            return JSONResponse({"error": f"No daily close history available for {ticker}."}, status_code=404)
        frame = frame[["Date", "Close"]].copy()
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
        frame["Date"] = frame["Date"].dt.tz_localize(None).dt.normalize()
        frame = frame.loc[frame["Date"] <= completed]
        # A stored intraday bar stays incomplete even when the clock advances.
        asset = assets.get(ticker, {})
        if source == "Market desk history" and asset.get("intraday") and asset.get("as_of"):
            frame = frame.loc[frame["Date"] != pd.Timestamp(asset["as_of"]).tz_localize(None).normalize()]
        frame = frame.dropna().sort_values("Date").drop_duplicates("Date", keep="last")
        rows = [[date.strftime("%Y-%m-%d"), float(close)] for date, close in frame.itertuples(index=False, name=None)
                if math.isfinite(float(close)) and close > 0]
        if len(rows) < 2:
            return JSONResponse({"error": f"Insufficient daily history for {ticker}."}, status_code=404)
        histories[ticker] = {"rows": rows[-760:], "source": source}
    start = max(history["rows"][0][0] for history in histories.values())
    sessions = data_manager.equity_calendar().sessions_in_range(start, completed)
    return JSONResponse({"left": tickers[0], "right": tickers[1], "histories": histories,
                         "sessions": sessions.strftime("%Y-%m-%d").tolist(),
                         "completed": completed.date().isoformat()},
                        headers={"Cache-Control": "no-store"})


def is_ui_sync_request(request: Request):
    if request.headers.get("x-preview-sync") != "1":
        return False
    origin = request.headers.get("origin")
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
    return bool(host and origin in {f"{scheme}://{host}", f"https://{host}", f"http://{host}"})


def authorized_refresh(request: Request):
    secret = os.environ.get("CRON_SECRET")
    provided = request.headers.get("authorization", "")
    if secret:
        return hmac.compare_digest(provided.encode(), f"Bearer {secret}".encode())
    if os.environ.get("VERCEL"):
        return False
    origin = request.headers.get("origin")
    return (request.client and request.client.host in {"127.0.0.1", "::1"}
            and origin == f"{request.url.scheme}://{request.headers.get('host', '')}"
            and request.headers.get("x-preview-sync") == "1")


@app.post("/api/preview/sync-csv")
def sync_csv(request: Request):
    if not (is_ui_sync_request(request) or authorized_refresh(request)):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    from update_data import update_public_snapshot

    legacy._CACHE.clear()
    # If raw_csv has newer bars than the current publication, clear stale publication pointer so CSVs take effect.
    pub = read_publication(runtime)
    raw_spy = raw_writable / "spy_us_d.csv"
    if pub and raw_spy.is_file():
        try:
            import pandas as pd
            raw_df = pd.read_csv(raw_spy, usecols=["Date"])
            raw_last = str(pd.to_datetime(raw_df["Date"]).max().date()) if not raw_df.empty else ""
            if raw_last and raw_last > pub.get("as_of", ""):
                (runtime / "market_current.json").unlink(missing_ok=True)
                data_manager.generate_synthetic_ratios()
        except Exception:
            pass
    spy_df = load_ticker_data("SPY")
    last_date = str(spy_df["Date"].iloc[-1]).split()[0] if not spy_df.empty and "Date" in spy_df.columns else None
    try:
        update_public_snapshot(ROOT / "public")
    except Exception:
        pass
    return {"message": "Saved market data reloaded.", "last_date": last_date}


@app.get("/api/cron/market-refresh", include_in_schema=False)
@app.post("/api/sync-data", include_in_schema=False)
def sync_yfinance_cron(request: Request):
    if not authorized_refresh(request):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    return _run_market_refresh()


@app.post("/api/preview/sync-yfinance")
def sync_yfinance(request: Request):
    if not (is_ui_sync_request(request) or authorized_refresh(request)):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    return _run_market_refresh()


@app.post("/api/preview/sync-ticker/{ticker}")
def sync_ticker(request: Request, ticker: str, force: bool = True):
    if not (is_ui_sync_request(request) or authorized_refresh(request)):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    ticker = ticker.upper()
    if ticker not in data_manager.get_available_tickers() or not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", ticker):
        return JSONResponse({"message": "Ticker not found."}, status_code=404)
    from update_data import refresh_ticker

    try:
        return refresh_ticker(ticker, force=force)
    except RuntimeError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except (OSError, ValueError) as exc:
        print(f"[Half Past Nine] {ticker} refresh failed: {exc}")
        return JSONResponse({"message": f"{ticker} refresh failed. The last published history remains available."}, status_code=503)


@app.post("/api/preview/sync-mag7")
def sync_mag7(request: Request, force: bool = True):
    if not (is_ui_sync_request(request) or authorized_refresh(request)):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    from update_data import refresh_mag7
    try:
        return refresh_mag7(force=force)
    except RuntimeError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except (OSError, ValueError) as exc:
        print(f"[Half Past Nine] Magnificent 7 refresh failed: {exc}")
        return JSONResponse({"message": "Magnificent 7 refresh failed. The last published histories remain available."}, status_code=503)


@app.post("/api/preview/sync-ratios")
def sync_ratios(request: Request, force: bool = True):
    if not (is_ui_sync_request(request) or authorized_refresh(request)):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    from update_data import refresh_ratios
    try:
        return refresh_ratios(force=force)
    except RuntimeError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except (OSError, ValueError) as exc:
        print(f"[Half Past Nine] Ratio refresh failed: {exc}")
        return JSONResponse({"message": "Ratio refresh failed. The last published histories remain available."}, status_code=503)


def _run_market_refresh():
    from update_data import refresh_dashboard, update_public_snapshot
    try:
        summary = refresh_dashboard()
        legacy._CACHE.clear()
        if summary["updated_count"] == 0:
            return JSONResponse(summary, status_code=503)
        try:
            update_public_snapshot(ROOT / "public")
        except Exception:
            pass
        return summary
    except RuntimeError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except Exception:
        return JSONResponse({"message": "Market refresh failed. The last published snapshot remains available."}, status_code=503)


@app.get("/api/cron/opportunities-refresh", include_in_schema=False)
def sync_opportunities(request: Request):
    if not authorized_refresh(request):
        return JSONResponse({"message": "Refresh authorization required."}, status_code=401)
    from update_data import refresh_opportunities
    try:
        return refresh_opportunities()
    except RuntimeError as exc:
        return JSONResponse({"message": str(exc)}, status_code=409)
    except Exception:
        return JSONResponse({"message": "Opportunities refresh failed."}, status_code=503)


public_dir = ROOT / "public"
if public_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(public_dir), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
