import os
import base64
import hmac
import secrets
import zlib
import sys
import time
import json
import math
import re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from typing import Literal, Optional
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import data_manager

# app.py initializes the hosted runtime. Keep the direct API entry point usable locally.
runtime = Path("/tmp/double-edge-preview") if os.environ.get("VERCEL") else Path(ROOT_DIR) / ".runtime"
if Path(data_manager.PROCESSED_DIR) != runtime:
    runtime.mkdir(parents=True, exist_ok=True)
    data_manager.PROCESSED_DIR = str(runtime)

from data_manager import (
    load_ticker_data, get_available_tickers,
    MAG_7, INDEXES, SECTORS, MACRO_ASSETS,
    PROCESSED_DIR
)
from indicators import compute_all_metrics
from narrative_engine import analyze_market_narrative, compute_ratio_analytics, study_ratio_setups
from confluence_engine import compute_all_confluences, study_confluence

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

app = FastAPI(title="Half Past Nine Quantitative Market Intelligence Desk")

def clean_json(obj):
    encoded = json.dumps(obj, default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else str(x))
    return json.loads(encoded, parse_constant=lambda _: None)


def price_history_rows(frame):
    columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if not set(columns).issubset(frame.columns):
        return []
    return [
        [date.strftime("%Y-%m-%d"), *map(float, values)]
        for date, *values in frame[columns].tail(520).itertuples(index=False, name=None)
        if all(math.isfinite(float(value)) for value in values)
    ]

_CACHE = {}

def get_cached_analysis():
    now = time.time()
    version = data_manager.current_publication().get("snapshot_id")
    if ("market_data" in _CACHE and _CACHE.get("market_version") == version
            and now - _CACHE.get("market_data_time", 0) < 300):
        return _CACHE["market_data"]
    data = analyze_market_narrative()
    _CACHE["market_data"] = data
    _CACHE["market_data_time"] = now
    _CACHE["market_version"] = version
    return data

def get_cached_confluence(scope: str = "core"):
    now = time.time()
    scope = scope if scope in {"mag7", "indexes", "sectors", "macro"} else "core"
    cache_key = f"conf_{scope}"
    from confluence_engine import _closed_through
    version = (data_manager.current_publication().get("snapshot_id"), _closed_through().date().isoformat())
    if (cache_key in _CACHE and _CACHE.get(f"{cache_key}_version") == version
            and now - _CACHE.get(f"{cache_key}_time", 0) < 300):
        return _CACHE[cache_key]
    if scope == "mag7":
        universe = MAG_7
    elif scope == "indexes":
        universe = INDEXES
    elif scope == "sectors":
        universe = SECTORS
    elif scope == "macro":
        universe = MACRO_ASSETS
    else:
        universe = MAG_7 + INDEXES + SECTORS + MACRO_ASSETS
    items = compute_all_confluences(universe)
    _CACHE[cache_key] = items
    _CACHE[f"{cache_key}_time"] = now
    _CACHE[f"{cache_key}_version"] = version
    return items

@app.get("/api/market-data")
def api_market_data():
    market_data = get_cached_analysis()
    
    benchmarks = {ticker: compute_all_metrics(load_ticker_data(ticker)) for ticker in INDEXES}
    
    # 5-session (6-close) real price trajectory for smooth SVG sparklines
    sparklines = {}
    for sym in ["SPY", "QQQ", "IWM", "GLD", "TLT", "IBIT", "USO", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]:
        df_sym = load_ticker_data(sym)
        if not df_sym.empty and "Close" in df_sym.columns:
            sparklines[sym] = [round(float(c), 2) for c in df_sym["Close"].tail(6).tolist()]
    
    last_date = "Today"
    if benchmarks.get("SPY", {}).get("date"):
        last_date = benchmarks["SPY"]["date"]

    manifest = data_manager.current_publication()
    expected_session = data_manager.last_completed_session().date().isoformat()
    freshness = {}
    for group in (benchmarks, market_data.get("macro_assets", {}), market_data.get("mag7", {}), market_data.get("sectors", {})):
        for ticker, metrics in group.items():
            as_of = metrics.get("date")
            origin = manifest.get("assets", {}).get(ticker, {})
            source = origin.get("source", "legacy_csv")
            is_intraday = bool(origin.get("intraday")) and as_of and as_of > expected_session
            status = (
                "unavailable" if not as_of
                else ("intraday" if is_intraday
                      else ("stale" if as_of < expected_session
                            else ("current" if source == "yfinance" else "saved")))
            )
            freshness[ticker] = {**origin, "source": source, "as_of": as_of, "status": status,
                                 "snapshot_id": manifest.get("snapshot_id"), "published_at": manifest.get("published_at")}
    for ratio in ("SPY_RSP", "QQQ_RSP", "IWM_QQQ"):
        history = load_ticker_data(ratio)
        as_of = None if history.empty else history["Date"].iloc[-1].date().isoformat()
        ratio_status = (
            "unavailable" if not as_of
            else ("intraday" if as_of > expected_session
                  else ("stale" if as_of < expected_session else "current"))
        )
        freshness[ratio] = {"source": "calculated_ratio", "as_of": as_of,
                            "status": ratio_status,
                            "snapshot_id": manifest.get("snapshot_id"), "published_at": manifest.get("published_at")}

    return clean_json({
        "market_data": market_data,
        "benchmarks": benchmarks,
        "freshness": freshness,
        "sparklines": sparklines,
        "last_market_session": last_date,
        "available_tickers": get_available_tickers()
    })


@app.get("/api/confluence")
def api_confluence(scope: str = Query("core")):
    return clean_json(get_cached_confluence(scope))


def _mag7_session_prices(tickers, completed, force=False):
    """Keep a validated group in memory when the publication trails the close."""
    cached = _CACHE.get("mag7_completed")
    if not force and cached and cached[0] == completed:
        return cached[1]
    bars = data_manager.yf.download(tickers, period="max", auto_adjust=True, progress=False, timeout=15)
    result = {}
    for ticker in tickers:
        prices = data_manager.extract_yahoo_bars(bars, ticker)
        prices = data_manager.validate_daily_bars(prices, completed)
        if len(prices) < 100:
            raise ValueError(f"Insufficient completed history for {ticker}")
        result[ticker] = prices
    _CACHE["mag7_completed"] = (completed, result)
    return result


@app.get("/api/mag7-flow")
def api_mag7_flow(force: bool = False):
    """Return the diagnostics and return series from a single pinned market publication."""
    tickers = MAG_7 + ["QQQ"]
    frames = {ticker: load_ticker_data(ticker) for ticker in tickers}
    if any(frame.empty or not {"Date", "Close"}.issubset(frame.columns) for frame in frames.values()):
        return JSONResponse({"error": "A complete Magnificent 7 and QQQ price history is unavailable."}, status_code=503)

    manifest = data_manager.current_publication()
    assets = manifest.get("assets", {})
    completed = data_manager.last_completed_session()
    target = data_manager.latest_available_session()
    for ticker, frame in frames.items():
        info = assets.get(ticker, {})
        valid = (frame["Date"] <= completed) & (frame["Close"] > 0) & (frame["Close"] < float("inf"))
        if info.get("intraday") and info.get("as_of"):
            valid &= frame["Date"] != pd.Timestamp(info["as_of"])
        frames[ticker] = frame.loc[valid].drop_duplicates("Date", keep="last").sort_values("Date")
    if any(frame.empty or frame["Date"].max() < completed for frame in frames.values()):
        try:
            frames = _mag7_session_prices(tickers, completed, force)
        except Exception as exc:
            print(f"Mag 7 completed history unavailable: {exc}")
        else:
            assets = {ticker: {"source": "yfinance"} for ticker in tickers}
            manifest = {"assets": assets, "published_at": datetime.now(timezone.utc).isoformat()}
    common = set.intersection(*(set(frame["Date"]) for frame in frames.values()))
    dates = sorted(common)[-100:]
    if len(dates) < 2:
        return JSONResponse({"error": "Not enough shared trading sessions."}, status_code=503)

    as_of = dates[-1]
    latest_dates = {ticker: frame["Date"].max() for ticker, frame in frames.items()}
    lagging = [ticker for ticker, latest in latest_dates.items() if latest < completed or
               (assets.get(ticker, {}).get("intraday") and latest <= completed)]
    status = ("stale" if as_of < completed or any(assets.get(ticker, {}).get("intraday") and latest_dates[ticker] <= completed for ticker in tickers)
              else "intraday" if as_of > completed else "current")
    if status == "current" and any(assets.get(ticker, {}).get("source") != "yfinance" for ticker in tickers):
        status = "saved"
    metrics = {ticker: compute_all_metrics(frames[ticker].loc[frames[ticker]["Date"].isin(common)], score_inputs={}) for ticker in MAG_7}
    history = {
        ticker: [{"date": date.date().isoformat(), "close": float(close)}
                 for date, close in frame.set_index("Date")["Close"].reindex(dates).items()]
        for ticker, frame in frames.items()
    }
    return clean_json({"metrics": metrics, "history": history, "freshness": {
        "source": "published_market_history" if manifest.get("snapshot_id") else "yfinance", "status": status, "as_of": as_of.date().isoformat(),
        "expected_session": target.date().isoformat(), "refresh_needed": bool(lagging),
        "lagging_tickers": lagging, "snapshot_id": manifest.get("snapshot_id"),
        "published_at": manifest.get("published_at"),
    }})


@app.get("/api/confluence/{ticker}/study")
def api_confluence_study(ticker: str):
    symbol = ticker.upper()
    if symbol not in MAG_7 + INDEXES + SECTORS + MACRO_ASSETS:
        return JSONResponse({"error": "No bias study for this asset."}, status_code=404)
    from confluence_engine import _closed_through
    version = (data_manager.current_publication().get("snapshot_id"), _closed_through().date().isoformat())
    key = f"bias_study_{symbol}"
    cached = _CACHE.get(key)
    if cached and cached[0] == version and time.monotonic() < cached[1]:
        return cached[2]
    study = clean_json(study_confluence(symbol))
    _CACHE[key] = (version, time.monotonic() + 300, study)
    return study


def ratio_payload(key, histories):
    numerator, denominator = data_manager.SYNTHETIC_RATIO_PAIRS[key]
    df = data_manager.synthetic_ratio_frame(histories[numerator], histories[denominator])
    if df.empty:
        return {"error": "Ratio not found"}
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["STD50"] = df["Close"].rolling(50).std()
    df["Upper2"] = df["EMA50"] + 2 * df["STD50"]
    df["Lower2"] = df["EMA50"] - 2 * df["STD50"]
    sub = df.iloc[-500:].copy()
    sub["Date"] = sub["Date"].dt.strftime("%Y-%m-%d")
    as_of = sub["Date"].iloc[-1]
    manifest = data_manager.current_publication()
    assets = manifest.get("assets", {})
    completed = data_manager.last_completed_session().date().isoformat()
    target = data_manager.latest_available_session().date().isoformat()
    lagging = [ticker for ticker in (numerator, denominator)
               if histories[ticker]["Date"].max().date().isoformat() < target or
               (assets.get(ticker, {}).get("intraday") and histories[ticker]["Date"].max().date().isoformat() <= completed)]
    status = ("stale" if as_of < completed or (as_of <= completed and any(assets.get(ticker, {}).get("intraday") for ticker in (numerator, denominator)))
              else "intraday" if as_of > completed else "current")
    if status == "current" and any(assets.get(ticker, {}).get("source") != "yfinance" for ticker in (numerator, denominator)):
        status = "saved"
    return clean_json({
        "dates": sub["Date"].tolist(),
        "close": [round(float(v), 4) for v in sub["Close"]],
        "ema20": [round(float(v), 4) if v == v else None for v in sub["EMA20"]],
        "ema50": [round(float(v), 4) if v == v else None for v in sub["EMA50"]],
        "sma50": [round(float(v), 4) if v == v else None for v in sub["SMA50"]],
        "upper2": [round(float(v), 4) if v == v else None for v in sub["Upper2"]],
        "lower2": [round(float(v), 4) if v == v else None for v in sub["Lower2"]],
        "study": study_ratio_setups(key, df, histories=histories),
        "summary": compute_ratio_analytics(key, ratio=df),
        "freshness": {"source": "calculated_ratio", "status": status, "as_of": as_of,
                      "expected_session": target, "refresh_needed": bool(lagging), "lagging_tickers": lagging,
                      "snapshot_id": manifest.get("snapshot_id"), "published_at": manifest.get("published_at")},
    })

@app.get("/api/ratio/{ratio_name}")
def api_ratio(ratio_name: str):
    key = ratio_name.upper().replace("/", "_")
    if key not in data_manager.SYNTHETIC_RATIO_PAIRS:
        return {"error": "Ratio not found"}
    histories = {ticker: load_ticker_data(ticker) for ticker in data_manager.SYNTHETIC_RATIO_PAIRS[key]}
    return ratio_payload(key, histories)


@app.get("/api/ratio-rotations")
def api_ratio_rotations():
    tickers = dict.fromkeys(ticker for pair in data_manager.SYNTHETIC_RATIO_PAIRS.values() for ticker in pair)
    histories = {ticker: load_ticker_data(ticker) for ticker in tickers}
    ratios = {key.replace("_", "/"): ratio_payload(key, histories) for key in data_manager.SYNTHETIC_RATIO_PAIRS}
    if any(ratio.get("error") for ratio in ratios.values()):
        return JSONResponse({"error": "A complete set of ratio histories is unavailable."}, status_code=503)
    return {"ratios": ratios}


@app.get("/api/ticker/{ticker}")
def api_ticker(ticker: str, horizon: str = Query("All Historical Data"), include_ohlc: bool = False):
    t_up = ticker.upper()
    df = load_ticker_data(t_up)
    if df.empty:
        return {"error": "Ticker not found"}
    
    # Retrieve latest implied volatility if available from gamma tracking
    iv = None
    try:
        from gamma_tracker import load_gamma_history
        hist = load_gamma_history(t_up)
        if hist and len(hist) > 0 and hist[-1].get("current_iv"):
            iv = float(hist[-1]["current_iv"])
    except Exception:
        pass

    metrics = compute_all_metrics(df, iv=iv)
    
    # Enrich with live ATM Straddle Expected Moves (85% Market Maker rule)
    try:
        from options_engine import get_straddle_expected_moves
        spot_price = float(df["Close"].iloc[-1])
        straddle_data = get_straddle_expected_moves(t_up)
        if straddle_data:
            spot_price = float(straddle_data.get('spot_price') or spot_price)
            f_strad = straddle_data.get('front_straddle')
            w_strad = straddle_data.get('weekly_straddle')
            
            if f_strad:
                metrics["expected_move_1d"] = f_strad['move_85']
                metrics["expected_move_1d_pct"] = f_strad['pct_move']
                metrics["expected_range_1d"] = [round(spot_price - f_strad['move_85'], 2), round(spot_price + f_strad['move_85'], 2)]
                metrics["expected_range_1d_str"] = f"${spot_price - f_strad['move_85']:.2f} – ${spot_price + f_strad['move_85']:.2f}"
                metrics["straddle_1d_cost"] = f_strad['straddle_cost']
                metrics["straddle_1d_exp"] = straddle_data.get('front_exp')
                metrics["straddle_1d_dte"] = straddle_data.get('front_dte')
                metrics["straddle_1d_scaled"] = f_strad.get('is_scaled', False)
                metrics["straddle_1d_raw_dte"] = f_strad.get('raw_dte')
            
            if w_strad:
                metrics["expected_move_1w"] = w_strad['move_85']
                metrics["expected_move_1w_pct"] = w_strad['pct_move']
                metrics["expected_range_1w"] = [round(spot_price - w_strad['move_85'], 2), round(spot_price + w_strad['move_85'], 2)]
                metrics["expected_range_1w_str"] = f"${spot_price - w_strad['move_85']:.2f} – ${spot_price + w_strad['move_85']:.2f}"
                metrics["straddle_1w_cost"] = w_strad['straddle_cost']
                metrics["straddle_1w_exp"] = straddle_data.get('weekly_exp')
                metrics["straddle_1w_dte"] = straddle_data.get('weekly_dte')
                metrics["straddle_1w_mode"] = straddle_data.get('mode', 'EOW')
            if f_strad and w_strad:
                metrics["expected_vol_source"] = "ATM Straddle (85% Rule)"
            elif f_strad or w_strad:
                metrics["expected_vol_source"] = "Front straddle only" if f_strad else "Weekly straddle only"
    except Exception:
        pass
    
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
    cummax = df["Close"].cummax()
    df["Drawdown_ATH"] = (df["Close"] - cummax) / cummax * 100
    
    if horizon == "1 Year":
        lookback = min(len(df), 252)
    elif horizon == "2 Years":
        lookback = min(len(df), 504)
    elif horizon == "5 Years":
        lookback = min(len(df), 1260)
    else:
        lookback = len(df)
        
    sub = df.iloc[-lookback:].copy()
    sub["Date"] = sub["Date"].dt.strftime("%Y-%m-%d")

    as_of = sub["Date"].iloc[-1]
    manifest = data_manager.current_publication()
    origin = manifest.get("assets", {}).get(t_up, {})
    completed = data_manager.last_completed_session().date().isoformat()
    target = data_manager.latest_available_session().date().isoformat()
    source = origin.get("source", "legacy_csv")
    needs_refresh = as_of < target or bool(origin.get("intraday") and as_of <= completed)
    status = ("stale" if as_of < completed or (origin.get("intraday") and as_of <= completed) else "intraday" if as_of > completed else
              "current" if source == "yfinance" else "saved")
    freshness = {**origin, "source": source, "as_of": as_of, "status": status,
                 "refresh_needed": needs_refresh, "expected_session": target,
                 "snapshot_id": manifest.get("snapshot_id"), "published_at": manifest.get("published_at")}
    ohlc = {}
    if include_ohlc:
        ohlc["ohlc_rows"] = price_history_rows(df)
    return clean_json({
        "ticker": ticker.upper(),
        "metrics": metrics,
        "freshness": freshness,
        **ohlc,
        "dates": sub["Date"].tolist(),
        "close": [round(float(v), 2) for v in sub["Close"]],
        "ema20": [round(float(v), 2) for v in sub["EMA20"]],
        "ema50": [round(float(v), 2) for v in sub["EMA50"]],
        "ema200": [round(float(v), 2) for v in sub["EMA200"]],
        "drawdown_ath": [round(float(v), 2) for v in sub["Drawdown_ATH"]]
    })

@app.get("/api/gamma/{ticker}")
def api_gamma(ticker: str, force: bool = Query(False)):
    try:
        from options_engine import compute_gamma_exposure_profile
        from gamma_tracker import load_gamma_history
        t_up = ticker.upper()
        data = compute_gamma_exposure_profile(t_up, max_expirations=5, force_refresh=force)
        hist = load_gamma_history(t_up)
        return clean_json({**data, "history": hist or []})
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/gamma/{ticker}/history")
def api_gamma_history(ticker: str):
    try:
        from gamma_tracker import load_gamma_history
        hist = load_gamma_history(ticker.upper())
        return clean_json({"ticker": ticker.upper(), "history": hist or []})
    except Exception as e:
        return {"error": str(e), "history": []}

@app.get("/api/gamma/{ticker}/shift")
def api_gamma_shift(ticker: str):
    try:
        from gamma_tracker import compute_gamma_shift
        return clean_json(compute_gamma_shift(ticker))
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/gamma/{ticker}/heatmap")
def api_gamma_heatmap(ticker: str, mode: str = Query("net_gex"), days: int = Query(10)):
    try:
        from gamma_tracker import generate_gamma_heatmap_matrix
        return clean_json(generate_gamma_heatmap_matrix(ticker, mode=mode, max_days=days))
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/gamma/{ticker}/oi-history")
def api_gamma_oi_history(ticker: str, days: int = Query(5)):
    try:
        from gamma_tracker import get_historical_oi_migration
        return clean_json(get_historical_oi_migration(ticker, max_days=days))
    except Exception as e:
        return {"error": str(e)}

_FORWARD_FIELDS = ("Expiration", "DTE", "Remaining_Days", "ATM_IV", "Call_Bid", "Call_Ask", "Call_Bid_IV", "Call_Ask_IV", "Call_Theta", "Call_Mid_IV", "Close_Epoch")
_FORWARD_LOCAL_SIGNING_KEY = secrets.token_bytes(32)


def _forward_key():
    configured = os.environ.get("OPTIONS_SNAPSHOT_SECRET") or os.environ.get("CRON_SECRET")
    return configured.encode() if configured else _FORWARD_LOCAL_SIGNING_KEY


def _sign_forward_snapshot(ticker, chains, issued_at):
    rows = [[chain.get(field) for field in _FORWARD_FIELDS] for chain in chains]
    content = base64.urlsafe_b64encode(zlib.compress(json.dumps(clean_json([ticker, issued_at, rows]), allow_nan=False).encode()))
    signature = hmac.digest(_forward_key(), b"forward-v1:" + content, "sha256").hex()
    return content.decode() + "." + signature


def _forward_pair(front, back):
    from options_engine import compute_forward_iv

    dte1 = front.get("Remaining_Days") or front["DTE"]
    dte2 = back.get("Remaining_Days") or back["DTE"]
    mid, mid_status = None, "missing_quotes"
    front_bid, front_ask = front.get("Call_Bid"), front.get("Call_Ask")
    back_bid, back_ask = back.get("Call_Bid"), back.get("Call_Ask")
    quote, debit, quote_status = None, None, "missing_quotes"
    if (all(v is not None and math.isfinite(v) and v > 0 for v in (front_bid, front_ask, back_bid, back_ask))
            and front_bid <= front_ask and back_bid <= back_ask):
        mid, mid_status = compute_forward_iv(dte1, dte2, front.get("Call_Mid_IV"), back.get("Call_Mid_IV"))
        quote, quote_status = compute_forward_iv(dte1, dte2, front.get("Call_Bid_IV"), back.get("Call_Ask_IV"))
        debit = round(back_ask - front_bid, 2)
    th1, th2 = front.get("Call_Theta"), back.get("Call_Theta")
    theta = th2 - th1 if mid is not None and all(v is not None and math.isfinite(v) for v in (th1, th2)) else None
    return {"mid_iv": mid, "quote_iv": quote, "mid_status": mid_status, "quote_status": quote_status,
            "net_debit": debit, "net_theta": theta}


class ForwardPairRequest(BaseModel):
    snapshot: str = Field(max_length=65536)
    front: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    back: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class PaperOptionScenario(BaseModel):
    side: Literal["call", "put"]
    spot: float = Field(gt=0, le=1_000_000_000)
    strike: float = Field(gt=0, le=1_000_000_000)
    iv: float = Field(gt=0, le=500)
    dte: float = Field(gt=0, le=731)
    spot_change: float = Field(ge=-50, le=50)
    iv_change: float = Field(ge=-50, le=50)
    elapsed: float = Field(ge=0, le=731)


@app.post("/api/options/{ticker}/scenario")
def api_options_scenario(ticker: str, payload: PaperOptionScenario):
    from options_engine import black_scholes_price, get_dividend_yield

    scenario_iv = payload.iv + payload.iv_change
    if payload.elapsed > payload.dte or (payload.elapsed < payload.dte and scenario_iv <= 0):
        return JSONResponse({"error": "Choose positive IV and a date on or before expiration."}, status_code=422)
    spot = payload.spot * (1 + payload.spot_change / 100)
    remaining = payload.dte - payload.elapsed
    is_call = payload.side == "call"
    dividend = get_dividend_yield(ticker.upper())
    start = black_scholes_price(payload.spot, payload.strike, payload.dte / 365.25, payload.iv / 100,
                                q=dividend, is_call=is_call)
    if remaining:
        end = black_scholes_price(spot, payload.strike, remaining / 365.25, scenario_iv / 100,
                                  q=dividend, is_call=is_call)
    else:
        end = max(0.0, spot - payload.strike if is_call else payload.strike - spot)
    return {"initial_value": round(float(start), 2), "scenario_value": round(float(end), 2),
            "change": round(float(end - start), 2), "spot": round(spot, 2), "iv": round(scenario_iv, 2) if remaining else None,
            "remaining_days": remaining}


@app.post("/api/options/{ticker}/forward")
def api_options_forward(ticker: str, payload: ForwardPairRequest):
    content, _, signature = payload.snapshot.partition(".")
    encoded = content.encode()
    expected = hmac.digest(_forward_key(), b"forward-v1:" + encoded, "sha256").hex()
    if not hmac.compare_digest(signature.encode(), expected.encode()):
        return JSONResponse({"error": "Options snapshot unavailable. Refresh the options quotes."}, status_code=409)
    symbol, issued_at, rows = json.loads(zlib.decompress(base64.urlsafe_b64decode(encoded)))
    if symbol != ticker.upper() or time.time() - issued_at > 300:
        return JSONResponse({"error": "Options snapshot expired. Refresh the options quotes."}, status_code=409)
    chains = {row[0]: dict(zip(_FORWARD_FIELDS, row)) for row in rows}
    front, back = chains.get(payload.front), chains.get(payload.back)
    if front is None or back is None or front["DTE"] >= back["DTE"]:
        return JSONResponse({"error": "Select two distinct expirations from the same snapshot."}, status_code=422)
    now = time.time()
    for leg in (front, back):
        close = leg.get("Close_Epoch")
        if close is None:
            continue
        if close <= now:
            return JSONResponse({"error": "Contract expired. Refresh the options quotes."}, status_code=409)
        if close - now <= 3600:
            leg["Call_Theta"] = None
    return _forward_pair(front, back)


def _iv_hv_comparison(iv30, clean_hv, history_date):
    comparison = {"history_date": history_date, "iv_30d": iv30, "spread_pp": None, "ratio": None}
    if history_date and iv30 is not None and clean_hv is not None:
        comparison["spread_pp"] = round(iv30 - clean_hv, 2)
        comparison["ratio"] = round(iv30 / clean_hv, 2) if clean_hv > 0 else None
    return comparison


def _term_comparison(term_df, expiration):
    """Next listed expiry minus selected, using a single term snapshot."""
    result = {"term_slope": None, "term_slope_text": "Comparison unavailable",
              "term_from": str(expiration), "term_to": None}
    if term_df is None or term_df.empty:
        return result
    dates = term_df["Expiration"].astype(str).tolist()
    if expiration not in dates:
        return result
    index = dates.index(expiration)
    if index + 1 == len(dates):
        result["term_slope_text"] = "No later expiry"
        return result
    result["term_to"] = dates[index + 1]
    pair = term_df["ATM_IV"].iloc[index:index + 2]
    if all(pd.notna(v) and math.isfinite(float(v)) and float(v)>0 for v in pair):
        result["term_slope"] = round(float(pair.iloc[1]) - float(pair.iloc[0]), 2)
        result["term_slope_text"] = f"{dates[index + 1]} minus {expiration}"
    return result


@app.get("/api/options/{ticker}")
def api_options(ticker: str, direction: str = Query(None), side: str = Query(None), expiration: str = Query(None), refresh: bool = False):
    try:
        t_up = ticker.upper()
        from options_engine import analyze_smile_and_skew, compare_iv_to_realized_volatility, compute_realized_volatilities, constant_maturity_iv, fetch_term_structure, volatility_history
        df_hist = volatility_history(load_ticker_data(t_up), t_up)
        hvs = compute_realized_volatilities(df_hist)
        clean_hv = hvs.get('HV_30_clean')
        hv_1y = hvs.get('HV_252', hvs.get('HV_1Y'))
        term_df, spot_price, next_earnings = fetch_term_structure(t_up, hvs_dict=hvs, hv_benchmark=clean_hv, force_refresh=refresh)
        if term_df.empty or spot_price is None:
            return {"error": f"Live options data not available for {t_up}"}
            
        front_atm_iv = float(term_df['ATM_IV'].iloc[0])
        
        # Enrich term_df with Term Slopes vs Front and vs Prev
        valid_exps = [str(e) for e in term_df['Expiration'].tolist()]
        enriched_chains = []
        for idx, row in term_df.iterrows():
            atm_iv = float(row['ATM_IV'])
            slope_front = round(atm_iv - front_atm_iv, 2)
            spread_clean = round(atm_iv - clean_hv, 2) if clean_hv is not None else None
            spread_1y = round(atm_iv - hv_1y, 2) if hv_1y is not None else None
            ratio_clean = round(atm_iv / clean_hv, 2) if clean_hv else None
            ratio_1y = round(atm_iv / hv_1y, 2) if hv_1y else None
            if idx == 0:
                slope_prev = 0.0
                struct_label = "Front Baseline"
            else:
                prev_atm = float(term_df.iloc[idx - 1]['ATM_IV'])
                slope_prev = round(atm_iv - prev_atm, 2)
                if slope_front > 0.5:
                    struct_label = "Contango"
                elif slope_front < -0.5:
                    struct_label = "Backwardation"
                else:
                    struct_label = "Flat"
            
            r_dict = row.astype(object).where(row.notna(), None).to_dict()
            r_dict['Expiration'] = str(row['Expiration'])
            r_dict['Slope_Front'] = slope_front
            r_dict.update(_term_comparison(term_df, r_dict['Expiration']))
            r_dict['Slope_Prev'] = slope_prev
            r_dict['Spread_HV_Clean'] = spread_clean
            r_dict['Spread_HV_1Y'] = spread_1y
            r_dict['Ratio_HV_Clean'] = ratio_clean
            r_dict['Ratio_HV_1Y'] = ratio_1y
            r_dict['Structure'] = struct_label
            r_dict['Total_OI'] = int(row.get('Total_OI', 0))
            enriched_chains.append(r_dict)
            
        # Identify High-OI Benchmark cycles (Front, 1M, 2M, 3M, Quarterly/4M, 6M, 12M)
        buckets = [
            ("Front Cycle", 1, 20),
            ("1M Benchmark", 21, 48),
            ("2M Benchmark", 49, 75),
            ("3M Benchmark", 76, 110),
            ("Quarterly (4M)", 111, 160),
            ("6M Benchmark", 161, 260),
            ("12M Benchmark", 261, 420),
        ]
        benchmark_map = {}
        for label, min_d, max_d in buckets:
            candidates = [r for r in enriched_chains if min_d <= int(r.get('DTE', 0)) <= max_d]
            if candidates:
                best_cand = max(candidates, key=lambda x: int(x.get('Total_OI', 0)))
                benchmark_map[best_cand['Expiration']] = label

        for r in enriched_chains:
            r['Benchmark_Tenor'] = benchmark_map.get(r['Expiration'], None)
            r['Is_Benchmark'] = r['Expiration'] in benchmark_map
            
        # Determine overall Term Structure Regime
        back_atm = float(term_df['ATM_IV'].iloc[-1])
        net_slope = round(back_atm - front_atm_iv, 2)
        if net_slope > 1.0:
            regime_name = f"Contango (+{net_slope} pts)"
            regime_desc = "Normal upward slope: Back-month premium"
            regime_style = "mint"
        elif net_slope < -1.0:
            regime_name = f"Backwardation ({net_slope} pts)"
            regime_desc = "Inverted slope: Front elevated / event spike"
            regime_style = "cherry"
        else:
            regime_name = f"Flat Term ({net_slope:+} pts)"
            regime_desc = "Balanced slope across horizons"
            regime_style = "slate"
            
        term_regime = {
            "name": regime_name,
            "slope": net_slope,
            "style": regime_style,
            "description": regime_desc
        }
        
        # Expiration selection for smile analysis
        if expiration and expiration in valid_exps:
            chosen_exp = expiration
        else:
            chosen_exp = valid_exps[0]
            
        smile = analyze_smile_and_skew(t_up, chosen_exp, spot_price, force_refresh=refresh)
        smile_payload = None
        if smile:
            metrics = dict(smile.get('metrics', {}))
            metrics.update(_term_comparison(term_df, chosen_exp))
            smile_payload = {
                "expiration": chosen_exp,
                "fetched_at": smile.get("fetched_at"),
                "dte": smile['dte'],
                "exp_move": round(smile['exp_move'], 2),
                "metrics": metrics,
                "structural_markers": smile.get('structural_markers', {}),
                "strike_iv": smile.get("strike_iv", {}),
                "otm_put_curve": smile.get('otm_put_curve', {}),
                "otm_call_curve": smile.get('otm_call_curve', {}),
                "otm_puts_market": smile.get('otm_puts_market', {}),
                "otm_calls_market": smile.get('otm_calls_market', {}),
            }
            
        expirations_list = [
            {
                "expiration": str(row['Expiration']),
                "dte": int(row['DTE']),
                "atm_iv": round(float(row.get('ATM_IV', 0)), 1),
                "iv_hv_ratio": row.get('IV_HV_Ratio'),
                "exp_move_pct": row.get('Expected_Move_Pct'),
                "exp_move_dollars": row.get('Expected_Move'),
                "spans_earnings": bool(row.get('Spans_Earnings', False)),
                "structure": row.get('Structure', 'Flat'),
                "slope_front": row.get('Slope_Front', 0.0),
                "total_oi": int(row.get('Total_OI', 0)),
                "is_benchmark": bool(row.get('Is_Benchmark', False)),
                "benchmark_tenor": row.get('Benchmark_Tenor', None)
            }
            for row in enriched_chains
        ]

        # Use the same forward IV marks for the manual comparison and the ranking.
        rv_opportunities = []
        n_chains = len(enriched_chains)
        for i in range(n_chains):
            for j in range(i + 1, min(i + 6, n_chains)):
                r1 = enriched_chains[i]
                r2 = enriched_chains[j]
                dte1 = int(r1.get('DTE', 0))
                dte2 = int(r2.get('DTE', 0))
                if dte2 - dte1 < 4:
                    continue
                pair = _forward_pair(r1, r2)
                fwd_mid, fwd_exec = pair["mid_iv"], pair["quote_iv"]
                if fwd_mid is None or fwd_exec is None:
                    continue
                iv1_mid, iv2_mid = r1["Call_Mid_IV"], r2["Call_Mid_IV"]
                c1_b, c1_a = r1["Call_Bid"], r1["Call_Ask"]
                c2_b, c2_a = r2["Call_Bid"], r2["Call_Ask"]
                debit, net_theta = pair["net_debit"], pair["net_theta"]

                if clean_hv is None:
                    continue
                drag = round(fwd_exec - fwd_mid, 1)
                spread_clean = round(fwd_exec - clean_hv, 1) if clean_hv is not None else None
                spread_1y = round(fwd_exec - hv_1y, 1) if hv_1y is not None else None
                ratio_clean = round(fwd_exec / clean_hv, 2) if clean_hv else None
                ratio_1y = round(fwd_exec / hv_1y, 2) if hv_1y else None
                
                net_debit_mid = round(((c2_b + c2_a)/2.0) - ((c1_b + c1_a)/2.0), 2)
                slippage_cost = round(debit - net_debit_mid, 2)
                
                # Check Short Leg elevation: Front leg must be relatively expensive or higher than back leg
                front_is_elevated = (iv1_mid >= clean_hv - 0.5) or (iv1_mid - iv2_mid >= 1.5)
                front_is_near = (dte1 <= 21)
                vol_edge = iv1_mid - fwd_exec
                
                # Prime Trade Criteria:
                # 1. Front leg is elevated (or slopes down steeply to back leg)
                # 2. Forward window is discounted vs Clean HV or 1Y Normal HV
                # 3. Trader earns positive theta carry (front decays faster than back)
                # 4. Front leg is near-term (<= 21 DTE) so decay actually accrues
                # 5. Net debit > 0
                front_strike = r1.get("ATM_Strike")
                same_strike = front_strike is not None and front_strike == r2.get("ATM_Strike")
                discounted = fwd_exec <= clean_hv - 2 or (hv_1y is not None and fwd_exec <= hv_1y - 2)
                is_prime = bool(same_strike and front_is_elevated and discounted and front_is_near
                                and net_theta is not None and net_theta > 0 and debit > 0)

                # Institutional Trade Quality Score:
                # Rewards high spread sold vs bought, high discount vs clean HV, and near-term decay focus
                quality_score = vol_edge + max(0.0, clean_hv - fwd_exec) + (10.0 if dte1 <= 10 else (5.0 if dte1 <= 21 else 0.0))
                
                rv_opportunities.append({
                    'marks': pair,
                    'front_exp': str(r1['Expiration']),
                    'back_exp': str(r2['Expiration']),
                    'dte1': dte1,
                    'dte2': dte2,
                    'window_days': dte2 - dte1,
                    'iv1': iv1_mid,
                    'iv2': iv2_mid,
                    'vol_edge': vol_edge,
                    'fwd_mid': round(fwd_mid, 1),
                    'fwd_exec': round(fwd_exec, 1),
                    'drag': drag,
                    'spread_clean': spread_clean,
                    'spread_1y': spread_1y,
                    'ratio_clean': ratio_clean,
                    'ratio_1y': ratio_1y,
                    'net_debit_exec': debit,
                    'net_debit_mid': net_debit_mid,
                    'slippage_cost': slippage_cost,
                    'net_theta': net_theta,
                    'is_prime': is_prime,
                    'score': quality_score,
                    'strike_front': float(r1.get('ATM_Strike', 0)),
                    'strike_back': float(r2.get('ATM_Strike', 0)),
                    'front_tenor': r1.get('Benchmark_Tenor'),
                    'back_tenor': r2.get('Benchmark_Tenor')
                })
        
        # Sort so prime opportunities with highest trade quality score come first
        rv_opportunities = sorted(rv_opportunities, key=lambda x: (not x['is_prime'], -x['score']))

        issued_at = int(time.time())
        forward_snapshot = _sign_forward_snapshot(t_up, enriched_chains, issued_at)
        marks, intervals = constant_maturity_iv(enriched_chains, include_intervals=True)
        mark30 = marks.get("30", {})
        iv30 = None if mark30.get("variance_warning") else mark30.get("iv")
        history_date = None
        if not df_hist.empty and "Date" in df_hist and "Close" in df_hist:
            close = pd.to_numeric(df_hist["Close"], errors="coerce").iloc[-1]
            if pd.notna(close) and math.isfinite(close) and close > 0:
                history_date = pd.Timestamp(df_hist["Date"].iloc[-1]).date().isoformat()
        # Keep front-expiry IV for the term structure. Only a validated 30-day
        # mark is comparable to a roughly one-month realized-volatility window.
        iv_stats = compare_iv_to_realized_volatility(t_up, current_iv_pct=iv30, df_history=df_hist)
        iv_stats.update(iv_tenor_days=30, current_iv=iv30)
        comparison = _iv_hv_comparison(iv30, clean_hv, history_date)
        history = price_history_rows(df_hist)
        return clean_json({
            "ticker": t_up,
            "freshness": {"source": "yfinance_options_chain", "status": "estimated",
                          "fetched_at": term_df.attrs.get("fetched_at")},
            "price_history": history,
            "price_history_as_of": history[-1][0] if history else None,
            "spot_price": round(spot_price, 2),
            "next_earnings": next_earnings.strftime("%b %d, %Y") if next_earnings else None,
            "clean_hv": clean_hv,
            "hv_1y": hv_1y,
            "hvs": hvs,
            "iv_stats": iv_stats,
            "term_regime": term_regime,
            "term_chains": enriched_chains,
            "constant_maturity_iv": marks,
            "variance_declines": intervals,
            "iv_hv_comparison": comparison,
            "expirations": expirations_list,
            "selected_expiration": chosen_exp,
            "smile": smile_payload,
            "forward_snapshot": forward_snapshot,
            "rv_opportunities": rv_opportunities[:20]
        })
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/options/{ticker}/smile")
def api_options_smile(ticker: str, expiration: str = Query(...), direction: str = Query(None), side: str = Query(None), spot: float = Query(None), refresh: bool = False):
    try:
        t_up = ticker.upper()
        from options_engine import analyze_smile_and_skew
        spot_price = spot
        if spot_price is None or spot_price <= 0:
            import yfinance as yf
            t = yf.Ticker(t_up)
            spot_price = float(t.fast_info.last_price or t.fast_info.previous_close)
                
        smile = analyze_smile_and_skew(t_up, expiration, spot_price, force_refresh=refresh)
        if not smile:
            return {"error": f"Could not construct volatility smile for {expiration}"}
            
        metrics = dict(smile.get('metrics', {}))
        try:
            from options_engine import fetch_term_structure
            term_df, _, _ = fetch_term_structure(t_up)
            metrics.update(_term_comparison(term_df, expiration))
        except Exception:
            metrics.update(_term_comparison(None, expiration))

        return clean_json({
            "ticker": t_up,
            "spot_price": round(spot_price, 2),
            "smile": {
                "expiration": expiration,
                "fetched_at": smile.get("fetched_at"),
                "dte": smile['dte'],
                "exp_move": round(smile['exp_move'], 2),
                "metrics": metrics,
                "structural_markers": smile.get('structural_markers', {}),
                "strike_iv": smile.get("strike_iv", {}),
                "otm_put_curve": smile.get('otm_put_curve', {}),
                "otm_call_curve": smile.get('otm_call_curve', {}),
                "otm_puts_market": smile.get('otm_puts_market', {}),
                "otm_calls_market": smile.get('otm_calls_market', {}),
            }
        })
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/opportunities")
def api_opportunities(refresh: bool = False):
    try:
        from opportunities_engine import _read_cached_opportunities, get_opportunities_data
        if refresh:
            from update_data import refresh_opportunities
            result = refresh_opportunities(include_payload=True)
            payload = result["payload"]
        else:
            payload = _read_cached_opportunities() if os.environ.get("VERCEL") else get_opportunities_data(force_refresh=False)
        if not payload:
            return JSONResponse({"error": "No published opportunities scan is available."}, status_code=503)
        timestamp = payload.get("completed_timestamp") or payload.get("scan_timestamp")
        return {**payload, "freshness": {
            "source": "live_scan" if refresh else "saved_scan", "as_of": datetime.fromtimestamp(timestamp, timezone.utc).isoformat() if timestamp else None,
            "status": "stale" if not timestamp or time.time() - timestamp > 86400 else "current",
        }}
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except Exception as e:
        print(f"[Half Past Nine] Opportunities scan failed: {e}")
        return JSONResponse({"error": "Could not refresh the opportunities scan. The last published scan remains available."}, status_code=503)

@app.get("/api/preview/history/{ticker}")
def api_preview_history(ticker: str):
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


_LEADER_SECONDARY_CLASS = {
    "GOOG": "GOOGL",
    "BRK-A": "BRK-B",
    "FOX": "FOXA",
    "NWS": "NWSA",
    "HEI-A": "HEI",
    "LEN-B": "LEN",
    "BF-A": "BF-B",
}


def _finite_float(value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _exchange_label(raw: str) -> str:
    code = str(raw or "").upper()
    if code in {"NMS", "NGM", "NCM"}:
        return "NASDAQ"
    if code in {"NYQ", "ASE", "PCX"}:
        return "NYSE"
    return code or "US"


@app.get("/api/market-cap-leaders")
def api_market_cap_leaders(force: bool = False):
    now = time.time()
    cached = _CACHE.get("market_cap_leaders")
    if not force and cached and now - _CACHE.get("market_cap_leaders_time", 0) < 300:
        return cached
    try:
        import yfinance as yf

        query = yf.EquityQuery("and", [
            yf.EquityQuery("eq", ["region", "us"]),
            yf.EquityQuery("is-in", ["exchange", "NMS", "NYQ"]),
            yf.EquityQuery("gt", ["intradaymarketcap", 10_000_000_000]),
        ])
        response = yf.screen(query, sortField="intradaymarketcap", sortAsc=False, size=140)
        quotes = response.get("quotes") or []
    except Exception as exc:
        if cached:
            return {**cached, "stale": True, "warning": "Live screener unavailable; showing cached rankings."}
        return JSONResponse({"error": f"Unable to load market cap leaders: {exc}"}, status_code=503)

    seen_symbols = set()
    quotes = sorted(quotes, key=lambda q: _finite_float(q.get("marketCap")) or 0, reverse=True)
    rows = []
    primary_count = 0
    for item in quotes:
        symbol = str(item.get("symbol") or "").upper().strip()
        if not symbol or symbol in seen_symbols:
            continue
        if item.get("quoteType") not in (None, "EQUITY") or re.search(r"-P[A-Z]*$", symbol):
            continue
        market_cap = _finite_float(item.get("marketCap"))
        price = _finite_float(item.get("regularMarketPrice"))
        if not market_cap or market_cap <= 0 or not price or price <= 0:
            continue

        seen_symbols.add(symbol)
        full_name = str(item.get("shortName") or item.get("longName") or item.get("displayName") or symbol).strip()
        name = str(item.get("displayName") or full_name).strip()
        secondary_class = symbol in _LEADER_SECONDARY_CLASS
        quote_time = _finite_float(item.get("regularMarketTime"))
        quoted_at = None
        if quote_time and 0 < quote_time < 253402300800:
            quoted_at = datetime.fromtimestamp(quote_time, timezone.utc).isoformat()

        pct_1d = _finite_float(item.get("regularMarketChangePercent"))
        pct_52w = _finite_float(item.get("fiftyTwoWeekChangePercent"))
        mcap_gain_1d = (
            market_cap * (pct_1d / (100.0 + pct_1d))
            if pct_1d is not None and (100.0 + pct_1d) > 0
            else None
        )
        mcap_gain_52w = (
            market_cap * (pct_52w / (100.0 + pct_52w))
            if pct_52w is not None and (100.0 + pct_52w) > 0
            else None
        )
        trailing_pe = _finite_float(item.get("trailingPE"))
        forward_pe = _finite_float(item.get("forwardPE"))
        eps_ttm = _finite_float(item.get("epsTrailingTwelveMonths"))
        eps_fwd = _finite_float(item.get("epsForward"))
        if trailing_pe is not None and trailing_pe > 0:
            implied_earnings = market_cap / trailing_pe
        elif eps_ttm is not None:
            implied_earnings = eps_ttm * (market_cap / price)
        else:
            implied_earnings = None

        price_to_book = _finite_float(item.get("priceToBook"))
        d50 = _finite_float(item.get("fiftyDayAverageChangePercent"))
        d200 = _finite_float(item.get("twoHundredDayAverageChangePercent"))
        dd_high = _finite_float(item.get("fiftyTwoWeekHighChangePercent"))
        vol_now = _finite_float(item.get("regularMarketVolume"))
        vol_avg = _finite_float(item.get("averageDailyVolume3Month"))
        rvol = (vol_now / vol_avg) if (vol_now is not None and vol_avg and vol_avg > 0) else None
        fwd_eps_growth_pct = (
            ((eps_fwd / eps_ttm) - 1.0) * 100.0
            if (eps_fwd is not None and eps_ttm is not None and eps_ttm > 0)
            else None
        )

        rows.append({
            "symbol": symbol,
            "name": name,
            "full_name": full_name,
            "exchange": _exchange_label(item.get("exchange")),
            "price": price,
            "change_1d_pct": pct_1d,
            "change_52w_pct": pct_52w,
            "market_cap": market_cap,
            "mcap_gain_1d": mcap_gain_1d,
            "mcap_gain_52w": mcap_gain_52w,
            "trailing_pe": trailing_pe,
            "forward_pe": forward_pe,
            "eps_ttm": eps_ttm,
            "implied_earnings": implied_earnings,
            "price_to_book": price_to_book,
            "dist_50dma_pct": d50 * 100.0 if d50 is not None else None,
            "dist_200dma_pct": d200 * 100.0 if d200 is not None else None,
            "dd_52w_high_pct": dd_high * 100.0 if dd_high is not None else None,
            "rvol": rvol,
            "fwd_eps_growth_pct": fwd_eps_growth_pct,
            "analyst_rating": item.get("averageAnalystRating"),
            "secondary_class": secondary_class,
            "quoted_at": quoted_at,
        })
        if not secondary_class:
            primary_count += 1
        if primary_count >= 100 and len(rows) >= 100:
            break

    if not rows:
        if cached:
            return {**cached, "stale": True, "warning": "Live screener returned no eligible equities; showing cached rankings."}
        return JSONResponse({"error": "No eligible market cap leaders returned."}, status_code=503)

    payload = clean_json({
        "leaders": rows,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source": "yfinance_screener",
        "total_universe": response.get("total"),
    })
    _CACHE["market_cap_leaders"] = payload
    _CACHE["market_cap_leaders_time"] = now
    return payload


@app.get("/", response_class=HTMLResponse)
def index_page():
    index_file = os.path.join(ROOT_DIR, "public", "index.html")
    if os.path.isfile(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse('Dashboard index not found.', status_code=404)

