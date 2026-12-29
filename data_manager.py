import os
import glob
import re
from functools import lru_cache
from contextvars import ContextVar
from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yf
from exchange_calendars import get_calendar
from market_publication import history_path, publish_market, read_publication
try:
    cache_dir = "/tmp" if (os.path.exists("/tmp") or os.name != "nt") else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        pass
    if hasattr(yf, "cache") and hasattr(yf.cache, "set_cache_location"):
        yf.cache.set_cache_location(cache_dir)
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(cache_dir)
except Exception:
    pass
from datetime import datetime

RAW_CSV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_csv")
PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
try:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
except Exception:
    PROCESSED_DIR = os.path.join("/tmp", "processed_data")
    try:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
    except Exception:
        pass

MAG_7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]
INDEXES = ["SPY", "QQQ", "DIA", "IWM", "RSP"]
SECTORS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC", "XBI", "SMH"]
MACRO_ASSETS = ["GLD", "USO", "TLT", "IBIT"]
SYNTHETIC_RATIO_PAIRS = {"SPY_RSP": ("SPY", "RSP"), "QQQ_RSP": ("QQQ", "RSP"), "IWM_QQQ": ("IWM", "QQQ")}

# Fast in-memory cache for serverless environments (e.g. Vercel read-only containers)
_IN_MEMORY_TICKER_DATA: dict[str, pd.DataFrame] = {}
market_read_version = ContextVar("market_read_version", default=None)


def current_publication():
    version = market_read_version.get()
    return read_publication(Path(PROCESSED_DIR)) if version is None else version

# Map ticker to filename pattern in raw_csv: <ticker_lower>_us_d.csv
def ticker_to_filename(ticker: str) -> str:
    return os.path.join(RAW_CSV_DIR, f"{ticker.lower()}_us_d.csv")

def filename_to_ticker(filepath: str) -> str:
    base = os.path.basename(filepath)
    return base.replace("_us_d.csv", "").upper()

def get_available_tickers() -> list[str]:
    files = glob.glob(os.path.join(RAW_CSV_DIR, "*_us_d.csv"))
    disk_tickers = [filename_to_ticker(f) for f in files]
    all_tickers = set(disk_tickers) | set(_IN_MEMORY_TICKER_DATA.keys())
    return sorted(list(all_tickers))

def load_ticker_data(ticker: str) -> pd.DataFrame:
    """Load daily OHLCV dataframe for a given ticker from in-memory cache, /tmp, or raw_csv."""
    ticker_up = ticker.upper()
    ticker_clean = ticker_up.replace('/', '_')
    if ticker_clean in {"SPY_RSP", "QQQ_RSP", "IWM_QQQ"} or re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", ticker_clean):
        manifest = current_publication()
        if manifest:
            name = ticker_clean.lower() + (".csv" if "_" in ticker_clean else "_us_d.csv")
            published = history_path(Path(PROCESSED_DIR), manifest, name)
            if published.is_file():
                return pd.read_csv(published, parse_dates=["Date"])
    if ticker_up in _IN_MEMORY_TICKER_DATA:
        df = _IN_MEMORY_TICKER_DATA[ticker_up].copy()
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        return df
    if ticker_clean in _IN_MEMORY_TICKER_DATA:
        df = _IN_MEMORY_TICKER_DATA[ticker_clean].copy()
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        return df

    # Check /tmp first if it exists
    tmp_path = os.path.join("/tmp", "raw_csv", f"{ticker.lower()}_us_d.csv")
    if os.path.exists(tmp_path):
        try:
            df = pd.read_csv(tmp_path)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.sort_values("Date").reset_index(drop=True)
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                return df
        except Exception:
            pass

    filepath = ticker_to_filename(ticker)
    if not os.path.exists(filepath):
        # Check if it's a synthetic pair
        synthetic_path = os.path.join(PROCESSED_DIR, f"{ticker.lower().replace('/', '_')}.csv")
        if not os.path.exists(synthetic_path):
            bundle_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data", f"{ticker.lower().replace('/', '_')}.csv")
            if os.path.exists(bundle_path):
                synthetic_path = bundle_path
        if os.path.exists(synthetic_path):
            try:
                df = pd.read_csv(synthetic_path)
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"])
                    return df.sort_values("Date").reset_index(drop=True)
            except Exception:
                pass
        return pd.DataFrame()

    try:
        df = pd.read_csv(filepath)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.sort_values("Date").reset_index(drop=True)
            # Ensure numeric types
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_BASIS = "yfinance_auto_adjusted"


@lru_cache(maxsize=1)
def equity_calendar():
    return get_calendar("XNYS", start="1950-01-01", end="2100-01-01")


def last_completed_session(now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    calendar = equity_calendar()
    session = calendar.date_to_session(now.tz_convert("America/New_York").date(), direction="previous")
    if now < calendar.session_close(session) + pd.Timedelta(minutes=20):
        session = calendar.previous_session(session)
    return session


def latest_available_session(now=None):
    """Return today's NYSE session once the market has opened, else the last completed session."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    calendar = equity_calendar()
    ny_date = now.tz_convert("America/New_York").date()
    today_session = calendar.date_to_session(ny_date, direction="previous")
    if today_session.date() == ny_date and now >= calendar.session_open(today_session):
        return today_session
    return last_completed_session(now)


def extract_yahoo_bars(download, ticker):
    if isinstance(download.columns, pd.MultiIndex):
        level = next((i for i in range(download.columns.nlevels) if ticker in download.columns.get_level_values(i)), None)
        download = download.xs(ticker, axis=1, level=level) if level is not None else pd.DataFrame()
    if download.empty or not set(PRICE_COLUMNS).issubset(download.columns):
        raise ValueError("Provider returned no complete OHLCV columns")
    bars = download[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
    bars = bars.rename_axis("Date").reset_index()
    bars["Date"] = pd.to_datetime(bars["Date"]).dt.tz_localize(None).dt.normalize()
    return bars


def _extract_intraday_daily_bar(download, ticker, session):
    """Aggregate intraday bars for `session` into a single daily OHLCV DataFrame row."""
    if download is None or download.empty:
        return pd.DataFrame()
    frame = download
    if isinstance(frame.columns, pd.MultiIndex):
        level = next((i for i in range(frame.columns.nlevels) if ticker in frame.columns.get_level_values(i)), None)
        frame = frame.xs(ticker, axis=1, level=level) if level is not None else pd.DataFrame()
    if frame.empty or not set(PRICE_COLUMNS).issubset(frame.columns):
        return pd.DataFrame()
    idx = pd.to_datetime(frame.index)
    if idx.tz is None:
        idx = idx.tz_localize("America/New_York")
    else:
        idx = idx.tz_convert("America/New_York")
    day_rows = frame[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    day_rows = day_rows.loc[idx.date == session.date()].dropna(subset=["Open", "High", "Low", "Close"])
    if day_rows.empty:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Date": pd.Timestamp(session).tz_localize(None).normalize(),
        "Open": float(day_rows["Open"].iloc[0]),
        "High": float(day_rows["High"].max()),
        "Low": float(day_rows["Low"].min()),
        "Close": float(day_rows["Close"].iloc[-1]),
        "Volume": float(day_rows["Volume"].fillna(0).sum()),
    }])


def validate_daily_bars(bars, completed_session, first_session=None):
    bars = bars.loc[bars["Date"] <= completed_session].sort_values("Date").reset_index(drop=True)
    if bars.empty or bars["Date"].duplicated().any():
        raise ValueError("No completed daily bars or duplicate sessions")
    calendar = equity_calendar()
    actual = pd.DatetimeIndex(bars["Date"])
    # The calendar includes some historical exchange holidays before 1970 as sessions.
    # Preserve valid older provider bars, but require uninterrupted coverage from 1970 onward.
    continuity_start = max(first_session if first_session is not None else actual[0], pd.Timestamp("1970-01-01"))
    missing = (calendar.sessions_in_range(continuity_start, completed_session).difference(actual)
               if continuity_start <= completed_session else pd.DatetimeIndex([]))
    if actual[-1] != completed_session or len(missing) or len(actual.difference(calendar.sessions_in_range(actual[0], completed_session))):
        raise ValueError("Provider history has missing or unexpected market sessions")
    values = bars[PRICE_COLUMNS]
    bar_max = values[["Open", "Low", "Close"]].max(axis=1)
    bar_min = values[["Open", "High", "Close"]].min(axis=1)
    ohlc_tol = 1e-12
    if (not np.isfinite(values.to_numpy()).all() or (values["Volume"] < 0).any()
            or (values[PRICE_COLUMNS[:4]] <= 0).any().any()
            or (values["High"] < bar_max * (1 - ohlc_tol)).any()
            or (values["Low"] > bar_min * (1 + ohlc_tol)).any()):
        raise ValueError("Provider history contains invalid OHLCV bars")
    bars["High"] = np.maximum(bars["High"], bar_max)
    bars["Low"] = np.minimum(bars["Low"], bar_min)
    return bars


def sync_tickers_batch(tickers: list[str] = None, force: bool = True) -> list[dict]:
    """Validate adjusted series and publish one complete, versioned market dataset."""
    if tickers is None:
        tickers = MAG_7 + INDEXES + SECTORS + MACRO_ASSETS + [
            ticker for ticker in get_available_tickers() if re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", ticker)
        ]
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        return []
    runtime = Path(PROCESSED_DIR)
    previous = read_publication(runtime)
    completed_session = last_completed_session()
    target_session = latest_available_session()
    assets = dict(previous.get("assets", {}))
    requested = set(tickers)
    needed = requested.copy()
    if previous.get("files"):
        for legs in SYNTHETIC_RATIO_PAIRS.values():
            if requested.intersection(legs):
                needed.update(legs)
    else:
        # A legacy ZIP must be migrated in full before retiring its pointer.
        needed.update(assets)
    histories = {ticker: load_ticker_data(ticker) for ticker in needed}
    incremental = [t for t in tickers if not histories[t].empty and assets.get(t, {}).get("price_basis") == PRICE_BASIS]
    full = [t for t in tickers if t not in incremental]
    start = min((histories[t]["Date"].iloc[-1] for t in incremental), default=completed_session) - pd.Timedelta(days=10)
    settings = {"auto_adjust": True, "progress": False, "timeout": 15}
    recent_download = yf.download(incremental, start=start.date(), **settings) if incremental else pd.DataFrame()
    full_download = yf.download(full, period="max", **settings) if full else pd.DataFrame()
    intraday_download = pd.DataFrame()
    if 0 <= (target_session - completed_session).days <= 4:
        missing_today = []
        for ticker in tickers:
            dl = recent_download if ticker in incremental else full_download
            try:
                extracted = extract_yahoo_bars(dl, ticker)
                has_target = (extracted["Date"] == target_session).any()
            except ValueError:
                has_target = False
            if not has_target:
                missing_today.append(ticker)
        if missing_today:
            intraday_download = yf.download(missing_today, period="2d", interval="5m", **settings)

    def _merge_intraday_bar(bars, ticker):
        if intraday_download.empty or (bars["Date"] == target_session).any():
            return bars
        intraday_row = _extract_intraday_daily_bar(intraday_download, ticker, target_session)
        if intraday_row.empty:
            return bars
        return pd.concat([bars, intraday_row], ignore_index=True).sort_values("Date").reset_index(drop=True)

    results = []
    for ticker in tickers:
        old = histories[ticker]
        try:
            if ticker in incremental:
                bars = _merge_intraday_bar(extract_yahoo_bars(recent_download, ticker), ticker)
                old_close = old.set_index("Date")["Close"]
                new_close = bars.set_index("Date")["Close"]
                overlap = old_close.index.intersection(new_close.index)
                completed_overlap = overlap[overlap <= completed_session]
                if len(completed_overlap) and np.allclose(old_close.loc[completed_overlap], new_close.loc[completed_overlap], rtol=0.000001):
                    bar_session = target_session if (target_session > completed_session and (bars["Date"] == target_session).any()) else completed_session
                    if not (bars["Date"] == bar_session).any():
                        raise ValueError("Provider history has missing or unexpected market sessions")
                    # Retain previously validated closes omitted from a later incremental response.
                    # A saved forming bar must be replaced by the provider before it can become a close.
                    retained = old.loc[~old["Date"].isin(bars["Date"])].copy()
                    if assets[ticker].get("intraday"):
                        retained = retained.loc[retained["Date"] != old["Date"].iloc[-1]]
                    bars = validate_daily_bars(pd.concat([retained, bars], ignore_index=True), bar_session)
                else:
                    revised = yf.download([ticker], period="max", **settings)
                    rev_bars = _merge_intraday_bar(extract_yahoo_bars(revised, ticker), ticker)
                    bar_session = target_session if (target_session > completed_session and (rev_bars["Date"] == target_session).any()) else completed_session
                    bars = validate_daily_bars(rev_bars, bar_session)
            else:
                raw_bars = _merge_intraday_bar(extract_yahoo_bars(full_download, ticker), ticker)
                bar_session = target_session if (target_session > completed_session and (raw_bars["Date"] == target_session).any()) else completed_session
                bars = validate_daily_bars(raw_bars, bar_session)
            histories[ticker] = bars
            as_of_ts = bars["Date"].iloc[-1]
            as_of = as_of_ts.date().isoformat()
            assets[ticker] = {
                "as_of": as_of,
                "source": "yfinance",
                "price_basis": PRICE_BASIS,
                "intraday": bool(as_of_ts > completed_session),
            }
            results.append({"ticker": ticker, "status": "updated", "last_date": as_of,
                            "added_rows": len(bars) if old.empty else int((bars["Date"] > old["Date"].iloc[-1]).sum())})
        except (KeyError, ValueError) as exc:
            if not old.empty:
                assets[ticker] = {**assets.get(ticker, {"source": "legacy_csv", "as_of": old["Date"].iloc[-1].date().isoformat()}),
                                  "refresh_error": str(exc)}
            results.append({"ticker": ticker, "status": "error", "error": str(exc)})

    if any(result["status"] == "updated" for result in results):
        files = {
            f"{ticker.lower()}_us_d.csv": frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
            for ticker, frame in histories.items() if not frame.empty and (ticker in requested or not previous.get("files"))
        }
        adjusted = {ticker: frame for ticker, frame in histories.items()
                    if assets.get(ticker, {}).get("price_basis") == PRICE_BASIS}
        files.update(generate_synthetic_ratios(adjusted))
        for ratio in ("SPY_RSP", "QQQ_RSP", "IWM_QQQ"):
            name = f"{ratio.lower()}.csv"
            if name not in files and name not in previous.get("files", {}):
                saved = load_ticker_data(ratio)
                if not saved.empty:
                    files[name] = saved.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
        published_session = max(
            (pd.Timestamp(a["as_of"]) for a in assets.values() if a.get("as_of")),
            default=completed_session,
        ).date().isoformat()
        publish_market(runtime, files, assets, published_session, previous)
    return results


def update_single_ticker(ticker: str, force: bool = False) -> dict:
    """Fetch incremental daily updates from yfinance and append to CSV."""
    filepath = ticker_to_filename(ticker)
    if not os.path.exists(filepath):
        # Brand new download
        try:
            df_new = yf.download(ticker, period="max", progress=False)
            if df_new.empty:
                return {"ticker": ticker, "status": "empty", "added_rows": 0}
            if isinstance(df_new.columns, pd.MultiIndex):
                df_new.columns = [c[0] for c in df_new.columns]
            df_new = df_new.reset_index()
            df_new["Date"] = pd.to_datetime(df_new["Date"]).dt.strftime("%Y-%m-%d")
            cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
            df_new = df_new[[c for c in cols if c in df_new.columns]]
            df_new.to_csv(filepath, index=False)
            return {"ticker": ticker, "status": "created", "added_rows": len(df_new)}
        except Exception as e:
            return {"ticker": ticker, "status": "error", "error": str(e), "added_rows": 0}

    # Load existing to find last date
    df_existing = pd.read_csv(filepath)
    if df_existing.empty or "Date" not in df_existing.columns:
        last_date_str = "2000-01-01"
    else:
        last_date_str = str(df_existing["Date"].iloc[-1]).split()[0]

    last_date = pd.to_datetime(last_date_str).date()
    today = datetime.now().date()

    if not force and last_date >= today:
        return {"ticker": ticker, "status": "up_to_date", "added_rows": 0, "last_date": last_date_str}

    # Download from last_date forward (with lookback to handle splits & refresh recent bars)
    try:
        lookback_days = 5 if force else 2
        start_date = (pd.to_datetime(last_date) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        df_new = yf.download(ticker, start=start_date, progress=False)
        if df_new.empty:
            return {"ticker": ticker, "status": "up_to_date", "added_rows": 0, "last_date": last_date_str}

        if isinstance(df_new.columns, pd.MultiIndex):
            df_new.columns = [c[0] for c in df_new.columns]
        df_new = df_new.reset_index()
        df_new["Date"] = pd.to_datetime(df_new["Date"]).dt.strftime("%Y-%m-%d")

        cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        df_new = df_new[[c for c in cols if c in df_new.columns]]

        # Merge existing with new by replacing overlapping dates with fresh prices
        df_existing["Date"] = pd.to_datetime(df_existing["Date"]).dt.strftime("%Y-%m-%d")
        new_dates = set(df_new["Date"])
        df_kept = df_existing[~df_existing["Date"].isin(new_dates)]
        df_combined = pd.concat([df_kept, df_new], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        df_combined.to_csv(filepath, index=False)

        new_last_date = str(df_combined["Date"].iloc[-1])
        added_count = len(df_combined) - len(df_existing)
        return {"ticker": ticker, "status": "updated", "added_rows": max(0, added_count), "last_date": new_last_date}
    except Exception as e:
        return {"ticker": ticker, "status": "error", "error": str(e), "added_rows": 0}


def update_all_tickers(tickers: list[str] = None, progress_callback=None, force: bool = False) -> list[dict]:
    """Updates all specified tickers (or all available CSVs) incrementally."""
    if tickers is None:
        # Prioritize Mag 7, Indexes, Sectors, Macro Assets first, then any other files in raw_csv
        all_available = get_available_tickers()
        priority = MAG_7 + INDEXES + SECTORS + MACRO_ASSETS
        seen = set(priority)
        tickers = priority + [t for t in all_available if t not in seen]

    results = []
    total = len(tickers)
    for idx, ticker in enumerate(tickers):
        res = update_single_ticker(ticker, force=force)
        results.append(res)
        if progress_callback:
            progress_callback(idx + 1, total, ticker, res)

    # After updating tickers, compute synthetic ratios
    generate_synthetic_ratios()
    return results

def synthetic_ratio_frame(df_num, df_den):
    """Calculate a price ratio from matching sessions in two price histories."""
    if df_num.empty or df_den.empty:
        return pd.DataFrame()
    numerator = df_num[["Date", "Close", "Volume"]].rename(columns={"Close": "Num_Close", "Volume": "Num_Volume"}).copy()
    denominator = df_den[["Date", "Close", "Volume"]].rename(columns={"Close": "Den_Close", "Volume": "Den_Volume"}).copy()
    numerator["Date"] = pd.to_datetime(numerator["Date"])
    denominator["Date"] = pd.to_datetime(denominator["Date"])
    merged = numerator.merge(denominator, on="Date", how="inner").sort_values("Date")
    merged = merged.loc[np.isfinite(merged["Num_Close"]) & np.isfinite(merged["Den_Close"]) &
                        (merged["Num_Close"] > 0) & (merged["Den_Close"] > 0)]
    if merged.empty:
        return pd.DataFrame()
    ratio = merged["Num_Close"] / merged["Den_Close"]
    return pd.DataFrame({"Date": merged["Date"], "Open": ratio, "High": ratio, "Low": ratio,
                         "Close": ratio, "Volume": (merged["Num_Volume"] + merged["Den_Volume"]) / 2}).reset_index(drop=True)


def generate_synthetic_ratios(histories=None):
    """Generates synthetic ratio series: SPY/RSP, QQQ/RSP, IWM/QQQ."""
    files = {}
    for ratio_name, (num, den) in SYNTHETIC_RATIO_PAIRS.items():
        try:
            df_num = load_ticker_data(num) if histories is None else histories.get(num, pd.DataFrame())
            df_den = load_ticker_data(den) if histories is None else histories.get(den, pd.DataFrame())
            ratio_df = synthetic_ratio_frame(df_num, df_den)
            if ratio_df.empty:
                continue
            if histories is not None:
                files[f"{ratio_name.lower()}.csv"] = ratio_df.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
                continue
            _IN_MEMORY_TICKER_DATA[ratio_name] = ratio_df
            _IN_MEMORY_TICKER_DATA[ratio_name.lower()] = ratio_df
            _IN_MEMORY_TICKER_DATA[ratio_name.replace("_", "/")] = ratio_df

            out_path = os.path.join(PROCESSED_DIR, f"{ratio_name.lower()}.csv")
            try:
                save_df = ratio_df.copy()
                save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
                save_df.to_csv(out_path, index=False)
            except Exception:
                try:
                    tmp_out = os.path.join("/tmp", "processed_data", f"{ratio_name.lower()}.csv")
                    os.makedirs(os.path.dirname(tmp_out), exist_ok=True)
                    save_df = ratio_df.copy()
                    save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
                    save_df.to_csv(tmp_out, index=False)
                except Exception:
                    pass
        except Exception:
            continue
    return files
