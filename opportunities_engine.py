import json
import os
import threading
import time
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import data_manager
from data_manager import load_ticker_data
from durable_storage import write_atomic
from options_engine import compare_iv_to_realized_volatility, compute_realized_volatilities, constant_maturity_iv, fetch_term_structure, volatility_history

DEFAULT_UNIVERSE = [
    # Benchmark Indexes & Macro ETFs (Apex Options Volume)
    'SPY', 'QQQ', 'IWM', 'DIA', 'GLD', 'SLV', 'GDX', 'TLT', 'HYG', 'USO', 'IBIT', 'FXI', 'XBI', 'SMH',
    # Major Sector ETFs
    'XLF', 'XLE', 'XLK', 'XLI', 'XLY', 'XLP', 'XLU', 'XLV', 'XLB', 'XLC',
    # Mega-Cap Tech (Mag 7) & High-Beta Semis
    'AAPL', 'MSFT', 'AMZN', 'NVDA', 'GOOGL', 'META', 'TSLA',
    'AMD', 'AVGO', 'MU', 'INTC', 'QCOM', 'TSM', 'ARM',
    # High-Beta Crypto & Software Momentum
    'MSTR', 'COIN', 'MARA', 'PLTR', 'HOOD', 'NFLX', 'CRM', 'ORCL', 'SNOW',
    # High-Volume Blue Chips, Financials, Industrials & Energy
    'JPM', 'BAC', 'GS', 'BA', 'CAT', 'DIS', 'XOM', 'CVX', 'LLY'
]

OPPORTUNITIES_FILE = Path(data_manager.PROCESSED_DIR) / "opportunities.json"
BASE_PROCESSED_FILE = Path(__file__).resolve().parent / "processed_data" / "opportunities.json"


def _opportunities_file():
    return Path(data_manager.PROCESSED_DIR) / "opportunities.json"


def _low_contract(percentile):
    return bool(percentile is not None and np.isfinite(percentile) and 0 <= percentile <= 50)


def _horizon(days):
    if days < 60:
        return None, None
    if days <= 125:
        return "3M", "60–125D"
    if days <= 235:
        return "6M", "126–235D"
    if days < 365:
        return "LONG", "236–364D"
    return "LEAP", "1Y+ (365D+)"


def _category(ratio, percentile, spread):
    discount = ratio < 1
    low = _low_contract(percentile)
    if discount and low:
        kind, badge, tone = 'double_edge', 'Half Past Nine Prime', 'mint'
        reason = 'Expiry IV below clean HV and at or below the 50th RV percentile'
    elif discount:
        kind, badge, tone = 'relative_discount', 'Relative Discount', 'mint'
        reason = 'Expiry IV below 30-session clean HV'
    elif low:
        kind, badge, tone = 'low_vol', 'Low IV vs. RV', 'sky'
        reason = 'Expiry IV at or below the 50th RV percentile'
    elif spread < 0:
        kind, badge, tone = 'term_inversion', 'Term Inversion', 'amber'
        reason = 'Expiry IV below front IV'
    else:
        kind, badge, tone = 'fair_value', 'Other', 'slate'
        reason = 'No discount, low percentile or inversion'
    return dict(opportunity_type=kind, type_badge=badge, tier_tone=tone,
                edge_tier=badge, recommended_strategy=reason)


def _scan_single_ticker(ticker, *, marks=None, coverage=None, force_refresh=False):
    """Scans a single ticker across expirations for volatility discounts and mispricings."""
    try:
        df_hist = volatility_history(load_ticker_data(ticker), ticker)
        if df_hist.empty:
            return ticker, []
        hvs = compute_realized_volatilities(df_hist)
        clean_hv = hvs.get('HV_30_clean')
        hv_1y = hvs.get('HV_252', hvs.get('HV_1Y'))
        if clean_hv is None or not np.isfinite(clean_hv) or clean_hv <= 0:
            return ticker, []
        if hv_1y is not None and (not np.isfinite(hv_1y) or hv_1y < 0):
            hv_1y = None

        term_df, spot_price, next_earnings = fetch_term_structure(ticker, hvs_dict=hvs, hv_benchmark=clean_hv, force_refresh=force_refresh)
        if term_df is None or term_df.empty or spot_price is None:
            return ticker, []

        if marks is not None:
            marks.update(constant_maturity_iv(term_df.to_dict("records")))
        price_history_as_of = pd.Timestamp(df_hist["Date"].iloc[-1]).date().isoformat() if "Date" in df_hist else None
        options_fetched_at = term_df.attrs.get("fetched_at")

        term_df = term_df.sort_values(['DTE', 'Expiration']).drop_duplicates('Expiration')
        front_iv = float(term_df['ATM_IV'].iloc[0])
        if not np.isfinite(front_iv) or front_iv <= 0:
            return ticker, []
        front_dte = int(term_df['DTE'].iloc[0])
        iv_stats = compare_iv_to_realized_volatility(ticker, current_iv_pct=front_iv, df_history=df_hist)
        front_iv_pct = iv_stats['iv_vs_rv_percentile']
        front_iv_rank = iv_stats['iv_vs_rv_range_position']
        vol_regime = iv_stats.get('vol_regime', 'Neutral Volatility')

        ticker_opps = []
        for _, row in term_df.iterrows():
            dte = int(row['DTE'])
            exp = str(row['Expiration'])
            atm_iv = float(row['ATM_IV'])
            oi = int(row.get('Total_OI', 0)) if pd.notna(row.get('Total_OI')) else 0
            vol = int(row.get('Total_Volume', 0)) if pd.notna(row.get('Total_Volume')) else 0
            spans_earnings = bool(row.get('Spans_Earnings', False))

            horizon_code, tenor = _horizon(dte)
            if not tenor or dte <= front_dte or not np.isfinite(atm_iv) or atm_iv <= 0:
                continue

            # Aggregate expiry activity cannot establish individual strike liquidity.
            if oi < 50:
                continue

            spread_clean = round(atm_iv - clean_hv, 2)
            spread_1y = round(atm_iv - hv_1y, 2) if hv_1y is not None else None
            ratio_clean = atm_iv / clean_hv
            ratio_1y = round(atm_iv / hv_1y, 4) if hv_1y else None
            term_spread = round(atm_iv - front_iv, 2)

            contract_iv_stats = compare_iv_to_realized_volatility(ticker, current_iv_pct=atm_iv, df_history=df_hist)
            contract_iv_pct = contract_iv_stats['iv_vs_rv_percentile']
            contract_iv_rank = contract_iv_stats['iv_vs_rv_range_position']

            # Reward IV below historical realized vol alongside relative discounts, inversion, and open interest.
            discount_pts = max(0.0, clean_hv - atm_iv)
            inversion_pts = max(0.0, front_iv - atm_iv)
            score_components = {
                "IV/HV ratio": (1.15 - ratio_clean) * 45.0,
                "IV discount": discount_pts * 1.5,
                "Term inversion": inversion_pts,
                "IV vs. RV percentile": (100.0 - contract_iv_pct) * 0.20 if contract_iv_pct is not None else 0.0,
                "Expiry open interest": min(float(np.log10(max(oi, 10.0))) * 2.0, 10.0),
            }
            edge_score = sum(score_components.values())

            ticker_opps.append({
                "ticker": ticker,
                "price_history_as_of": price_history_as_of,
                "options_fetched_at": options_fetched_at,
                "spot_price": round(spot_price, 2),
                "horizon": tenor,
                "horizon_code": horizon_code,
                "expiration": exp,
                "dte": dte,
                "atm_iv": round(atm_iv, 2),
                "front_iv": round(front_iv, 2),
                "front_dte": front_dte,
                "front_expiration": str(term_df.iloc[0]['Expiration']),
                "front_close_epoch": int(term_df.iloc[0]['Close_Epoch']) if pd.notna(term_df.iloc[0].get('Close_Epoch')) else None,
                "close_epoch": int(row['Close_Epoch']) if pd.notna(row.get('Close_Epoch')) else None,
                "atm_strike": float(row['ATM_Strike']) if pd.notna(row.get('ATM_Strike')) else None,
                "front_atm_strike": float(term_df.iloc[0]['ATM_Strike']) if pd.notna(term_df.iloc[0].get('ATM_Strike')) else None,
                "term_spread": term_spread,
                "clean_hv": round(clean_hv, 2),
                "hv_1y": round(hv_1y, 2) if hv_1y is not None else None,
                "vrp_clean": spread_clean,
                "vrp_1y": spread_1y,
                "ratio_clean": ratio_clean,
                "ratio_1y": ratio_1y,
                "front_iv_vs_rv_percentile": front_iv_pct,
                "contract_iv_vs_rv_percentile": contract_iv_pct,
                "front_iv_percentile": front_iv_pct,
                "front_iv_rank": front_iv_rank,
                "contract_iv_percentile": contract_iv_pct,
                "contract_iv_rank": contract_iv_rank,
                "iv_percentile": front_iv_pct,
                "iv_rank": front_iv_rank,
                "vol_regime": vol_regime,
                "total_oi": oi,
                "total_vol": vol,
                "spans_earnings": spans_earnings,
                "next_earnings": next_earnings.date().isoformat() if next_earnings is not None else None,
                "atm_quotes": row.get("ATM_Quote_Details") or {},
                "score_components": {label: round(value, 2) for label, value in score_components.items()},
                "edge_score": round(edge_score, 1),
                **_category(ratio_clean, contract_iv_pct, term_spread)
            })
        if coverage is not None:
            coverage.update({"options_fetched_at": options_fetched_at, "price_history_as_of": price_history_as_of})
        return ticker, ticker_opps
    except Exception as e:
        print(f"[Opportunities Engine] Error scanning {ticker}: {e}")
        return ticker, []

def _summarize(opportunities, ticker_biases):
    """Classify saved rows and new scans with the same thresholds."""
    opportunities.sort(key=lambda x: (x['ratio_clean'], -x['total_oi'], x['ticker'], x['expiration']))

    # Top Highlights across horizons and term structures
    top_leaps = [o for o in opportunities if o['horizon_code'] == 'LEAP'][:3]
    top_6m = [o for o in opportunities if o['horizon_code'] == '6M'][:3]
    top_3m = [o for o in opportunities if o['horizon_code'] == '3M'][:3]
    top_inversion = sorted([o for o in opportunities if o['term_spread'] < 0], key=lambda x: (x['term_spread'], x['ratio_clean']))[:3]

    relative_discount_count = sum(1 for o in opportunities if o['ratio_clean'] < 1.0)
    inverted_count = sum(1 for o in opportunities if o['term_spread'] < 0)
    low_vol_count = sum(_low_contract(o.get('contract_iv_vs_rv_percentile')) for o in opportunities)
    double_edge_count = sum(o['ratio_clean'] < 1.0 and _low_contract(o.get('contract_iv_vs_rv_percentile')) for o in opportunities)

    # This screen compares expiries. ATM strikes can differ between legs.
    calendars = [
        o for o in opportunities
        if o['horizon_code'] in ('3M', '6M') and o['front_dte'] < o['dte'] and o.get('term_spread', 0) <= -4.0 and o.get('ratio_clean', 1.0) < 1.0
    ]
    calendars.sort(key=lambda x: (x['ratio_clean'], x['term_spread']))
    prime_cal = calendars[0] if calendars else None

    leaps = [o for o in opportunities if o['horizon_code'] == 'LEAP' and o.get('ratio_clean', 1.0) < 1.0]
    leaps.sort(key=lambda x: (x['ratio_clean'], -x['total_oi']))
    prime_leap = leaps[0] if leaps else None

    confluence_candidates = []
    for o in opportunities:
        conf = ticker_biases.get(o['ticker'])
        if conf and conf.get('score', 0) >= 20 and o.get('ratio_clean', 1.0) <= 0.98:
            confluence_candidates.append({
                **o,
                'bias_score': conf.get('score', 0),
                'bias_label': conf.get('bias_label', 'Bullish')
            })
    confluence_candidates.sort(key=lambda x: (-x['bias_score'], x['ratio_clean']))
    prime_conf = confluence_candidates[0] if confluence_candidates else None

    tickers_term = {}
    for o in opportunities:
        t = o['ticker']
        if t not in tickers_term:
            tickers_term[t] = {'front_iv': o['front_iv'], 'back_ivs': []}
        tickers_term[t]['back_ivs'].append(o['atm_iv'])

    inv_t_count = 0
    front_skews = []
    for t_info in tickers_term.values():
        if t_info['back_ivs']:
            avg_back = sum(t_info['back_ivs']) / len(t_info['back_ivs'])
            diff = round(t_info['front_iv'] - avg_back, 10)
            front_skews.append(diff)
            if diff > 0:
                inv_t_count += 1

    total_scanned_tickers = len(tickers_term)
    inversion_pct = round((inv_t_count / max(total_scanned_tickers, 1)) * 100)
    avg_front_skew = round(sum(front_skews) / max(len(front_skews), 1), 1)

    if not total_scanned_tickers:
        macro_label, macro_tone = "No eligible curves", "slate"
    elif all(abs(diff)<1e-10 for diff in front_skews):
        macro_label, macro_tone = "Flat", "slate"
    elif inv_t_count * 100 >= 70 * total_scanned_tickers:
        macro_label = "Deep Backwardation"
        macro_tone = "cherry"
    elif inv_t_count * 100 >= 50 * total_scanned_tickers:
        macro_label = "Mild Backwardation"
        macro_tone = "amber"
    elif inv_t_count * 100 <= 30 * total_scanned_tickers:
        macro_label = "Mostly upward curves"
        macro_tone = "mint"
    else:
        macro_label = "Flat / Mixed Curve"
        macro_tone = "slate"

    macro_term_state = {
        "state_label": macro_label,
        "tone": macro_tone,
        "inversion_pct": inversion_pct,
        "inverted_count": inv_t_count,
        "total_tickers": total_scanned_tickers,
        "avg_front_skew": avg_front_skew
    }

    # Highest observed front IV; the scan cannot predict a future IV decline.
    crush_candidates = sorted(opportunities, key=lambda x: (x.get('front_iv', 0), -x.get('term_spread', 0)), reverse=True)
    top_crush = crush_candidates[0] if crush_candidates else None
    peak_crush = {
        "ticker": top_crush['ticker'] if top_crush else "—",
        "front_iv": top_crush['front_iv'] if top_crush else 0.0,
        "front_dte": top_crush["front_dte"],
        "front_expiration": top_crush.get("front_expiration"),
        "front_iv_vs_rv_percentile": top_crush.get('front_iv_vs_rv_percentile'),
        "front_iv_percentile": top_crush.get('front_iv_percentile'),
        "term_spread": top_crush['term_spread'] if top_crush else 0.0,
        "back_exp": top_crush['expiration'] if top_crush else "",
        "back_iv": top_crush['atm_iv'] if top_crush else 0.0
    } if top_crush else {}

    actionable_cards = {
        "prime_calendar": prime_cal,
        "prime_leap": prime_leap,
        "prime_confluence": prime_conf,
        "macro_term_state": macro_term_state,
        "peak_iv_crush": peak_crush
    }

    return {
        "total_opportunities": len(opportunities),
        "relative_discount_count": relative_discount_count,
        "inverted_count": inverted_count,
        "low_vol_count": low_vol_count,
        "double_edge_count": double_edge_count,
        "top_leaps": top_leaps,
        "top_6m": top_6m,
        "top_3m": top_3m,
        "top_inversion": top_inversion,
        "actionable_cards": actionable_cards,
        "opportunities": opportunities
    }

def scan_volatility_opportunities(universe=None, *, save=True, iv_marks=None, force_refresh=False, allow_cached_fallback=True):
    """Screen 60+ day expirations with complete 30-session HV and expiry OI of at least 50."""
    tickers = list(dict.fromkeys(t.strip().upper() for t in (DEFAULT_UNIVERSE if universe is None else universe) if t.strip()))
    if not tickers:
        raise ValueError("Select at least one ticker for the scan.")
    opportunities = []
    scan_timestamp = int(time.time())
    publication = data_manager.current_publication()
    coverage = {ticker: {} for ticker in tickers}

    def run_pinned(fn, *args, **kwargs):
        context = data_manager.market_read_version.set(publication)
        try:
            return fn(*args, **kwargs)
        finally:
            data_manager.market_read_version.reset(context)

    # Scan tickers concurrently with ThreadPoolExecutor
    max_workers = min(6, len(tickers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        ticker_marks = {ticker: {} for ticker in tickers} if iv_marks is not None else {}
        futures = {executor.submit(run_pinned, _scan_single_ticker, t, marks=ticker_marks.get(t), coverage=coverage[t], force_refresh=force_refresh): t for t in tickers}
        for future in as_completed(futures):
            try:
                _, ticker_opps = future.result()
                if ticker_opps:
                    opportunities.extend(ticker_opps)
            except Exception as e:
                t = futures[future]
                print(f"[Opportunities Engine] Error resolving future for {t}: {e}")

    if iv_marks is not None:
        iv_marks.update({ticker: marks for ticker, marks in ticker_marks.items() if marks})

    # A complete, empty scan is a valid observation. Preserve old results on failure.
    if not opportunities and not all(coverage.values()) and allow_cached_fallback:
        print("[Opportunities Engine] Scan yielded 0 opportunities; falling back to existing cache if available.")
        cached = _read_cached_opportunities()
        if cached and (cached.get('opportunities') or complete_empty_scan(cached)):
            return cached

    # Combine directional bias and volatility discounts.
    ticker_biases = {}
    try:
        from confluence_engine import compute_confluence_score
        unique_opp_tickers = list({o['ticker'] for o in opportunities})
        if unique_opp_tickers:
            with ThreadPoolExecutor(max_workers=min(6, len(unique_opp_tickers))) as conf_exec:
                conf_futures = {conf_exec.submit(run_pinned, compute_confluence_score, t): t for t in unique_opp_tickers}
                for cf in as_completed(conf_futures):
                    t = conf_futures[cf]
                    try:
                        res = cf.result()
                        if res and isinstance(res, dict):
                            ticker_biases[t] = res
                    except Exception:
                        pass
    except Exception:
        pass

    completed_timestamp = int(time.time())
    payload = {
        "scan_timestamp": scan_timestamp,
        "completed_timestamp": completed_timestamp,
        "scan_date": pd.Timestamp(completed_timestamp, unit="s", tz="UTC").tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M:%S %Z"),
        "market_snapshot_id": publication.get("snapshot_id"),
        "universe_count": len(tickers),
        "scanned_count": sum(bool(item) for item in coverage.values()),
        "missing_tickers": [ticker for ticker, item in coverage.items() if not item],
        "rules_version": 2,
        **_summarize(opportunities, ticker_biases)
    }

    if save and (opportunities or complete_empty_scan(payload)):
        write_atomic(_opportunities_file(), json.dumps(payload, allow_nan=False).encode("utf-8"))

    return payload

def complete_empty_scan(payload):
    return (payload.get("rules_version") == 2 and payload.get("opportunities") == []
            and payload.get("universe_count", 0) > 0 and payload.get("scanned_count") == payload["universe_count"])


def reviewed_scan(payload):
    """Apply current labels to previously published data without changing the as-of time."""
    if not payload or payload.get("rules_version") == 2:
        return payload
    original = payload.get("opportunities", [])
    required = {"ticker","dte","ratio_clean","term_spread","front_dte","total_oi","atm_iv","front_iv","expiration"}
    if not original or not all(isinstance(row, dict) and required <= row.keys() for row in original):
        return payload
    rows = []
    as_of = payload.get('scan_timestamp')
    day = pd.Timestamp(as_of, unit='s', tz='UTC').tz_convert('America/New_York').date() if as_of else None
    for saved in original:
        row = saved.copy()
        if not all(isinstance(row[k], (int,float)) and np.isfinite(row[k])
                   for k in ('dte', 'front_dte', 'front_iv', 'atm_iv', 'term_spread', 'ratio_clean', 'total_oi')):
            continue
        code, label = _horizon(row['dte'])
        if code is None or row['ratio_clean'] <= 0 or row['dte'] <= row['front_dte'] or row['total_oi'] < 50:
            continue
        row.update(horizon_code=code, horizon=label)
        # Provider marks and the published history are immutable in archived scans.
        if not row.get('front_expiration') and day:
            row['front_expiration'] = (day + pd.Timedelta(days=row['front_dte'])).isoformat()
        # Saved ratios were rounded to hundredths. The saved gap retains
        # the direction even when the displayed ratio rounded to exactly one.
        if row.get('clean_hv') and row.get('vrp_clean') is not None:
            row['ratio_clean'] = 1 + row['vrp_clean']/row['clean_hv']
        if not np.isfinite(row['ratio_clean']) or row['ratio_clean'] <= 0:
            continue
        row.update(_category(row['ratio_clean'], row.get('contract_iv_vs_rv_percentile'), row['term_spread']))
        rows.append(row)
    conf = (payload.get("actionable_cards") or {}).get("prime_confluence") or {}
    biases = {conf['ticker']:dict(score=conf.get('bias_score',0), bias_label=conf.get('bias_label'))} if conf.get('ticker') else {}
    summary = _summarize(rows, biases)
    return {**payload, **summary, "rules_version": 2, "legacy_marks": True}


def _read_cached_opportunities():
    """Reads the most recent valid opportunities cache from disk."""
    candidates = [
        _opportunities_file(),
        Path(__file__).resolve().parent / "processed_data" / "opportunities.json",
        Path(__file__).resolve().parent / ".runtime" / "opportunities.json"
    ]
    best_data = None
    best_ts = 0
    for fpath in dict.fromkeys(candidates):
        if fpath.exists():
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    d = json.load(f)
                ts = d.get('scan_timestamp', 0)
                if ts > best_ts and (d.get('opportunities') or complete_empty_scan(d)):
                    best_ts = ts
                    best_data = d
            except Exception:
                pass
    return reviewed_scan(best_data)


_BG_SCAN_LOCK = threading.Lock()

def _trigger_background_scan():
    """Runs scan_volatility_opportunities in a background thread if one is not already running."""
    if not _BG_SCAN_LOCK.acquire(blocking=False):
        return
    def _runner():
        try:
            scan_volatility_opportunities()
        finally:
            _BG_SCAN_LOCK.release()
    threading.Thread(target=_runner, daemon=True).start()

def get_opportunities_data(force_refresh=False):
    """
    Returns cached opportunities immediately if available (triggering a non-blocking
    background refresh if older than 18 hours), or performs a synchronous scan if
    no cache exists or force_refresh is requested.
    """
    if not force_refresh:
        cached = _read_cached_opportunities()
        if cached:
            if time.time() - cached.get('scan_timestamp', 0) >= 64800:
                _trigger_background_scan()
            return cached

    return scan_volatility_opportunities(force_refresh=force_refresh, allow_cached_fallback=not force_refresh)


if __name__ == "__main__":
    res = scan_volatility_opportunities()
    print("Done. Total opportunities:", res["total_opportunities"])
