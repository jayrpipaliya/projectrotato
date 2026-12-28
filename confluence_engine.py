import numpy as np
import pandas as pd
from data_manager import current_publication, last_completed_session, load_ticker_data, MAG_7, INDEXES, SECTORS
from indicators import compute_all_metrics, summarize_historical_returns


def _closed_prices(frame, cutoff):
    """Keep a single bar per completed session, in chronological order."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    ordered = frame.assign(Date=dates.dt.normalize()).sort_values("Date", kind="stable")
    return ordered.loc[ordered.Date <= cutoff].drop_duplicates("Date", keep="last").reset_index(drop=True)


def _closed_through():
    try:
        return pd.Timestamp(last_completed_session()).tz_localize(None).normalize()
    except Exception:
        # If the exchange calendar cannot load, never score today's unfinished bar.
        return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize() - pd.Timedelta(days=1)


def _published_prices(symbol, cutoff):
    # An intraday OHLCV aggregate remains partial after the wall clock rolls over.
    origin = (current_publication() or {}).get("assets", {}).get(symbol, {})
    frame = _closed_prices(load_ticker_data(symbol), cutoff)
    if origin.get("intraday") and origin.get("as_of") and not frame.empty:
        frame = frame.loc[frame.Date != pd.Timestamp(origin["as_of"]).tz_localize(None).normalize()]
    return frame


def compute_confluence_score(ticker: str, market_narrative: dict = None, *, prices=None, benchmark=None) -> dict:
    """
    Computes a multi-factor conviction score from -100 (Deep Bearish Red) to +100 (Deep Bullish Green).
    Scores seven related confirmation layers:
    1. Structural Trend (Price vs 20EMA, 50EMA, 200EMA)
    2. Value / Extension Zone (Drawdown from ATH, ATR Stretch)
    3. Session volume versus its 20-session average and five-session return
    4. Momentum & Divergence (14D RSI, Bullish/Bearish Divergence)
    5. Realized Volatility Regime (20D Realized Vol, 20D/60D Vol Ratio Squeeze)
    6. Five-session return vs SPY and the SPY 50 EMA
    7. Historical setup (non-overlapping 20-session underlying returns)
    """
    df = _published_prices(ticker, _closed_through()) if prices is None else prices
    if df.empty or len(df) < 65:
        return {}
    if not np.isfinite(df["Close"]).all() or (df["Close"] <= 0).any():
        return {}

    inputs = {}
    m = compute_all_metrics(df, score_inputs=inputs)
    if not m:
        return {}
    if not inputs.get("volume_ok", True):
        m["rvol"] = None
    if not inputs.get("atr_ok", True):
        m["atr_stretch"] = None
    if not inputs.get("vol_ok", True):
        m["vol_ratio"] = None

    checklist = []

    close = inputs.get("close", m["close"])
    ema20 = inputs.get("ema20", m["ema20"])
    ema50 = inputs.get("ema50", m.get("ema50", close))
    ema200 = inputs.get("ema200", m.get("ema200", close))
    rsi = inputs.get("rsi", m["rsi"])
    rsi_div = m["rsi_divergence"]
    atr_stretch = inputs.get("atr_stretch", m["atr_stretch"])
    rvol = inputs.get("rvol", m["rvol"])
    rv20 = m["rv20"]
    vol_ratio = inputs.get("vol_ratio", m["vol_ratio"])
    dd_ath = inputs.get("drawdown_ath", m["drawdown_ath"])
    pct_5d = inputs.get("pct_5d", m["pct_5d"])

    # -------------------------------------------------------------
    # LAYER 1: STRUCTURAL TREND (Max +/- 15 pts)
    # -------------------------------------------------------------
    if len(df) < 200:
        checklist.append({"layer": "Structural Trend", "status": "NEUTRAL", "points": "0",
                          "detail": "Need 200 completed closes for the long trend."})
    elif close > ema20 and ema20 > ema50 and close > ema200:
        checklist.append({
            "layer": "Structural Trend",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Close ${close:.2f} above the 20 and 200 EMAs. The 20 EMA exceeds the 50 EMA."
        })
    elif close > ema50 and close > ema200:
        checklist.append({
            "layer": "Structural Trend",
            "status": "PASS_BULL",
            "points": "+10",
            "detail": f"Close above the 50 EMA (${ema50:.2f}) and 200 EMA."
        })
    elif close < ema20 and close < ema50 and close < ema200:
        checklist.append({
            "layer": "Structural Trend",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Close ${close:.2f} below the 20, 50 and 200 EMAs."
        })
    elif close < ema20 and close < ema50:
        checklist.append({
            "layer": "Structural Trend",
            "status": "PASS_BEAR",
            "points": "-10",
            "detail": f"Price lost 20 EMA and 50 EMA support"
        })
    else:
        checklist.append({
            "layer": "Structural Trend",
            "status": "NEUTRAL",
            "points": "0",
            "detail": "Choppy trend structure / consolidating between key moving averages"
        })

    # -------------------------------------------------------------
    # LAYER 2: VALUE & EXTENSION ZONE (Max +/- 15 pts)
    # -------------------------------------------------------------
    if not inputs.get("atr_ok", True):
        checklist.append({"layer": "Value / Extension Zone", "status": "NEUTRAL", "points": "0",
                          "detail": "ATR stretch unavailable."})
    elif -10.0 <= dd_ath <= -3.0 and close > ema50 and atr_stretch < 0.5:
        checklist.append({
            "layer": "Value / Extension Zone",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Price is {abs(dd_ath):.2f}% below its history high and above the 50 EMA. Stretch: {atr_stretch:+.2f} ATR."
        })
    elif atr_stretch > 2.0 or (dd_ath > -0.5 and atr_stretch > 1.6):
        checklist.append({
            "layer": "Value / Extension Zone",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Price is {atr_stretch:+.2f} ATR above the 20 EMA."
        })
    elif atr_stretch < -2.0:
        checklist.append({
            "layer": "Value / Extension Zone",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Price is {abs(atr_stretch):.2f} ATR below the 20 EMA."
        })
    else:
        checklist.append({
            "layer": "Value / Extension Zone",
            "status": "NEUTRAL",
            "points": "0",
            "detail": f"Distance from the 20 EMA: {atr_stretch:+.2f} ATR."
        })

    # -------------------------------------------------------------
    # LAYER 3: VOLUME & FLOW CONVICTION (Max +/- 15 pts)
    # -------------------------------------------------------------
    if not inputs.get("volume_ok", True):
        checklist.append({"layer": "Volume Flow", "status": "NEUTRAL", "points": "0",
                          "detail": "No usable session volume or 20-session comparison."})
    elif pct_5d > 0 and rvol >= 1.2:
        checklist.append({
            "layer": "Volume Flow",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Five-session gain of {pct_5d:.2f}% on {rvol:.2f}× average volume."
        })
    elif pct_5d < 0 and dd_ath < -3.0 and rvol <= 0.85:
        checklist.append({
            "layer": "Volume Flow",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Five-session return {pct_5d:.2f}% on {rvol:.2f}× average volume. Low-volume pullback."
        })
    elif pct_5d > 0 and rvol <= 0.70:
        checklist.append({
            "layer": "Volume Flow",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Five-session return {pct_5d:+.2f}% on just {rvol:.2f}× average volume."
        })
    elif pct_5d < 0 and rvol >= 1.3:
        checklist.append({
            "layer": "Volume Flow",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Five-session return {pct_5d:.2f}% on elevated volume ({rvol:.2f}×)."
        })
    else:
        checklist.append({
            "layer": "Volume Flow",
            "status": "NEUTRAL",
            "points": "0",
            "detail": f"Five-session return {pct_5d:+.2f}%, relative volume {rvol:.2f}×."
        })

    # -------------------------------------------------------------
    # LAYER 4: MOMENTUM & DIVERGENCE (Max +/- 15 pts)
    # -------------------------------------------------------------
    if not inputs.get("momentum_ok", True):
        checklist.append({"layer": "Momentum & Divergence", "status": "NEUTRAL", "points": "0",
                          "detail": "RSI unavailable or unchanged closing prices."})
    elif "Bullish" in rsi_div or ("Bearish" not in rsi_div and 40 <= rsi <= 55 and pct_5d > -1.0):
        checklist.append({
            "layer": "Momentum & Divergence",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Momentum reset: 14-session RSI {rsi:.1f}, five-session return {pct_5d:+.2f}%." if "Bullish" not in rsi_div else f"Bullish RSI divergence · RSI {rsi:.1f}."
        })
    elif "Bearish" in rsi_div:
        checklist.append({
            "layer": "Momentum & Divergence",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Bearish divergence across two 20-session windows. RSI {rsi:.1f}."
        })
    elif rsi > 70:
        checklist.append({
            "layer": "Momentum & Divergence",
            "status": "PASS_BEAR",
            "points": "-10",
            "detail": f"RSI above 70 ({rsi:.2f})."
        })
    elif rsi < 30:
        checklist.append({
            "layer": "Momentum & Divergence",
            "status": "PASS_BULL",
            "points": "+10",
            "detail": f"RSI below 30 ({rsi:.2f})."
        })
    else:
        checklist.append({
            "layer": "Momentum & Divergence",
            "status": "NEUTRAL",
            "points": "0",
            "detail": f"RSI {rsi:.1f}. No momentum threshold met."
        })

    # -------------------------------------------------------------
    # LAYER 5: REALIZED VOLATILITY SQUEEZE (Max +/- 15 pts)
    # -------------------------------------------------------------
    if not inputs.get("vol_ok", True):
        checklist.append({"layer": "Realized Volatility", "status": "NEUTRAL", "points": "0",
                          "detail": "No usable 20/60-session volatility ratio."})
    elif vol_ratio <= 0.85:
        checklist.append({
            "layer": "Realized Volatility",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"20-session realized volatility ({rv20:.1f}%) is {vol_ratio:.2f}× 60-session volatility."
        })
    elif vol_ratio >= 1.30 and rsi > 65:
        checklist.append({
            "layer": "Realized Volatility",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"20-session volatility is {vol_ratio:.2f}× 60-session volatility, with RSI at {rsi:.1f}."
        })
    else:
        checklist.append({
            "layer": "Realized Volatility",
            "status": "NEUTRAL",
            "points": "0",
            "detail": f"20-session realized volatility {rv20:.1f}%, ratio {vol_ratio:.2f}×. No threshold met."
        })

    # -------------------------------------------------------------
    # LAYER 6: FIVE-SESSION RETURN VS SPY (Max +/- 15 pts)
    # -------------------------------------------------------------
    # Require the same six closing dates for both legs of the five-session spread.
    spy_df = _published_prices("SPY", df["Date"].iloc[-1]) if benchmark is None else benchmark
    if spy_df is not None and not spy_df.empty:
        spy_df = spy_df.loc[spy_df["Date"] <= df["Date"].iloc[-1]]
    if (spy_df is not None and len(spy_df) >= 50
            and np.array_equal(spy_df["Date"].tail(6).to_numpy(), df["Date"].tail(6).to_numpy())
            and np.isfinite(spy_df['Close'].tail(50)).all() and (spy_df['Close'].tail(50) > 0).all()):
        spy_close = spy_df["Close"].iloc[-1]
        spy_ema50 = spy_df["Close"].ewm(span=50, adjust=False).mean().iloc[-1]
        rel_strength = pct_5d - (spy_close / spy_df["Close"].iloc[-6] - 1) * 100
    else:
        rel_strength = None
    if ticker.upper() == "SPY":
        checklist.append({"layer": "Macro Confluence", "status": "NEUTRAL", "points": "0",
                          "detail": "SPY is the benchmark. No relative-strength points."})
    elif rel_strength is None:
        checklist.append({"layer": "Macro Confluence", "status": "NEUTRAL", "points": "0",
                          "detail": "Benchmark history unavailable for this session."})
    elif rel_strength > 1.0 and spy_close > spy_ema50:
        checklist.append({
            "layer": "Macro Confluence",
            "status": "PASS_BULL",
            "points": "+15",
            "detail": f"Five-session return minus SPY: {rel_strength:+.2f} pp. SPY above its 50 EMA."
        })
    elif rel_strength < -2.0:
        checklist.append({
            "layer": "Macro Confluence",
            "status": "PASS_BEAR",
            "points": "-15",
            "detail": f"Five-session return minus SPY: {rel_strength:+.2f} pp."
        })
    else:
        checklist.append({
            "layer": "Macro Confluence",
            "status": "NEUTRAL",
            "points": "0",
            "detail": f"Five-session return minus SPY: {rel_strength:+.2f} pp. Relative-strength criteria unmet."
        })

    # -------------------------------------------------------------
    # LAYER 7: HISTORICAL SETUP (Max +/- 20 pts)
    # -------------------------------------------------------------
    edge = m.get("edge_match", {})
    sample_size = edge.get("sample_size", 0)
    win_rate_20d = edge.get("win_rate_20d", 0.0)
    med_ret = edge.get("median_return_20d", 0.0)

    points = 0
    if edge.get("matches_current") is False:
        history_detail = "The latest close does not meet this setup. No history points."
    elif sample_size < 10 or win_rate_20d is None or med_ret is None:
        history_detail = f"{sample_size} non-overlapping matches. At least 10 are required to score."
    else:
        if win_rate_20d >= 72.0 and med_ret > 1.5:
            points = +20
        elif win_rate_20d >= 60.0 and med_ret > 0:
            points = +10
        elif win_rate_20d <= 35.0 or med_ret < -1.5:
            points = -20
        elif win_rate_20d <= 45.0:
            points = -10
        history_detail = (f"{sample_size} non-overlapping matches · {win_rate_20d:.2f}% positive "
                          f"over 20 sessions · median underlying return {med_ret:+.2f}%.")
    checklist.append({
        "layer": "Historical setup",
        "status": "PASS_BULL" if points > 0 else "PASS_BEAR" if points < 0 else "NEUTRAL",
        "points": f"{points:+d}" if points else "0",
        "detail": history_detail,
    })

    # Keep availability separate from a measured neutral reading.
    checklist[0]["available"] = len(df) >= 200
    checklist[1]["available"] = inputs.get("atr_ok", True)
    checklist[2]["available"] = inputs.get("volume_ok", True)
    checklist[3]["available"] = inputs.get("momentum_ok", True)
    checklist[4]["available"] = inputs.get("vol_ok", True)
    checklist[5]["available"] = ticker.upper() != "SPY" and rel_strength is not None
    checklist[6]["available"] = bool(edge.get("matches_current", True) and sample_size >= 10
                                      and win_rate_20d is not None and med_ret is not None)
    score = sum(int(entry["points"]) for entry in checklist)
    bull_confirmations = sum(int(entry["points"]) > 0 for entry in checklist)
    bear_confirmations = sum(int(entry["points"]) < 0 for entry in checklist)
    # Bound score between -100 and +100
    final_score = int(np.clip(score, -100, 100))

    # Bias Label & Flicker Status
    if final_score >= 65:
        bias_label = "STRONG BULLISH"
        flicker_status = "Solid High Conviction Green"
        color_hex = "#00F5A0" # Vivid emerald green
    elif final_score >= 25:
        bias_label = "LEAN BULLISH"
        flicker_status = "Flickering Green (Building Confirmation)"
        color_hex = "#4efac1" # Mint / lighter green
    elif final_score <= -65:
        bias_label = "STRONG BEARISH"
        flicker_status = "Solid High Conviction Red"
        color_hex = "#FF2E55" # Vivid crimson red
    elif final_score <= -25:
        bias_label = "LEAN BEARISH"
        flicker_status = "Flickering Red (Early Exhaustion / Fade)"
        color_hex = "#ff6b85" # Coral / lighter red
    else:
        bias_label = "NEUTRAL"
        flicker_status = "Neutral / Mixed Signals"
        color_hex = "#90a4ae" # Muted slate grey

    return {
        "ticker": ticker,
        "price": m["close"],
        "score_version": 2,
        "raw_score": score,
        "score": final_score,
        "bias_label": bias_label,
        "flicker_status": flicker_status,
        "color_hex": color_hex,
        "bull_count": bull_confirmations,
        "bear_count": bear_confirmations,
        "total_layers": 7,
        "checklist": checklist,
        "metrics": m
    }

def compute_all_confluences(tickers: list[str]) -> list[dict]:
    """Computes conviction scores for a list of tickers, sorted from most bullish to most bearish."""
    results = []
    cutoff = _closed_through()
    benchmark = _published_prices("SPY", cutoff)
    for t in dict.fromkeys(tickers):
        prices = benchmark if t == "SPY" else _published_prices(t, cutoff)
        res = compute_confluence_score(t, prices=prices, benchmark=benchmark)
        if res:
            results.append(res)
    return sorted(results, key=lambda x: x["score"], reverse=True)


def study_confluence(ticker: str) -> dict:
    cutoff = _closed_through()
    prices = _published_prices(ticker, cutoff)
    benchmark = _published_prices("SPY", cutoff)
    if len(prices) < 65:
        return {}
    current = compute_confluence_score(ticker, prices=prices, benchmark=benchmark)
    previous = compute_confluence_score(ticker, prices=prices.iloc[:-1], benchmark=benchmark)
    if not current:
        return {}
    previous_points = {layer["layer"]: int(layer["points"]) for layer in previous.get("checklist", [])}
    changes = [
        {"layer": layer["layer"], "previous": previous_points[layer["layer"]], "current": int(layer["points"])}
        for layer in current["checklist"]
        if layer["layer"] in previous_points and previous_points[layer["layer"]] != int(layer["points"])
    ]
    # Sample every twentieth close over five years and score using only history through that close.
    window, horizon = 5 * 252, 20
    closes = prices["Close"].to_numpy()
    thresholds = (-65, -25, 25, 65)
    bands = [[] for _ in range(5)]
    baseline = []
    sample_start = None
    for index in range(len(prices) - horizon - 1, max(249, len(prices) - window - 1) - 1, -horizon):
        scored = compute_confluence_score(ticker, prices=prices.iloc[:index + 1], benchmark=benchmark)
        if not scored or not np.isfinite(closes[index + horizon]) or closes[index + horizon] <= 0:
            continue
        score = scored["score"]
        band = 0 if score <= thresholds[0] else 1 if score <= thresholds[1] else 2 if score < thresholds[2] else 3 if score < thresholds[3] else 4
        outcome = closes[index + horizon] / closes[index] - 1
        sample_start = prices["Date"].iloc[index].date().isoformat()
        bands[band].append(outcome)
        baseline.append(outcome)
    return {
        "as_of": current["metrics"]["date"],
        "score_version": 2,
        "current_score": current["score"],
        "previous_score": previous.get("score"),
        "sample_start": sample_start,
        "raw_change": current["raw_score"] - previous["raw_score"] if previous else None,
        "previous_as_of": previous.get("metrics", {}).get("date"),
        "score_change": current["score"] - previous["score"] if previous else None,
        "changes": changes,
        "horizon": horizon,
        "baseline": summarize_historical_returns(baseline),
        "bands": [
            {"label": label, **summarize_historical_returns(values)}
            for label, values in zip(("≤−65", "−64 to −25", "−24 to +24", "+25 to +64", "≥+65"), bands)
        ],
    }
