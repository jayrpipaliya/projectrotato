import numpy as np
import pandas as pd

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculates 14-period Wilder's RSI."""
    delta = series.reset_index(drop=True).diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    result = pd.Series(np.nan, index=delta.index, dtype=float)
    # Restart the Wilder seed when a missing close interrupts the return series.
    for _, segment in delta.dropna().groupby(delta.isna().cumsum()):
        positions = segment.index
        if len(positions) < period:
            continue
        averages = pd.DataFrame({"gain": gain.loc[positions], "loss": loss.loc[positions]})
        seeded = averages.iloc[period - 1:].copy()
        seeded.iloc[0] = averages.iloc[:period].mean()
        smoothed = seeded.ewm(alpha=1 / period, adjust=False).mean()
        total = smoothed["gain"] + smoothed["loss"]
        result.loc[seeded.index] = (100 * smoothed["gain"] / total.where(total > 0)).fillna(50)
    return result.set_axis(series.index)

def calculate_atr(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Calculates Average True Range (ATR)."""
    high = df["High"]
    low = df["Low"]
    close_prev = df["Close"].shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def detect_rsi_divergence(df: pd.DataFrame, window: int = 20) -> str:
    """
    Detects if there is a bullish or bearish RSI divergence in the recent window.
    - Bearish Divergence: Price printed higher high, but RSI printed lower high.
    - Bullish Divergence: Price printed lower low, but RSI printed higher low.
    """
    if len(df) < window + 10:
        return "None"

    recent = df.iloc[-window:].copy()
    prev = df.iloc[-(window * 2):-window].copy()

    price_curr_max = recent["Close"].max()
    price_prev_max = prev["Close"].max()
    rsi_curr_max = recent["RSI"].max()
    rsi_prev_max = prev["RSI"].max()

    # Bearish divergence
    if price_curr_max > price_prev_max * 1.005 and rsi_curr_max < rsi_prev_max - 2 and recent["RSI"].iloc[-1] > 60:
        return "Bearish Divergence (Upside Exhaustion)"

    price_curr_min = recent["Close"].min()
    price_prev_min = prev["Close"].min()
    rsi_curr_min = recent["RSI"].min()
    rsi_prev_min = prev["RSI"].min()

    # Bullish divergence
    if price_curr_min < price_prev_min * 0.995 and rsi_curr_min > rsi_prev_min + 2 and recent["RSI"].iloc[-1] < 45:
        return "Bullish Divergence (Downside Exhaustion)"

    return "None"

def compute_all_metrics(df: pd.DataFrame, iv: float = None, *, score_inputs=None) -> dict:
    """
    Computes complete quantitative feature set for a single ticker dataframe:
    - Realized Volatility (20D, 60D, percentile, vol ratio)
    - Moving averages & ATR stretch
    - RVOL and RSI divergences
    - Drawdown & rally metrics
    - Historical probability match
    """
    if df.empty or len(df) < 65:
        return {}

    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    # 1. Moving Averages (Strictly 20, 50, 200 EMAs)
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()
    
    # 2. RSI & ATR
    df["RSI"] = calculate_rsi(close, period=14)
    df["ATR20"] = calculate_atr(df, period=20)
    df["ATR_Stretch"] = (close - df["EMA20"]) / df["ATR20"].replace(0, np.nan)

    # 3. Relative Volume (RVOL)
    df["VolAvg20"] = volume.rolling(20).mean()
    df["RVOL"] = volume / df["VolAvg20"].replace(0, np.nan)

    # 4. Realized Volatility (Annualized %)
    log_ret = np.log(close / close.shift(1))
    df["RV20"] = log_ret.rolling(20).std() * np.sqrt(252) * 100
    df["RV60"] = log_ret.rolling(60).std() * np.sqrt(252) * 100
    df["Vol_Ratio"] = df["RV20"] / df["RV60"].replace(0, np.nan)

    # Realized Vol Percentile (over last 252 and 756 trading days)
    rv20_series = df["RV20"].dropna()
    curr_rv20 = rv20_series.iloc[-1] if not rv20_series.empty else np.nan
    rv20_1y = rv20_series.iloc[-252:] if len(rv20_series) >= 252 else rv20_series
    rv20_pct_1y = (rv20_1y < curr_rv20).mean() * 100 if len(rv20_1y) > 0 else 50.0

    # 5. Drawdown Analytics
    cummax = close.cummax()
    df["Drawdown_ATH"] = (close - cummax) / cummax * 100
    
    # 52-week high drawdown
    rolling_52w_max = close.rolling(252, min_periods=20).max()
    df["Drawdown_52W"] = (close - rolling_52w_max) / rolling_52w_max * 100

    # Current Drawdown duration (days since last ATH)
    is_ath = (close == cummax)
    last_ath_idx = np.where(is_ath)[0][-1] if np.any(is_ath) else 0
    days_in_dd = len(df) - 1 - last_ath_idx

    # Historical Drawdown Profile (All completed drawdowns)
    dd_series = df["Drawdown_ATH"]
    median_dd = float(dd_series[dd_series < -1.0].median()) if (dd_series < -1.0).any() else -3.0
    p75_dd = float(dd_series[dd_series < -1.0].quantile(0.25)) if (dd_series < -1.0).any() else -6.0
    max_dd = float(dd_series.min())

    # 6. Current Ticker Values
    curr_close = float(close.iloc[-1])
    curr_date = str(df["Date"].iloc[-1]).split()[0]
    curr_ema20 = float(df["EMA20"].iloc[-1])
    curr_ema50 = float(df["EMA50"].iloc[-1]) if pd.notnull(df["EMA50"].iloc[-1]) else curr_close
    curr_ema200 = float(df["EMA200"].iloc[-1]) if pd.notnull(df["EMA200"].iloc[-1]) else curr_close
    curr_rsi = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else 50.0
    curr_rvol = float(df["RVOL"].iloc[-1]) if pd.notnull(df["RVOL"].iloc[-1]) else 1.0
    curr_atr_stretch = float(df["ATR_Stretch"].iloc[-1]) if pd.notnull(df["ATR_Stretch"].iloc[-1]) else 0.0
    curr_rv60 = float(df["RV60"].iloc[-1]) if pd.notnull(df["RV60"].iloc[-1]) else curr_rv20
    curr_vol_ratio = float(df["Vol_Ratio"].iloc[-1]) if pd.notnull(df["Vol_Ratio"].iloc[-1]) else 1.0
    curr_dd_ath = float(df["Drawdown_ATH"].iloc[-1])
    curr_dd_52w = float(df["Drawdown_52W"].iloc[-1])
    curr_atr = float(df["ATR20"].iloc[-1]) if ("ATR20" in df and pd.notnull(df["ATR20"].iloc[-1])) else (curr_close * 0.018)
    high_5d = float(df["High"].tail(5).max()) if "High" in df else curr_close
    low_5d = float(df["Low"].tail(5).min()) if "Low" in df else curr_close

    # Percentage changes
    pct_1d = float((curr_close / close.iloc[-2] - 1) * 100) if len(close) > 1 else 0.0
    pct_5d = float((curr_close / close.iloc[-6] - 1) * 100) if len(close) > 5 else 0.0
    pct_20d = float((curr_close / close.iloc[-21] - 1) * 100) if len(close) > 20 else 0.0
    pct_60d = float((curr_close / close.iloc[-61] - 1) * 100) if len(close) > 60 else 0.0

    # Distances to Moving Averages (Strictly 20, 50, 200 EMAs)
    dist_ema20 = (curr_close / curr_ema20 - 1) * 100
    dist_ema50 = (curr_close / curr_ema50 - 1) * 100
    dist_ema200 = (curr_close / curr_ema200 - 1) * 100

    # RSI Divergence detection
    rsi_div = detect_rsi_divergence(df, window=20)

    # Volatility Status description
    if curr_vol_ratio < 0.85:
        vol_status = "Vol Squeeze (Coiling for Breakout)"
    elif curr_vol_ratio > 1.25:
        vol_status = "Vol Explosion / Expansion"
    else:
        vol_status = "Balanced Vol Regime"

    # Exhaustion / Technical State description
    if curr_atr_stretch > 2.0 or (curr_rsi > 70 and "Bearish" in rsi_div):
        tech_status = "[Alert] Upside Exhaustion (Overbought / Pullback Risk)"
    elif curr_atr_stretch < -2.0 or (curr_rsi < 30 and "Bullish" in rsi_div):
        tech_status = "[Signal] Downside Exhaustion (Oversold Dip / Bounce Watch)"
    elif curr_dd_ath < -3.0 and curr_close > curr_ema50 and curr_rvol < 0.9:
        tech_status = "[Signal] Orderly Pullback to Support (Low Volume Dip)"
    elif curr_close > curr_ema20 and curr_ema20 > curr_ema50:
        tech_status = "Healthy Uptrend Continuation"
    else:
        tech_status = "Neutral / Consolidation"

    # 7. Historical Edge Match Engine
    if score_inputs is not None:
        # Do not round indicators before comparing them with a scoring threshold.
        score_inputs.update(close=curr_close, ema20=curr_ema20, ema50=curr_ema50, ema200=curr_ema200,
                            rsi=curr_rsi, atr_stretch=curr_atr_stretch, rvol=curr_rvol,
                            vol_ratio=curr_vol_ratio, drawdown_ath=curr_dd_ath, pct_5d=pct_5d,
                            volume_ok=bool(np.isfinite(df["RVOL"].iloc[-1]) and (volume.tail(20) > 0).all()),
                            momentum_ok=bool(np.isfinite(df["RSI"].iloc[-1]) and close.tail(15).nunique()>1),
                            atr_ok=bool(np.isfinite(df["ATR_Stretch"].iloc[-1])),
                            vol_ok=bool(np.isfinite(df["Vol_Ratio"].iloc[-1])))
    edge_match = find_historical_edge(
        df, curr_dd_ath, curr_rsi, curr_atr_stretch, curr_rvol, curr_close > curr_ema50,
        bias_sample=score_inputs is not None,
    )

    # 8. Expected Daily and Weekly Moves (1-sigma, 68% statistical probability band)
    # Uses Implied Volatility if available, or 20D Realized Volatility
    vol_for_move = float(iv) if (iv is not None and isinstance(iv, (int, float)) and iv > 0) else curr_rv20
    vol_source = "Options IV" if (iv is not None and isinstance(iv, (int, float)) and iv > 0) else "20D Realized Vol"

    # Daily Expected Move: Spot * (Vol / 100) / sqrt(252)
    daily_move_pct = float(vol_for_move / np.sqrt(252.0))
    daily_move = float(curr_close * (daily_move_pct / 100.0))
    range_1d_low = max(0.0, curr_close - daily_move)
    range_1d_high = curr_close + daily_move

    # Weekly Expected Move (5 trading sessions): Spot * (Vol / 100) * sqrt(5 / 252)
    weekly_move_pct = float(vol_for_move * np.sqrt(5.0 / 252.0))
    weekly_move = float(curr_close * (weekly_move_pct / 100.0))
    range_1w_low = max(0.0, curr_close - weekly_move)
    range_1w_high = curr_close + weekly_move

    return {
        "date": curr_date,
        "close": round(curr_close, 2),
        "pct_1d": round(pct_1d, 2),
        "pct_5d": round(pct_5d, 2),
        "pct_20d": round(pct_20d, 2),
        "pct_60d": round(pct_60d, 2),
        "ema20": round(curr_ema20, 2),
        "ema50": round(curr_ema50, 2),
        "ema200": round(curr_ema200, 2),
        "dist_ema20": round(dist_ema20, 2),
        "dist_ema50": round(dist_ema50, 2),
        "dist_ema200": round(dist_ema200, 2),
        # Backward-compatibility alias for dist_sma50
        "dist_sma50": round(dist_ema50, 2),
        "rsi": round(curr_rsi, 1),
        "rsi_divergence": rsi_div,
        "rvol": round(curr_rvol, 2),
        "atr_stretch": round(curr_atr_stretch, 2),
        "atr20": round(curr_atr, 2),
        "high_5d": round(high_5d, 2),
        "low_5d": round(low_5d, 2),
        # Realized Volatility suite
        "rv20": round(curr_rv20, 1),
        "rv60": round(curr_rv60, 1),
        "vol_ratio": round(curr_vol_ratio, 2),
        "rv20_pct_1y": round(rv20_pct_1y, 1),
        "vol_status": vol_status,
        # Expected Moves (1-sigma institutional ranges)
        "expected_move_1d": round(daily_move, 2),
        "expected_move_1d_pct": round(daily_move_pct, 2),
        "expected_range_1d": [round(range_1d_low, 2), round(range_1d_high, 2)],
        "expected_range_1d_str": f"${range_1d_low:.2f} – ${range_1d_high:.2f}",
        "expected_move_1w": round(weekly_move, 2),
        "expected_move_1w_pct": round(weekly_move_pct, 2),
        "expected_range_1w": [round(range_1w_low, 2), round(range_1w_high, 2)],
        "expected_range_1w_str": f"${range_1w_low:.2f} – ${range_1w_high:.2f}",
        "expected_vol": round(vol_for_move, 1),
        "expected_vol_source": vol_source,
        # Drawdowns
        "drawdown_ath": round(curr_dd_ath, 2),
        "drawdown_52w": round(curr_dd_52w, 2),
        "days_in_drawdown": days_in_dd,
        "median_drawdown": round(median_dd, 2),
        "p75_drawdown": round(p75_dd, 2),
        "max_drawdown": round(max_dd, 2),
        "tech_status": tech_status,
        "edge_match": edge_match
    }

def summarize_historical_returns(returns) -> dict:
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "sample_size": len(values),
        "positive_rate": round(float((values > 0).mean()) * 100, 1) if len(values) else None,
        "median_return": round(float(np.median(values)) * 100, 2) if len(values) else None,
    }


def find_historical_edge(df: pd.DataFrame, curr_dd: float, curr_rsi: float, curr_stretch: float, curr_rvol: float, above_50: bool, *, bias_sample=False) -> dict:
    """
    Scans the entire price history for similar technical setups and returns forward probabilities.
    """
    if len(df) < 250:
        return {"sample_size": 0, "status": "Insufficient history"}

    closes = df["Close"].values
    rsis = df["RSI"].values
    dd_aths = df["Drawdown_ATH"].values
    ema50s = df["EMA50"].values

    atr_values = df["ATR20"].replace(0, np.nan).values
    ema20_values = df["EMA20"].fillna(df["Close"]).values

    # Identify the reference rule from the current state
    if curr_stretch > 1.8 or curr_rsi > 68:
        rule_name = "RSI above 68 or price more than 1.8 ATR above the 20 EMA"
        cond = (rsis > 68) | (df["ATR_Stretch"].fillna(0).values > 1.8)
    elif curr_dd < -3.0 and above_50:
        rule_name = f"Uptrend Pullback ({round(curr_dd-3, 2)}% to {round(curr_dd+2, 2)}% Drawdown above 50 EMA)"
        cond = (dd_aths <= curr_dd + 2.0) & (dd_aths >= curr_dd - 3.0) & (closes > ema50s)
    elif curr_stretch < -1.8 or curr_rsi < 35:
        rule_name = "RSI below 35 or price more than 1.8 ATR below the 20 EMA"
        cond = (rsis < 35) | (df["ATR_Stretch"].fillna(0).values < -1.8)
    else:
        rule_name = "Within 0.6 ATR of the 20 EMA and above the 50 EMA"
        cond = (np.abs(closes - ema20_values) / atr_values < 0.6) & (closes > ema50s)

    if bias_sample:
        # The score uses only the 20-session outcome. The latest eligible entry
        # closes exactly 20 observations before the valuation close.
        end = len(closes) - 20
        valid = np.isfinite(closes) & (closes > 0)
        # Each complete window has 21 positive prices, including both endpoints.
        complete = np.convolve(valid.astype(int), np.ones(21, dtype=int), mode='valid') == 21
        eligible = np.flatnonzero(cond[49:end] & complete[49:end]) + 49
        starts = []
        for index in eligible:
            if not starts or index - starts[-1] >= 20:
                starts.append(index)
        entries = np.asarray(starts, dtype=int)
        sample = closes[entries + 20] / closes[entries] - 1
        base = np.arange(end - 1, 48, -20)
        base = base[complete[base]]
        summary = summarize_historical_returns(sample)
        if len(sample):
            summary["positive_rate"] = float((sample > 0).mean() * 100)
            summary["median_return"] = float(np.median(sample) * 100)
        return {
            "matches_current": bool(cond[-1]), "rule_name": rule_name, "sample_size": summary["sample_size"],
            "win_rate_20d": summary["positive_rate"], "median_return_20d": summary["median_return"],
            "comparison": {"horizon": 20, "direction": "underlying_return",
                           "baseline": summarize_historical_returns(closes[base+20] / closes[base] - 1),
                           "analogue": summary},
        }

    # We need at least 60 trading days of future data to test forward outcomes
    valid_indices = np.where(cond)[0]
    valid_indices = [i for i in valid_indices if i < len(closes) - 60]

    # Cluster filter: avoid counting adjacent days of the same signal
    filtered_indices = []
    last_idx = -999
    for idx in valid_indices:
        if idx - last_idx >= 5: # At least 5 days apart
            filtered_indices.append(idx)
            last_idx = idx

    sample_size = len(filtered_indices)
    # Use non-overlapping 20-session observations over the same eligible history.
    starts = np.arange(max(0, len(closes) - 61) % 20, len(closes) - 60, 20)
    baseline = summarize_historical_returns(closes[starts + 20] / closes[starts] - 1)
    independent = []
    for start in valid_indices:
        if not independent or start - independent[-1] >= 20:
            independent.append(start)
    independent = np.asarray(independent, dtype=int)
    analogue = summarize_historical_returns(closes[independent + 20] / closes[independent] - 1)
    comparison = {
        "horizon": 20,
        "baseline": baseline,
        "analogue": analogue,
        "direction": "underlying_return",
    }
    if sample_size < 5:
        return {
            "rule_name": rule_name,
            "sample_size": sample_size,
            "win_rate_5d": 0.0,
            "win_rate_20d": 0.0,
            "win_rate_60d": 0.0,
            "median_return_20d": 0.0,
            "max_adverse_excursion": 0.0,
            "comparison": comparison
        }

    ret_5d = [(closes[i+5] / closes[i] - 1) * 100 for i in filtered_indices]
    ret_20d = [(closes[i+20] / closes[i] - 1) * 100 for i in filtered_indices]
    ret_60d = [(closes[i+60] / closes[i] - 1) * 100 for i in filtered_indices]
    
    # Max drawdown over next 20 days (Max Adverse Excursion)
    mae_20d = []
    for i in filtered_indices:
        window_min = np.min(closes[i:i+21])
        mae_20d.append((window_min / closes[i] - 1) * 100)

    win_5d = (np.array(ret_5d) > 0).mean() * 100
    win_20d = (np.array(ret_20d) > 0).mean() * 100
    win_60d = (np.array(ret_60d) > 0).mean() * 100
    med_20d = float(np.median(ret_20d))
    avg_mae = float(np.median(mae_20d))

    return {
        "rule_name": rule_name,
        "sample_size": sample_size,
        "win_rate_5d": round(win_5d, 1),
        "win_rate_20d": round(win_20d, 1),
        "win_rate_60d": round(win_60d, 1),
        "median_return_20d": round(med_20d, 2),
        "max_adverse_excursion": round(avg_mae, 2),
        "comparison": comparison
    }
