from __future__ import annotations

import numpy as np
import pandas as pd

from src.candlesticks import add_candlestick_features


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical, momentum, volatility, and volume indicators."""
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"].replace(0, np.nan)

    # Multi-horizon returns
    for w in (1, 3, 5, 10, 20):
        out[f"ret_{w}d"] = close.pct_change(w)

    # Moving averages
    out["sma_20"] = close.rolling(20).mean()
    out["sma_50"] = close.rolling(50).mean()
    out["sma_200"] = close.rolling(200).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    out["close_sma20_ratio"] = close / out["sma_20"] - 1.0
    out["close_sma50_ratio"] = close / out["sma_50"] - 1.0
    out["sma20_sma50_ratio"] = out["sma_20"] / out["sma_50"] - 1.0

    # RSI (14) via Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi_slope_3"] = out["rsi_14"].diff(3).fillna(0.0)

    # MACD (12, 26, 9)
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_hist_slope"] = out["macd_hist"].diff(1).fillna(0.0)

    # Bollinger Bands (20, 2)
    bb_std = close.rolling(20).std()
    out["bb_upper"] = out["sma_20"] + 2.0 * bb_std
    out["bb_lower"] = out["sma_20"] - 2.0 * bb_std
    bb_span = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_width"] = bb_span / out["sma_20"]
    out["bb_pos"] = (close - out["bb_lower"]) / bb_span

    # Average True Range (ATR 14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    out["atr_pct"] = out["atr_14"] / close

    # Rolling volatility
    out["vol_10d"] = out["ret_1d"].rolling(10).std()
    out["vol_20d"] = out["ret_1d"].rolling(20).std()

    # Volume features
    out["vol_sma20"] = volume.rolling(20).mean()
    out["volume_ratio"] = (volume / out["vol_sma20"]).fillna(1.0)

    # Intraday range, overnight gap & candle body
    out["hl_range_pct"] = (high - low) / close
    out["oc_change_pct"] = (close - out["Open"]) / out["Open"].replace(0, np.nan)
    out["gap_pct"] = (out["Open"] - prev_close) / prev_close.replace(0, np.nan)

    # Abnormal price-shock memory (event drift / mean-reversion features)
    out["ret_zscore"] = (out["ret_1d"] / out["vol_20d"].replace(0, np.nan)).clip(-6.0, 6.0)
    is_shock = out["ret_zscore"].abs() >= 1.8
    shock_idx = pd.Series(np.where(is_shock, np.arange(len(out)), np.nan), index=out.index).ffill()
    out["days_since_shock"] = (np.arange(len(out)) - shock_idx).fillna(30.0).clip(0.0, 60.0)
    shock_dir = pd.Series(np.where(is_shock, np.sign(out["ret_1d"]), np.nan), index=out.index).ffill()
    out["last_shock_dir"] = shock_dir.fillna(0.0)

    # Calendar context
    out["day_of_week"] = out.index.dayofweek
    out["month"] = out.index.month

    # Candlestick anatomy & pattern signals
    out = add_candlestick_features(out)

    return out
