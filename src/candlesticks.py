from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def add_candlestick_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute candle anatomy and classic single/multi-bar candlestick pattern signals."""
    out = df.copy()
    o = out["Open"]
    h = out["High"]
    l = out["Low"]
    c = out["Close"]

    candle_range = (h - l).replace(0, np.nan)
    body = c - o
    abs_body = body.abs()
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    out["body_ratio"] = (body / candle_range).fillna(0.0).clip(-1.0, 1.0)
    out["abs_body_ratio"] = (abs_body / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["upper_wick_ratio"] = (upper_wick / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["lower_wick_ratio"] = (lower_wick / candle_range).fillna(0.0).clip(0.0, 1.0)

    # Single-candle patterns
    is_doji = out["abs_body_ratio"] <= 0.12
    is_hammer = (
        (out["lower_wick_ratio"] >= 0.55)
        & (out["upper_wick_ratio"] <= 0.15)
        & (out["abs_body_ratio"] >= 0.08)
        & (out["abs_body_ratio"] <= 0.35)
    )
    is_shooting_star = (
        (out["upper_wick_ratio"] >= 0.55)
        & (out["lower_wick_ratio"] <= 0.15)
        & (out["abs_body_ratio"] >= 0.08)
        & (out["abs_body_ratio"] <= 0.35)
    )
    is_bull_marubozu = (out["body_ratio"] >= 0.72) & (out["upper_wick_ratio"] <= 0.14) & (out["lower_wick_ratio"] <= 0.14)
    is_bear_marubozu = (out["body_ratio"] <= -0.72) & (out["upper_wick_ratio"] <= 0.14) & (out["lower_wick_ratio"] <= 0.14)

    # 2-candle patterns
    prev_o = o.shift(1)
    prev_c = c.shift(1)
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_body = prev_c - prev_o

    is_bull_engulfing = (prev_body < 0) & (body > 0) & (o <= prev_c) & (c >= prev_o) & (abs_body > prev_body.abs())
    is_bear_engulfing = (prev_body > 0) & (body < 0) & (o >= prev_c) & (c <= prev_o) & (abs_body > prev_body.abs())
    is_inside_bar = (h <= prev_h) & (l >= prev_l)

    # 3-candle Morning / Evening Star
    o2 = o.shift(2)
    c2 = c.shift(2)
    body2 = c2 - o2
    prev_small = out["abs_body_ratio"].shift(1) <= 0.30
    is_morning_star = (body2 < 0) & prev_small & (body > 0) & (c > (o2 + c2) / 2.0)
    is_evening_star = (body2 > 0) & prev_small & (body < 0) & (c < (o2 + c2) / 2.0)

    out["pat_doji"] = is_doji.astype(int)
    out["pat_hammer"] = is_hammer.astype(int)
    out["pat_shooting_star"] = is_shooting_star.astype(int)
    out["pat_bull_engulfing"] = is_bull_engulfing.astype(int)
    out["pat_bear_engulfing"] = is_bear_engulfing.astype(int)
    out["pat_bull_marubozu"] = is_bull_marubozu.astype(int)
    out["pat_bear_marubozu"] = is_bear_marubozu.astype(int)
    out["pat_inside_bar"] = is_inside_bar.astype(int)
    out["pat_morning_star"] = is_morning_star.astype(int)
    out["pat_evening_star"] = is_evening_star.astype(int)

    # Composite signed candlestick score (-3 to +3)
    bull_score = (
        is_hammer.astype(float) * 1.2
        + is_bull_marubozu.astype(float) * 1.5
        + is_bull_engulfing.astype(float) * 1.8
        + is_morning_star.astype(float) * 2.0
    )
    bear_score = (
        is_shooting_star.astype(float) * 1.2
        + is_bear_marubozu.astype(float) * 1.5
        + is_bear_engulfing.astype(float) * 1.8
        + is_evening_star.astype(float) * 2.0
    )
    out["candle_pattern_score"] = (bull_score - bear_score).clip(-3.0, 3.0)

    # Multi-bar candle price-action & volume confirmation features
    out["wick_imbalance"] = (out["lower_wick_ratio"] - out["upper_wick_ratio"]).clip(-1.0, 1.0)
    out["close_pos_in_range"] = ((c - l) / candle_range).fillna(0.5).clip(0.0, 1.0)
    out["candle_score_3bar"] = out["candle_pattern_score"].rolling(3).sum().fillna(0.0).clip(-6.0, 6.0)

    vol_mult = out["volume_ratio"].clip(0.5, 3.0) if "volume_ratio" in out.columns else 1.0
    out["candle_vol_score"] = (out["candle_pattern_score"] * vol_mult).clip(-6.0, 6.0)

    # Signed consecutive green/red candle streak (capped at +/-5)
    dir_sign = np.sign(body).fillna(0.0)
    streaks = []
    cur = 0.0
    for s in dir_sign:
        if s > 0:
            cur = cur + 1.0 if cur > 0 else 1.0
        elif s < 0:
            cur = cur - 1.0 if cur < 0 else -1.0
        else:
            cur = 0.0
        streaks.append(max(-5.0, min(5.0, cur)))
    out["candle_streak"] = streaks
    return out


def _describe_row_patterns(row: pd.Series) -> tuple[str, str]:
    """Return `(pattern_names, bias_label)` for a single candle row."""
    found: list[str] = []
    if row.get("pat_morning_star", 0):
        found.append("Morning Star (Bullish)")
    if row.get("pat_evening_star", 0):
        found.append("Evening Star (Bearish)")
    if row.get("pat_bull_engulfing", 0):
        found.append("Bullish Engulfing")
    if row.get("pat_bear_engulfing", 0):
        found.append("Bearish Engulfing")
    if row.get("pat_bull_marubozu", 0):
        found.append("Bullish Marubozu")
    if row.get("pat_bear_marubozu", 0):
        found.append("Bearish Marubozu")
    if row.get("pat_hammer", 0):
        found.append("Hammer (Bullish)")
    if row.get("pat_shooting_star", 0):
        found.append("Shooting Star (Bearish)")
    if row.get("pat_inside_bar", 0):
        found.append("Inside Bar (Breakout Setup)")
    if row.get("pat_doji", 0):
        found.append("Doji (Indecision)")

    score = float(row.get("candle_pattern_score", 0.0))
    if score >= 0.8:
        bias = "Bullish"
    elif score <= -0.8:
        bias = "Bearish"
    elif float(row.get("body_ratio", 0.0)) >= 0.25:
        bias = "Mild Bullish"
    elif float(row.get("body_ratio", 0.0)) <= -0.25:
        bias = "Mild Bearish"
    else:
        bias = "Neutral / Indecision"

    if not found:
        if float(row.get("body_ratio", 0.0)) >= 0.25:
            found.append("Green Bullish Candle")
        elif float(row.get("body_ratio", 0.0)) <= -0.25:
            found.append("Red Bearish Candle")
        else:
            found.append("Small-Body Consolidation")

    return ", ".join(found), bias


def analyze_candle_status(df_ind: pd.DataFrame, ml_signal: str = "Neutral / Sideways", lookback: int = 10) -> dict[str, Any]:
    """Summarize latest candle status, recent detected patterns, and alignment with ML F&O signal."""
    if df_ind.empty:
        return {
            "latest_status": "N/A",
            "latest_bias": "Neutral",
            "body_pct": 0.0,
            "upper_wick_pct": 0.0,
            "lower_wick_pct": 0.0,
            "volume_confirmed": False,
            "alignment": "⚖️ Neutral",
            "recent_table": pd.DataFrame(),
        }

    latest = df_ind.iloc[-1]
    pat_str, bias = _describe_row_patterns(latest)
    vol_ratio = float(latest.get("volume_ratio", 1.0)) if pd.notna(latest.get("volume_ratio", 1.0)) else 1.0
    vol_confirmed = vol_ratio >= 1.2

    ml_bull = ml_signal == "Bullish"
    ml_bear = ml_signal == "Bearish"
    c_bull = "Bullish" in bias
    c_bear = "Bearish" in bias

    if (ml_bull and c_bull) or (ml_bear and c_bear):
        alignment = f"✅ Confirms {ml_signal}" + (" (High Volume)" if vol_confirmed else "")
    elif (ml_bull and c_bear) or (ml_bear and c_bull):
        alignment = f"⚠️ Conflicts with {ml_signal} (Candle is {bias})"
    else:
        alignment = f"⚖️ Neutral / Wait ({bias})"

    recent_rows: list[dict[str, Any]] = []
    tail_df = df_ind.tail(lookback).iloc[::-1]
    for dt, row in tail_df.iterrows():
        p_txt, b_txt = _describe_row_patterns(row)
        recent_rows.append(
            {
                "Time / Date": pd.Timestamp(dt).strftime("%Y-%m-%d %H:%M") if pd.Timestamp(dt).hour != 0 else pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "Close": round(float(row["Close"]), 2),
                "Candle Bias": b_txt,
                "Detected Pattern / Status": p_txt,
                "Body %": f"{float(row.get('body_ratio', 0.0)) * 100:+.1f}%",
                "Vol Ratio": f"{float(row.get('volume_ratio', 1.0)):.2f}x",
            }
        )

    return {
        "latest_status": pat_str,
        "latest_bias": bias,
        "body_pct": round(float(latest.get("body_ratio", 0.0)) * 100.0, 1),
        "upper_wick_pct": round(float(latest.get("upper_wick_ratio", 0.0)) * 100.0, 1),
        "lower_wick_pct": round(float(latest.get("lower_wick_ratio", 0.0)) * 100.0, 1),
        "volume_ratio": round(vol_ratio, 2),
        "volume_confirmed": vol_confirmed,
        "alignment": alignment,
        "recent_table": pd.DataFrame(recent_rows),
    }


def analyze_intraday_day_candles(df_ind: pd.DataFrame) -> dict[str, Any]:
    """Analyze all candles of the latest trading day (VWAP/open trend + volume-weighted candle bias)."""
    if df_ind is None or df_ind.empty:
        return {
            "day_candle_score": 0.0,
            "day_bias": "Neutral",
            "bull_candles": 0,
            "bear_candles": 0,
            "day_summary": "No intraday candle data",
        }

    idx_dates = pd.to_datetime(df_ind.index).date
    latest_day = idx_dates[-1]
    day_df = df_ind.loc[idx_dates == latest_day]
    if day_df.empty:
        day_df = df_ind.tail(15)

    n = len(day_df)
    bull_count = 0
    bear_count = 0
    weighted_sum = 0.0
    weight_total = 0.0

    for i, (_, row) in enumerate(day_df.iterrows()):
        _, bias = _describe_row_patterns(row)
        vol_r = float(row.get("volume_ratio", 1.0)) if pd.notna(row.get("volume_ratio", 1.0)) else 1.0
        recency_w = 2.0 if i >= max(0, n - 6) else 1.0
        w = max(0.5, min(vol_r, 3.0)) * recency_w
        if "Bullish" in bias:
            bull_count += 1
            weighted_sum += w
        elif "Bearish" in bias:
            bear_count += 1
            weighted_sum -= w
        weight_total += w

    candle_flow = (weighted_sum / weight_total) if weight_total > 0 else 0.0

    day_open = float(day_df["Open"].iloc[0])
    day_close = float(day_df["Close"].iloc[-1])
    day_high = float(day_df["High"].max())
    day_low = float(day_df["Low"].min())
    vols = day_df["Volume"].astype(float).clip(lower=0.0)
    if float(vols.sum()) > 0:
        session_vwap = float((day_df["Close"].astype(float) * vols).sum() / vols.sum())
    else:
        session_vwap = 0.5 * (day_high + day_low)

    above_open = 1.0 if day_close > day_open else (-1.0 if day_close < day_open else 0.0)
    above_vwap = 1.0 if day_close > session_vwap else (-1.0 if day_close < session_vwap else 0.0)
    range_pos = ((day_close - day_low) / max(day_high - day_low, 1e-6)) * 2.0 - 1.0  # -1..+1

    # Kaufman Efficiency Ratio (trend vs chop) + Ornstein-Uhlenbeck VWAP Z-score
    closes = day_df["Close"].astype(float).values
    if len(closes) >= 3:
        net_move = abs(closes[-1] - closes[0])
        path_sum = float(sum(abs(closes[i] - closes[i - 1]) for i in range(1, len(closes))))
        eff_ratio = float(net_move / path_sum) if path_sum > 1e-9 else 0.0
        day_std = float(day_df["Close"].astype(float).std())
    else:
        eff_ratio = 0.0
        day_std = 0.0
    vwap_scale = max(day_std, day_close * 0.0008, 1e-6)
    vwap_z = float((day_close - session_vwap) / vwap_scale)
    # Mean-revert toward VWAP when stretched on non-trending/choppy sessions
    ou_reversion = float(-0.30 * (1.0 - min(eff_ratio, 0.85)) * (vwap_z / (1.0 + abs(vwap_z))))

    raw_score = 0.45 * candle_flow + 0.25 * above_vwap + 0.15 * above_open + 0.15 * range_pos
    day_score = float(max(-1.0, min(1.0, raw_score)))
    day_bias = "Bullish" if day_score >= 0.18 else ("Bearish" if day_score <= -0.18 else "Neutral")

    vwap_pos = "Above VWAP" if day_close >= session_vwap else "Below VWAP"
    summary = f"{day_bias} Day ({bull_count}B / {bear_count}S candles, {vwap_pos} {session_vwap:,.1f}, ER {eff_ratio:.2f})"

    return {
        "day_candle_score": round(day_score, 4),
        "day_bias": day_bias,
        "bull_candles": bull_count,
        "bear_candles": bear_count,
        "session_vwap": round(session_vwap, 2),
        "vwap_zscore": round(vwap_z, 3),
        "efficiency_ratio": round(eff_ratio, 3),
        "ou_reversion": round(ou_reversion, 4),
        "day_summary": summary,
    }
