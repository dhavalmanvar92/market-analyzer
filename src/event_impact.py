from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
import re
from typing import Any
from urllib.parse import quote_plus

import feedparser
import numpy as np
import pandas as pd

from src.news_events import score_headline


def _clean_base_query(company_name: str, ticker: str) -> str:
    base_symbol = ticker.split(".")[0].lstrip("^")
    cleaned = re.sub(r"\b(Limited|Ltd\.?|Inc\.?|Corp\.?|PLC|Pvt\.?)\b", "", company_name, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned.lower() != base_symbol.lower():
        return f'"{cleaned}" OR {base_symbol}'
    return base_symbol


def _fetch_news_around_date(query_base: str, target_date: pd.Timestamp) -> list[dict[str, Any]]:
    """Fetch Google News RSS headlines in a [-2d, +1d] window around a historical shock date."""
    start_str = (target_date - timedelta(days=2)).strftime("%Y-%m-%d")
    end_str = (target_date + timedelta(days=2)).strftime("%Y-%m-%d")
    q = f"({query_base}) after:{start_str} before:{end_str}"
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"

    results: list[dict[str, Any]] = []
    try:
        feed = feedparser.parse(url)
        for entry in (feed.entries or [])[:5]:
            title = getattr(entry, "title", "").strip()
            if not title:
                continue
            scored = score_headline(title)
            source = ""
            if hasattr(entry, "source") and isinstance(entry.source, dict):
                source = entry.source.get("title", "")
            results.append(
                {
                    "shock_date": target_date.strftime("%Y-%m-%d"),
                    "title": title,
                    "source": source or "Google News",
                    "url": getattr(entry, "link", ""),
                    "event_type": scored["event_type"],
                    "sentiment_label": scored["sentiment_label"],
                    "sentiment_score": scored["sentiment_score"],
                }
            )
    except Exception:
        pass
    return results


def detect_historical_price_events(
    df_ind: pd.DataFrame,
    info: dict[str, Any] | None = None,
    z_threshold: float = 1.8,
    max_shocks: int = 12,
) -> pd.DataFrame:
    """Detect significant historical price-shock days and corporate action dates from OHLCV history."""
    df = df_ind.copy()
    df["fwd_1d"] = df["Close"].shift(-1) / df["Close"] - 1.0
    df["fwd_3d"] = df["Close"].shift(-3) / df["Close"] - 1.0
    df["fwd_5d"] = df["Close"].shift(-5) / df["Close"] - 1.0

    vol = df["vol_20d"].replace(0, np.nan)
    df["zscore"] = (df["ret_1d"] / vol).replace([np.inf, -np.inf], np.nan)

    shocks = df[df["zscore"].abs() >= z_threshold].copy()
    shocks["abs_z"] = shocks["zscore"].abs()
    shocks = shocks.sort_values("abs_z", ascending=False).head(max_shocks)

    rows: list[dict[str, Any]] = []
    for dt, row in shocks.iterrows():
        direction = "Surge (Up)" if row["ret_1d"] > 0 else "Drop (Down)"
        rows.append(
            {
                "Date": dt.strftime("%Y-%m-%d"),
                "Timestamp": dt,
                "Trigger": direction,
                "Move %": round(float(row["ret_1d"]) * 100.0, 2),
                "Z-Score": round(float(row["zscore"]), 2),
                "Volume Ratio": round(float(row.get("volume_ratio", 1.0)), 2),
                "1D After %": round(float(row["fwd_1d"]) * 100.0, 2) if pd.notna(row["fwd_1d"]) else np.nan,
                "3D After %": round(float(row["fwd_3d"]) * 100.0, 2) if pd.notna(row["fwd_3d"]) else np.nan,
                "5D After %": round(float(row["fwd_5d"]) * 100.0, 2) if pd.notna(row["fwd_5d"]) else np.nan,
            }
        )

    # Also include known corporate actions (dividends/splits) within the history range
    if info and info.get("events"):
        min_dt = df.index.min()
        max_dt = df.index.max()
        existing_dates = {r["Date"] for r in rows}
        for ev in info["events"]:
            try:
                ev_dt = pd.Timestamp(ev["date"])
            except Exception:
                continue
            if min_dt <= ev_dt <= max_dt and ev["date"] not in existing_dates:
                # Find nearest trading day on or after ev_dt
                idx = df.index.searchsorted(ev_dt)
                if idx < len(df.index):
                    td = df.index[idx]
                    r = df.loc[td]
                    rows.append(
                        {
                            "Date": td.strftime("%Y-%m-%d"),
                            "Timestamp": td,
                            "Trigger": ev["type"],
                            "Move %": round(float(r["ret_1d"]) * 100.0, 2) if pd.notna(r["ret_1d"]) else 0.0,
                            "Z-Score": round(float(r["zscore"]), 2) if pd.notna(r["zscore"]) else 0.0,
                            "Volume Ratio": round(float(r.get("volume_ratio", 1.0)), 2),
                            "1D After %": round(float(r["fwd_1d"]) * 100.0, 2) if pd.notna(r["fwd_1d"]) else np.nan,
                            "3D After %": round(float(r["fwd_3d"]) * 100.0, 2) if pd.notna(r["fwd_3d"]) else np.nan,
                            "5D After %": round(float(r["fwd_5d"]) * 100.0, 2) if pd.notna(r["fwd_5d"]) else np.nan,
                        }
                    )

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows).sort_values("Date", ascending=False).reset_index(drop=True)
    return out


def analyze_past_events_and_impact(
    ticker: str,
    company_name: str,
    df_ind: pd.DataFrame,
    info: dict[str, Any] | None = None,
    recent_news_df: pd.DataFrame | None = None,
    fetch_historical_news: bool = True,
) -> dict[str, Any]:
    """Correlate historical price shocks with past news/events and measure post-event follow-through."""
    events_df = detect_historical_price_events(df_ind, info=info, z_threshold=1.8, max_shocks=10)

    matched_news_by_date: dict[str, list[dict[str, Any]]] = {}
    if fetch_historical_news and not events_df.empty:
        query_base = _clean_base_query(company_name or ticker, ticker)
        top_dates = events_df["Timestamp"].tolist()[:6]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(_fetch_news_around_date, query_base, dt): dt for dt in top_dates}
            for fut in as_completed(futures):
                dt = futures[fut]
                try:
                    items = fut.result()
                    if items:
                        matched_news_by_date[dt.strftime("%Y-%m-%d")] = items
                except Exception:
                    pass

    # Attach top matched headline & event type to each historical shock row
    if not events_df.empty:
        headlines = []
        ev_types = []
        sentiments = []
        urls = []
        for _, row in events_df.iterrows():
            d_str = row["Date"]
            items = matched_news_by_date.get(d_str, [])
            if items:
                # Prefer non-general event or strongest sentiment headline
                best = sorted(items, key=lambda x: (x["event_type"] != "General News", abs(x["sentiment_score"])), reverse=True)[0]
                headlines.append(best["title"])
                ev_types.append(best["event_type"])
                sentiments.append(best["sentiment_label"])
                urls.append(best["url"])
            else:
                headlines.append("Price/Volume Technical Shock (no archived RSS headline)")
                ev_types.append(row["Trigger"] if row["Trigger"] in ("Dividend", "Stock Split") else "Technical / Market")
                sentiments.append("Bullish" if row["Move %"] > 0 else "Bearish")
                urls.append("")

        events_df["Likely Event / Headline"] = headlines
        events_df["Event Category"] = ev_types
        events_df["News Sentiment"] = sentiments
        events_df["URL"] = urls

    # Measure post-shock drift (Up shocks vs Down shocks) across full history
    df_hist = df_ind.copy()
    df_hist["fwd_1d"] = df_hist["Close"].shift(-1) / df_hist["Close"] - 1.0
    df_hist["fwd_3d"] = df_hist["Close"].shift(-3) / df_hist["Close"] - 1.0
    df_hist["fwd_5d"] = df_hist["Close"].shift(-5) / df_hist["Close"] - 1.0
    vol = df_hist["vol_20d"].replace(0, np.nan)
    df_hist["zscore"] = df_hist["ret_1d"] / vol

    up_shocks = df_hist[df_hist["zscore"] >= 1.8]
    down_shocks = df_hist[df_hist["zscore"] <= -1.8]

    drift_rows = []
    for label, sub in [("After >1.8σ Surge", up_shocks), ("After >1.8σ Drop", down_shocks)]:
        if not sub.empty:
            drift_rows.append(
                {
                    "Regime": label,
                    "Occurrences": int(len(sub)),
                    "Avg 1D After %": round(float(sub["fwd_1d"].mean()) * 100.0, 2),
                    "Avg 3D After %": round(float(sub["fwd_3d"].mean()) * 100.0, 2),
                    "Avg 5D After %": round(float(sub["fwd_5d"].mean()) * 100.0, 2),
                    "Up Win Rate (3D) %": round(float((sub["fwd_3d"] > 0).mean()) * 100.0, 1),
                }
            )
    drift_df = pd.DataFrame(drift_rows)

    # Also measure impact by Event Category from matched historical + recent news aligned to trading days
    cat_records: list[dict[str, Any]] = []
    if not events_df.empty:
        for _, r in events_df.iterrows():
            if pd.notna(r["1D After %"]):
                cat_records.append(
                    {
                        "Event Category": r["Event Category"],
                        "Same-Day Move %": r["Move %"],
                        "1D After %": r["1D After %"],
                        "3D After %": r["3D After %"],
                        "5D After %": r["5D After %"],
                    }
                )

    if recent_news_df is not None and not recent_news_df.empty:
        for _, art in recent_news_df.iterrows():
            pub_dt = pd.Timestamp(art["published_utc"]).tz_localize(None).normalize()
            idx = df_hist.index.searchsorted(pub_dt)
            if idx < len(df_hist.index):
                td = df_hist.index[idx]
                row = df_hist.loc[td]
                if pd.notna(row["fwd_1d"]):
                    cat_records.append(
                        {
                            "Event Category": art["event_type"],
                            "Same-Day Move %": round(float(row["ret_1d"]) * 100.0, 2) if pd.notna(row["ret_1d"]) else 0.0,
                            "1D After %": round(float(row["fwd_1d"]) * 100.0, 2),
                            "3D After %": round(float(row["fwd_3d"]) * 100.0, 2) if pd.notna(row["fwd_3d"]) else np.nan,
                            "5D After %": round(float(row["fwd_5d"]) * 100.0, 2) if pd.notna(row["fwd_5d"]) else np.nan,
                        }
                    )

    if cat_records:
        cat_raw = pd.DataFrame(cat_records)
        category_impact_df = (
            cat_raw.groupby("Event Category", as_index=False)
            .agg(
                Events=("Same-Day Move %", "count"),
                Avg_Same_Day_Move=("Same-Day Move %", "mean"),
                Avg_1D_After=("1D After %", "mean"),
                Avg_3D_After=("3D After %", "mean"),
                Avg_5D_After=("5D After %", "mean"),
            )
            .round(2)
        )
        category_impact_df.columns = [
            "Event Category",
            "Events",
            "Avg Same-Day %",
            "Avg 1D After %",
            "Avg 3D After %",
            "Avg 5D After %",
        ]
    else:
        category_impact_df = pd.DataFrame()

    # Compute stock-specific sensitivity multiplier (0.5x to 2.0x) from empirical post-shock magnitude
    sensitivity_multiplier = 1.0
    if not events_df.empty and events_df["1D After %"].notna().any():
        avg_abs_follow = float(events_df["1D After %"].abs().mean())
        # Normalize relative to ~1.2% baseline 1D post-event move
        sensitivity_multiplier = float(np.clip(avg_abs_follow / 1.2, 0.6, 1.8))

    return {
        "events_df": events_df.drop(columns=["Timestamp"]) if not events_df.empty else events_df,
        "drift_df": drift_df,
        "category_impact_df": category_impact_df,
        "sensitivity_multiplier": round(sensitivity_multiplier, 2),
    }
