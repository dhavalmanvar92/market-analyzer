from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
from typing import Any
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.time_utils import to_ist


_ANALYZER = SentimentIntensityAnalyzer()
# Augment VADER lexicon with Indian/global equity market terms
_MARKET_LEXICON = {
    "upgrade": 2.0,
    "upgraded": 2.0,
    "outperform": 1.8,
    "overweight": 1.5,
    "buyback": 1.8,
    "dividend": 1.2,
    "bonus": 1.5,
    "beat": 1.8,
    "beats": 1.8,
    "surge": 2.0,
    "surges": 2.0,
    "rally": 1.8,
    "rallies": 1.8,
    "breakout": 1.6,
    "order win": 2.0,
    "acquisition": 1.0,
    "expansion": 1.3,
    "profit": 1.3,
    "downgrade": -2.2,
    "downgraded": -2.2,
    "underperform": -1.8,
    "underweight": -1.5,
    "miss": -1.8,
    "misses": -1.8,
    "plunge": -2.3,
    "plunges": -2.3,
    "slump": -2.0,
    "tumble": -2.0,
    "penalty": -2.0,
    "fine": -1.6,
    "sebi": -0.5,
    "probe": -2.0,
    "investigation": -2.0,
    "lawsuit": -1.8,
    "fraud": -2.8,
    "default": -2.5,
    "resigns": -1.5,
    "layoffs": -1.5,
    "loss": -1.6,
    "decline": -1.5,
}
_ANALYZER.lexicon.update(_MARKET_LEXICON)


EVENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Earnings / Results", ("q1", "q2", "q3", "q4", "quarter", "earnings", "results", "ebitda", "revenue", "profit", "pat", "margin")),
    ("Corporate Action / Deal", ("dividend", "split", "bonus", "buyback", "merger", "acqui", "stake", "ipo", "rights issue", "order win", "contract")),
    ("Regulatory / Policy", ("sebi", "rbi", "govt", "government", "tax", "gst", "policy", "regulator", "penalty", "notice", "court", "compliance")),
    ("Analyst / Target", ("target", "upgrade", "downgrade", "brokerage", "rating", "buy", "sell", "hold", "outperform", "jefferies", "motilal", "morgan", "goldman")),
    ("Macro / Sector", ("nifty", "sensex", "inflation", "rate", "fed", "crude", "rupee", "export", "import", "tariff", "sector")),
]


def classify_event(text: str) -> str:
    lower = text.lower()
    for category, keywords in EVENT_RULES:
        if any(kw in lower for kw in keywords):
            return category
    return "General News"


def score_headline(title: str, summary: str = "") -> dict[str, Any]:
    combined = f"{title}. {summary}".strip()
    scores = _ANALYZER.polarity_scores(combined)
    compound = float(scores["compound"])
    if compound >= 0.15:
        label = "Bullish"
    elif compound <= -0.15:
        label = "Bearish"
    else:
        label = "Neutral"
    return {
        "sentiment_score": round(compound, 4),
        "sentiment_label": label,
        "event_type": classify_event(combined),
    }


def _parse_pub_date(raw_date: Any) -> datetime:
    if isinstance(raw_date, (int, float)):
        return datetime.fromtimestamp(raw_date, tz=timezone.utc)
    if isinstance(raw_date, str) and raw_date.strip():
        try:
            dt = parsedate_to_datetime(raw_date)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
        try:
            dt = pd.to_datetime(raw_date, utc=True).to_pydatetime()
            return dt
        except Exception:
            pass
    return datetime.now(timezone.utc)


def _fetch_google_news_rss(query: str, max_items: int = 25) -> list[dict[str, Any]]:
    encoded = quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(url)
    articles: list[dict[str, Any]] = []
    for entry in (feed.entries or [])[:max_items]:
        title = getattr(entry, "title", "").strip()
        if not title:
            continue
        source = ""
        if hasattr(entry, "source") and isinstance(entry.source, dict):
            source = entry.source.get("title", "")
        pub_dt = _parse_pub_date(getattr(entry, "published", ""))
        articles.append({
            "title": title,
            "summary": "",
            "source": source or "Google News",
            "url": getattr(entry, "link", ""),
            "published_utc": pub_dt,
        })
    return articles


def _fetch_yahoo_news(ticker: str, max_items: int = 15) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    try:
        raw_news = yf.Ticker(ticker).news or []
    except Exception:
        return articles

    for item in raw_news[:max_items]:
        # Support both legacy flat structure and newer yfinance nested 'content' structure
        content = item.get("content", item) if isinstance(item, dict) else {}
        title = (content.get("title") or "").strip()
        if not title:
            continue
        summary = (content.get("summary") or "").strip()
        pub_raw = content.get("pubDate") or content.get("providerPublishTime") or item.get("providerPublishTime")
        pub_dt = _parse_pub_date(pub_raw)
        provider = content.get("provider")
        if isinstance(provider, dict):
            source = provider.get("displayName", "Yahoo Finance")
        else:
            source = item.get("publisher", "Yahoo Finance")
        canonical = content.get("canonicalUrl")
        if isinstance(canonical, dict):
            url = canonical.get("url", "")
        else:
            url = content.get("link") or item.get("link") or ""
        articles.append({
            "title": title,
            "summary": summary,
            "source": source,
            "url": url,
            "published_utc": pub_dt,
        })
    return articles


def _clean_company_query(company_name: str, ticker: str) -> str:
    base_symbol = ticker.split(".")[0]
    cleaned = re.sub(r"\b(Limited|Ltd\.?|Inc\.?|Corp\.?|PLC|Pvt\.?)\b", "", company_name, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned.lower() != base_symbol.lower():
        return f'"{cleaned}" OR {base_symbol} stock'
    return f"{base_symbol} share price stock"


def fetch_news_and_events(
    ticker: str,
    company_name: str = "",
    max_articles: int = 35,
) -> dict[str, Any]:
    """Fetch, deduplicate, and score live news & corporate events for a target stock."""
    query = _clean_company_query(company_name or ticker, ticker)
    raw_articles = _fetch_google_news_rss(query, max_items=25) + _fetch_yahoo_news(ticker, max_items=15)

    seen_titles: set[str] = set()
    now_utc = datetime.now(timezone.utc)
    processed: list[dict[str, Any]] = []

    for art in raw_articles:
        norm_title = re.sub(r"[^a-z0-9]+", " ", art["title"].lower()).strip()
        if not norm_title or norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)

        scored = score_headline(art["title"], art["summary"])
        age_hours = max(0.0, (now_utc - art["published_utc"]).total_seconds() / 3600.0)
        # Exponential recency decay (half-life ~48 hours)
        recency_weight = math.exp(-age_hours / 48.0)

        processed.append({
            "published_utc": art["published_utc"],
            "published_local": to_ist(art["published_utc"]).strftime("%Y-%m-%d %H:%M"),
            "age_hours": round(age_hours, 1),
            "title": art["title"],
            "source": art["source"],
            "url": art["url"],
            "event_type": scored["event_type"],
            "sentiment_score": scored["sentiment_score"],
            "sentiment_label": scored["sentiment_label"],
            "recency_weight": round(recency_weight, 4),
        })

    processed.sort(key=lambda x: x["published_utc"], reverse=True)
    processed = processed[:max_articles]

    if not processed:
        return {
            "articles": pd.DataFrame(),
            "weighted_sentiment": 0.0,
            "avg_sentiment": 0.0,
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "sentiment_regime": "Neutral",
            "event_breakdown": {},
        }

    df = pd.DataFrame(processed)
    total_w = df["recency_weight"].sum()
    weighted_sent = float((df["sentiment_score"] * df["recency_weight"]).sum() / total_w) if total_w > 0 else 0.0
    avg_sent = float(df["sentiment_score"].mean())

    bullish_count = int((df["sentiment_label"] == "Bullish").sum())
    bearish_count = int((df["sentiment_label"] == "Bearish").sum())
    neutral_count = int((df["sentiment_label"] == "Neutral").sum())

    if weighted_sent >= 0.12:
        regime = "Bullish"
    elif weighted_sent <= -0.12:
        regime = "Bearish"
    else:
        regime = "Neutral"

    event_breakdown = df["event_type"].value_counts().to_dict()

    return {
        "articles": df,
        "weighted_sentiment": round(weighted_sent, 4),
        "avg_sentiment": round(avg_sent, 4),
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "neutral_count": neutral_count,
        "sentiment_regime": regime,
        "event_breakdown": event_breakdown,
    }
