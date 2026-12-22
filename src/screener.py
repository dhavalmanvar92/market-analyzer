from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from src.angel_client import fetch_angel_ltp, load_angel_session
from src.indicators import add_technical_indicators
from src.market_data import fetch_stock_history, fetch_stock_info
from src.news_events import fetch_news_and_events
from src.predictor import train_and_predict


POPULAR_OPPORTUNITY_UNIVERSE = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "SBIN.NS",
    "BAJFINANCE.NS",
    "LT.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "AXISBANK.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TRENT.NS",
    "TITAN.NS",
]


def _analyze_single_candidate(ticker: str, horizon_days: int) -> dict[str, Any] | None:
    try:
        info = fetch_stock_info(ticker)
        df_raw = fetch_stock_history(ticker, period="2y", interval="1d")
        df_ind = add_technical_indicators(df_raw)
        news = fetch_news_and_events(ticker, company_name=info["name"], max_articles=20)
        forecast = train_and_predict(
            df_ind,
            horizon=horizon_days,
            weighted_sentiment=news["weighted_sentiment"],
        )

        exp_ret_pct = float(forecast["final_expected_ret"]) * 100.0
        bull_prob_pct = float(forecast["final_bullish_prob"]) * 100.0
        sent_score = float(news["weighted_sentiment"])

        # Composite score rewarding positive expected return, high bullish probability, and positive news
        opp_score = exp_ret_pct * 2.0 + (bull_prob_pct - 50.0) * 0.25 + sent_score * 8.0

        art_df = news["articles"]
        top_headline = "No major recent headline"
        top_event = "General"
        if art_df is not None and not art_df.empty:
            best_row = art_df.iloc[0]
            top_headline = str(best_row["title"])
            top_event = str(best_row["event_type"])

        cur_px = float(forecast["last_close"])
        pred_px = float(forecast["predicted_price"])
        ang_sess = load_angel_session()
        if ang_sess and cur_px > 0:
            try:
                ang_res = fetch_angel_ltp(ang_sess["api_key"], ang_sess["jwt_token"], ticker)
                if ang_res.get("price") is not None:
                    ratio = float(ang_res["price"]) / cur_px
                    cur_px = float(ang_res["price"])
                    pred_px *= ratio
            except Exception:
                pass

        return {
            "Ticker": ticker,
            "Company": info["name"],
            "Current Price": round(cur_px, 2),
            "Predicted Price": round(pred_px, 2),
            "Expected Gain %": round(exp_ret_pct, 2),
            "Bullish Prob %": round(bull_prob_pct, 1),
            "Signal": forecast["signal"],
            "News Sentiment": news["sentiment_regime"],
            "Sentiment Score": round(sent_score, 3),
            "Top Event": top_event,
            "Top Catalyst Headline": top_headline,
            "Opportunity Score": round(opp_score, 2),
        }
    except Exception:
        return None


def scan_event_opportunities(
    tickers: list[str] | None = None,
    horizon_days: int = 5,
) -> pd.DataFrame:
    """Scan popular NSE shares in parallel and rank by event/news + ML expected gain."""
    universe = tickers or POPULAR_OPPORTUNITY_UNIVERSE
    rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_analyze_single_candidate, t, horizon_days) for t in universe]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                rows.append(res)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("Opportunity Score", ascending=False).reset_index(drop=True)
    return df
