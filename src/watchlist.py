from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.angel_client import fetch_angel_ltp, load_angel_session
from src.cloud_storage import load_json_doc, save_json_doc
from src.indicators import add_technical_indicators
from src.market_data import fetch_live_ltp, fetch_stock_history, fetch_stock_info, normalize_ticker
from src.news_events import fetch_news_and_events
from src.predictor import train_and_predict
from src.time_utils import now_ist, today_ist


DATA_DIR = Path("data")
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
PREDICTION_LOG_FILE = DATA_DIR / "prediction_log.json"
DEFAULT_WATCHLIST = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_watchlist() -> list[str]:
    items = load_json_doc("watchlist.json", list(DEFAULT_WATCHLIST))
    if isinstance(items, list):
        return [normalize_ticker(str(x)) for x in items if str(x).strip()]
    return list(DEFAULT_WATCHLIST)


def save_watchlist(tickers: list[str]) -> list[str]:
    cleaned = list(dict.fromkeys(normalize_ticker(t) for t in tickers if t.strip()))
    save_json_doc("watchlist.json", cleaned)
    return cleaned


def add_to_watchlist(ticker: str) -> list[str]:
    current = load_watchlist()
    norm = normalize_ticker(ticker)
    if norm not in current:
        current.append(norm)
    return save_watchlist(current)


def remove_from_watchlist(ticker: str) -> list[str]:
    norm = normalize_ticker(ticker)
    current = [t for t in load_watchlist() if t != norm]
    return save_watchlist(current)


def load_prediction_log() -> list[dict[str, Any]]:
    data = load_json_doc("prediction_log.json", [])
    return data if isinstance(data, list) else []


def save_prediction_log(entries: list[dict[str, Any]]) -> None:
    save_json_doc("prediction_log.json", entries)


def update_prediction_snapshot(
    index: int,
    new_target_date: str,
    new_horizon_days: int,
    new_predicted_price: float,
) -> list[dict[str, Any]]:
    """Edit a saved prediction snapshot at `index` and persist to disk."""
    entries = load_prediction_log()
    if 0 <= index < len(entries):
        row = entries[index]
        base_close = float(row.get("base_close", 0.0))
        row["target_date"] = new_target_date.strip()
        row["horizon_days"] = int(new_horizon_days)
        row["predicted_price"] = round(float(new_predicted_price), 2)
        if base_close > 0:
            row["expected_ret_pct"] = round(((float(new_predicted_price) - base_close) / base_close) * 100.0, 2)
        save_prediction_log(entries)
    return entries


def delete_prediction_snapshot(index: int) -> list[dict[str, Any]]:
    """Delete a single saved prediction snapshot at `index` and persist to disk."""
    entries = load_prediction_log()
    if 0 <= index < len(entries):
        entries.pop(index)
        save_prediction_log(entries)
    return entries


def upsert_prediction_snapshots(new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Save prediction snapshots, deduplicating by (snapshot_date, ticker, horizon_days)."""
    existing = load_prediction_log()
    key_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in existing:
        k = (str(row.get("snapshot_date", "")), str(row.get("ticker", "")), int(row.get("horizon_days", 1)))
        key_map[k] = row

    for row in new_rows:
        k = (str(row.get("snapshot_date", "")), str(row.get("ticker", "")), int(row.get("horizon_days", 1)))
        key_map[k] = row

    merged = sorted(
        key_map.values(),
        key=lambda r: (str(r.get("snapshot_date", "")), str(r.get("ticker", ""))),
        reverse=True,
    )
    save_prediction_log(merged)
    return merged


def analyze_single_watchlist_share(
    raw_t: str,
    horizon_days: int = 1,
    period: str = "2y",
    ang_key: str = "",
    ang_tok: str = "",
) -> dict[str, Any]:
    """Analyze a single watchlist share and return its prediction row."""
    now_ts = now_ist()
    today_str = now_ts.strftime("%Y-%m-%d")
    time_str = now_ts.strftime("%H:%M:%S")
    t = normalize_ticker(raw_t)

    info = fetch_stock_info(t)
    df_raw = fetch_stock_history(t, period=period, interval="1d")
    df_ind = add_technical_indicators(df_raw)
    news = fetch_news_and_events(t, company_name=info["name"])
    forecast = train_and_predict(
        df_ind,
        horizon=horizon_days,
        weighted_sentiment=news["weighted_sentiment"],
    )
    live_close = float(forecast["last_close"])
    pred_price = float(forecast["predicted_price"])
    low_80 = float(forecast["low_80"])
    high_80 = float(forecast["high_80"])
    if ang_key and ang_tok:
        try:
            ang_res = fetch_angel_ltp(ang_key, ang_tok, t)
            if ang_res.get("price") is not None and live_close > 0:
                ratio = float(ang_res["price"]) / live_close
                live_close = float(ang_res["price"])
                pred_price *= ratio
                low_80 *= ratio
                high_80 *= ratio
        except Exception:
            pass

    prev_close = info.get("previous_close") or (
        float(df_raw["Close"].iloc[-2]) if len(df_raw) > 1 else live_close
    )
    day_chg_pct = ((live_close - prev_close) / prev_close * 100.0) if prev_close else 0.0
    target_dt = pd.bdate_range(start=forecast["last_date"], periods=horizon_days + 1)[-1]
    return {
        "snapshot_date": today_str,
        "updated_time": time_str,
        "base_date": pd.Timestamp(forecast["last_date"]).strftime("%Y-%m-%d"),
        "target_date": target_dt.strftime("%Y-%m-%d"),
        "ticker": t,
        "name": info["name"],
        "horizon_days": int(horizon_days),
        "base_close": round(live_close, 2),
        "day_chg_pct": round(day_chg_pct, 2),
        "predicted_price": round(pred_price, 2),
        "expected_ret_pct": round(float(forecast["final_expected_ret"]) * 100.0, 2),
        "low_80": round(low_80, 2),
        "high_80": round(high_80, 2),
        "signal": forecast["signal"],
        "bullish_prob_pct": round(float(forecast["final_bullish_prob"]) * 100.0, 1),
        "news_sentiment": news["sentiment_regime"],
    }


def run_watchlist_predictions(
    tickers: list[str],
    horizon_days: int = 1,
    period: str = "2y",
    save_snapshot: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Run live ML + news prediction for every ticker in the watchlist and optionally save snapshot."""
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    ang_sess = load_angel_session()
    ang_key = ang_sess["api_key"] if ang_sess else ""
    ang_tok = ang_sess["jwt_token"] if ang_sess else ""

    for raw_t in tickers:
        t = normalize_ticker(raw_t)
        try:
            results.append(
                analyze_single_watchlist_share(
                    t, horizon_days=horizon_days, period=period, ang_key=ang_key, ang_tok=ang_tok
                )
            )
        except Exception as exc:
            errors.append(f"{t}: {exc}")

    if results and save_snapshot:
        upsert_prediction_snapshots(results)

    return pd.DataFrame(results), errors


def evaluate_snapshots_with_history(
    snapshots: list[dict[str, Any]],
    history_by_ticker: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare saved predictions against actual closing prices from `history_by_ticker`."""
    eval_rows: list[dict[str, Any]] = []
    hits = 0
    evaluated = 0
    abs_err_pcts: list[float] = []

    for snap in snapshots:
        t = snap["ticker"]
        base_close = float(snap["base_close"])
        pred_price = float(snap["predicted_price"])
        low_80 = float(snap["low_80"])
        high_80 = float(snap["high_80"])
        target_ts = pd.Timestamp(snap["target_date"])

        df_h = history_by_ticker.get(t)
        actual_close: float | None = None
        actual_date_str = f"Waiting ({snap['target_date']})"
        latest_close: float | None = None
        latest_date_str = "N/A"

        if df_h is not None and not df_h.empty:
            latest_close = float(df_h["Close"].iloc[-1])
            latest_date_str = pd.Timestamp(df_h.index[-1]).strftime("%Y-%m-%d")
            on_or_after = df_h[df_h.index >= target_ts]
            if not on_or_after.empty:
                actual_close = float(on_or_after["Close"].iloc[0])
                actual_date_str = pd.Timestamp(on_or_after.index[0]).strftime("%Y-%m-%d")

        if actual_close is not None:
            actual_ret_pct = ((actual_close - base_close) / base_close) * 100.0
            err_val = actual_close - pred_price
            err_pct = (abs(err_val) / actual_close) * 100.0 if actual_close else 0.0
            pred_dir = pred_price - base_close
            act_dir = actual_close - base_close
            dir_hit = (pred_dir >= 0 and act_dir >= 0) or (pred_dir < 0 and act_dir < 0)
            in_band = low_80 <= actual_close <= high_80

            evaluated += 1
            if dir_hit:
                hits += 1
            abs_err_pcts.append(err_pct)

            eval_rows.append(
                {
                    "Saved On": snap["snapshot_date"],
                    "Target Date": snap["target_date"],
                    "Status": f"✅ Evaluated ({actual_date_str})",
                    "Ticker": t,
                    "Horizon (D)": snap["horizon_days"],
                    "Base Close": f"{base_close:,.2f}",
                    "Predicted Price": f"{pred_price:,.2f}",
                    "Latest / Actual Price": f"{actual_close:,.2f}",
                    "Pred %": f"{float(snap['expected_ret_pct']):+.2f}%",
                    "Actual / So-Far %": f"{actual_ret_pct:+.2f}%",
                    "Abs Error %": f"{err_pct:.2f}%",
                    "Direction": "✅ Hit" if dir_hit else "❌ Miss",
                    "In 80% Band": "✅ Yes" if in_band else "❌ No",
                }
            )
        else:
            latest_str = f"{latest_close:,.2f}" if latest_close is not None else f"{base_close:,.2f}"
            so_far_pct = (
                ((latest_close - base_close) / base_close) * 100.0 if latest_close is not None else 0.0
            )
            diff_to_pred = (
                (abs(latest_close - pred_price) / latest_close) * 100.0
                if latest_close is not None and latest_close > 0
                else 0.0
            )
            saved_ts = pd.Timestamp(snap["snapshot_date"])
            cal_gap = (target_ts - saved_ts).days
            h_days = int(snap.get("horizon_days", 1))
            if cal_gap > h_days:
                wait_reason = f"Next Trading Day {snap['target_date']} ({h_days}D; weekend/holiday)"
            else:
                wait_reason = f"{snap['target_date']} ({h_days}D)"
            eval_rows.append(
                {
                    "Saved On": snap["snapshot_date"],
                    "Target Date": snap["target_date"],
                    "Status": f"⏳ Waiting: {wait_reason} | Latest {latest_date_str}",
                    "Ticker": t,
                    "Horizon (D)": snap["horizon_days"],
                    "Base Close": f"{base_close:,.2f}",
                    "Predicted Price": f"{pred_price:,.2f}",
                    "Latest / Actual Price": latest_str,
                    "Pred %": f"{float(snap['expected_ret_pct']):+.2f}%",
                    "Actual / So-Far %": f"{so_far_pct:+.2f}%",
                    "Abs Error %": f"{diff_to_pred:.2f}% (live)",
                    "Direction": "⏳ Tracking",
                    "In 80% Band": "✅ Yes (live)" if (latest_close is not None and low_80 <= latest_close <= high_80) else "⏳ Tracking",
                }
            )

    summary = {
        "total_saved": len(snapshots),
        "evaluated": evaluated,
        "direction_hit_rate": round((hits / evaluated) * 100.0, 1) if evaluated > 0 else 0.0,
        "mean_abs_err_pct": round(sum(abs_err_pcts) / len(abs_err_pcts), 2) if abs_err_pcts else 0.0,
    }
    return pd.DataFrame(eval_rows), summary


def compare_saved_predictions_live(snapshots: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch recent price history (plus live price for today if target_date <= today) and compare."""
    tickers = list(dict.fromkeys(s["ticker"] for s in snapshots))
    history_map: dict[str, pd.DataFrame] = {}
    today_ts = pd.Timestamp(today_ist())

    ang_sess = load_angel_session()
    ang_key = ang_sess["api_key"] if ang_sess else ""
    ang_tok = ang_sess["jwt_token"] if ang_sess else ""

    for t in tickers:
        try:
            df_h = fetch_stock_history(t, period="3mo", interval="1d")
        except Exception:
            df_h = pd.DataFrame()

        # If today's daily candle isn't closed/published yet, inject live price so target_date == today evaluates immediately
        has_today = (not df_h.empty) and (df_h.index.max().normalize() >= today_ts)
        if not has_today:
            try:
                ltp_info = fetch_live_ltp(t, angel_api_key=ang_key, angel_jwt_token=ang_tok)
                if ltp_info.get("price") is not None:
                    live_row = pd.DataFrame(
                        {"Close": [float(ltp_info["price"])]},
                        index=pd.DatetimeIndex([today_ts]),
                    )
                    df_h = pd.concat([df_h, live_row]) if not df_h.empty else live_row
            except Exception:
                pass

        if not df_h.empty:
            history_map[t] = df_h

    return evaluate_snapshots_with_history(snapshots, history_map)
