from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import calendar
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.angel_client import fetch_angel_ltp, load_angel_session
from src.cloud_storage import load_json_doc, save_json_doc
from src.indicators import add_technical_indicators
from src.market_data import fetch_stock_history, fetch_stock_info
from src.news_events import fetch_news_and_events
from src.predictor import train_and_predict
from src.time_utils import now_ist, today_ist


FNO_LOG_FILE = Path("data/fno_prediction_log.json")

FNO_STOCK_UNIVERSE = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "TCS.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
    "TATAMOTORS.NS",
    "AXISBANK.NS",
    "LT.NS",
    "MARUTI.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "SUNPHARMA.NS",
]


FNO_PRESETS = [
    "^NSEI",
    "^NSEBANK",
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "TCS.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
    "TATAMOTORS.NS",
    "AXISBANK.NS",
    "LT.NS",
    "MARUTI.NS",
    "BHARTIARTL.NS",
]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _last_thursday_of_month(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    # Thursday is weekday() == 3
    offset = (d.weekday() - 3) % 7
    return d - timedelta(days=offset)


def get_indian_fno_expiries(reference_date: date | None = None) -> list[dict[str, Any]]:
    """Return standard Indian NSE Weekly (Thursday) and Monthly (Last Thursday) F&O expiry choices."""
    today = reference_date or today_ist()

    # Next two Thursdays for Weekly Index Options
    days_to_thu = (3 - today.weekday()) % 7
    this_thu = today + timedelta(days=days_to_thu)
    next_thu = this_thu + timedelta(days=7)

    # Current, Next, and Far Monthly Expiries (Last Thursday of month)
    monthly_dates: list[date] = []
    y, m = today.year, today.month
    for _ in range(4):
        exp = _last_thursday_of_month(y, m)
        if exp >= today:
            monthly_dates.append(exp)
        m += 1
        if m > 12:
            m = 1
            y += 1
        if len(monthly_dates) >= 3:
            break

    choices: list[dict[str, Any]] = [
        {
            "label": f"Weekly — This Thu ({this_thu.strftime('%d-%b-%Y')})",
            "expiry_date": this_thu,
            "dte": max(1, (this_thu - today).days),
            "kind": "Weekly",
        },
        {
            "label": f"Weekly — Next Thu ({next_thu.strftime('%d-%b-%Y')})",
            "expiry_date": next_thu,
            "dte": max(1, (next_thu - today).days),
            "kind": "Weekly",
        },
    ]

    month_names = ["Current Month", "Next Month", "Far Month"]
    for idx, exp_dt in enumerate(monthly_dates):
        choices.append(
            {
                "label": f"{month_names[idx]} Monthly — Last Thu ({exp_dt.strftime('%d-%b-%Y')})",
                "expiry_date": exp_dt,
                "dte": max(1, (exp_dt - today).days),
                "kind": "Monthly",
            }
        )

    return choices


def compute_fno_metrics(df_ind: pd.DataFrame, bars_per_day: int = 1) -> dict[str, Any]:
    """Compute F&O volatility regime, HV rank/percentile, expected moves, and pivot levels."""
    close = df_ind["Close"].dropna()
    log_ret = np.log(close / close.shift(1)).dropna()
    spot = float(close.iloc[-1])

    bars_per_year = 252.0 * max(1, bars_per_day)
    w_short = 10 * max(1, bars_per_day)
    w_med = 20 * max(1, bars_per_day)
    w_long = 30 * max(1, bars_per_day)

    hv_10 = float(log_ret.tail(w_short).std() * np.sqrt(bars_per_year)) if len(log_ret) >= w_short else 0.20
    hv_20 = float(log_ret.tail(w_med).std() * np.sqrt(bars_per_year)) if len(log_ret) >= w_med else hv_10
    hv_30 = float(log_ret.tail(w_long).std() * np.sqrt(bars_per_year)) if len(log_ret) >= w_long else hv_20

    rolling_hv20 = (log_ret.rolling(w_med).std() * np.sqrt(bars_per_year)).dropna().tail(252 * max(1, bars_per_day))
    if len(rolling_hv20) >= 20:
        hv_min = float(rolling_hv20.min())
        hv_max = float(rolling_hv20.max())
        hv_rank = ((hv_20 - hv_min) / (hv_max - hv_min) * 100.0) if hv_max > hv_min else 50.0
        hv_percentile = float((rolling_hv20 <= hv_20).mean() * 100.0)
    else:
        hv_rank = 50.0
        hv_percentile = 50.0

    if hv_rank >= 65.0:
        vol_regime = "High Volatility"
    elif hv_rank <= 35.0:
        vol_regime = "Low Volatility"
    else:
        vol_regime = "Normal Volatility"

    expected_moves = []
    for label, days in [("1 Trading Day", 1), ("1 Week (5D)", 5), ("1 Month (21D)", 21)]:
        move_pct = hv_20 * math.sqrt(days / 252.0)
        expected_moves.append(
            {
                "Horizon": label,
                "Expected Move (±%)": round(move_pct * 100.0, 2),
                "Lower Range (1σ)": round(spot * (1.0 - move_pct), 2),
                "Upper Range (1σ)": round(spot * (1.0 + move_pct), 2),
            }
        )

    # Classic Pivot Points from latest session
    last_row = df_ind.iloc[-1]
    h = float(last_row["High"])
    l = float(last_row["Low"])
    c = float(last_row["Close"])
    p = (h + l + c) / 3.0
    r1 = 2.0 * p - l
    s1 = 2.0 * p - h
    r2 = p + (h - l)
    s2 = p - (h - l)
    r3 = h + 2.0 * (p - l)
    s3 = l - 2.0 * (h - p)

    return {
        "spot": spot,
        "hv_10": hv_10,
        "hv_20": hv_20,
        "hv_30": hv_30,
        "hv_rank": round(hv_rank, 1),
        "hv_percentile": round(hv_percentile, 1),
        "vol_regime": vol_regime,
        "expected_moves": expected_moves,
        "pivots": {
            "R3": round(r3, 2),
            "R2": round(r2, 2),
            "R1": round(r1, 2),
            "Pivot (P)": round(p, 2),
            "S1": round(s1, 2),
            "S2": round(s2, 2),
            "S3": round(s3, 2),
        },
    }


def black_scholes_greeks(
    spot: float,
    strike: float,
    days_to_expiry: float,
    volatility: float,
    risk_free_rate: float = 0.068,
    option_type: str = "CE",
) -> dict[str, float]:
    """Calculate Black-Scholes theoretical option price and Greeks."""
    t = max(float(days_to_expiry), 0.02) / 365.0
    sigma = max(volatility, 0.01)
    sqrt_t = math.sqrt(t)

    d1 = (math.log(spot / strike) + (risk_free_rate + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-risk_free_rate * t)
    pdf_d1 = _norm_pdf(d1)

    is_call = option_type.upper() in ("CE", "CALL", "C")
    if is_call:
        price = spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - risk_free_rate * strike * disc * _norm_cdf(d2)
        )
    else:
        price = strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + risk_free_rate * strike * disc * _norm_cdf(-d2)
        )

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega_per_1pct = (spot * pdf_d1 * sqrt_t) / 100.0
    theta_daily = theta_annual / 365.0

    return {
        "price": round(price, 2),
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta_daily": round(theta_daily, 2),
        "vega": round(vega_per_1pct, 2),
    }


def implied_volatility_from_price(
    market_price: float,
    spot: float,
    strike: float,
    days_to_expiry: float,
    option_type: str = "CE",
    fallback_vol: float = 0.20,
) -> float:
    """Solve for market Implied Volatility from live option LTP using fast bisection."""
    if market_price <= 0 or spot <= 0 or strike <= 0:
        return fallback_vol
    intrinsic = max(0.0, spot - strike) if option_type.upper() in ("CE", "CALL", "C") else max(0.0, strike - spot)
    if market_price <= intrinsic + 0.5:
        return min(fallback_vol, 0.14)

    lo, hi = 0.03, 2.00
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        px = black_scholes_greeks(spot, strike, days_to_expiry, mid, option_type=option_type)["price"]
        if px < market_price:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def suggest_fno_strategy(signal: str, vol_regime: str) -> dict[str, str]:
    """Map ML directional signal + volatility regime to a risk-defined F&O strategy idea."""
    if signal == "Bullish":
        if vol_regime == "High Volatility":
            return {
                "strategy": "Bull Put Spread (Credit Spread)",
                "rationale": "Bullish bias with elevated option premiums—selling OTM put & buying further OTM put captures theta + upside.",
            }
        return {
            "strategy": "Bull Call Spread / Long Futures with Stop-Loss",
            "rationale": "Bullish bias with reasonable/low volatility—debit call spread caps risk and reduces theta decay.",
        }

    if signal == "Bearish":
        if vol_regime == "High Volatility":
            return {
                "strategy": "Bear Call Spread (Credit Spread)",
                "rationale": "Bearish bias with rich premiums—selling OTM call & hedging higher OTM call benefits from time decay.",
            }
        return {
            "strategy": "Bear Put Spread / Short Futures with Stop-Loss",
            "rationale": "Bearish bias with low/normal volatility—debit put spread limits downside exposure.",
        }

    if vol_regime == "High Volatility":
        return {
            "strategy": "Iron Condor / Short Strangle (Hedged)",
            "rationale": "Sideways/neutral outlook with high volatility—range-bound defined-risk credit strategies benefit if spot stays inside 1σ.",
        }

    return {
        "strategy": "Wait / Iron Butterfly / Calendar Spread",
        "rationale": "Neutral outlook with low/normal volatility—avoid naked option buying until a breakout or event catalyst.",
    }


def round_to_nse_strike(spot: float, ticker: str = "") -> float:
    """Round spot price to a realistic NSE F&O strike interval."""
    t = ticker.upper()
    if t == "^NSEBANK":
        step = 100.0
    elif t == "^NSEI" or spot >= 5000.0:
        step = 50.0
    elif spot >= 1000.0:
        step = 20.0
    elif spot >= 300.0:
        step = 10.0
    else:
        step = 5.0
    return round(spot / step) * step


def compute_fundamental_stability(info: dict[str, Any] | None) -> dict[str, Any]:
    """Score fundamental quality, beta, leverage, and upcoming events to dampen volatile F&O swings."""
    if not info:
        return {"fundamental_bias": 0.0, "volatility_damping": 0.90, "summary": "Index / Neutral Fundamentals"}

    pe = info.get("pe_ratio")
    fpe = info.get("forward_pe")
    roe = info.get("roe")
    dte_ratio = info.get("debt_to_equity")
    beta = info.get("beta")
    events = info.get("events") or []

    bias = 0.0
    damp = 1.0
    notes: list[str] = []

    if roe is not None and isinstance(roe, (int, float)):
        if roe >= 0.15:
            bias += 0.05
            notes.append(f"ROE {roe*100:.1f}%")
        elif roe < 0.05:
            bias -= 0.04
            damp *= 0.92

    if pe is not None and fpe is not None and isinstance(pe, (int, float)) and isinstance(fpe, (int, float)) and pe > 0 and fpe > 0:
        if fpe < pe * 0.90:
            bias += 0.04
        elif fpe > pe * 1.15:
            bias -= 0.04

    if dte_ratio is not None and isinstance(dte_ratio, (int, float)) and dte_ratio > 120:
        bias -= 0.04
        damp *= 0.90
        notes.append(f"High Debt {dte_ratio:.0f}")

    if beta is not None and isinstance(beta, (int, float)) and beta > 0:
        notes.append(f"Beta {beta:.2f}")
        if beta > 1.25:
            damp *= max(0.65, 1.0 - 0.25 * (beta - 1.2))

    # Check if earnings or major corporate event is within 3 days
    today_s = today_ist().isoformat()
    for ev in events[:4]:
        ev_type = str(ev.get("type", ""))
        ev_date = str(ev.get("date", ""))
        if "Earnings" in ev_type and ev_date >= today_s:
            damp *= 0.80
            notes.append("Upcoming Earnings")
            break

    bias = float(max(-0.15, min(0.15, bias)))
    damp = float(max(0.55, min(1.0, damp)))
    summary = ", ".join(notes) if notes else "Index / Standard Volatility"
    return {"fundamental_bias": round(bias, 4), "volatility_damping": round(damp, 4), "summary": summary}


def build_recommended_fno_contract(
    ticker: str,
    company_name: str,
    spot: float,
    predicted_price: float,
    signal: str,
    expiry_date: date,
    dte: int,
    hv_20: float,
    strike_override: float | None = None,
    option_type_override: str | None = None,
    current_option_ltp: float | None = None,
    horizon_mins: int = 5,
    predicted_price_10m: float | None = None,
    predicted_price_15m: float | None = None,
    futures_price: float | None = None,
    option_order_imbalance: float = 0.0,
) -> dict[str, Any]:
    """Build a structured F&O contract summary including current & 5m-predicted option premium."""
    atm_strike = float(strike_override) if strike_override and strike_override > 0 else round_to_nse_strike(spot, ticker)
    if option_type_override in ("CE", "PE"):
        option_type = option_type_override
        option_label = f"{option_type} ({'Call' if option_type == 'CE' else 'Put'})"
    elif signal == "Bullish":
        option_type = "CE"
        option_label = "CE (Call — Bullish)"
    elif signal == "Bearish":
        option_type = "PE"
        option_label = "PE (Put — Bearish)"
    else:
        option_type = "CE"
        option_label = "CE / PE (Neutral — Range Strategy)"

    eff_dte = float(max(0, int(dte)))
    if eff_dte <= 0.0:
        now_dt = now_ist()
        market_close = now_dt.replace(hour=15, minute=30, second=0, microsecond=0)
        rem_hours = (market_close - now_dt).total_seconds() / 3600.0
        eff_dte = float(np.clip(rem_hours / 24.0, 0.04, 0.30)) if rem_hours > 0 else 0.15

    # Anchor Black-Scholes forward price on Futures LTP when available (eliminates cash-vs-futures basis skew)
    bs_spot = spot
    if futures_price is not None and futures_price > 0:
        t_yr = max(eff_dte, 0.02) / 365.0
        bs_spot = float(futures_price) * math.exp(-0.068 * t_yr)

    vol = max(hv_20, 0.05)
    if current_option_ltp is not None and current_option_ltp > 0:
        vol = implied_volatility_from_price(
            market_price=float(current_option_ltp),
            spot=bs_spot,
            strike=atm_strike,
            days_to_expiry=eff_dte,
            option_type=option_type,
            fallback_vol=vol,
        )
    greeks_now = black_scholes_greeks(
        spot=bs_spot,
        strike=atm_strike,
        days_to_expiry=eff_dte,
        volatility=vol,
        option_type=option_type,
    )
    next_dte = max(0.02, eff_dte - (max(1, int(horizon_mins)) / 1440.0))
    vol_next = max(0.03, vol * (1.0 + 0.012 * float(option_order_imbalance) * math.sqrt(max(1, int(horizon_mins)) / 5.0)))
    greeks_next = black_scholes_greeks(
        spot=bs_spot + (predicted_price - spot),
        strike=atm_strike,
        days_to_expiry=next_dte,
        volatility=vol_next,
        option_type=option_type,
    )
    bs_delta_change = greeks_next["price"] - greeks_now["price"]

    opt_price_now = float(current_option_ltp) if (current_option_ltp is not None and current_option_ltp > 0) else greeks_now["price"]
    max_step_5m = 0.06 * math.sqrt(max(1, int(horizon_mins)) / 5.0)
    raw_delta = bs_delta_change
    if opt_price_now >= 20.0:
        max_abs = opt_price_now * max_step_5m
        raw_delta = max(-max_abs, min(max_abs, raw_delta))
    opt_price_pred = max(0.05, round(opt_price_now + raw_delta, 2))
    opt_chg_pct = ((opt_price_pred - opt_price_now) / opt_price_now * 100.0) if opt_price_now > 0 else 0.0

    base_sym = ticker.split(".")[0].lstrip("^")
    if base_sym == "NSEI":
        base_sym = "NIFTY"
    elif base_sym == "NSEBANK":
        base_sym = "BANKNIFTY"
    strike_str = str(int(atm_strike)) if atm_strike == int(atm_strike) else f"{atm_strike:.1f}"
    contract_preview = f"{base_sym}{expiry_date.strftime('%y%b').upper()}{strike_str}{option_type}"

    if predicted_price_10m is not None and predicted_price_15m is not None:
        def _opt_at(target_spot: float, mins: int) -> tuple[float, str]:
            v_m = max(0.03, vol * (1.0 + 0.010 * float(option_order_imbalance) * math.sqrt(mins / 5.0)))
            g_t = black_scholes_greeks(
                spot=bs_spot + (target_spot - spot),
                strike=atm_strike,
                days_to_expiry=max(0.02, eff_dte - (mins / 1440.0)),
                volatility=v_m,
                option_type=option_type,
            )
            delta_m = g_t["price"] - greeks_now["price"]
            if opt_price_now >= 20.0:
                cap_m = opt_price_now * (0.06 * math.sqrt(mins / 5.0))
                delta_m = max(-cap_m, min(cap_m, delta_m))
            px = max(0.05, round(opt_price_now + delta_m, 2))
            pct = ((px - opt_price_now) / opt_price_now * 100.0) if opt_price_now > 0 else 0.0
            return px, f"{px:,.2f} ({pct:+.2f}%)"

        _, opt_5m_lbl = _opt_at(predicted_price, 5)
        _, opt_10m_lbl = _opt_at(predicted_price_10m, 10)
        _, opt_15m_lbl = _opt_at(predicted_price_15m, 15)

        return {
            "Share Name": company_name,
            "Contract": contract_preview,
            "Option Type": option_label,
            "Strike Price": atm_strike,
            "Expiry Date": f"{expiry_date.strftime('%d-%b-%Y')} ({dte} DTE)",
            "Spot Now": round(spot, 2),
            "5m Spot": round(predicted_price, 2),
            "10m Spot": round(predicted_price_10m, 2),
            "15m Spot": round(predicted_price_15m, 2),
            "Option Price (Now)": round(opt_price_now, 2),
            "Next 5m Option": opt_5m_lbl,
            "Next 10m Option": opt_10m_lbl,
            "Next 15m Option": opt_15m_lbl,
            "Bias": signal,
            "Delta": greeks_now["delta"],
            "Theta / Day": greeks_now["theta_daily"],
        }

    return {
        "Share Name": company_name,
        "Symbol": ticker,
        "Contract": contract_preview,
        "Option Type": option_label,
        "Strike Price": atm_strike,
        "Expiry Date": f"{expiry_date.strftime('%d-%b-%Y')} ({dte} DTE)",
        "Underlying Spot": round(spot, 2),
        f"Underlying {horizon_mins}m Target": round(predicted_price, 2),
        "Option Price (Now)": round(opt_price_now, 2),
        f"Option {horizon_mins}m Predicted": opt_price_pred,
        f"Option {horizon_mins}m Chg %": f"{opt_chg_pct:+.2f}%",
        "Bias": signal,
        "Delta": greeks_now["delta"],
        "Theta / Day": greeks_now["theta_daily"],
    }


def _scan_single_fno_stock(ticker: str, horizon_days: int) -> dict[str, Any] | None:
    try:
        info = fetch_stock_info(ticker)
        df_raw = fetch_stock_history(ticker, period="2y", interval="1d")
        df_ind = add_technical_indicators(df_raw)
        news = fetch_news_and_events(ticker, company_name=info["name"], max_articles=15)
        forecast = train_and_predict(
            df_ind,
            horizon=horizon_days,
            weighted_sentiment=news["weighted_sentiment"],
        )
        fno = compute_fno_metrics(df_ind, bars_per_day=1)

        bull_prob = float(forecast["final_bullish_prob"])
        exp_ret_pct = float(forecast["final_expected_ret"]) * 100.0
        dir_acc = float(forecast["backtest"]["dir_accuracy"])

        if bull_prob >= 0.5:
            bias = "Bullish"
            confidence_pct = bull_prob * 100.0
        else:
            bias = "Bearish"
            confidence_pct = (1.0 - bull_prob) * 100.0

        # Reward high directional confidence, meaningful expected move, and backtest accuracy
        conviction_score = (
            (confidence_pct - 50.0) * 1.6
            + abs(exp_ret_pct) * 2.5
            + max(0.0, (dir_acc - 0.5) * 40.0)
        )

        strat = suggest_fno_strategy(bias, fno["vol_regime"])
        target_dt = pd.bdate_range(start=forecast["last_date"], periods=horizon_days + 1)[-1]
        art_df = news["articles"]
        top_cat = str(art_df.iloc[0]["title"]) if (art_df is not None and not art_df.empty) else "Technical / Momentum"

        cur_px = float(forecast["last_close"])
        pred_px = float(forecast["predicted_price"])
        l80 = float(forecast["low_80"])
        h80 = float(forecast["high_80"])
        ang_sess = load_angel_session()
        if ang_sess and cur_px > 0:
            try:
                ang_res = fetch_angel_ltp(ang_sess["api_key"], ang_sess["jwt_token"], ticker)
                if ang_res.get("price") is not None:
                    ratio = float(ang_res["price"]) / cur_px
                    cur_px = float(ang_res["price"])
                    pred_px *= ratio
                    l80 *= ratio
                    h80 *= ratio
            except Exception:
                pass

        return {
            "snapshot_date": now_ist().strftime("%Y-%m-%d"),
            "target_date": target_dt.strftime("%Y-%m-%d"),
            "horizon_days": int(horizon_days),
            "ticker": ticker,
            "name": info["name"],
            "base_close": round(cur_px, 2),
            "predicted_price": round(pred_px, 2),
            "expected_ret_pct": round(exp_ret_pct, 2),
            "low_80": round(l80, 2),
            "high_80": round(h80, 2),
            "bias": bias,
            "confidence_pct": round(confidence_pct, 1),
            "vol_regime": fno["vol_regime"],
            "strategy": strat["strategy"],
            "news_sentiment": news["sentiment_regime"],
            "top_catalyst": top_cat,
            "conviction_score": round(conviction_score, 2),
        }
    except Exception:
        return None


def scan_top_trending_fno(horizon_days: int = 1, top_n: int = 5) -> pd.DataFrame:
    """Scan liquid NSE F&O stocks and return the Top `top_n` highest-conviction Bullish/Bearish setups."""
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_scan_single_fno_stock, t, horizon_days) for t in FNO_STOCK_UNIVERSE]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                rows.append(res)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("conviction_score", ascending=False).head(top_n).reset_index(drop=True)
    return df


def load_fno_prediction_log() -> list[dict[str, Any]]:
    data = load_json_doc("fno_prediction_log.json", [])
    return data if isinstance(data, list) else []


def save_fno_prediction_log(entries: list[dict[str, Any]]) -> None:
    save_json_doc("fno_prediction_log.json", entries)


def upsert_fno_snapshots(new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = load_fno_prediction_log()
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
    save_fno_prediction_log(merged)
    return merged


def update_fno_snapshot(
    index: int,
    new_target_date: str,
    new_horizon_days: int,
    new_predicted_price: float,
) -> list[dict[str, Any]]:
    entries = load_fno_prediction_log()
    if 0 <= index < len(entries):
        row = entries[index]
        base_close = float(row.get("base_close", 0.0))
        row["target_date"] = new_target_date.strip()
        row["horizon_days"] = int(new_horizon_days)
        row["predicted_price"] = round(float(new_predicted_price), 2)
        if base_close > 0:
            row["expected_ret_pct"] = round(((float(new_predicted_price) - base_close) / base_close) * 100.0, 2)
        save_fno_prediction_log(entries)
    return entries


def delete_fno_snapshot(index: int) -> list[dict[str, Any]]:
    entries = load_fno_prediction_log()
    if 0 <= index < len(entries):
        entries.pop(index)
        save_fno_prediction_log(entries)
    return entries
