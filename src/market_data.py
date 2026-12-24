from __future__ import annotations

from datetime import datetime
from typing import Any
import pandas as pd
import requests
import yfinance as yf

from src.time_utils import now_ist


INTRADAY_INTERVALS: dict[str, dict[str, Any]] = {
    "1d": {"label": "Daily (Swing / Positional)", "default_period": "2y", "bars_per_day": 1, "minutes": 1440},
    "1h": {"label": "1 Hour (Intraday / Short-Term)", "default_period": "6mo", "bars_per_day": 7, "minutes": 60},
    "15m": {"label": "15 Min (F&O Intraday)", "default_period": "60d", "bars_per_day": 25, "minutes": 15},
    "5m": {"label": "5 Min (F&O Scalping)", "default_period": "30d", "bars_per_day": 75, "minutes": 5},
}


def search_nse_bse_stocks(query: str, max_results: int = 12) -> list[dict[str, str]]:
    """Search Yahoo Finance for any listed NSE (.NS), BSE (.BO), or Indian index symbol."""
    q = query.strip()
    if len(q) < 2:
        return []
    url = "https://query2.finance.yahoo.com/v1/finance/search"
    params = {"q": q, "quotesCount": 25, "newsCount": 0}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=6)
        resp.raise_for_status()
        quotes = resp.json().get("quotes", [])
    except Exception:
        return []

    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in quotes:
        sym = (item.get("symbol") or "").upper()
        if not sym or sym in seen:
            continue
        exch = (item.get("exchange") or "").upper()
        is_indian = sym.endswith((".NS", ".BO")) or sym in ("^NSEI", "^NSEBANK", "^BSESN") or exch in ("NSI", "BSE")
        if not is_indian:
            continue
        seen.add(sym)
        name = item.get("shortname") or item.get("longname") or sym
        exch_label = "NSE" if sym.endswith(".NS") or sym.startswith("^NSE") else "BSE"
        results.append(
            {
                "symbol": sym,
                "name": name,
                "exchange": exch_label,
                "label": f"{sym} — {name} ({exch_label})",
            }
        )
        if len(results) >= max_results:
            break
    return results


DEFAULT_NSE_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "TATAMOTORS.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "LT.NS",
]


def normalize_ticker(raw_ticker: str) -> str:
    """Normalize ticker input; default bare Indian symbols to NSE (.NS)."""
    ticker = raw_ticker.strip().upper()
    if not ticker:
        return "RELIANCE.NS"
    if "." not in ticker and "^" not in ticker and "-" not in ticker:
        return f"{ticker}.NS"
    return ticker


def fetch_stock_history(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch OHLCV history (uses Angel One official NSE/BSE candles when connected, else Yahoo Finance)."""
    if ticker.upper().endswith((".NS", ".BO")) or ticker.upper() in ("^NSEI", "^NSEBANK"):
        try:
            from src.angel_client import fetch_angel_history, load_angel_session

            ang_sess = load_angel_session()
            if ang_sess:
                ang_df = fetch_angel_history(
                    ang_sess["api_key"],
                    ang_sess["jwt_token"],
                    ticker,
                    period=period,
                    interval=interval,
                )
                if ang_df is not None and not ang_df.empty:
                    return ang_df
        except Exception:
            pass

    t = yf.Ticker(ticker)
    df = t.history(period=period, interval=interval, auto_adjust=True)

    # Yahoo Finance often has very sparse/short history for BSE (.BO) tickers; fall back to .NS if needed
    if ticker.upper().endswith(".BO") and (df is None or len(df) < 60):
        ns_ticker = f"{ticker[:-3]}.NS"
        try:
            df_ns = yf.Ticker(ns_ticker).history(period=period, interval=interval, auto_adjust=True)
            if df_ns is not None and len(df_ns) > (len(df) if df is not None else 0):
                df = df_ns
        except Exception:
            pass

    if df is None or df.empty:
        raise ValueError(f"No historical price data found for '{ticker}'.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns {missing} for '{ticker}'.")

    df = df[required].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    df = df.dropna(subset=["Close"]).sort_index()
    return df


def _safe_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def fetch_stock_info(ticker: str) -> dict[str, Any]:
    """Fetch company fundamentals, quote metadata, and corporate events."""
    t = yf.Ticker(ticker)
    info: dict[str, Any] = {}
    try:
        info = t.info or {}
    except Exception:
        info = {}

    fast_price = None
    prev_close = None
    try:
        fi = t.fast_info
        fast_price = getattr(fi, "last_price", None)
        prev_close = getattr(fi, "previous_close", None)
    except Exception:
        pass

    current_price = _safe_get(info, "currentPrice", "regularMarketPrice", default=fast_price)
    previous_close = _safe_get(info, "previousClose", "regularMarketPreviousClose", default=prev_close)

    # Recent corporate actions (dividends & splits)
    recent_events: list[dict[str, str]] = []
    try:
        divs = t.dividends
        if divs is not None and not divs.empty:
            for dt, val in divs.tail(4).items():
                recent_events.append({
                    "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                    "type": "Dividend",
                    "detail": f"Dividend declared/ex-date: {val:.2f}",
                })
    except Exception:
        pass

    try:
        splits = t.splits
        if splits is not None and not splits.empty:
            for dt, val in splits.tail(3).items():
                recent_events.append({
                    "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                    "type": "Stock Split",
                    "detail": f"Split ratio: {val}:1",
                })
    except Exception:
        pass

    try:
        cal = t.calendar
        if isinstance(cal, dict) and cal:
            ed = cal.get("Earnings Date")
            if ed:
                dates = ed if isinstance(ed, list) else [ed]
                for d in dates[:2]:
                    recent_events.append({
                        "date": str(d)[:10],
                        "type": "Upcoming Earnings",
                        "detail": "Scheduled earnings announcement window",
                    })
    except Exception:
        pass

    recent_events.sort(key=lambda x: x["date"], reverse=True)

    is_indian_sym = ticker.upper().endswith((".NS", ".BO")) or ticker.upper() in ("^NSEI", "^NSEBANK", "^BSESN")
    raw_curr = str(_safe_get(info, "currency", default="") or "").strip().upper()
    resolved_curr = "INR" if (is_indian_sym or not raw_curr) else raw_curr

    return {
        "ticker": ticker,
        "name": _safe_get(info, "longName", "shortName", default=ticker),
        "sector": _safe_get(info, "sector", default="N/A"),
        "industry": _safe_get(info, "industry", default="N/A"),
        "currency": resolved_curr,
        "current_price": current_price,
        "previous_close": previous_close,
        "day_high": _safe_get(info, "dayHigh", "regularMarketDayHigh"),
        "day_low": _safe_get(info, "dayLow", "regularMarketDayLow"),
        "fifty_two_week_high": _safe_get(info, "fiftyTwoWeekHigh"),
        "fifty_two_week_low": _safe_get(info, "fiftyTwoWeekLow"),
        "market_cap": _safe_get(info, "marketCap"),
        "pe_ratio": _safe_get(info, "trailingPE"),
        "forward_pe": _safe_get(info, "forwardPE"),
        "pb_ratio": _safe_get(info, "priceToBook"),
        "roe": _safe_get(info, "returnOnEquity"),
        "debt_to_equity": _safe_get(info, "debtToEquity"),
        "dividend_yield": _safe_get(info, "dividendYield"),
        "beta": _safe_get(info, "beta"),
        "summary": _safe_get(info, "longBusinessSummary", default=""),
        "events": recent_events,
    }


def format_nse_option_symbol(
    ticker: str,
    expiry_date: Any,
    strike: float,
    option_type: str,
    is_weekly: bool = False,
) -> str:
    """Build NSE/Zerodha NFO option tradingsymbol for Monthly or Weekly expiry."""
    base_sym = ticker.split(".")[0].lstrip("^").upper()
    if base_sym == "NSEI":
        base_sym = "NIFTY"
    elif base_sym == "NSEBANK":
        base_sym = "BANKNIFTY"

    strike_str = str(int(strike)) if float(strike) == int(strike) else f"{float(strike):.1f}"
    opt = option_type.upper()

    if is_weekly:
        month_codes = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "O", 11: "N", 12: "D"}
        m_code = month_codes[expiry_date.month]
        return f"{base_sym}{expiry_date.strftime('%y')}{m_code}{expiry_date.strftime('%d')}{strike_str}{opt}"
    return f"{base_sym}{expiry_date.strftime('%y%b').upper()}{strike_str}{opt}"


_NSE_SESSION: requests.Session | None = None
_NSE_EXPIRY_CACHE: dict[str, tuple[datetime, list[str]]] = {}


def _get_nse_session(headers: dict[str, str]) -> requests.Session:
    global _NSE_SESSION
    if _NSE_SESSION is None:
        _NSE_SESSION = requests.Session()
        _NSE_SESSION.get("https://www.nseindia.com", headers=headers, timeout=5)
    return _NSE_SESSION


def fetch_nse_option_ltp(
    ticker: str,
    expiry_date: Any = None,
    strike: float | None = None,
    option_type: str = "CE",
) -> dict[str, Any]:
    """Fetch live Option LTP, Implied Volatility, and Underlying Spot from NSE Option Chain v3 (free)."""
    global _NSE_SESSION
    sym_up = ticker.upper()
    if sym_up == "^NSEI":
        oc_type, oc_sym = "Indices", "NIFTY"
    elif sym_up == "^NSEBANK":
        oc_type, oc_sym = "Indices", "BANKNIFTY"
    elif sym_up.endswith(".NS"):
        oc_type, oc_sym = "Equities", sym_up[:-3]
    else:
        return {}

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Referer": "https://www.nseindia.com/option-chain",
    }
    try:
        sess = _get_nse_session(headers)
        cached_exp = _NSE_EXPIRY_CACHE.get(oc_sym)
        if cached_exp and (now_ist() - cached_exp[0]).total_seconds() < 600:
            expiries = cached_exp[1]
        else:
            info_r = sess.get(
                f"https://www.nseindia.com/api/option-chain-contract-info?symbol={oc_sym}",
                headers=headers,
                timeout=4,
            )
            if info_r.status_code in (401, 403):
                _NSE_SESSION = None
                sess = _get_nse_session(headers)
                info_r = sess.get(
                    f"https://www.nseindia.com/api/option-chain-contract-info?symbol={oc_sym}",
                    headers=headers,
                    timeout=4,
                )
            if info_r.status_code != 200:
                return {}
            expiries = info_r.json().get("expiryDates", [])
            if expiries:
                _NSE_EXPIRY_CACHE[oc_sym] = (now_ist(), expiries)
        if not expiries:
            return {}

        # Match closest NSE expiry date if expiry_date provided
        chosen_exp = expiries[0]
        if expiry_date is not None:
            try:
                target_d = pd.Timestamp(expiry_date).date()
                best_diff = 9999
                for e_str in expiries:
                    e_d = datetime.strptime(e_str, "%d-%b-%Y").date()
                    diff = abs((e_d - target_d).days)
                    if diff < best_diff:
                        best_diff = diff
                        chosen_exp = e_str
            except Exception:
                pass

        oc_r = sess.get(
            f"https://www.nseindia.com/api/option-chain-v3?type={oc_type}&symbol={oc_sym}&expiry={chosen_exp}",
            headers=headers,
            timeout=5,
        )
        if oc_r.status_code in (401, 403):
            _NSE_SESSION = None
            sess = _get_nse_session(headers)
            oc_r = sess.get(
                f"https://www.nseindia.com/api/option-chain-v3?type={oc_type}&symbol={oc_sym}&expiry={chosen_exp}",
                headers=headers,
                timeout=5,
            )
        if oc_r.status_code != 200:
            return {}
        records = oc_r.json().get("records", {}).get("data", [])
        if not records:
            return {}

        opt_key = "CE" if option_type.upper() == "CE" else "PE"
        best_row = None
        if strike is not None:
            best_diff_s = 1e12
            for row in records:
                s_val = row.get("strikePrice")
                if s_val is not None and opt_key in row:
                    d_s = abs(float(s_val) - float(strike))
                    if d_s < best_diff_s:
                        best_diff_s = d_s
                        best_row = row

        if best_row is None or opt_key not in best_row:
            return {}

        leg = best_row[opt_key]
        ltp = leg.get("lastPrice")
        iv = leg.get("impliedVolatility")
        under = leg.get("underlyingValue")
        return {
            "option_price": float(ltp) if ltp is not None and float(ltp) > 0 else None,
            "iv": float(iv) if iv is not None and float(iv) > 0 else None,
            "underlying_price": float(under) if under is not None and float(under) > 0 else None,
            "matched_strike": float(best_row["strikePrice"]),
            "nse_expiry": chosen_exp,
            "open_interest": leg.get("openInterest"),
        }
    except Exception:
        return {}


def fetch_live_ltp(
    ticker: str,
    kite_api_key: str = "",
    kite_access_token: str = "",
    option_contract: str = "",
    expiry_date: Any = None,
    strike: float | None = None,
    option_type: str = "CE",
    angel_api_key: str = "",
    angel_jwt_token: str = "",
) -> dict[str, Any]:
    """Fetch freshest available live price (Angel One SmartAPI / Zerodha Kite / NSE Option Chain / Yahoo)."""
    now_str = now_ist().strftime("%H:%M:%S")
    kite_note = ""
    spot_px = None
    opt_px = None
    live_iv = None
    source_label = ""

    # 0) Angel One SmartAPI real-time LTP (100% free live ticks if logged in)
    if angel_api_key and angel_jwt_token:
        try:
            from src.angel_client import fetch_angel_ltp

            ang = fetch_angel_ltp(
                api_key=angel_api_key,
                jwt_token=angel_jwt_token,
                ticker=ticker,
                expiry_date=expiry_date,
                strike=strike,
                option_type=option_type,
            )
            if ang.get("price") is not None:
                spot_px = float(ang["price"])
                source_label = "Angel One Live"
            if ang.get("option_price") is not None:
                opt_px = float(ang["option_price"])
                kite_note = ang.get("note") or "Angel One Live Option"
            if spot_px is not None and (opt_px is not None or strike is None):
                return {
                    "price": spot_px,
                    "option_price": opt_px,
                    "iv": live_iv,
                    "source": source_label,
                    "time_str": now_str,
                    "kite_note": kite_note,
                }
        except Exception as exc:
            kite_note = f"Angel error ({exc})"

    # 1) Zerodha Kite real-time LTP (if connected)
    if kite_api_key and kite_access_token:
        try:
            from kiteconnect import KiteConnect

            kite = KiteConnect(api_key=kite_api_key)
            kite.set_access_token(kite_access_token)
            sym = ticker.upper()
            if sym == "^NSEI":
                inst = "NSE:NIFTY 50"
            elif sym == "^NSEBANK":
                inst = "NSE:NIFTY BANK"
            elif sym.endswith(".BO"):
                inst = f"BSE:{sym[:-3]}"
            elif sym.endswith(".NS"):
                inst = f"NSE:{sym[:-3]}"
            else:
                inst = f"NSE:{sym}"

            spot_px = None
            opt_px = None

            try:
                spot_data = kite.ltp([inst])
                if inst in spot_data and spot_data[inst].get("last_price") is not None:
                    spot_px = float(spot_data[inst]["last_price"])
            except Exception as exc:
                kite_note = f"Kite LTP unavailable ({exc})"

            if option_contract:
                opt_inst = f"NFO:{option_contract}"
                try:
                    opt_data = kite.ltp([opt_inst])
                    if opt_inst in opt_data and opt_data[opt_inst].get("last_price") is not None:
                        opt_px = float(opt_data[opt_inst]["last_price"])
                    else:
                        kite_note = f"Contract {opt_inst} not found on Kite"
                except Exception as exc:
                    if not kite_note:
                        kite_note = f"Option LTP unavailable ({exc})"

                # Fallback: check open Zerodha positions (works even on Personal tier)
                if opt_px is None:
                    try:
                        net_pos = (kite.positions() or {}).get("net", [])
                        for p in net_pos:
                            if str(p.get("tradingsymbol", "")).upper() == option_contract.upper():
                                if p.get("last_price") is not None:
                                    opt_px = float(p["last_price"])
                                    kite_note = "From Zerodha Position"
                                    break
                    except Exception:
                        pass

            if spot_px is not None and (opt_px is not None or not option_contract):
                return {
                    "price": spot_px,
                    "option_price": opt_px,
                    "iv": live_iv,
                    "source": "Zerodha Kite Live",
                    "time_str": now_str,
                    "kite_note": kite_note,
                }
        except Exception as exc:
            kite_note = f"Kite error ({exc})"

    # 2) Free NSE Option Chain v3 (provides live Option LTP, IV %, and Spot for Indices & F&O stocks)
    if strike is not None and (ticker.upper() in ("^NSEI", "^NSEBANK") or ticker.upper().endswith(".NS")):
        oc = fetch_nse_option_ltp(ticker, expiry_date=expiry_date, strike=strike, option_type=option_type)
        if oc:
            if spot_px is None and oc.get("underlying_price") is not None:
                spot_px = oc["underlying_price"]
                source_label = "NSE Option Chain Live"
            if opt_px is None and oc.get("option_price") is not None:
                opt_px = oc["option_price"]
                live_iv = oc.get("iv")
                kite_note = f"NSE Chain ({oc.get('nse_expiry')}, Strike {int(oc.get('matched_strike', strike))})"
            if spot_px is not None:
                return {
                    "price": spot_px,
                    "option_price": opt_px,
                    "iv": live_iv,
                    "source": source_label or "NSE Live",
                    "time_str": now_str,
                    "kite_note": kite_note,
                }

    # 3) NSE Live API fallback for NSE equities/indices
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        }
        sess = requests.Session()
        if ticker.upper() in ("^NSEI", "^NSEBANK"):
            sess.get("https://www.nseindia.com", headers=headers, timeout=4)
            r = sess.get("https://www.nseindia.com/api/allIndices", headers=headers, timeout=4)
            if r.status_code == 200:
                target_idx = "NIFTY 50" if ticker.upper() == "^NSEI" else "NIFTY BANK"
                for row in r.json().get("data", []):
                    if row.get("index") == target_idx and row.get("last") is not None:
                        return {
                            "price": float(row["last"]),
                            "option_price": None,
                            "source": "NSE Live",
                            "time_str": now_str,
                            "kite_note": kite_note,
                        }
        elif ticker.upper().endswith(".NS"):
            sym_nse = ticker.upper()[:-3]
            sess.get("https://www.nseindia.com", headers=headers, timeout=4)
            r = sess.get(f"https://www.nseindia.com/api/quote-equity?symbol={sym_nse}", headers=headers, timeout=4)
            if r.status_code == 200:
                p_info = r.json().get("priceInfo", {})
                if p_info.get("lastPrice") is not None:
                    return {
                        "price": float(p_info["lastPrice"]),
                        "option_price": None,
                        "source": "NSE Live",
                        "time_str": now_str,
                        "kite_note": kite_note,
                    }
    except Exception:
        pass

    # 3) Yahoo Finance 1m latest bar fallback
    try:
        df_1m = yf.Ticker(ticker).history(period="1d", interval="1m")
        if df_1m is not None and not df_1m.empty:
            return {
                "price": float(df_1m["Close"].iloc[-1]),
                "option_price": None,
                "source": "Yahoo 1m",
                "time_str": now_str,
                "kite_note": kite_note,
            }
    except Exception:
        pass

    return {"price": None, "option_price": None, "source": "Cached", "time_str": now_str, "kite_note": kite_note}
