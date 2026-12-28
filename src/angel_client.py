from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd
import pyotp
import requests

from src.cloud_storage import load_json_doc, save_json_doc
from src.time_utils import now_ist, today_ist


ANGEL_SESSION_FILE = Path(".angel_session.json")
SCRIP_MASTER_CACHE = Path("data/cache/angel_scrip_master.json")
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

_SCRIP_INDEX: dict[str, dict[str, str]] | None = None


def load_angel_credentials() -> tuple[str, str]:
    """Load optional Angel One SmartAPI credentials from .env / environment / Streamlit secrets."""
    load_dotenv(override=False)
    api_key = os.getenv("ANGEL_API_KEY", "").strip()
    client_id = os.getenv("ANGEL_CLIENT_ID", "").strip()
    if not api_key or not client_id:
        try:
            import streamlit as st

            api_key = api_key or str(st.secrets.get("ANGEL_API_KEY", "")).strip()
            client_id = client_id or str(st.secrets.get("ANGEL_CLIENT_ID", "")).strip()
        except Exception:
            pass
    if api_key == "your_angel_api_key_here":
        api_key = ""
    if client_id == "your_angel_client_id_here":
        client_id = ""
    return api_key, client_id


def try_angel_auto_login() -> dict[str, str] | None:
    """If ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_MPIN, and ANGEL_TOTP_SECRET are configured, auto-login."""
    existing = load_angel_session()
    if existing:
        return existing
    api_key, client_id = load_angel_credentials()
    mpin = os.getenv("ANGEL_MPIN", "").strip()
    totp_sec = os.getenv("ANGEL_TOTP_SECRET", "").strip()
    if not mpin or not totp_sec:
        try:
            import streamlit as st

            mpin = mpin or str(st.secrets.get("ANGEL_MPIN", "")).strip()
            totp_sec = totp_sec or str(st.secrets.get("ANGEL_TOTP_SECRET", "")).strip()
        except Exception:
            pass
    if api_key and client_id and mpin and totp_sec:
        try:
            return angel_login(api_key, client_id, mpin, totp_sec)
        except Exception:
            return None
    return None


def save_angel_session(api_key: str, client_id: str, jwt_token: str, feed_token: str = "", user_name: str = "") -> None:
    payload = {
        "date": today_ist().isoformat(),
        "api_key": api_key,
        "client_id": client_id,
        "jwt_token": jwt_token,
        "feed_token": feed_token,
        "user_name": user_name,
    }
    save_json_doc("angel_session.json", payload)


def load_angel_session() -> dict[str, str] | None:
    data = load_json_doc("angel_session.json", {})
    if isinstance(data, dict) and data.get("date") == today_ist().isoformat() and data.get("jwt_token") and data.get("api_key"):
        return data
    return None


def clear_angel_session() -> None:
    save_json_doc("angel_session.json", {})
    if ANGEL_SESSION_FILE.exists():
        ANGEL_SESSION_FILE.unlink()


def angel_login(api_key: str, client_id: str, mpin: str, totp_input: str) -> dict[str, str]:
    """Authenticate with Angel One SmartAPI in read-only mode (supports 6-digit TOTP or TOTP secret)."""
    from SmartApi import SmartConnect

    totp_clean = totp_input.strip().replace(" ", "")
    if totp_clean.isdigit() and len(totp_clean) == 6:
        totp_code = totp_clean
    else:
        totp_code = pyotp.TOTP(totp_clean).now()

    smart = SmartConnect(api_key=api_key.strip())
    resp = smart.generateSession(client_id.strip(), mpin.strip(), totp_code)
    if not resp or not resp.get("status"):
        msg = (resp or {}).get("message") or "Angel One login failed."
        raise ValueError(msg)

    data = resp.get("data", {})
    jwt_token = data.get("jwtToken", "")
    feed_token = data.get("feedToken", "")
    user_name = data.get("name") or client_id.strip()
    if not jwt_token:
        raise ValueError("Angel One did not return a valid session token.")

    # Verify that the API Key itself is valid for market data (generateSession doesn't check X-PrivateKey)
    clean_tok = jwt_token.removeprefix("Bearer ").strip()
    smart_check = SmartConnect(api_key=api_key.strip(), access_token=clean_tok)
    test_ltp = smart_check.ltpData("NSE", "Nifty 50", "99926000")
    if not test_ltp or not test_ltp.get("status"):
        err_msg = (test_ltp or {}).get("message") or "API Key rejected by Angel One."
        raise ValueError(
            f"{err_msg} — Please check that you entered the short ~8-character 'API Key' from "
            "https://smartapi.angelbroking.com/ (My Apps), not your Secret Key or TOTP Secret."
        )

    save_angel_session(api_key.strip(), client_id.strip(), jwt_token, feed_token, user_name)
    return {
        "api_key": api_key.strip(),
        "client_id": client_id.strip(),
        "jwt_token": jwt_token,
        "feed_token": feed_token,
        "user_name": user_name,
    }


def _load_scrip_index() -> dict[str, dict[str, str]]:
    """Download & index Angel One OpenAPIScripMaster once per day for fast symboltoken lookup."""
    global _SCRIP_INDEX
    if _SCRIP_INDEX is not None:
        return _SCRIP_INDEX

    raw_list: list[dict[str, Any]] = []
    use_cached = False
    if SCRIP_MASTER_CACHE.exists():
        mtime = datetime.fromtimestamp(SCRIP_MASTER_CACHE.stat().st_mtime).date()
        if mtime == today_ist():
            use_cached = True

    if use_cached:
        try:
            raw_list = json.loads(SCRIP_MASTER_CACHE.read_text(encoding="utf-8"))
        except Exception:
            raw_list = []

    if not raw_list:
        try:
            r = requests.get(SCRIP_MASTER_URL, timeout=15)
            if r.status_code == 200:
                raw_list = r.json()
                SCRIP_MASTER_CACHE.parent.mkdir(parents=True, exist_ok=True)
                SCRIP_MASTER_CACHE.write_text(json.dumps(raw_list), encoding="utf-8")
        except Exception:
            raw_list = []

    idx: dict[str, dict[str, str]] = {}
    for item in raw_list:
        exch = str(item.get("exch_seg", "")).upper()
        sym = str(item.get("symbol", "")).upper()
        tok = str(item.get("token", ""))
        if not exch or not sym or not tok:
            continue
        if exch in ("NSE", "BSE", "NFO"):
            idx[f"{exch}:{sym}"] = {"exchange": exch, "tradingsymbol": sym, "symboltoken": tok}

    _SCRIP_INDEX = idx
    return idx


def _resolve_angel_spot_key(ticker: str) -> tuple[str, str]:
    t = ticker.upper()
    if t == "^NSEI":
        return "NSE", "Nifty 50"
    if t == "^NSEBANK":
        return "NSE", "Nifty Bank"
    if t.endswith(".BO"):
        return "BSE", f"{t[:-3]}-EQ"
    if t.endswith(".NS"):
        return "NSE", f"{t[:-3]}-EQ"
    return "NSE", f"{t}-EQ"


def _resolve_angel_option_entry(
    idx: dict[str, dict[str, str]],
    ticker: str,
    expiry_date: Any,
    strike: float,
    option_type: str,
) -> dict[str, str] | None:
    base = ticker.split(".")[0].lstrip("^").upper()
    if base == "NSEI":
        base = "NIFTY"
    elif base == "NSEBANK":
        base = "BANKNIFTY"

    strike_str = str(int(strike)) if float(strike) == int(strike) else f"{float(strike):.1f}"
    opt = option_type.upper()

    if expiry_date is not None:
        exp_dt = expiry_date.date() if isinstance(expiry_date, datetime) else expiry_date
        cand = f"NFO:{base}{exp_dt.strftime('%d%b%y').upper()}{strike_str}{opt}"
        if cand in idx:
            return idx[cand]
    else:
        exp_dt = today_ist()

    # Fallback: find all matching contracts for this strike & option type, then pick closest expiry date
    suffix = f"{strike_str}{opt}"
    prefix = f"NFO:{base}"
    best_entry = None
    best_diff = 999999
    for k, v in idx.items():
        if not (k.startswith(prefix) and k.endswith(suffix)):
            continue
        mid = k[len(prefix) : -len(suffix)]
        try:
            k_dt = datetime.strptime(mid, "%d%b%y").date()
            if k_dt < today_ist():
                continue
            diff = abs((k_dt - exp_dt).days)
            if diff < best_diff:
                best_diff = diff
                best_entry = v
        except Exception:
            continue
    return best_entry


def _resolve_angel_futures_entry(
    idx: dict[str, dict[str, str]],
    ticker: str,
) -> dict[str, str] | None:
    """Find the nearest active NFO Futures contract for a stock or index."""
    base = ticker.split(".")[0].lstrip("^").upper()
    if base == "NSEI":
        base = "NIFTY"
    elif base == "NSEBANK":
        base = "BANKNIFTY"
    prefix = f"NFO:{base}"
    best_entry = None
    best_dt: date | None = None
    today = today_ist()
    for k, v in idx.items():
        if not (k.startswith(prefix) and k.endswith("FUT")):
            continue
        mid = k[len(prefix) : -3]
        try:
            k_dt = datetime.strptime(mid, "%d%b%y").date()
            if k_dt < today:
                continue
            if best_dt is None or k_dt < best_dt:
                best_dt = k_dt
                best_entry = v
        except Exception:
            continue
    return best_entry


def fetch_angel_ltp(
    api_key: str,
    jwt_token: str,
    ticker: str,
    expiry_date: Any = None,
    strike: float | None = None,
    option_type: str = "CE",
) -> dict[str, Any]:
    """Fetch real-time Spot & Option LTP from Angel One SmartAPI (strictly read-only)."""
    from SmartApi import SmartConnect

    clean_tok = jwt_token.removeprefix("Bearer ").strip()
    smart = SmartConnect(api_key=api_key.strip(), access_token=clean_tok)
    idx = _load_scrip_index()

    exch, sym = _resolve_angel_spot_key(ticker)
    spot_entry = idx.get(f"{exch}:{sym.upper()}")
    if not spot_entry and exch == "NSE" and ticker.upper().endswith(".NS"):
        spot_entry = idx.get(f"NSE:{ticker.upper()[:-3]}")

    spot_px = None
    opt_px = None
    note = ""

    if spot_entry:
        try:
            res = smart.ltpData(spot_entry["exchange"], spot_entry["tradingsymbol"], spot_entry["symboltoken"])
            if res and res.get("status") and res.get("data", {}).get("ltp") is not None:
                spot_px = float(res["data"]["ltp"])
            elif res and res.get("message"):
                note = f"Angel: {res.get('message')}"
        except Exception as exc:
            note = f"Angel Spot err ({exc})"

    if strike is not None and expiry_date is not None:
        opt_entry = _resolve_angel_option_entry(idx, ticker, expiry_date, strike, option_type)
        if opt_entry:
            try:
                ores = smart.ltpData(opt_entry["exchange"], opt_entry["tradingsymbol"], opt_entry["symboltoken"])
                if ores and ores.get("status") and ores.get("data", {}).get("ltp") is not None:
                    opt_px = float(ores["data"]["ltp"])
                    note = f"Angel Live ({opt_entry['tradingsymbol']})"
                elif ores and ores.get("message") and not note:
                    note = f"Angel: {ores.get('message')}"
            except Exception as exc:
                note = f"Angel Opt err ({exc})"

    return {"price": spot_px, "option_price": opt_px, "note": note}


def fetch_angel_history(
    api_key: str,
    jwt_token: str,
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame | None:
    """Fetch official NSE/BSE OHLCV historical candles from Angel One SmartAPI."""
    from SmartApi import SmartConnect

    interval_map = {
        "1d": ("ONE_DAY", 730 if period == "2y" else (1825 if period == "5y" else 365)),
        "1h": ("ONE_HOUR", 180),
        "15m": ("FIFTEEN_MINUTE", 60),
        "5m": ("FIVE_MINUTE", 30),
    }
    if interval not in interval_map:
        return None
    angel_interval, lookback_days = interval_map[interval]

    idx = _load_scrip_index()
    exch, sym = _resolve_angel_spot_key(ticker)
    spot_entry = idx.get(f"{exch}:{sym.upper()}")
    if not spot_entry and exch == "NSE" and ticker.upper().endswith(".NS"):
        spot_entry = idx.get(f"NSE:{ticker.upper()[:-3]}")
    if not spot_entry and exch == "BSE" and ticker.upper().endswith(".BO"):
        spot_entry = idx.get(f"NSE:{ticker.upper()[:-3]}-EQ")
    if not spot_entry:
        return None

    clean_tok = jwt_token.removeprefix("Bearer ").strip()
    smart = SmartConnect(api_key=api_key.strip(), access_token=clean_tok)

    end_dt = now_ist()
    start_dt = end_dt - timedelta(days=lookback_days)
    params = {
        "exchange": spot_entry["exchange"],
        "symboltoken": spot_entry["symboltoken"],
        "interval": angel_interval,
        "fromdate": start_dt.strftime("%Y-%m-%d 09:00"),
        "todate": end_dt.strftime("%Y-%m-%d %H:%M"),
    }
    try:
        resp = smart.getCandleData(params)
        if not resp or not resp.get("status") or not resp.get("data"):
            return None
        df = pd.DataFrame(
            resp["data"],
            columns=["Date", "Open", "High", "Low", "Close", "Volume"],
        )
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        df = df.dropna(subset=["Close"]).sort_index()
        return df if len(df) >= 30 else None
    except Exception:
        return None


def fetch_angel_market_depth(
    api_key: str,
    jwt_token: str,
    ticker: str,
    expiry_date: Any = None,
    strike: float | None = None,
    option_type: str = "CE",
) -> dict[str, Any]:
    """Fetch live Angel One FULL market depth (total buy/sell requests, OI, VWAP, volume)."""
    empty = {
        "available": False,
        "tot_buy_qty": 0,
        "tot_sell_qty": 0,
        "buy_sell_ratio": 1.0,
        "order_imbalance": 0.0,
        "open_interest": 0,
        "vwap": 0.0,
        "volume": 0,
        "summary": "Order book unavailable",
    }
    if not api_key or not jwt_token:
        return empty

    try:
        from SmartApi import SmartConnect

        clean_tok = jwt_token.removeprefix("Bearer ").strip()
        smart = SmartConnect(api_key=api_key.strip(), access_token=clean_tok)
        idx = _load_scrip_index()

        target_entry = None
        if strike is not None and expiry_date is not None:
            target_entry = _resolve_angel_option_entry(idx, ticker, expiry_date, strike, option_type)
        if target_entry is None:
            exch, sym = _resolve_angel_spot_key(ticker)
            target_entry = idx.get(f"{exch}:{sym.upper()}")
            if not target_entry and exch == "NSE" and ticker.upper().endswith(".NS"):
                target_entry = idx.get(f"NSE:{ticker.upper()[:-3]}")
        if not target_entry:
            return empty

        fut_entry = _resolve_angel_futures_entry(idx, ticker)
        req_tokens: dict[str, list[str]] = {target_entry["exchange"]: [target_entry["symboltoken"]]}
        if fut_entry and fut_entry["symboltoken"] != target_entry["symboltoken"]:
            req_tokens.setdefault(fut_entry["exchange"], []).append(fut_entry["symboltoken"])

        resp = smart.getMarketData("FULL", req_tokens)
        fetched = (resp or {}).get("data", {}).get("fetched", []) if resp and resp.get("status") else []
        if not fetched:
            return empty

        item = next((f for f in fetched if str(f.get("symbolToken", "")) == target_entry["symboltoken"]), fetched[0])
        fut_px = 0.0
        if fut_entry:
            fut_item = next((f for f in fetched if str(f.get("symbolToken", "")) == fut_entry["symboltoken"]), None)
            if fut_item and fut_item.get("ltp") is not None:
                fut_px = float(fut_item["ltp"])
        tot_buy = int(item.get("totBuyQuan") or 0)
        tot_sell = int(item.get("totSellQuan") or 0)
        total_req = tot_buy + tot_sell
        imbalance = float((tot_buy - tot_sell) / total_req) if total_req > 0 else 0.0
        ratio = float(tot_buy / max(tot_sell, 1)) if total_req > 0 else 1.0
        oi = int(item.get("opnInterest") or 0)
        vwap = float(item.get("avgPrice") or 0.0)
        vol = int(item.get("tradeVolume") or 0)

        # Level-1 Microprice formula: (Bid * AskQty + Ask * BidQty) / (BidQty + AskQty)
        microprice = 0.0
        depth_obj = item.get("depth") or {}
        buys = depth_obj.get("buy") or []
        sells = depth_obj.get("sell") or []
        if buys and sells:
            b_px = float(buys[0].get("price") or 0.0)
            b_qty = float(buys[0].get("quantity") or 0.0)
            a_px = float(sells[0].get("price") or 0.0)
            a_qty = float(sells[0].get("quantity") or 0.0)
            if b_px > 0 and a_px > 0 and (b_qty + a_qty) > 0:
                microprice = (b_px * a_qty + a_px * b_qty) / (b_qty + a_qty)

        return {
            "available": True,
            "tot_buy_qty": tot_buy,
            "tot_sell_qty": tot_sell,
            "buy_sell_ratio": round(ratio, 2),
            "order_imbalance": round(imbalance, 4),
            "open_interest": oi,
            "vwap": round(vwap, 2),
            "volume": vol,
            "microprice": round(microprice, 2),
            "futures_price": round(fut_px, 2),
            "summary": f"Buy Req: {tot_buy:,} | Sell Req: {tot_sell:,} ({ratio:.2f}x)",
        }
    except Exception:
        return empty
