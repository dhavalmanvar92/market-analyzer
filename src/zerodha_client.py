from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from kiteconnect import KiteConnect
import pandas as pd

from src.cloud_storage import load_json_doc, save_json_doc
from src.time_utils import today_ist


SESSION_FILE = Path(".kite_session.json")


def load_kite_credentials() -> tuple[str, str]:
    """Load Zerodha Kite API credentials from .env / environment / Streamlit secrets."""
    load_dotenv(override=False)
    api_key = os.getenv("KITE_API_KEY", "").strip()
    api_secret = os.getenv("KITE_API_SECRET", "").strip()
    if not api_key or not api_secret:
        try:
            import streamlit as st

            api_key = api_key or str(st.secrets.get("KITE_API_KEY", "")).strip()
            api_secret = api_secret or str(st.secrets.get("KITE_API_SECRET", "")).strip()
        except Exception:
            pass
    if api_key == "your_kite_api_key_here":
        api_key = ""
    if api_secret == "your_kite_api_secret_here":
        api_secret = ""
    return api_key, api_secret


def has_valid_credentials(api_key: str, api_secret: str) -> bool:
    return bool(api_key and api_secret)


def get_login_url(api_key: str) -> str:
    """Return official Zerodha Kite OAuth login URL."""
    kite = KiteConnect(api_key=api_key)
    return kite.login_url()


def save_daily_session(api_key: str, access_token: str, user_name: str = "") -> None:
    payload = {
        "date": today_ist().isoformat(),
        "api_key": api_key,
        "access_token": access_token,
        "user_name": user_name,
    }
    save_json_doc("kite_session.json", payload)


def load_daily_session(api_key: str) -> dict[str, str] | None:
    data = load_json_doc("kite_session.json", {})
    if not isinstance(data, dict) or data.get("date") != today_ist().isoformat():
        return None
    if api_key and data.get("api_key") != api_key:
        return None
    if not data.get("access_token"):
        return None
    return data


def clear_daily_session() -> None:
    save_json_doc("kite_session.json", {})
    if SESSION_FILE.exists():
        SESSION_FILE.unlink()


def exchange_request_token(api_key: str, api_secret: str, request_token: str) -> dict[str, str]:
    """Exchange temporary OAuth request_token for today's read-only access_token."""
    kite = KiteConnect(api_key=api_key)
    session = kite.generate_session(request_token.strip(), api_secret=api_secret)
    access_token = session["access_token"]
    user_name = session.get("user_name") or session.get("user_shortname") or ""
    save_daily_session(api_key, access_token, user_name)
    return {"access_token": access_token, "user_name": user_name}


def map_zerodha_symbol_to_yf(tradingsymbol: str, exchange: str = "NSE") -> str:
    """Map Zerodha equity or F&O tradingsymbol to an underlying Yahoo Finance ticker."""
    sym = tradingsymbol.strip().upper()
    exch = exchange.strip().upper()

    # Strip F&O expiry/strike suffixes like RELIANCE26DECFUT or NIFTY26DEC24500CE
    if exch in ("NFO", "BFO"):
        m = re.match(r"^([A-Z&-]+?)(?:\d{2}[A-Z]{3}|\d{2,})", sym)
        if m:
            sym = m.group(1)
    else:
        m = re.match(r"^([A-Z&-]+?)\d{2}[A-Z0-9]+(?:FUT|CE|PE)$", sym)
        if m:
            sym = m.group(1)

    if sym in ("NIFTY", "NIFTY50", "NIFTY 50"):
        return "^NSEI"
    if sym in ("BANKNIFTY", "NIFTYBANK", "NIFTY BANK"):
        return "^NSEBANK"
    if exch in ("BSE", "BFO"):
        return f"{sym}.BO"
    return f"{sym}.NS"


def fetch_zerodha_portfolio(api_key: str, access_token: str) -> dict[str, Any]:
    """Strictly read-only fetch of Zerodha Demat holdings, F&O/equity positions, and margins.
    No order-placement methods exist in this module.
    """
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    profile = kite.profile()
    holdings_raw = kite.holdings() or []
    positions_raw = kite.positions() or {}
    margins_raw = kite.margins() or {}

    holdings_rows = []
    for h in holdings_raw:
        qty = float(h.get("quantity", 0)) + float(h.get("t1_quantity", 0))
        avg_price = float(h.get("average_price", 0))
        ltp = float(h.get("last_price", 0))
        pnl = float(h.get("pnl", (ltp - avg_price) * qty))
        exch = h.get("exchange", "NSE")
        tsym = h.get("tradingsymbol", "")
        holdings_rows.append(
            {
                "Symbol": tsym,
                "Exchange": exch,
                "Qty": int(qty),
                "Avg Price": round(avg_price, 2),
                "LTP": round(ltp, 2),
                "Current Value": round(qty * ltp, 2),
                "P&L": round(pnl, 2),
                "Day Chg %": round(float(h.get("day_change_percentage", 0)), 2),
                "YF_Ticker": map_zerodha_symbol_to_yf(tsym, exch),
            }
        )

    net_positions = positions_raw.get("net", []) if isinstance(positions_raw, dict) else []
    pos_rows = []
    for p in net_positions:
        tsym = p.get("tradingsymbol", "")
        exch = p.get("exchange", "NFO")
        pos_rows.append(
            {
                "Symbol": tsym,
                "Exchange": exch,
                "Product": p.get("product", ""),
                "Net Qty": int(p.get("quantity", 0)),
                "Avg Price": round(float(p.get("average_price", 0)), 2),
                "LTP": round(float(p.get("last_price", 0)), 2),
                "MTM P&L": round(float(p.get("pnl", 0)), 2),
                "YF_Ticker": map_zerodha_symbol_to_yf(tsym, exch),
            }
        )

    equity_margin = margins_raw.get("equity", {}) if isinstance(margins_raw, dict) else {}
    available_cash = float(equity_margin.get("available", {}).get("live_balance", 0.0))

    return {
        "user_name": profile.get("user_name") or profile.get("user_shortname") or "",
        "user_id": profile.get("user_id", ""),
        "holdings": pd.DataFrame(holdings_rows),
        "positions": pd.DataFrame(pos_rows),
        "available_cash": round(available_cash, 2),
    }
