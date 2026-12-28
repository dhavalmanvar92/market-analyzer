from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.angel_client import (
    angel_login,
    clear_angel_session,
    fetch_angel_market_depth,
    load_angel_credentials,
    load_angel_session,
    try_angel_auto_login,
)
from src.candlesticks import analyze_candle_status, analyze_intraday_day_candles
from src.cloud_storage import (
    export_all_user_data,
    import_all_user_data,
    is_cloud_sync_enabled,
    load_df_snapshot,
    load_json_doc,
    save_df_snapshot,
    save_json_doc,
)
from src.event_impact import analyze_past_events_and_impact
from src.fno_analysis import (
    FNO_PRESETS,
    black_scholes_greeks,
    build_recommended_fno_contract,
    compute_fno_metrics,
    compute_fundamental_stability,
    delete_fno_snapshot,
    get_indian_fno_expiries,
    load_fno_prediction_log,
    round_to_nse_strike,
    save_fno_prediction_log,
    scan_top_trending_fno,
    suggest_fno_strategy,
    update_fno_snapshot,
    upsert_fno_snapshots,
)
from src.indicators import add_technical_indicators
from src.ipo_analyzer import fetch_indian_ipos, fetch_recently_listed_ipos
from src.local_cache import (
    is_job_running,
    is_stale,
    load_cache,
    save_cache,
    trigger_background_refresh,
)
from src.market_data import (
    DEFAULT_NSE_TICKERS,
    INTRADAY_INTERVALS,
    fetch_live_ltp,
    fetch_stock_history,
    fetch_stock_info,
    format_nse_option_symbol,
    normalize_ticker,
    search_nse_bse_stocks,
)
from src.news_events import fetch_news_and_events
from src.predictor import train_and_predict
from src.screener import scan_event_opportunities
from src.time_utils import now_ist, today_ist
from src.watchlist import (
    add_to_watchlist,
    analyze_single_watchlist_share,
    compare_saved_predictions_live,
    delete_prediction_snapshot,
    load_prediction_log,
    load_watchlist,
    remove_from_watchlist,
    run_watchlist_predictions,
    save_prediction_log,
    update_prediction_snapshot,
    upsert_prediction_snapshots,
)
from src.zerodha_client import (
    clear_daily_session,
    exchange_request_token,
    fetch_zerodha_portfolio,
    get_login_url,
    has_valid_credentials,
    load_daily_session,
    load_kite_credentials,
)


st.set_page_config(
    page_title="Single-Share AI & F&O Analyzer",
    page_icon="📈",
    layout="wide",
)

# ---------------- Zerodha OAuth Callback Handler ----------------
env_api_key, env_api_secret = load_kite_credentials()
if "kite_api_key" not in st.session_state:
    st.session_state["kite_api_key"] = env_api_key
if "kite_api_secret" not in st.session_state:
    st.session_state["kite_api_secret"] = env_api_secret

active_api_key = st.session_state["kite_api_key"]
active_api_secret = st.session_state["kite_api_secret"]

if "request_token" in st.query_params and has_valid_credentials(active_api_key, active_api_secret):
    req_tok = st.query_params["request_token"]
    try:
        sess = exchange_request_token(active_api_key, active_api_secret, req_tok)
        st.session_state["kite_access_token"] = sess["access_token"]
        st.session_state["kite_user_name"] = sess["user_name"]
        st.query_params.clear()
        st.toast(f"Connected to Zerodha ({sess['user_name'] or 'Read-Only'})")
    except Exception as exc:
        st.query_params.clear()
        st.error(f"Zerodha login failed: {exc}")

if "kite_access_token" not in st.session_state and active_api_key:
    saved = load_daily_session(active_api_key)
    if saved:
        st.session_state["kite_access_token"] = saved["access_token"]
        st.session_state["kite_user_name"] = saved.get("user_name", "")

# ---------------- Angel One Session Restore ----------------
env_ang_key, env_ang_cid = load_angel_credentials()
if "angel_api_key" not in st.session_state:
    st.session_state["angel_api_key"] = env_ang_key
if "angel_client_id" not in st.session_state:
    st.session_state["angel_client_id"] = env_ang_cid
if "angel_jwt_token" not in st.session_state:
    ang_saved = load_angel_session() or try_angel_auto_login()
    if ang_saved:
        st.session_state["angel_api_key"] = ang_saved["api_key"]
        st.session_state["angel_client_id"] = ang_saved["client_id"]
        st.session_state["angel_jwt_token"] = ang_saved["jwt_token"]
        st.session_state["angel_user_name"] = ang_saved.get("user_name", "")

st.title("📈 Single-Share Deep Analyzer, F&O, IPO & Zerodha Portfolio")
st.caption(
    "Live prediction & analysis only (strictly read-only—no automated buying or selling). "
    "Shows cached data instantly on startup and refreshes in the background."
)

# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.success("🔒 **Read-Only Mode:** Live prediction & analysis only (no auto-trading).")
    st.header("Target Share (NSE / BSE / F&O)")

    search_q = st.text_input(
        "🔍 Search Any NSE / BSE Share",
        placeholder="Type name or symbol (e.g. Zomato, Suzlon, Tata, Nifty)",
    )
    search_hits = search_nse_bse_stocks(search_q) if search_q.strip() else []

    if search_hits:
        hit_labels = [h["label"] for h in search_hits]
        chosen_label = st.selectbox("Matching NSE / BSE Shares", options=hit_labels)
        raw_ticker = search_hits[hit_labels.index(chosen_label)]["symbol"]
        st.session_state.pop("selected_ticker", None)
    else:
        all_presets = list(dict.fromkeys(DEFAULT_NSE_TICKERS + FNO_PRESETS))
        if "selected_ticker" not in st.session_state:
            saved_prefs = load_json_doc("user_prefs.json", {})
            if saved_prefs.get("last_ticker"):
                st.session_state["selected_ticker"] = saved_prefs["last_ticker"]
        if "selected_ticker" in st.session_state:
            default_custom = st.session_state["selected_ticker"]
            default_idx = 1  # "Custom"
        else:
            default_custom = ""
            default_idx = 0  # "-- Select a Share --"

        preset = st.selectbox(
            "Quick Select (NSE / F&O)",
            options=["-- Select a Share --", "Custom"] + all_presets,
            index=default_idx,
        )
        if preset == "-- Select a Share --":
            raw_ticker = ""
        elif preset == "Custom":
            raw_ticker = st.text_input(
                "Or Enter Exact Ticker (.NS = NSE, .BO = BSE)",
                value=default_custom,
                placeholder="e.g. RELIANCE.NS, TCS.BO, ^NSEI",
            )
        else:
            raw_ticker = preset
            st.session_state.pop("selected_ticker", None)

    ticker = normalize_ticker(raw_ticker) if raw_ticker.strip() else None
    if ticker:
        # Persist last selected share to user_prefs.json (synced to cloud if enabled)
        prefs = load_json_doc("user_prefs.json", {})
        if prefs.get("last_ticker") != ticker:
            prefs["last_ticker"] = ticker
            save_json_doc("user_prefs.json", prefs)
        st.caption(f"Resolved symbol: `{ticker}`")
        if st.button(f"⭐ Add {ticker} to Watchlist", use_container_width=True):
            add_to_watchlist(ticker)
            st.toast(f"Added {ticker} to Watchlist")
    else:
        st.caption("No share selected yet. Search above or pick one from the dropdown.")

    interval_keys = list(INTRADAY_INTERVALS.keys())
    interval = st.selectbox(
        "Trading Mode / Candle Interval",
        options=interval_keys,
        format_func=lambda k: INTRADAY_INTERVALS[k]["label"],
        index=0,
    )
    interval_cfg = INTRADAY_INTERVALS[interval]
    period = interval_cfg["default_period"]
    if interval == "1d":
        period = st.selectbox("Training History", options=["1y", "2y", "5y"], index=1)
        horizon = st.select_slider("Forecast Horizon (Trading Days)", options=[1, 3, 5, 10], value=1)
    else:
        st.caption(f"Intraday history window: `{period}` (`{interval}` candles)")
        horizon = st.select_slider(
            f"Forecast Horizon ({interval} Candles Ahead)",
            options=[1, 2, 4, 8],
            value=2,
        )

    st.divider()
    st.header("Background Auto-Refresh")
    auto_refresh = st.checkbox("Auto-refresh data in background", value=False)
    refresh_minutes = st.selectbox("Refresh Interval (minutes)", options=[5, 15, 30], index=1)
    run_every = timedelta(minutes=refresh_minutes) if auto_refresh else None

    if st.button("🔄 Refresh Now", use_container_width=True):
        st.session_state["force_refresh_once"] = True
        st.rerun()

    st.divider()
    st.header("☁️ Cloud Sync & Backup")
    if is_cloud_sync_enabled():
        st.success("GitHub Gist Cloud Sync: **Active**")
    else:
        st.caption(
            "Add `GITHUB_TOKEN` & `GIST_ID` in Streamlit Secrets for automatic cloud persistence, "
            "or use Download/Restore Backup below."
        )
    st.download_button(
        "⬇️ Download Backup (.json)",
        data=export_all_user_data(),
        file_name="share_analyzer_backup.json",
        mime="application/json",
        use_container_width=True,
    )
    up_backup = st.file_uploader("Restore Backup (.json)", type=["json"], key="restore_backup_up")
    if up_backup is not None:
        try:
            import_all_user_data(up_backup.getvalue().decode("utf-8"))
            st.success("Backup restored!")
            st.rerun()
        except Exception as exc:
            st.error(f"Restore failed: {exc}")

    st.divider()
    st.warning(
        "**Disclaimer:** Stock, F&O & IPO markets carry high risk. "
        "This app provides probabilistic decision-support—never guaranteed financial advice."
    )


def _currency_symbol(target_ticker: str, info: dict) -> tuple[str, str]:
    """Return `(currency_code, symbol)` defaulting Indian NSE/BSE/index symbols to INR (₹)."""
    t = (target_ticker or "").upper()
    is_indian = t.endswith((".NS", ".BO")) or t in ("^NSEI", "^NSEBANK", "^BSESN")
    curr = str(info.get("currency") or "").strip().upper()
    if is_indian or not curr:
        return "INR", "₹"
    return curr, ("₹" if curr == "INR" else "$")


def _format_large_num(val: float | None, currency: str) -> str:
    if val is None:
        return "N/A"
    sym = "₹" if currency == "INR" else "$"
    if currency == "INR" and val >= 1e7:
        return f"{sym}{val / 1e7:,.2f} Cr"
    if val >= 1e9:
        return f"{sym}{val / 1e9:,.2f} B"
    if val >= 1e6:
        return f"{sym}{val / 1e6:,.2f} M"
    return f"{sym}{val:,.2f}"


def _fetch_share_bundle_sync(
    target_ticker: str,
    hist_period: str,
    candle_interval: str,
    pred_horizon: int,
) -> dict:
    cfg = INTRADAY_INTERVALS[candle_interval]
    bars_per_day = int(cfg["bars_per_day"])
    info = fetch_stock_info(target_ticker)
    df_raw = fetch_stock_history(target_ticker, period=hist_period, interval=candle_interval)
    df_ind = add_technical_indicators(df_raw)
    news_bundle = fetch_news_and_events(target_ticker, company_name=info["name"])
    past_impact = analyze_past_events_and_impact(
        target_ticker,
        company_name=info["name"],
        df_ind=df_ind,
        info=info,
        recent_news_df=news_bundle["articles"],
    )
    forecast = train_and_predict(
        df_ind,
        horizon=pred_horizon,
        weighted_sentiment=news_bundle["weighted_sentiment"],
        event_sensitivity=past_impact["sensitivity_multiplier"],
        bars_per_day=bars_per_day,
    )
    fno = compute_fno_metrics(df_ind, bars_per_day=bars_per_day)
    return {
        "info": info,
        "df_raw": df_raw,
        "df_ind": df_ind,
        "news_bundle": news_bundle,
        "past_impact": past_impact,
        "forecast": forecast,
        "fno": fno,
    }


def _get_cached_or_refresh_share(
    target_ticker: str,
    hist_period: str,
    candle_interval: str,
    pred_horizon: int,
    refresh_mins: int,
    auto_bg: bool,
) -> tuple[datetime | None, dict | None, bool]:
    cache_key = f"share_{target_ticker}_{hist_period}_{candle_interval}_h{pred_horizon}"
    force_once = st.session_state.pop("force_refresh_once", False)
    saved_at, bundle = load_cache(cache_key)

    if bundle is None:
        with st.spinner(f"Fetching {candle_interval} market data, live news & training ensemble for {target_ticker}..."):
            bundle = _fetch_share_bundle_sync(target_ticker, hist_period, candle_interval, pred_horizon)
            saved_at = save_cache(cache_key, bundle)
        return saved_at, bundle, False

    if force_once or (auto_bg and is_stale(saved_at, refresh_mins)):
        trigger_background_refresh(
            job_key=cache_key,
            fetch_fn=lambda: _fetch_share_bundle_sync(target_ticker, hist_period, candle_interval, pred_horizon),
            cache_key=cache_key,
        )

    return saved_at, bundle, is_job_running(cache_key)


def _fetch_5m_fno_prediction_sync(
    target_ticker: str,
    cached_info: dict | None = None,
    cached_news: dict | None = None,
    expiry_date: date | None = None,
    strike: float | None = None,
    option_type: str = "CE",
) -> dict:
    """Fast 5-minute intraday candles, whole-day candle patterns, Angel One buy/sell depth, news & ML forecasts."""
    info = cached_info or fetch_stock_info(target_ticker)
    df_5m = fetch_stock_history(target_ticker, period="10d", interval="5m")
    df_5m_ind = add_technical_indicators(df_5m)
    news_bundle = cached_news or fetch_news_and_events(target_ticker, company_name=info["name"], max_articles=15)
    forecast_5m = train_and_predict(
        df_5m_ind,
        horizon=1,
        weighted_sentiment=news_bundle["weighted_sentiment"],
        bars_per_day=75,
        fast_mode=True,
    )
    forecast_10m = train_and_predict(
        df_5m_ind,
        horizon=2,
        weighted_sentiment=news_bundle["weighted_sentiment"],
        bars_per_day=75,
        fast_mode=True,
    )
    forecast_15m = train_and_predict(
        df_5m_ind,
        horizon=3,
        weighted_sentiment=news_bundle["weighted_sentiment"],
        bars_per_day=75,
        fast_mode=True,
    )
    candle_5m = analyze_candle_status(df_5m_ind, ml_signal=forecast_5m["signal"], lookback=8)
    day_candle = analyze_intraday_day_candles(df_5m_ind)
    ang_key = st.session_state.get("angel_api_key", "")
    ang_tok = st.session_state.get("angel_jwt_token", "")
    market_depth = fetch_angel_market_depth(
        ang_key,
        ang_tok,
        target_ticker,
        expiry_date=expiry_date,
        strike=strike,
        option_type=option_type,
    )
    return {
        "info": info,
        "df_5m_ind": df_5m_ind,
        "news_bundle": news_bundle,
        "forecast_5m": forecast_5m,
        "forecast_10m": forecast_10m,
        "forecast_15m": forecast_15m,
        "candle_5m": candle_5m,
        "day_candle": day_candle,
        "market_depth": market_depth,
    }


def _render_welcome_guide() -> None:
    st.info(
        "👋 **Welcome! No share is selected yet.** Search or select any **NSE / BSE / F&O share** in the left sidebar "
        "(or pick a quick-start option below) to run deep price, news, event, and ML predictions."
    )
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            "#### 📊 Single-Share Deep Analysis\n"
            "- Search **any NSE (`.NS`) or BSE (`.BO`)** stock\n"
            "- **Candlestick patterns + Technicals + News/Events**\n"
            "- **Walk-forward ML forecast** with 80% / 95% bands"
        )
    with g2:
        st.markdown(
            "#### 🎯 F&O & 5-Min Intraday\n"
            "- Search any F&O stock or index (`^NSEI`, `^NSEBANK`)\n"
            "- **Live After-5-Min Prediction** (candle + news + ML)\n"
            "- **Indian Weekly/Monthly Expiries** & Option Greeks"
        )
    with g3:
        st.markdown(
            "#### ⭐ Watchlist, Top Picks & IPOs\n"
            "- Track your own **Watchlist** & compare predicted vs actual\n"
            "- Scan **Top Event/News Picks** & **Top 5 F&O Trends**\n"
            "- Research **Upcoming, Open & 15 Recently Listed IPOs**"
        )

    st.markdown("##### ⚡ Quick Start — Load a Popular Share:")
    q_cols = st.columns(5)
    quick_picks = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "^NSEI", "^NSEBANK"]
    for idx, q_sym in enumerate(quick_picks):
        if q_cols[idx].button(q_sym, use_container_width=True, key=f"welcome_pick_{q_sym}"):
            st.session_state["selected_ticker"] = q_sym
            st.rerun()


def _render_live_5m_fno_panel(
    target_ticker: str,
    info: dict,
    fno: dict,
    sym: str,
    sel_exp_dt,
    dte: int,
    opt_type: str,
    strike: float,
    iv_pct: float,
    live_opt_ltp_override: float,
    live_spot_override: float = 0.0,
    is_weekly: bool = False,
    cached_news: dict | None = None,
) -> None:
    """Fast-ticking F&O live price, manual Predict button, contract table, and merged live+predicted candle chart."""
    live_tick_on = st.checkbox("🔴 Live Tick (Every 2s)", value=False, key="fno_live_tick_chk")
    active_p = st.session_state.get("fno_manual_5m_pred")
    pending_auto = (
        isinstance(active_p, dict)
        and active_p.get("ticker") == target_ticker
        and ("15m" not in (active_p.get("actuals") or {}) or "recalc_10m" not in active_p)
        and active_p.get("t15_dt") is not None
        and now_ist() < (active_p["t15_dt"] + timedelta(minutes=2))
    )
    run_tick = timedelta(seconds=2) if live_tick_on else (timedelta(seconds=5) if pending_auto else None)

    opt_contract_sym = format_nse_option_symbol(
        target_ticker, sel_exp_dt, strike, opt_type, is_weekly=is_weekly
    )

    @st.fragment(run_every=run_tick)
    def _live_tick_and_predict_box() -> None:
        kite_key = st.session_state.get("kite_api_key", "")
        kite_tok = st.session_state.get("kite_access_token", "")
        ltp_res = fetch_live_ltp(
            target_ticker,
            kite_api_key=kite_key,
            kite_access_token=kite_tok,
            option_contract=opt_contract_sym,
            expiry_date=sel_exp_dt,
            strike=strike,
            option_type=opt_type,
            angel_api_key=st.session_state.get("angel_api_key", ""),
            angel_jwt_token=st.session_state.get("angel_jwt_token", ""),
        )

        # Load cached 5m candles/model if present
        key_5m = f"fno_5m_{target_ticker}"
        _, bundle_5m = load_cache(key_5m)

        live_spot = ltp_res["price"]
        src_label = ltp_res["source"]
        if live_spot_override > 0:
            live_spot = float(live_spot_override)
            src_label = "Manual Account LTP"
        elif live_spot is None and bundle_5m is not None:
            live_spot = float(bundle_5m["forecast_5m"]["last_close"])
        elif live_spot is None:
            live_spot = float(fno["spot"])

        live_opt_px = ltp_res.get("option_price")
        if live_opt_ltp_override > 0:
            live_opt_px = live_opt_ltp_override

        lc1, lc2, lc3, lc4 = st.columns([1.2, 1.2, 1.1, 1.5])
        lc1.metric(
            f"Current Value ({src_label})",
            f"{sym}{live_spot:,.2f}",
            f"Live Time: {ltp_res['time_str']}",
        )
        if live_opt_px is not None:
            lc2.metric(f"{opt_contract_sym} LTP", f"{sym}{live_opt_px:,.2f}", ltp_res.get("kite_note") or "Live / Custom")
        else:
            note_txt = ltp_res.get("kite_note") or (
                "Link in Tab 9 for exact option LTP" if not kite_tok else "Using BS Theoretical"
            )
            lc2.metric(
                "Zerodha Live Feed",
                "Not Linked" if not kite_tok else "Connected",
                note_txt[:38],
            )
        lc3.metric("Selected Contract", opt_contract_sym, f"{sel_exp_dt.strftime('%d-%b-%Y')} ({dte}D)")
        with lc4:
            st.write("")
            predict_clicked = st.button(
                "🚀 Predict Next 5/10/15-Min",
                type="primary",
                use_container_width=True,
                key="fno_predict_5m_btn",
            )

        def _build_fused_fno_step(step_spot: float, step_opt_px: float | None) -> dict:
            bundle_step = _fetch_5m_fno_prediction_sync(
                target_ticker,
                cached_info=info,
                cached_news=cached_news,
                expiry_date=sel_exp_dt,
                strike=strike,
                option_type=opt_type,
            )
            save_cache(key_5m, bundle_step)
            f5_s = bundle_step["forecast_5m"]
            f10_s = bundle_step.get("forecast_10m") or f5_s
            f15_s = bundle_step.get("forecast_15m") or f5_s
            c5_s = bundle_step["candle_5m"]
            d_c = bundle_step.get("day_candle") or {"day_candle_score": 0.0, "day_summary": "N/A"}
            m_d = bundle_step.get("market_depth") or {"order_imbalance": 0.0, "summary": "Order book unavailable"}
            n5_s = bundle_step["news_bundle"]

            atr_series = bundle_step["df_5m_ind"]["atr_14"].dropna() if "atr_14" in bundle_step["df_5m_ind"].columns else pd.Series(dtype=float)
            atr_v = float(atr_series.iloc[-1]) if not atr_series.empty else step_spot * 0.0010
            if not np.isfinite(atr_v) or atr_v <= 0:
                atr_v = step_spot * 0.0010
            atr_med = float(atr_series.median()) if not atr_series.empty else atr_v
            if not np.isfinite(atr_med) or atr_med <= 0:
                atr_med = atr_v
            vol_expansion = atr_v / max(atr_med, 1e-6)
            eff_atr_v = min(atr_v, 1.25 * atr_med)
            atr_p = eff_atr_v / max(step_spot, 1.0)

            fund = compute_fundamental_stability(info)
            vol_regime_damp = (1.0 / (1.0 + 0.50 * max(0.0, vol_expansion - 1.2))) * float(fund["volatility_damping"])
            d_score = float(d_c.get("day_candle_score", 0.0))
            ou_rev = float(d_c.get("ou_reversion", 0.0))
            ob_r = float(m_d.get("order_imbalance", 0.0))
            ob_dir = ob_r if opt_type == "CE" else -ob_r
            f_bias = float(fund["fundamental_bias"])

            def _fuse(base_r: float, h_bars: int) -> float:
                sc = np.sqrt(h_bars)
                cap = max(0.0002, 0.80 * atr_p * sc * vol_regime_damp)
                fused = (
                    base_r * vol_regime_damp
                    + (d_score * 0.18 + ou_rev + ob_dir * 0.18 + f_bias * 0.10) * atr_p * sc * vol_regime_damp
                )
                return float(np.clip(fused, -cap, cap))

            r5 = _fuse(float(f5_s["final_expected_ret"]), 1)
            r10 = _fuse(float(f10_s["final_expected_ret"]), 2)
            r15 = _fuse(float(f15_s["final_expected_ret"]), 3)
            sp5 = step_spot * (1.0 + r5)
            sp10 = step_spot * (1.0 + r10)
            sp15 = step_spot * (1.0 + r15)
            sig = "Bullish" if r5 > 0.00005 else ("Bearish" if r5 < -0.00005 else f5_s["signal"])
            iv_s = (ltp_res.get("iv") or iv_pct) / 100.0
            # Keep Base Option exact to live LTP; pass Futures LTP & option order imbalance to BS repricing
            fut_px = float(m_d.get("futures_price") or 0.0)
            fc_s = build_recommended_fno_contract(
                ticker=target_ticker,
                company_name=info["name"],
                spot=step_spot,
                predicted_price=sp5,
                signal=sig,
                expiry_date=sel_exp_dt,
                dte=dte,
                hv_20=iv_s,
                strike_override=strike,
                option_type_override=opt_type,
                current_option_ltp=step_opt_px if (step_opt_px is not None and step_opt_px > 0) else None,
                predicted_price_10m=sp10,
                predicted_price_15m=sp15,
                futures_price=fut_px if fut_px > 0 else None,
                option_order_imbalance=ob_r,
            )
            return {
                "bundle": bundle_step,
                "f5": f5_s,
                "c5": c5_s,
                "d_candle": d_c,
                "m_depth": m_d,
                "n5": n5_s,
                "atr_val": atr_v,
                "ret_5m": r5,
                "pred_spot_5m": float(sp5),
                "pred_spot_10m": float(sp10),
                "pred_spot_15m": float(sp15),
                "opt_now": float(fc_s["Option Price (Now)"]),
                "pred_opt_5m": float(str(fc_s["Next 5m Option"]).split(" ")[0].replace(",", "")),
                "pred_opt_10m": float(str(fc_s["Next 10m Option"]).split(" ")[0].replace(",", "")),
                "pred_opt_15m": float(str(fc_s["Next 15m Option"]).split(" ")[0].replace(",", "")),
                "signal": sig,
                "frozen_contract": fc_s,
            }

        if predict_clicked:
            with st.spinner(f"Running Whole-Day Candle + Buy/Sell Depth + Events + ML for {target_ticker}..."):
                step0 = _build_fused_fno_step(live_spot, live_opt_px)

            bundle_5m = step0["bundle"]
            f5 = step0["f5"]
            c5 = step0["c5"]
            d_candle = step0["d_candle"]
            m_depth = step0["m_depth"]
            n5 = step0["n5"]
            cap_dt = now_ist()
            t5_dt = cap_dt + timedelta(minutes=5)
            t10_dt = cap_dt + timedelta(minutes=10)
            t15_dt = cap_dt + timedelta(minutes=15)

            pred_payload = {
                "ticker": target_ticker,
                "capture_dt": cap_dt,
                "t5_dt": t5_dt,
                "t10_dt": t10_dt,
                "t15_dt": t15_dt,
                "live_spot": float(live_spot),
                "pred_spot_5m": step0["pred_spot_5m"],
                "pred_spot_10m": step0["pred_spot_10m"],
                "pred_spot_15m": step0["pred_spot_15m"],
                "opt_now": step0["opt_now"],
                "pred_opt_5m": step0["pred_opt_5m"],
                "pred_opt_10m": step0["pred_opt_10m"],
                "pred_opt_15m": step0["pred_opt_15m"],
                "frozen_contract": step0["frozen_contract"],
                "actuals": {},
                "expected_ret": float(step0["ret_5m"]),
                "bullish_prob": float(f5["final_bullish_prob"]),
                "signal": step0["signal"],
                "candle_status": c5["latest_status"],
                "candle_bias": c5["latest_bias"],
                "alignment": c5["alignment"],
                "day_summary": d_candle.get("day_summary", "N/A"),
                "order_book_summary": m_depth.get("summary", "Order book unavailable"),
                "vol_ratio": c5.get("volume_ratio", 1.0),
                "news_regime": n5["sentiment_regime"],
                "news_score": n5["weighted_sentiment"],
                "top_news": (
                    str(n5["articles"].iloc[0]["title"])
                    if (n5["articles"] is not None and not n5["articles"].empty)
                    else "No recent breaking headline"
                ),
                "atr_pad": step0["atr_val"] * 0.45,
                "df_5m_ind": bundle_5m["df_5m_ind"],
            }
            st.session_state["fno_manual_5m_pred"] = pred_payload

            # Persist frozen 5/10/15m prediction to disk & GitHub Gist
            df_tail = bundle_5m["df_5m_ind"].tail(40)[["Open", "High", "Low", "Close"]].copy()
            df_tail.index = df_tail.index.strftime("%Y-%m-%d %H:%M:%S")
            save_json_doc(
                "fno_frozen_5m.json",
                {
                    **{k: v for k, v in pred_payload.items() if k not in ("capture_dt", "t5_dt", "t10_dt", "t15_dt", "df_5m_ind")},
                    "capture_dt": cap_dt.isoformat(),
                    "t5_dt": t5_dt.isoformat(),
                    "t10_dt": t10_dt.isoformat(),
                    "t15_dt": t15_dt.isoformat(),
                    "df_5m_tail": df_tail.reset_index().to_dict(orient="records"),
                },
            )

        pred_state = st.session_state.get("fno_manual_5m_pred")
        if pred_state is None or pred_state.get("ticker") != target_ticker:
            # Try restoring from persistent cloud/disk snapshot
            saved_f5 = load_json_doc("fno_frozen_5m.json", {})
            if isinstance(saved_f5, dict) and saved_f5.get("ticker") == target_ticker and saved_f5.get("capture_dt"):
                try:
                    tail_df = pd.DataFrame(saved_f5.get("df_5m_tail", []))
                    if not tail_df.empty and "Date" in tail_df.columns:
                        tail_df["Date"] = pd.to_datetime(tail_df["Date"])
                        tail_df = tail_df.set_index("Date")
                    elif not tail_df.empty and "index" in tail_df.columns:
                        tail_df["index"] = pd.to_datetime(tail_df["index"])
                        tail_df = tail_df.set_index("index")
                    pred_state = {
                        **saved_f5,
                        "capture_dt": datetime.fromisoformat(saved_f5["capture_dt"]),
                        "t5_dt": datetime.fromisoformat(saved_f5["t5_dt"]),
                        "t10_dt": datetime.fromisoformat(saved_f5["t10_dt"]),
                        "t15_dt": datetime.fromisoformat(saved_f5["t15_dt"]),
                        "df_5m_ind": tail_df,
                    }
                    st.session_state["fno_manual_5m_pred"] = pred_state
                except Exception:
                    pred_state = None

        if pred_state is None or pred_state.get("ticker") != target_ticker:
            st.info("👆 Click **🚀 Predict Next 5/10/15-Min** when you are ready to capture the current live price & time and freeze the 5/10/15-minute predictions.")
            return

        # Freeze actual market values as each 5m / 10m / 15m timestamp is reached
        now_dt = now_ist()
        actuals = pred_state.setdefault("actuals", {})
        actuals_updated = False
        for h_key, dt_key in [("5m", "t5_dt"), ("10m", "t10_dt"), ("15m", "t15_dt")]:
            target_t = pred_state[dt_key]
            if now_dt >= target_t and h_key not in actuals:
                actuals[h_key] = {
                    "spot": float(live_spot),
                    "opt": float(live_opt_px) if (live_opt_px is not None and live_opt_px > 0) else None,
                    "recorded_at": now_dt.strftime("%H:%M:%S"),
                }
                actuals_updated = True
        if actuals_updated:
            saved_f5 = load_json_doc("fno_frozen_5m.json", {})
            if isinstance(saved_f5, dict) and saved_f5.get("ticker") == target_ticker:
                saved_f5["actuals"] = actuals
                save_json_doc("fno_frozen_5m.json", saved_f5)

        # Auto-compute Row 2 (+5m Update for 10m & 15m) and Row 3 (+10m Update for 15m) using latest 5m candles
        recalc_updated = False
        if now_dt >= pred_state["t5_dt"] and "recalc_5m" not in pred_state:
            s_5 = _build_fused_fno_step(live_spot, live_opt_px)
            # From t+5m, t10_dt is 5m ahead (pred_spot_5m/pred_opt_5m) and t15_dt is 10m ahead (pred_spot_10m/pred_opt_10m)
            pred_state["recalc_5m"] = {
                "captured_at": now_dt.strftime("%H:%M:%S"),
                "base_spot": float(live_spot),
                "base_opt": s_5["opt_now"],
                "pred_spot_10m": s_5["pred_spot_5m"],
                "pred_spot_15m": s_5["pred_spot_10m"],
                "pred_opt_10m": s_5["pred_opt_5m"],
                "pred_opt_15m": s_5["pred_opt_10m"],
                "signal": s_5["signal"],
                "delta": s_5["frozen_contract"]["Delta"],
                "candle_status": s_5["c5"]["latest_status"],
            }
            recalc_updated = True

        if now_dt >= pred_state["t10_dt"] and "recalc_10m" not in pred_state:
            s_10 = _build_fused_fno_step(live_spot, live_opt_px)
            # From t+10m, t15_dt is 5m ahead (pred_spot_5m/pred_opt_5m)
            pred_state["recalc_10m"] = {
                "captured_at": now_dt.strftime("%H:%M:%S"),
                "base_spot": float(live_spot),
                "base_opt": s_10["opt_now"],
                "pred_spot_15m": s_10["pred_spot_5m"],
                "pred_opt_15m": s_10["pred_opt_5m"],
                "signal": s_10["signal"],
                "delta": s_10["frozen_contract"]["Delta"],
                "candle_status": s_10["c5"]["latest_status"],
            }
            recalc_updated = True

        if recalc_updated:
            saved_f5 = load_json_doc("fno_frozen_5m.json", {})
            if isinstance(saved_f5, dict) and saved_f5.get("ticker") == target_ticker:
                if "recalc_5m" in pred_state:
                    saved_f5["recalc_5m"] = pred_state["recalc_5m"]
                if "recalc_10m" in pred_state:
                    saved_f5["recalc_10m"] = pred_state["recalc_10m"]
                save_json_doc("fno_frozen_5m.json", saved_f5)

        p_spot = float(pred_state["pred_spot_5m"])
        p_spot_10m = float(pred_state["pred_spot_10m"])
        p_spot_15m = float(pred_state["pred_spot_15m"])
        l_spot = float(pred_state["live_spot"])
        opt_now = float(pred_state["opt_now"])
        p_opt_5m = float(pred_state["pred_opt_5m"])
        p_opt_10m = float(pred_state["pred_opt_10m"])
        p_opt_15m = float(pred_state["pred_opt_15m"])
        cap_dt = pred_state["capture_dt"]
        after_5_dt = pred_state["t5_dt"]
        after_10_dt = pred_state["t10_dt"]
        after_15_dt = pred_state["t15_dt"]
        fc = pred_state["frozen_contract"]

        def _eval_cell(base_val: float, pred_val: float, act_val: float | None, tol_pct: float) -> tuple[str, str]:
            chg_pct = ((pred_val - base_val) / base_val * 100.0) if base_val > 0 else 0.0
            if act_val is None:
                return f"{pred_val:,.2f} ({chg_pct:+.2f}%)", ""
            err_pct = abs(act_val - pred_val) / act_val if act_val > 0 else 1.0
            same_dir = ((pred_val - base_val) >= 0 and (act_val - base_val) >= 0) or (
                (pred_val - base_val) < 0 and (act_val - base_val) < 0
            )
            # Green ONLY if within strict price error tolerance AND (same direction or very tight hit <= 1/3 tolerance)
            is_green = (err_pct <= tol_pct) and (same_dir or err_pct <= (tol_pct / 3.0))
            if is_green:
                return f"{pred_val:,.2f} ✅ (Act: {act_val:,.2f} | {err_pct*100:.2f}%)", "green"
            return f"{pred_val:,.2f} ❌ (Act: {act_val:,.2f} | {err_pct*100:.2f}%)", "red"

        s5_txt, s5_clr = _eval_cell(l_spot, p_spot, actuals.get("5m", {}).get("spot"), tol_pct=0.0015)
        s10_txt, s10_clr = _eval_cell(l_spot, p_spot_10m, actuals.get("10m", {}).get("spot"), tol_pct=0.0020)
        s15_txt, s15_clr = _eval_cell(l_spot, p_spot_15m, actuals.get("15m", {}).get("spot"), tol_pct=0.0025)

        o5_txt, o5_clr = _eval_cell(opt_now, p_opt_5m, actuals.get("5m", {}).get("opt"), tol_pct=0.015)
        o10_txt, o10_clr = _eval_cell(opt_now, p_opt_10m, actuals.get("10m", {}).get("opt"), tol_pct=0.020)
        o15_txt, o15_clr = _eval_cell(opt_now, p_opt_15m, actuals.get("15m", {}).get("opt"), tol_pct=0.025)

        col_s5 = f"5m Spot ({after_5_dt.strftime('%H:%M:%S')})"
        col_s10 = f"10m Spot ({after_10_dt.strftime('%H:%M:%S')})"
        col_s15 = f"15m Spot ({after_15_dt.strftime('%H:%M:%S')})"
        col_o5 = f"5m Option ({after_5_dt.strftime('%H:%M:%S')})"
        col_o10 = f"10m Option ({after_10_dt.strftime('%H:%M:%S')})"
        col_o15 = f"15m Option ({after_15_dt.strftime('%H:%M:%S')})"

        display_rows = [
            {
                "Stage / Snapshot": f"📌 Initial ({cap_dt.strftime('%H:%M:%S')})",
                "Contract": fc["Contract"],
                "Option Type": fc["Option Type"],
                "Strike Price": fc["Strike Price"],
                "Base Spot": round(l_spot, 2),
                "Live Spot Now": round(float(live_spot), 2),
                col_s5: s5_txt,
                col_s10: s10_txt,
                col_s15: s15_txt,
                "Base Option": round(opt_now, 2),
                "Live Option Now": round(float(live_opt_px), 2) if (live_opt_px is not None and live_opt_px > 0) else "—",
                col_o5: o5_txt,
                col_o10: o10_txt,
                col_o15: o15_txt,
                "Bias": fc["Bias"],
                "Delta": fc["Delta"],
            }
        ]
        row_colors: list[dict[str, str]] = [
            {
                col_s5: s5_clr,
                col_s10: s10_clr,
                col_s15: s15_clr,
                col_o5: o5_clr,
                col_o10: o10_clr,
                col_o15: o15_clr,
            }
        ]

        if "recalc_5m" in pred_state:
            r5m = pred_state["recalc_5m"]
            r5_b_sp = float(r5m["base_spot"])
            r5_b_op = float(r5m["base_opt"])
            r5_s10_t, r5_s10_c = _eval_cell(r5_b_sp, float(r5m["pred_spot_10m"]), actuals.get("10m", {}).get("spot"), tol_pct=0.0015)
            r5_s15_t, r5_s15_c = _eval_cell(r5_b_sp, float(r5m["pred_spot_15m"]), actuals.get("15m", {}).get("spot"), tol_pct=0.0020)
            r5_o10_t, r5_o10_c = _eval_cell(r5_b_op, float(r5m["pred_opt_10m"]), actuals.get("10m", {}).get("opt"), tol_pct=0.015)
            r5_o15_t, r5_o15_c = _eval_cell(r5_b_op, float(r5m["pred_opt_15m"]), actuals.get("15m", {}).get("opt"), tol_pct=0.020)
            display_rows.append(
                {
                    "Stage / Snapshot": f"🔄 +5m Update ({r5m['captured_at']})",
                    "Contract": fc["Contract"],
                    "Option Type": fc["Option Type"],
                    "Strike Price": fc["Strike Price"],
                    "Base Spot": round(r5_b_sp, 2),
                    "Live Spot Now": round(float(live_spot), 2),
                    col_s5: "—",
                    col_s10: r5_s10_t,
                    col_s15: r5_s15_t,
                    "Base Option": round(r5_b_op, 2),
                    "Live Option Now": round(float(live_opt_px), 2) if (live_opt_px is not None and live_opt_px > 0) else "—",
                    col_o5: "—",
                    col_o10: r5_o10_t,
                    col_o15: r5_o15_t,
                    "Bias": r5m.get("signal", fc["Bias"]),
                    "Delta": r5m.get("delta", fc["Delta"]),
                }
            )
            row_colors.append(
                {col_s10: r5_s10_c, col_s15: r5_s15_c, col_o10: r5_o10_c, col_o15: r5_o15_c}
            )

        if "recalc_10m" in pred_state:
            r10m = pred_state["recalc_10m"]
            r10_b_sp = float(r10m["base_spot"])
            r10_b_op = float(r10m["base_opt"])
            r10_s15_t, r10_s15_c = _eval_cell(r10_b_sp, float(r10m["pred_spot_15m"]), actuals.get("15m", {}).get("spot"), tol_pct=0.0015)
            r10_o15_t, r10_o15_c = _eval_cell(r10_b_op, float(r10m["pred_opt_15m"]), actuals.get("15m", {}).get("opt"), tol_pct=0.015)
            display_rows.append(
                {
                    "Stage / Snapshot": f"🔄 +10m Update ({r10m['captured_at']})",
                    "Contract": fc["Contract"],
                    "Option Type": fc["Option Type"],
                    "Strike Price": fc["Strike Price"],
                    "Base Spot": round(r10_b_sp, 2),
                    "Live Spot Now": round(float(live_spot), 2),
                    col_s5: "—",
                    col_s10: "—",
                    col_s15: r10_s15_t,
                    "Base Option": round(r10_b_op, 2),
                    "Live Option Now": round(float(live_opt_px), 2) if (live_opt_px is not None and live_opt_px > 0) else "—",
                    col_o5: "—",
                    col_o10: "—",
                    col_o15: r10_o15_t,
                    "Bias": r10m.get("signal", fc["Bias"]),
                    "Delta": r10m.get("delta", fc["Delta"]),
                }
            )
            row_colors.append({col_s15: r10_s15_c, col_o15: r10_o15_c})

        def _style_pred_cell(row_idx: int, col_name: str) -> str:
            clr = row_colors[row_idx].get(col_name, "") if row_idx < len(row_colors) else ""
            if clr == "green":
                return "background-color: #1b5e20; color: #ffffff; font-weight: 600;"
            if clr == "red":
                return "background-color: #b71c1c; color: #ffffff; font-weight: 600;"
            return ""

        tbl_df = pd.DataFrame(display_rows)
        styled_tbl = tbl_df.style.apply(
            lambda col: [_style_pred_cell(idx, col.name) for idx in range(len(col))],
            axis=0,
        )

        st.markdown(
            f"##### 📋 Frozen Contract Prediction (Captured at `{cap_dt.strftime('%d-%b %H:%M:%S')}` — "
            "Fixed until next Predict click)"
        )
        st.dataframe(styled_tbl, use_container_width=True, hide_index=True)
        st.caption(
            "**Green (`✅`) Criteria:** Actual price is within **0.15% / 0.20% / 0.25%** (Spot) or **1.5% / 2.0% / 2.5%** (Option) "
            "of predicted value **AND** matches predicted direction (otherwise **Red `❌`**)."
        )

        st.caption(
            f"**5m Candle:** {pred_state['candle_status']} ({pred_state['candle_bias']}, Vol {pred_state['vol_ratio']:.2f}x) | "
            f"**Whole Day:** {pred_state.get('day_summary', 'N/A')} | "
            f"**Angel Depth:** {pred_state.get('order_book_summary', 'N/A')} | "
            f"**News:** {pred_state['news_regime']} ({pred_state['news_score']:+.3f}) — _{pred_state['top_news']}_"
        )

        # Merged Live 5m Candles + Predicted 5m / 10m / 15m Candles Chart
        df_5m_plot = pred_state["df_5m_ind"].tail(40).copy()
        pad = float(pred_state["atr_pad"])
        p_times = [after_5_dt, after_10_dt, after_15_dt]
        p_opens = [l_spot, p_spot, p_spot_10m]
        p_closes = [p_spot, p_spot_10m, p_spot_15m]
        p_highs = [max(o, c) + pad for o, c in zip(p_opens, p_closes)]
        p_lows = [min(o, c) - pad for o, c in zip(p_opens, p_closes)]

        fig_5m = go.Figure()
        fig_5m.add_trace(
            go.Candlestick(
                x=df_5m_plot.index,
                open=df_5m_plot["Open"],
                high=df_5m_plot["High"],
                low=df_5m_plot["Low"],
                close=df_5m_plot["Close"],
                name="Live 5m Candles",
            )
        )
        fig_5m.add_trace(
            go.Candlestick(
                x=p_times,
                open=p_opens,
                high=p_highs,
                low=p_lows,
                close=p_closes,
                name="Predicted 5/10/15m Candles",
                increasing_line_color="#ff9900",
                increasing_fillcolor="#ff9900",
                decreasing_line_color="#00bcd4",
                decreasing_fillcolor="#00bcd4",
            )
        )
        fig_5m.add_trace(
            go.Scatter(
                x=[df_5m_plot.index[-1]] + p_times,
                y=[l_spot] + p_closes,
                mode="lines+markers",
                name="5/10/15m Forecast Path",
                line=dict(color="#ff9900", width=2, dash="dot"),
                marker=dict(size=7),
            )
        )
        fig_5m.update_layout(
            height=400,
            xaxis_rangeslider_visible=False,
            margin=dict(l=10, r=10, t=35, b=10),
            title=f"{target_ticker} — Live 5m Candles Merged with 5m / 10m / 15m Predicted Candles",
        )
        st.plotly_chart(fig_5m, use_container_width=True)

    _live_tick_and_predict_box()


def _render_share_header(
    target_ticker: str,
    candle_interval: str,
    pred_horizon: int,
    saved_at: datetime | None,
    bundle: dict,
    bg_running: bool,
) -> tuple[str, str]:
    cfg = INTRADAY_INTERVALS[candle_interval]
    bar_minutes = int(cfg["minutes"])
    horizon_label = (
        f"{pred_horizon}D"
        if candle_interval == "1d"
        else f"{pred_horizon}x{candle_interval} ({pred_horizon * bar_minutes}m)"
    )

    info = bundle["info"]
    df_raw = bundle["df_raw"]
    news_bundle = bundle["news_bundle"]
    forecast = bundle["forecast"]

    currency, sym = _currency_symbol(target_ticker, info)
    last_close = float(forecast["last_close"])
    pred_price_hdr = float(forecast["predicted_price"])
    low_80_hdr = float(forecast["low_80"])
    high_80_hdr = float(forecast["high_80"])
    low_95_hdr = float(forecast["low_95"])
    high_95_hdr = float(forecast["high_95"])
    price_src_note = ""

    ang_key = st.session_state.get("angel_api_key", "")
    ang_tok = st.session_state.get("angel_jwt_token", "")
    if ang_key and ang_tok and last_close > 0:
        ang_hdr = fetch_live_ltp(target_ticker, angel_api_key=ang_key, angel_jwt_token=ang_tok)
        if ang_hdr.get("price") is not None:
            ratio = float(ang_hdr["price"]) / last_close
            last_close = float(ang_hdr["price"])
            pred_price_hdr *= ratio
            low_80_hdr *= ratio
            high_80_hdr *= ratio
            low_95_hdr *= ratio
            high_95_hdr *= ratio
            price_src_note = f" ({ang_hdr['source']})"

    prev_close = info.get("previous_close") or (float(df_raw["Close"].iloc[-2]) if len(df_raw) > 1 else last_close)
    day_chg = last_close - prev_close
    day_chg_pct = (day_chg / prev_close * 100.0) if prev_close else 0.0

    bg_note = " | 🔄 _Refreshing in background..._" if bg_running else ""
    ts_str = saved_at.strftime("%Y-%m-%d %H:%M:%S") if saved_at else "Just now"

    st.subheader(f"{info['name']} (`{target_ticker}`)")
    st.caption(
        f"Sector: **{info['sector']}** | Industry: **{info['industry']}** | "
        f"Data Cached At: **{ts_str}**{bg_note}"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Latest Price{price_src_note}", f"{sym}{last_close:,.2f}", f"{day_chg:+.2f} ({day_chg_pct:+.2f}%)")
    c2.metric(
        f"{horizon_label} Predicted Target",
        f"{sym}{pred_price_hdr:,.2f}",
        f"{forecast['final_expected_ret'] * 100:+.2f}%",
    )
    c3.metric("Ensemble Signal", forecast["signal"], f"Bullish Prob: {forecast['final_bullish_prob'] * 100:.1f}%")
    c4.metric("Live News Sentiment", news_bundle["sentiment_regime"], f"Score: {news_bundle['weighted_sentiment']:+.3f}")
    c5.metric(
        "Backtest Dir. Accuracy",
        f"{forecast['backtest']['dir_accuracy'] * 100:.1f}%",
        f"Sharpe: {forecast['backtest']['sharpe']:.2f}",
    )

    st.info(
        f"**{horizon_label} Expected Range:** "
        f"80% CI: **{sym}{low_80_hdr:,.2f} – {sym}{high_80_hdr:,.2f}** | "
        f"95% CI: **{sym}{low_95_hdr:,.2f} – {sym}{high_95_hdr:,.2f}**"
    )
    return sym, horizon_label


def _format_watchlist_display(res_df: pd.DataFrame) -> pd.DataFrame:
    latest_df = res_df[
        [
            "ticker",
            "name",
            "base_close",
            "day_chg_pct",
            "horizon_days",
            "target_date",
            "predicted_price",
            "expected_ret_pct",
            "low_80",
            "high_80",
            "signal",
            "bullish_prob_pct",
            "news_sentiment",
            "updated_time",
        ]
    ].copy()
    latest_df.columns = [
        "Ticker",
        "Company",
        "Current Price",
        "Day Chg %",
        "Horizon (D)",
        "Target Date",
        "Predicted Price",
        "Expected %",
        "80% Low",
        "80% High",
        "Signal",
        "Bullish Prob %",
        "News Sentiment",
        "Updated At",
    ]
    return latest_df


def _render_watchlist_tab(refresh_mins: int, auto_bg: bool) -> None:
    st.markdown("#### ⭐ Watchlist & Prediction Tracker (Compare Predicted vs Actual)")
    st.caption(
        "Shows cached watchlist prices & predictions immediately, refreshes in background, "
        "and lets you compare saved predictions against actual market closes."
    )

    wl = load_watchlist()
    c_add1, c_add2, c_rem = st.columns([2, 1, 2])
    with c_add1:
        new_sym = st.text_input("Add Ticker to Watchlist (e.g. TATAMOTORS.NS, INFY.NS)", key="wl_add_input")
    with c_add2:
        st.write("")
        st.write("")
        if st.button("➕ Add Share", use_container_width=True) and new_sym.strip():
            add_to_watchlist(new_sym)
            st.rerun()
    with c_rem:
        if wl:
            rem_sym = st.selectbox("Remove from Watchlist", options=["-- Select --"] + wl, key="wl_rem_select")
            if rem_sym != "-- Select --":
                remove_from_watchlist(rem_sym)
                st.rerun()

    st.write(f"**Current Watchlist ({len(wl)} shares):** " + (", ".join(f"`{s}`" for s in wl) if wl else "_Empty_"))

    if wl:
        r_c1, r_c2, r_c3 = st.columns([1, 1, 1])
        with r_c1:
            wl_horizon = st.selectbox("Watchlist Prediction Horizon (Trading Days)", options=[1, 3, 5, 10], index=0)
        with r_c2:
            st.write("")
            st.write("")
            refresh_wl = st.button("🔄 Refresh Watchlist Now", use_container_width=True)
        with r_c3:
            st.write("")
            st.write("")
            save_wl = st.button("💾 Save Today's Snapshot for Tomorrow", type="primary", use_container_width=True)

        wl_cache_key = f"watchlist_live_h{int(wl_horizon)}_{'_'.join(wl)}"
        saved_at, cached_wl = load_cache(wl_cache_key)

        if refresh_wl:
            prog_bar = st.progress(0)
            status_ph = st.empty()
            st.markdown("##### 📋 All Watchlist Shares — Current Value & Live Predictions")
            table_ph = st.empty()
            ang_key_wl = st.session_state.get("angel_api_key", "")
            ang_tok_wl = st.session_state.get("angel_jwt_token", "")
            live_rows: list[dict] = []
            errs: list[str] = []
            total_w = len(wl)
            for idx_w, raw_sym in enumerate(wl, start=1):
                sym_clean = normalize_ticker(raw_sym)
                status_ph.caption(f"⏳ Analyzing {idx_w} / {total_w}: **`{sym_clean}`** ...")
                try:
                    row_dict = analyze_single_watchlist_share(
                        sym_clean,
                        horizon_days=int(wl_horizon),
                        ang_key=ang_key_wl,
                        ang_tok=ang_tok_wl,
                    )
                    live_rows.append(row_dict)
                    table_ph.dataframe(_format_watchlist_display(pd.DataFrame(live_rows)), use_container_width=True, hide_index=True)
                except Exception as exc:
                    errs.append(f"{sym_clean}: {exc}")
                prog_bar.progress(idx_w / total_w)

            status_ph.success(f"✅ Completed {len(live_rows)} / {total_w} shares.")
            res_df = pd.DataFrame(live_rows)
            saved_at = save_cache(wl_cache_key, {"res_df": res_df, "errs": errs})
            if not res_df.empty:
                save_df_snapshot("watchlist_live_snapshot.json", res_df, {"errs": errs})
            st.session_state["wl_rendered_live"] = True
        elif cached_wl is None:
            snap_ts, snap_df, snap_extra = load_df_snapshot("watchlist_live_snapshot.json")
            res_df = snap_df
            errs = snap_extra.get("errs", [])
            if res_df.empty:
                st.info("Click **🔄 Refresh Watchlist Now** to analyze and fill your watchlist shares one by one.")
            else:
                st.caption(f"Restored Watchlist snapshot from **{snap_ts}**")
        else:
            res_df = cached_wl.get("res_df", pd.DataFrame())
            errs = cached_wl.get("errs", [])
            if auto_bg and is_stale(saved_at, refresh_mins):
                trigger_background_refresh(
                    job_key=wl_cache_key,
                    fetch_fn=lambda: (
                        lambda r: {"res_df": r[0], "errs": r[1]}
                    )(run_watchlist_predictions(wl, horizon_days=int(wl_horizon), save_snapshot=False)),
                    cache_key=wl_cache_key,
                )

        if saved_at:
            bg_txt = " | 🔄 Refreshing in background..." if is_job_running(wl_cache_key) else ""
            st.caption(f"Watchlist cached at **{saved_at.strftime('%Y-%m-%d %H:%M:%S')}**{bg_txt}")
        if errs:
            st.warning("Some tickers failed: " + " | ".join(errs))

        if save_wl and not res_df.empty:
            upsert_prediction_snapshots(res_df.to_dict(orient="records"))
            st.session_state.pop("wl_cmp_cache", None)
            st.success(f"Saved {len(res_df)} predictions for today! Check back tomorrow evening to compare.")

        if not st.session_state.pop("wl_rendered_live", False) and not res_df.empty:
            st.markdown("##### 📋 All Watchlist Shares — Current Value & Live Predictions")
            st.dataframe(_format_watchlist_display(res_df), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("##### 📊 Compare Saved Predictions vs Actual Market Price")
    snapshots = load_prediction_log()
    if not snapshots:
        st.info("No saved predictions yet. Click **💾 Save Today's Snapshot for Tomorrow** above to start tracking.")
        return

    b_c1, b_c2 = st.columns([2, 1])
    with b_c1:
        refresh_cmp = st.button("🔄 Check Actual Prices & Compare Now", use_container_width=True)
    with b_c2:
        if st.button("🗑️ Clear Prediction Log", use_container_width=True):
            save_prediction_log([])
            st.session_state.pop("wl_cmp_cache", None)
            st.rerun()

    if refresh_cmp:
        with st.spinner("Fetching actual closing prices for saved snapshots..."):
            cmp_df, summary = compare_saved_predictions_live(snapshots)
        st.session_state["wl_cmp_cache"] = (cmp_df, summary)
        if not cmp_df.empty:
            save_df_snapshot("watchlist_cmp_snapshot.json", cmp_df, {"summary": summary})
    elif "wl_cmp_cache" in st.session_state:
        cmp_df, summary = st.session_state["wl_cmp_cache"]
    else:
        _, cmp_df, cmp_extra = load_df_snapshot("watchlist_cmp_snapshot.json")
        today_str = today_ist().strftime("%Y-%m-%d")
        needs_live_recheck = (
            not cmp_df.empty
            and "Status" in cmp_df.columns
            and "Target Date" in cmp_df.columns
            and ((cmp_df["Target Date"].astype(str) <= today_str) & cmp_df["Status"].astype(str).str.contains("Waiting")).any()
        )
        if not cmp_df.empty and not needs_live_recheck:
            summary = cmp_extra.get("summary", {"total_saved": len(snapshots), "evaluated": 0, "direction_hit_rate": 0.0, "mean_abs_err_pct": 0.0})
        else:
            with st.spinner("Fetching actual / live prices for saved snapshots..."):
                cmp_df, summary = compare_saved_predictions_live(snapshots)
            if not cmp_df.empty:
                save_df_snapshot("watchlist_cmp_snapshot.json", cmp_df, {"summary": summary})
        st.session_state["wl_cmp_cache"] = (cmp_df, summary)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Saved Predictions", summary["total_saved"])
    s2.metric("Evaluated (Target Reached)", summary["evaluated"])
    s3.metric("Direction Hit Rate", f"{summary['direction_hit_rate']:.1f}%")
    s4.metric("Mean Abs Price Error", f"{summary['mean_abs_err_pct']:.2f}%")

    if not cmp_df.empty:
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    with st.expander("✏️ Edit or Delete a Saved Prediction"):
        entry_labels = [
            f"#{i + 1} | {s.get('snapshot_date')} | {s.get('ticker')} | "
            f"Target: {s.get('target_date')} ({s.get('horizon_days')}D) | Pred: {s.get('predicted_price')}"
            for i, s in enumerate(snapshots)
        ]
        sel_idx = st.selectbox(
            "Select Saved Prediction Entry",
            options=list(range(len(snapshots))),
            format_func=lambda idx: entry_labels[idx],
            key="wl_edit_idx",
        )
        sel_snap = snapshots[sel_idx]

        ed1, ed2, ed3 = st.columns(3)
        with ed1:
            try:
                default_dt = datetime.strptime(str(sel_snap.get("target_date", "")), "%Y-%m-%d").date()
            except Exception:
                default_dt = today_ist()
            new_target_dt = st.date_input("Target Date", value=default_dt, key=f"ed_dt_{sel_idx}")
        with ed2:
            new_horizon = st.number_input(
                "Horizon (Days)",
                min_value=1,
                max_value=60,
                value=int(sel_snap.get("horizon_days", 1)),
                step=1,
                key=f"ed_h_{sel_idx}",
            )
        with ed3:
            new_pred_price = st.number_input(
                "Predicted Price",
                min_value=0.01,
                value=float(sel_snap.get("predicted_price", 100.0)),
                step=1.0,
                key=f"ed_p_{sel_idx}",
            )

        act_c1, act_c2 = st.columns(2)
        with act_c1:
            if st.button("💾 Save Changes", type="primary", use_container_width=True, key="wl_save_edit_btn"):
                update_prediction_snapshot(
                    sel_idx,
                    new_target_date=new_target_dt.strftime("%Y-%m-%d"),
                    new_horizon_days=int(new_horizon),
                    new_predicted_price=float(new_pred_price),
                )
                st.session_state.pop("wl_cmp_cache", None)
                st.success("Updated saved prediction.")
                st.rerun()
        with act_c2:
            if st.button("🗑️ Delete Selected Entry", use_container_width=True, key="wl_del_entry_btn"):
                delete_prediction_snapshot(sel_idx)
                st.session_state.pop("wl_cmp_cache", None)
                st.success("Deleted selected prediction.")
                st.rerun()


def _render_screener_tab(refresh_mins: int, auto_bg: bool) -> None:
    st.markdown("#### 🔥 Popular Share Opportunity Screener (News, Events & ML)")
    st.caption(
        "Scans 15 liquid NSE leaders in parallel, scores live news & corporate event catalysts, "
        "and ranks shares by probabilistic expected gain. (Research tool only—never guaranteed profits.)"
    )
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        sc_horizon = st.selectbox("Scan Horizon (Trading Days)", options=[1, 3, 5], index=2, key="sc_horizon")
    with sc2:
        st.write("")
        st.write("")
        run_scan = st.button("🔍 Scan Popular Shares by News & Events", type="primary", use_container_width=True)

    sc_key = f"screener_h{int(sc_horizon)}"
    saved_at, sc_df = load_cache(sc_key)

    if sc_df is None:
        if run_scan:
            with st.spinner("Scanning 15 popular NSE shares, live news & ML forecasts..."):
                sc_df = scan_event_opportunities(horizon_days=int(sc_horizon))
                if not sc_df.empty:
                    saved_at = save_cache(sc_key, sc_df)
                    save_df_snapshot("screener_snapshot.json", sc_df, {"horizon": int(sc_horizon)})
        else:
            snap_ts, sc_df, _ = load_df_snapshot("screener_snapshot.json")
            if sc_df.empty:
                st.info("Click **🔍 Scan Popular Shares by News & Events** to run the screener.")
                return
            st.caption(f"Restored Event & News Top Picks from **{snap_ts}**")
    elif run_scan or (auto_bg and is_stale(saved_at, refresh_mins)):
        trigger_background_refresh(
            job_key=sc_key,
            fetch_fn=lambda: scan_event_opportunities(horizon_days=int(sc_horizon)),
            cache_key=sc_key,
        )

    if saved_at:
        bg_txt = " | 🔄 Refreshing in background..." if is_job_running(sc_key) else ""
        st.caption(f"Screener cached at **{saved_at.strftime('%Y-%m-%d %H:%M:%S')}**{bg_txt}")

    if sc_df is None or sc_df.empty:
        st.warning("Could not scan shares right now. Please try again.")
        return

    st.dataframe(sc_df, use_container_width=True, hide_index=True)

    pick_c1, pick_c2, pick_c3, pick_c4 = st.columns([2, 1, 1, 1])
    with pick_c1:
        chosen_pick = st.selectbox("Select a Ranked Share", options=sc_df["Ticker"].tolist(), key="sc_pick")
    with pick_c2:
        st.write("")
        st.write("")
        if st.button("🎯 Full Deep Analysis", use_container_width=True, key="sc_load_btn"):
            st.session_state["selected_ticker"] = chosen_pick
            st.rerun()
    with pick_c3:
        st.write("")
        st.write("")
        if st.button("⭐ Add to Watchlist", use_container_width=True, key="sc_wl_btn"):
            add_to_watchlist(chosen_pick)
            st.toast(f"Added {chosen_pick} to Watchlist")
    with pick_c4:
        st.write("")
        st.write("")
        if st.button("⭐ Add All to Watchlist", use_container_width=True, key="sc_wl_all_btn"):
            all_picks = sc_df["Ticker"].tolist()
            for sym_item in all_picks:
                add_to_watchlist(sym_item)
            st.toast(f"Added {len(all_picks)} shares to Watchlist!")


def _render_ipo_tab(refresh_mins: int, auto_bg: bool) -> None:
    st.markdown("#### 🚀 Upcoming & Active Indian IPO Research & Listing Gain Analyzer")
    st.caption(
        "Fetches live Active & Upcoming IPOs directly from NSE with Apply Date Range, Price Band, "
        "Live Subscription (x), News/GMP Buzz, and Estimated Listing Gain Potential."
    )

    refresh_ipo = st.button("🔄 Refresh Live NSE IPO Data & Research", use_container_width=True)
    ipo_key = "ipo_live"
    saved_at, ipo_payload = load_cache(ipo_key)

    if ipo_payload is None:
        if refresh_ipo:
            with st.spinner("Fetching live NSE Active & Upcoming IPOs and researching GMP/news..."):
                ipo_df, headlines_map = fetch_indian_ipos()
                if not ipo_df.empty:
                    saved_at = save_cache(ipo_key, (ipo_df, headlines_map))
                    save_df_snapshot("ipo_snapshot.json", ipo_df, {"headlines_map": headlines_map})
        else:
            snap_ts, ipo_df, ipo_extra = load_df_snapshot("ipo_snapshot.json")
            headlines_map = ipo_extra.get("headlines_map", {})
            if ipo_df.empty:
                st.info("Click **🔄 Refresh Live NSE IPO Data & Research** to load live Active & Upcoming IPOs.")
            else:
                st.caption(f"Restored IPO data from **{snap_ts}**")
    else:
        ipo_df, headlines_map = ipo_payload
        if refresh_ipo or (auto_bg and is_stale(saved_at, refresh_mins)):
            trigger_background_refresh(
                job_key=ipo_key,
                fetch_fn=fetch_indian_ipos,
                cache_key=ipo_key,
            )

    if saved_at:
        bg_txt = " | 🔄 Refreshing in background..." if is_job_running(ipo_key) else ""
        st.caption(f"IPO data cached at **{saved_at.strftime('%Y-%m-%d %H:%M:%S')}**{bg_txt}")

    if ipo_df is None or ipo_df.empty:
        st.info("No active or upcoming IPOs returned by NSE right now, or NSE temporarily rate-limited the request.")
    else:
        open_cnt = int((ipo_df["Status"] == "Open Now").sum())
        up_cnt = int((ipo_df["Status"] == "Upcoming").sum())
        i1, i2, i3 = st.columns(3)
        i1.metric("Total Tracked IPOs", len(ipo_df))
        i2.metric("Open for Apply Now", open_cnt)
        i3.metric("Upcoming IPOs", up_cnt)

        st.dataframe(ipo_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("##### 📰 Deep IPO News, Review & GMP Research")
        selected_ipo = st.selectbox("Select an IPO to Read Research Headlines", options=ipo_df["Company"].tolist())
        ipo_news = headlines_map.get(selected_ipo, [])
        if not ipo_news:
            st.caption("No recent Google News IPO articles found for this company yet.")
        else:
            news_tbl = pd.DataFrame(ipo_news)
            news_tbl.columns = ["Headline", "URL", "Sentiment", "Score"]
            st.dataframe(
                news_tbl[["Sentiment", "Score", "Headline", "URL"]],
                use_container_width=True,
                hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("Read", display_text="Open")},
            )

    st.divider()
    st.markdown("##### 🏁 15 Recently Listed IPOs — Predicted GMP vs Actual Listing Gain")
    st.caption(
        "Compares pre-listing reported GMP % (from IPO news/GMP coverage) against actual listing-day gain "
        "(Listing Price vs Issue Price)."
    )
    recent_key = "ipo_recent_15"
    rec_saved_at, recent_df = load_cache(recent_key)
    if recent_df is None:
        if refresh_ipo:
            with st.spinner("Fetching 15 recently listed IPOs and comparing Predicted GMP vs Actual Gain..."):
                recent_df = fetch_recently_listed_ipos(limit=15)
                if not recent_df.empty:
                    rec_saved_at = save_cache(recent_key, recent_df)
                    save_df_snapshot("ipo_recent_15.json", recent_df)
        else:
            _, recent_df, _ = load_df_snapshot("ipo_recent_15.json")
    elif refresh_ipo or (auto_bg and is_stale(rec_saved_at, refresh_mins)):
        trigger_background_refresh(
            job_key=recent_key,
            fetch_fn=lambda: fetch_recently_listed_ipos(limit=15),
            cache_key=recent_key,
        )

    if rec_saved_at:
        rec_bg = " | 🔄 Refreshing in background..." if is_job_running(recent_key) else ""
        st.caption(f"Recently listed IPOs cached at **{rec_saved_at.strftime('%Y-%m-%d %H:%M:%S')}**{rec_bg}")

    if recent_df is not None and not recent_df.empty:
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Could not load recently listed IPO table right now.")


def _render_zerodha_tab() -> None:
    st.markdown("#### 🔐 Zerodha Kite Connect (Strictly Read-Only)")
    st.caption(
        "Connects via official Zerodha OAuth (`kite.zerodha.com`). "
        "Only Demat holdings, F&O positions, and margins are read—no order-placement code exists in this app."
    )

    api_key = st.session_state.get("kite_api_key", "")
    api_secret = st.session_state.get("kite_api_secret", "")
    access_token = st.session_state.get("kite_access_token", "")

    if not has_valid_credentials(api_key, api_secret):
        st.info(
            "**Setup (One-Time):** Create an app on `developers.kite.trade` with Redirect URL "
            "`http://localhost:8501`, then put `KITE_API_KEY` and `KITE_API_SECRET` in a `.env` file "
            "(see `.env.example`) or enter them below for this session."
        )
        with st.form("kite_creds_form"):
            in_key = st.text_input("Kite API Key", type="password")
            in_secret = st.text_input("Kite API Secret", type="password")
            submitted = st.form_submit_button("Save Credentials for Session")
            if submitted and in_key.strip() and in_secret.strip():
                st.session_state["kite_api_key"] = in_key.strip()
                st.session_state["kite_api_secret"] = in_secret.strip()
                st.rerun()
        return

    if not access_token:
        login_url = get_login_url(api_key)
        c_l1, c_l2 = st.columns([1, 2])
        with c_l1:
            st.link_button("🔑 Login with Zerodha Kite", login_url, type="primary", use_container_width=True)
        with c_l2:
            st.caption(
                "Clicking this opens Zerodha's official login page. After login, you will be redirected "
                "back here automatically."
            )

        with st.expander("Manual Request Token (if redirect URL isn't localhost:8501)"):
            manual_tok = st.text_input("Paste `request_token` from redirect URL")
            if st.button("Connect with Token") and manual_tok.strip():
                try:
                    sess = exchange_request_token(api_key, api_secret, manual_tok)
                    st.session_state["kite_access_token"] = sess["access_token"]
                    st.session_state["kite_user_name"] = sess["user_name"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Token exchange failed: {exc}")
        return

    col_u1, col_u2, col_u3 = st.columns([2.5, 1, 1])
    with col_u1:
        st.success(f"Connected to Zerodha as **{st.session_state.get('kite_user_name') or 'Active User'}** (Read-Only)")
    with col_u2:
        refresh_z = st.button("🔄 Refresh Portfolio", use_container_width=True)
    with col_u3:
        if st.button("Disconnect Zerodha", use_container_width=True):
            clear_daily_session()
            st.session_state.pop("kite_access_token", None)
            st.session_state.pop("kite_user_name", None)
            st.session_state.pop("zerodha_portfolio_cache", None)
            st.rerun()

    if refresh_z or "zerodha_portfolio_cache" not in st.session_state:
        try:
            port_data = fetch_zerodha_portfolio(api_key, access_token)
            st.session_state["zerodha_portfolio_cache"] = port_data
            save_json_doc(
                "zerodha_portfolio_snapshot.json",
                {
                    "user_name": port_data["user_name"],
                    "user_id": port_data["user_id"],
                    "available_cash": port_data["available_cash"],
                    "holdings": port_data["holdings"].to_dict(orient="records") if not port_data["holdings"].empty else [],
                    "positions": port_data["positions"].to_dict(orient="records") if not port_data["positions"].empty else [],
                },
            )
        except Exception as exc:
            st.error(f"Session expired or fetch failed ({exc}). Please log in again.")
            clear_daily_session()
            st.session_state.pop("kite_access_token", None)
            st.session_state.pop("zerodha_portfolio_cache", None)
            return

    portfolio = st.session_state["zerodha_portfolio_cache"]

    h_df = portfolio["holdings"]
    p_df = portfolio["positions"]

    total_val = float(h_df["Current Value"].sum()) if not h_df.empty else 0.0
    total_hpnl = float(h_df["P&L"].sum()) if not h_df.empty else 0.0
    total_ppnl = float(p_df["MTM P&L"].sum()) if not p_df.empty else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Available Cash", f"₹{portfolio['available_cash']:,.2f}")
    m2.metric("Demat Holdings Value", f"₹{total_val:,.2f}")
    m3.metric("Holdings Total P&L", f"₹{total_hpnl:,.2f}")
    m4.metric("F&O / Net Positions MTM", f"₹{total_ppnl:,.2f}")

    selectable: list[str] = []
    if not h_df.empty:
        selectable.extend(h_df["YF_Ticker"].tolist())
    if not p_df.empty:
        selectable.extend(p_df["YF_Ticker"].tolist())
    selectable = list(dict.fromkeys(selectable))

    if selectable:
        ac1, ac2, ac3 = st.columns([2, 1, 1])
        with ac1:
            chosen = st.selectbox("Pick a Zerodha Holding / F&O Underlying to Analyze", options=selectable)
        with ac2:
            st.write("")
            st.write("")
            if st.button("🎯 Load into Live Predictor", use_container_width=True):
                add_to_watchlist(chosen)
                st.session_state["selected_ticker"] = chosen
                st.toast(f"Loaded {chosen} & added to ⭐ Watchlist & Tracker!")
                st.rerun()
        with ac3:
            st.write("")
            st.write("")
            if st.button("⭐ Add All to Watchlist", use_container_width=True):
                for sym_item in selectable:
                    add_to_watchlist(sym_item)
                st.toast(f"Added {len(selectable)} Zerodha shares to ⭐ Watchlist & Tracker!")

    st.markdown("##### Demat Holdings")
    if h_df.empty:
        st.caption("No equity holdings found.")
    else:
        st.dataframe(h_df.drop(columns=["YF_Ticker"]), use_container_width=True, hide_index=True)

    st.markdown("##### F&O & Net Positions")
    if p_df.empty:
        st.caption("No open F&O or net positions today.")
    else:
        st.dataframe(p_df.drop(columns=["YF_Ticker"]), use_container_width=True, hide_index=True)


def _render_angel_panel() -> None:
    st.divider()
    st.markdown("#### ⚡ Angel One SmartAPI (Free Real-Time Second-by-Second Live Data)")
    st.caption(
        "Optional (₹0/month): Link your Angel One SmartAPI account in strictly read-only mode to get "
        "real-time second-by-second Spot & Option LTP ticks in the F&O tab (even while keeping Zerodha for holdings)."
    )
    ang_tok = st.session_state.get("angel_jwt_token", "")
    if ang_tok:
        ac1, ac2 = st.columns([3, 1])
        with ac1:
            st.success(
                f"Connected to Angel One SmartAPI as **{st.session_state.get('angel_user_name') or st.session_state.get('angel_client_id')}** "
                "(Free Live Data Active)"
            )
        with ac2:
            if st.button("Disconnect Angel One", use_container_width=True, key="angel_disc_btn"):
                clear_angel_session()
                st.session_state.pop("angel_jwt_token", None)
                st.session_state.pop("angel_user_name", None)
                st.rerun()
    else:
        with st.expander("🔑 Connect Angel One SmartAPI (Free Live Ticks Setup)", expanded=False):
            st.markdown(
                "1. Register at **`https://smartapi.angelbroking.com/`** and create a free app to get your **API Key**.\n"
                "2. Enable TOTP at **`https://smartapi.angelbroking.com/enable-totp`** (enter either your **6-digit TOTP** or your **TOTP Secret** below).\n"
                "3. Log in below—no order-placement endpoints exist in this app."
            )
            with st.form("angel_login_form"):
                a_key = st.text_input("Angel SmartAPI Key", value=st.session_state.get("angel_api_key", ""), type="password")
                a_cid = st.text_input("Angel Client ID", value=st.session_state.get("angel_client_id", ""))
                a_mpin = st.text_input("Angel MPIN / PIN", type="password")
                a_totp = st.text_input("6-Digit TOTP Code or TOTP Secret", type="password")
                a_sub = st.form_submit_button("Connect Angel One (Read-Only Live Data)", type="primary")
                if a_sub:
                    if not (a_key.strip() and a_cid.strip() and a_mpin.strip() and a_totp.strip()):
                        st.error("Please fill in all 4 fields.")
                    else:
                        try:
                            res = angel_login(a_key, a_cid, a_mpin, a_totp)
                            st.session_state["angel_api_key"] = res["api_key"]
                            st.session_state["angel_client_id"] = res["client_id"]
                            st.session_state["angel_jwt_token"] = res["jwt_token"]
                            st.session_state["angel_user_name"] = res["user_name"]
                            st.success("Connected to Angel One SmartAPI! Live ticks are now active in 🎯 F&O Analysis.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Angel One login failed: {exc}")


@st.fragment(run_every=run_every)
def render_top_tabs() -> None:
    # All 9 tabs always visible right below the title
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(
        [
            "📊 Price & Forecast",
            "⭐ Watchlist & Tracker",
            "🔥 Event & News Top Picks",
            "🚀 Upcoming & Active IPOs",
            "🎯 F&O Analysis",
            "📰 Live News & Events",
            "⚙️ Technicals & Fundamentals",
            "🧪 Walk-Forward Backtest",
            "🔐 Zerodha Portfolio (Read-Only)",
        ]
    )

    # Load single-share bundle from disk cache instantly (only when a share is selected)
    share_saved_at = None
    share_bundle = None
    share_bg = False
    share_err = None
    if ticker is not None:
        try:
            share_saved_at, share_bundle, share_bg = _get_cached_or_refresh_share(
                ticker, period, interval, horizon, refresh_minutes, auto_refresh
            )
        except Exception as exc:
            share_err = str(exc)

    # ---------------- TAB 1: Price & Forecast ----------------
    with tab1:
        if ticker is None:
            _render_welcome_guide()
        elif share_err or share_bundle is None:
            st.error(f"Could not analyze `{ticker}`: {share_err}")
        else:
            sym, horizon_label = _render_share_header(
                ticker, interval, horizon, share_saved_at, share_bundle, share_bg
            )
            df_ind = share_bundle["df_ind"]
            forecast = share_bundle["forecast"]
            news_bundle = share_bundle["news_bundle"]
            last_close = forecast["last_close"]
            bar_minutes = int(INTRADAY_INTERVALS[interval]["minutes"])

            plot_df = df_ind.tail(120).copy()
            if interval == "1d":
                future_date = pd.bdate_range(start=forecast["last_date"], periods=horizon + 1)[-1]
            else:
                future_date = forecast["last_date"] + timedelta(minutes=bar_minutes * horizon)

            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=plot_df.index,
                    open=plot_df["Open"],
                    high=plot_df["High"],
                    low=plot_df["Low"],
                    close=plot_df["Close"],
                    name="Price",
                )
            )
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["sma_20"], name="SMA 20", line=dict(width=1.3)))
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["sma_50"], name="SMA 50", line=dict(width=1.3)))

            fig.add_trace(
                go.Scatter(
                    x=[forecast["last_date"], future_date, future_date, forecast["last_date"]],
                    y=[last_close, forecast["high_95"], forecast["low_95"], last_close],
                    fill="toself",
                    fillcolor="rgba(99, 110, 250, 0.12)",
                    line=dict(color="rgba(99, 110, 250, 0.0)"),
                    name="95% Confidence Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[forecast["last_date"], future_date, future_date, forecast["last_date"]],
                    y=[last_close, forecast["high_80"], forecast["low_80"], last_close],
                    fill="toself",
                    fillcolor="rgba(99, 110, 250, 0.25)",
                    line=dict(color="rgba(99, 110, 250, 0.0)"),
                    name="80% Confidence Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[forecast["last_date"], future_date],
                    y=[last_close, forecast["predicted_price"]],
                    mode="lines+markers",
                    name=f"{horizon_label} Forecast",
                    line=dict(color="#ff9900", width=3, dash="dot"),
                    marker=dict(size=8),
                )
            )
            fig.update_layout(
                height=500,
                xaxis_rangeslider_visible=False,
                margin=dict(l=10, r=10, t=30, b=10),
                title=f"{ticker} ({interval}) — Last 120 Candles + {horizon_label} Forecast Cone",
            )
            st.plotly_chart(fig, use_container_width=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### Individual Model Votes")
                votes_rows = [
                    {
                        "Model": m_name,
                        "Expected Return": f"{r_val * 100:+.2f}%",
                        "Bullish Probability": f"{forecast['model_cls_probs'].get(m_name, 0.5) * 100:.1f}%",
                    }
                    for m_name, r_val in forecast["model_reg_outputs"].items()
                ]
                st.dataframe(pd.DataFrame(votes_rows), use_container_width=True, hide_index=True)

            with col_b:
                st.markdown("#### Signal Composition")
                st.write(f"- **ML Base Expected Return:** `{forecast['ml_expected_ret'] * 100:+.2f}%`")
                st.write(f"- **Live News/Event Adjustment:** `{forecast['sentiment_ret_nudge'] * 100:+.2f}%`")
                st.write(f"- **Combined Expected Return:** `{forecast['final_expected_ret'] * 100:+.2f}%`")
                st.write(
                    f"- **News Breakdown:** {news_bundle['bullish_count']} Bullish | "
                    f"{news_bundle['neutral_count']} Neutral | {news_bundle['bearish_count']} Bearish"
                )

    # ---------------- TAB 2: Watchlist & Tracker ----------------
    with tab2:
        _render_watchlist_tab(refresh_minutes, auto_refresh)

    # ---------------- TAB 3: Event & News Top Picks ----------------
    with tab3:
        _render_screener_tab(refresh_minutes, auto_refresh)

    # ---------------- TAB 4: Upcoming & Active IPOs ----------------
    with tab4:
        _render_ipo_tab(refresh_minutes, auto_refresh)

    # ---------------- TAB 5: F&O Analysis ----------------
    with tab5:
        st.markdown("#### 🔍 Search & Select Any F&O Share or Index")
        fs_c1, fs_c2, fs_c3 = st.columns([2, 2, 1])
        with fs_c1:
            fno_search_q = st.text_input(
                "Search NSE / BSE F&O Stock or Index",
                placeholder="Type name or symbol (e.g. Nifty, BankNifty, Bajaj, Reliance, SBIN)",
                key="fno_tab_search_q",
            )
        fno_hits = search_nse_bse_stocks(fno_search_q) if fno_search_q.strip() else []
        with fs_c2:
            if fno_hits:
                fno_hit_labels = [h["label"] for h in fno_hits]
                chosen_fno_lbl = st.selectbox("Matching F&O / NSE / BSE Shares", options=fno_hit_labels, key="fno_hit_sel")
                fno_target_sym = fno_hits[fno_hit_labels.index(chosen_fno_lbl)]["symbol"]
            else:
                fno_target_sym = st.selectbox(
                    "Or Quick-Select Active F&O Leader",
                    options=FNO_PRESETS,
                    index=FNO_PRESETS.index(ticker) if ticker in FNO_PRESETS else 0,
                    key="fno_preset_sel",
                )
        with fs_c3:
            st.write("")
            st.write("")
            if st.button("🎯 Load F&O Share", type="primary", use_container_width=True, key="fno_tab_load_btn"):
                st.session_state["selected_ticker"] = normalize_ticker(fno_target_sym)
                st.rerun()

        st.divider()
        if ticker is None:
            st.info(
                "👆 **Search or select an F&O share/index above** (or in the sidebar) and click **🎯 Load F&O Share** "
                "to see its **Live 5-Minute Prediction**, **Candlestick Pattern Analysis**, **Indian Expiry Greeks**, and **Expected Move**."
            )
        elif share_err or share_bundle is None:
            st.error(f"Could not analyze `{ticker}`: {share_err}")
        else:
            info = share_bundle["info"]
            df_ind = share_bundle["df_ind"]
            forecast = share_bundle["forecast"]
            fno = share_bundle["fno"]
            _, sym = _currency_symbol(ticker, info)
            last_close = forecast["last_close"]

            st.caption(f"Currently analyzing F&O & Candlestick setup for **{info['name']} (`{ticker}`, `{interval}` candles)**")

            st.markdown("#### 📅 Indian F&O Expiry & Contract Selector")
            exp_choices = get_indian_fno_expiries()
            exp_labels = [e["label"] for e in exp_choices] + ["Custom Expiry Date"]
            default_exp_idx = 0 if ticker.startswith("^") else 2
            exp_c1, exp_c2 = st.columns([2, 1])
            with exp_c1:
                sel_exp_lbl = st.selectbox(
                    "Select Indian F&O Expiry (Weekly / Monthly)",
                    options=exp_labels,
                    index=min(default_exp_idx, len(exp_labels) - 1),
                    key="fno_expiry_sel",
                )
            with exp_c2:
                is_weekly_exp = False
                if sel_exp_lbl == "Custom Expiry Date":
                    custom_exp_dt = st.date_input(
                        "Expiry Date",
                        value=today_ist() + timedelta(days=7),
                        min_value=today_ist(),
                        key="fno_custom_exp_dt",
                    )
                    sel_exp_dt = custom_exp_dt
                    dte = max(1, (sel_exp_dt - today_ist()).days)
                else:
                    chosen_exp = exp_choices[exp_labels.index(sel_exp_lbl)]
                    sel_exp_dt = chosen_exp["expiry_date"]
                    dte = int(chosen_exp["dte"])
                    is_weekly_exp = chosen_exp.get("kind") == "Weekly"
                    st.metric("Expiry Date / DTE", sel_exp_dt.strftime("%d-%b-%Y"), f"{dte} days left")

            g_c1, g_c2, g_c3, g_c4, g_c5, g_c6 = st.columns(6)
            default_opt_idx = 1 if forecast["signal"] == "Bearish" else 0
            opt_type = g_c1.selectbox("Option Type", ["CE", "PE"], index=default_opt_idx)
            default_strike = round_to_nse_strike(last_close, ticker)
            strike = g_c2.number_input("Strike Price", min_value=1.0, value=float(default_strike), step=10.0)
            iv_pct = g_c3.number_input(
                "Volatility / IV (%)", min_value=5.0, max_value=150.0, value=round(fno["hv_20"] * 100, 1)
            )
            live_spot_override = g_c4.number_input(
                "Account Spot LTP (0 = Auto)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Optional: enter exact spot price from your broker if free Yahoo/NSE feed is slightly delayed.",
            )
            live_opt_ltp = g_c5.number_input(
                "Option LTP (0 = Auto)",
                min_value=0.0,
                value=0.0,
                step=5.0,
                help="Optional: enter live CE/PE premium (e.g. 679) or link Zerodha in Tab 9.",
            )
            lot_size = g_c6.number_input("Lot Size", min_value=1, value=1, step=1)

            st.divider()
            st.markdown("#### ⚡ Live Second-by-Second Price & 5-Min Prediction (Click Predict)")
            _render_live_5m_fno_panel(
                target_ticker=ticker,
                info=info,
                fno=fno,
                sym=sym,
                sel_exp_dt=sel_exp_dt,
                dte=dte,
                opt_type=opt_type,
                strike=strike,
                iv_pct=iv_pct,
                live_opt_ltp_override=live_opt_ltp,
                live_spot_override=live_spot_override,
                is_weekly=is_weekly_exp,
                cached_news=share_bundle.get("news_bundle"),
            )

            st.divider()

            v1, v2, v3, v4 = st.columns(4)
            v1.metric("20D Historical Vol (Annualized)", f"{fno['hv_20'] * 100:.1f}%")
            v2.metric("1Y HV Rank", f"{fno['hv_rank']:.1f} / 100")
            v3.metric("1Y HV Percentile", f"{fno['hv_percentile']:.1f}%")
            v4.metric("Volatility Regime", fno["vol_regime"])

            strat = suggest_fno_strategy(forecast["signal"], fno["vol_regime"])
            st.info(f"**Analytical F&O Strategy Idea:** **{strat['strategy']}** — {strat['rationale']}")

            # Candlestick Status & Pattern Panel
            st.markdown("#### 🕯️ Live Candlestick Status & Pattern Signals (Used in ML Prediction)")
            candle_info = analyze_candle_status(df_ind, ml_signal=forecast["signal"], lookback=10)
            cs1, cs2, cs3, cs4 = st.columns(4)
            cs1.metric("Latest Candle Pattern", candle_info["latest_status"])
            cs2.metric("Candle Bias", candle_info["latest_bias"], f"Body: {candle_info['body_pct']:+.1f}%")
            cs3.metric(
                "Wicks (Upper / Lower)",
                f"{candle_info['upper_wick_pct']:.0f}% / {candle_info['lower_wick_pct']:.0f}%",
                f"Vol: {candle_info.get('volume_ratio', 1.0):.2f}x",
            )
            cs4.metric("F&O Signal Confirmation", candle_info["alignment"])

            if not candle_info["recent_table"].empty:
                with st.expander("View Recent 10 Candles & Detected Patterns"):
                    st.dataframe(candle_info["recent_table"], use_container_width=True, hide_index=True)

            col_f1, col_f2 = st.columns(2)
            with col_f1:
                st.markdown("#### Expected Move (1σ Range for Strike Selection)")
                st.dataframe(pd.DataFrame(fno["expected_moves"]), use_container_width=True, hide_index=True)
            with col_f2:
                st.markdown("#### Classic Session Pivot Levels")
                piv_df = pd.DataFrame(list(fno["pivots"].items()), columns=["Level", f"Price ({sym})"])
                st.dataframe(piv_df, use_container_width=True, hide_index=True)

            st.divider()
            st.markdown("#### 📐 Option Greeks & Expiry Payoff Chart")
            exp_move_pct = fno["hv_20"] * np.sqrt(dte / 365.0)
            st.caption(
                f"Selected Expiry **{sel_exp_dt.strftime('%d-%b-%Y')} ({dte} DTE)** — "
                f"Expected 1σ Range: **{sym}{last_close * (1 - exp_move_pct):,.2f} – {sym}{last_close * (1 + exp_move_pct):,.2f}** "
                f"(±{exp_move_pct * 100:.2f}%)"
            )

            greeks = black_scholes_greeks(
                spot=last_close,
                strike=strike,
                days_to_expiry=int(dte),
                volatility=iv_pct / 100.0,
                option_type=opt_type,
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Theoretical Fair Price", f"{sym}{greeks['price']:,.2f}")
            k2.metric("Delta", f"{greeks['delta']:+.4f}")
            k3.metric("Gamma", f"{greeks['gamma']:.6f}")
            k4.metric("Theta (Daily Decay)", f"{sym}{greeks['theta_daily']:+.2f}")
            k5.metric("Vega (per 1% IV)", f"{sym}{greeks['vega']:+.2f}")

            spot_grid = np.linspace(last_close * 0.85, last_close * 1.15, 60)
            if opt_type == "CE":
                payoff = (np.maximum(spot_grid - strike, 0.0) - greeks["price"]) * lot_size
            else:
                payoff = (np.maximum(strike - spot_grid, 0.0) - greeks["price"]) * lot_size

            fig_pay = go.Figure()
            fig_pay.add_trace(go.Scatter(x=spot_grid, y=payoff, name="Long Option P&L at Expiry"))
            fig_pay.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_pay.add_vline(x=last_close, line_dash="dot", line_color="orange", annotation_text="Spot")
            fig_pay.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=30, b=10),
                title=f"Expiry Payoff — Long {int(lot_size)}x {strike} {opt_type} (Est. Premium {sym}{greeks['price']:.2f})",
                xaxis_title="Underlying Price at Expiry",
                yaxis_title=f"P&L ({sym})",
            )
            st.plotly_chart(fig_pay, use_container_width=True)

        st.divider()
        st.markdown("#### 🔥 Top 5 Most Trending F&O Shares (High-Conviction Bullish / Bearish)")
        st.caption(
            "Scans active NSE F&O leaders, ranks the 5 strongest Bullish or Bearish setups by directional confidence, "
            "and lets you save & compare predicted vs actual prices (probabilistic research—never guaranteed)."
        )

        fc1, fc2, fc3 = st.columns([1, 1, 1])
        with fc1:
            fno_scan_h = st.selectbox("F&O Scan Horizon (Days)", options=[1, 3, 5], index=0, key="fno_scan_h")
        with fc2:
            st.write("")
            st.write("")
            refresh_fno_scan = st.button("🔍 Refresh Top 5 F&O Scan", use_container_width=True, key="fno_scan_btn")
        with fc3:
            st.write("")
            st.write("")
            save_fno_btn = st.button("💾 Save Top 5 F&O Predictions", type="primary", use_container_width=True, key="fno_save_btn")

        fno_cache_key = f"fno_top5_h{int(fno_scan_h)}"
        fno_saved_at, top5_df = load_cache(fno_cache_key)
        if top5_df is None:
            if refresh_fno_scan:
                with st.spinner("Scanning NSE F&O universe for the 5 strongest Bullish/Bearish trends..."):
                    top5_df = scan_top_trending_fno(horizon_days=int(fno_scan_h), top_n=5)
                    if not top5_df.empty:
                        fno_saved_at = save_cache(fno_cache_key, top5_df)
                        save_df_snapshot("fno_top5_snapshot.json", top5_df)
            else:
                snap_ts, top5_df, _ = load_df_snapshot("fno_top5_snapshot.json")
                if top5_df.empty:
                    st.info("Click **🔍 Refresh Top 5 F&O Scan** to scan the NSE F&O universe.")
                else:
                    st.caption(f"Restored Top 5 F&O scan from **{snap_ts}**")
        elif refresh_fno_scan or (auto_refresh and is_stale(fno_saved_at, refresh_minutes)):
            trigger_background_refresh(
                job_key=fno_cache_key,
                fetch_fn=lambda: scan_top_trending_fno(horizon_days=int(fno_scan_h), top_n=5),
                cache_key=fno_cache_key,
            )

        if fno_saved_at:
            fno_bg = " | 🔄 Refreshing in background..." if is_job_running(fno_cache_key) else ""
            st.caption(f"F&O Top 5 cached at **{fno_saved_at.strftime('%Y-%m-%d %H:%M:%S')}**{fno_bg}")

        if save_fno_btn and top5_df is not None and not top5_df.empty:
            upsert_fno_snapshots(top5_df.to_dict(orient="records"))
            st.session_state.pop("fno_cmp_cache", None)
            st.success(f"Saved Top {len(top5_df)} F&O predictions! Compare against actual closes below.")

        if top5_df is not None and not top5_df.empty:
            disp_t5 = top5_df[
                [
                    "ticker",
                    "name",
                    "base_close",
                    "bias",
                    "confidence_pct",
                    "predicted_price",
                    "expected_ret_pct",
                    "low_80",
                    "high_80",
                    "target_date",
                    "vol_regime",
                    "strategy",
                    "news_sentiment",
                    "top_catalyst",
                ]
            ].copy()
            disp_t5.columns = [
                "Ticker",
                "Company",
                "Spot Price",
                "Bias",
                "Confidence %",
                "Predicted Target",
                "Expected %",
                "80% Low",
                "80% High",
                "Target Date",
                "Vol Regime",
                "Suggested Strategy",
                "News",
                "Top Catalyst",
            ]
            st.dataframe(disp_t5, use_container_width=True, hide_index=True)

            fp1, fp2, fp3 = st.columns([2, 1, 1])
            with fp1:
                chosen_fno = st.selectbox("Quick Action on Top 5 F&O Share", options=top5_df["ticker"].tolist(), key="fno_pick_sym")
            with fp2:
                st.write("")
                st.write("")
                if st.button("🎯 Analyze F&O Share", use_container_width=True, key="fno_load_sym"):
                    st.session_state["selected_ticker"] = chosen_fno
                    st.rerun()
            with fp3:
                st.write("")
                st.write("")
                if st.button("⭐ Add to Watchlist", use_container_width=True, key="fno_add_wl"):
                    add_to_watchlist(chosen_fno)
                    st.toast(f"Added {chosen_fno} to Watchlist")

        st.divider()
        st.markdown("##### 📊 Compare Saved F&O Predictions vs Actual Market Price")
        fno_snaps = load_fno_prediction_log()
        if not fno_snaps:
            st.info("No saved F&O predictions yet. Click **💾 Save Top 5 F&O Predictions** above to start tracking.")
        else:
            fb1, fb2 = st.columns([2, 1])
            with fb1:
                refresh_fno_cmp = st.button("🔄 Check Actual F&O Prices & Compare Now", use_container_width=True, key="fno_cmp_btn")
            with fb2:
                if st.button("🗑️ Clear F&O Log", use_container_width=True, key="fno_clr_btn"):
                    save_fno_prediction_log([])
                    st.session_state.pop("fno_cmp_cache", None)
                    st.rerun()

            if refresh_fno_cmp or "fno_cmp_cache" not in st.session_state:
                with st.spinner("Fetching actual closing prices for saved F&O predictions..."):
                    fno_cmp_df, fno_sum = compare_saved_predictions_live(fno_snaps)
                st.session_state["fno_cmp_cache"] = (fno_cmp_df, fno_sum)
            else:
                fno_cmp_df, fno_sum = st.session_state["fno_cmp_cache"]

            fs1, fs2, fs3, fs4 = st.columns(4)
            fs1.metric("Saved F&O Predictions", fno_sum["total_saved"])
            fs2.metric("Evaluated (Target Reached)", fno_sum["evaluated"])
            fs3.metric("Direction Hit Rate", f"{fno_sum['direction_hit_rate']:.1f}%")
            fs4.metric("Mean Abs Price Error", f"{fno_sum['mean_abs_err_pct']:.2f}%")

            if not fno_cmp_df.empty:
                st.dataframe(fno_cmp_df, use_container_width=True, hide_index=True)

            with st.expander("✏️ Edit or Delete a Saved F&O Prediction"):
                f_labels = [
                    f"#{i + 1} | {s.get('snapshot_date')} | {s.get('ticker')} | "
                    f"Target: {s.get('target_date')} ({s.get('horizon_days')}D) | Pred: {s.get('predicted_price')}"
                    for i, s in enumerate(fno_snaps)
                ]
                f_idx = st.selectbox(
                    "Select Saved F&O Entry",
                    options=list(range(len(fno_snaps))),
                    format_func=lambda idx: f_labels[idx],
                    key="fno_edit_idx",
                )
                f_snap = fno_snaps[f_idx]
                fe1, fe2, fe3 = st.columns(3)
                with fe1:
                    try:
                        f_dt = datetime.strptime(str(f_snap.get("target_date", "")), "%Y-%m-%d").date()
                    except Exception:
                        f_dt = today_ist()
                    f_new_dt = st.date_input("Target Date", value=f_dt, key=f"fno_ed_dt_{f_idx}")
                with fe2:
                    f_new_h = st.number_input(
                        "Horizon (Days)", min_value=1, max_value=60, value=int(f_snap.get("horizon_days", 1)), step=1, key=f"fno_ed_h_{f_idx}"
                    )
                with fe3:
                    f_new_p = st.number_input(
                        "Predicted Price", min_value=0.01, value=float(f_snap.get("predicted_price", 100.0)), step=1.0, key=f"fno_ed_p_{f_idx}"
                    )
                fa1, fa2 = st.columns(2)
                with fa1:
                    if st.button("💾 Save F&O Changes", type="primary", use_container_width=True, key="fno_save_ed"):
                        update_fno_snapshot(f_idx, f_new_dt.strftime("%Y-%m-%d"), int(f_new_h), float(f_new_p))
                        st.session_state.pop("fno_cmp_cache", None)
                        st.rerun()
                with fa2:
                    if st.button("🗑️ Delete F&O Entry", use_container_width=True, key="fno_del_ed"):
                        delete_fno_snapshot(f_idx)
                        st.session_state.pop("fno_cmp_cache", None)
                        st.rerun()

    # ---------------- TAB 6: Live News & Events ----------------
    with tab6:
        if ticker is None:
            st.info("Select a share in the sidebar (or click a quick-start share in **📊 Price & Forecast**) to view its live news and past event-impact analysis.")
        elif share_err or share_bundle is None:
            st.error(f"Could not analyze `{ticker}`: {share_err}")
        else:
            info = share_bundle["info"]
            news_bundle = share_bundle["news_bundle"]
            past_impact = share_bundle["past_impact"]

            col_n1, col_n2 = st.columns([2, 1])
            with col_n1:
                st.markdown("#### Latest News & Event Sentiment")
                art_df = news_bundle["articles"]
                if art_df.empty:
                    st.warning("No recent news articles were returned for this ticker.")
                else:
                    display_df = art_df[
                        ["published_local", "event_type", "sentiment_label", "sentiment_score", "source", "title", "url"]
                    ].copy()
                    display_df.columns = ["Published", "Event Type", "Sentiment", "Score", "Source", "Headline", "URL"]
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={"URL": st.column_config.LinkColumn("Link", display_text="Read")},
                    )

            with col_n2:
                st.markdown("#### Event Category Mix")
                if news_bundle["event_breakdown"]:
                    ev_df = pd.DataFrame(
                        list(news_bundle["event_breakdown"].items()),
                        columns=["Event Type", "Count"],
                    )
                    fig_ev = go.Figure(go.Bar(x=ev_df["Count"], y=ev_df["Event Type"], orientation="h"))
                    fig_ev.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig_ev, use_container_width=True)

                st.markdown("#### Corporate Calendar & Actions")
                if info["events"]:
                    st.dataframe(pd.DataFrame(info["events"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("No upcoming earnings/dividend dates returned by Yahoo Finance.")

            st.divider()
            st.markdown(
                f"#### 🔍 Deep Past Event & Price-Shock Impact Analysis "
                f"(Stock Event Sensitivity: **{past_impact['sensitivity_multiplier']:.2f}x**)"
            )
            st.caption(
                "Scans the fetched price history for major abnormal moves (>1.8σ), matches archived news/corporate events "
                "from those exact dates, and measures 1D/3D/5D post-event follow-through to calibrate predictions."
            )

            ev_hist_df = past_impact["events_df"]
            if ev_hist_df is not None and not ev_hist_df.empty:
                st.markdown("##### Major Past Price Shocks & Matched Event Drivers")
                show_cols = [
                    "Date",
                    "Trigger",
                    "Move %",
                    "Volume Ratio",
                    "Event Category",
                    "News Sentiment",
                    "Likely Event / Headline",
                    "1D After %",
                    "3D After %",
                    "5D After %",
                    "URL",
                ]
                avail_cols = [c for c in show_cols if c in ev_hist_df.columns]
                st.dataframe(
                    ev_hist_df[avail_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config={"URL": st.column_config.LinkColumn("Source", display_text="Read")},
                )
            else:
                st.caption("No >1.8σ historical price shocks detected in the selected lookback window.")

            p_c1, p_c2 = st.columns(2)
            with p_c1:
                st.markdown("##### Post-Shock Drift Behavior (Full History)")
                if not past_impact["drift_df"].empty:
                    st.dataframe(past_impact["drift_df"], use_container_width=True, hide_index=True)
                else:
                    st.caption("Insufficient shock samples for drift statistics.")
            with p_c2:
                st.markdown("##### Historical Impact by Event Category")
                if not past_impact["category_impact_df"].empty:
                    st.dataframe(past_impact["category_impact_df"], use_container_width=True, hide_index=True)
                else:
                    st.caption("Not enough dated event matches yet.")

    # ---------------- TAB 7: Technicals & Fundamentals ----------------
    with tab7:
        if ticker is None:
            st.info("Select a share in the sidebar to view its RSI, MACD, volume profile, and key fundamentals.")
        elif share_err or share_bundle is None:
            st.error(f"Could not analyze `{ticker}`: {share_err}")
        else:
            df_ind = share_bundle["df_ind"]
            info = share_bundle["info"]
            currency, sym = _currency_symbol(ticker, info)

            sub_df = df_ind.tail(120)
            fig_ind = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.06,
                subplot_titles=("RSI (14)", "MACD (12, 26, 9)", "Volume vs 20D Avg"),
            )
            fig_ind.add_trace(go.Scatter(x=sub_df.index, y=sub_df["rsi_14"], name="RSI 14"), row=1, col=1)
            fig_ind.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=1)
            fig_ind.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=1)

            fig_ind.add_trace(go.Scatter(x=sub_df.index, y=sub_df["macd"], name="MACD"), row=2, col=1)
            fig_ind.add_trace(go.Scatter(x=sub_df.index, y=sub_df["macd_signal"], name="Signal"), row=2, col=1)
            fig_ind.add_trace(go.Bar(x=sub_df.index, y=sub_df["macd_hist"], name="Histogram"), row=2, col=1)

            fig_ind.add_trace(go.Bar(x=sub_df.index, y=sub_df["Volume"], name="Volume"), row=3, col=1)
            fig_ind.add_trace(go.Scatter(x=sub_df.index, y=sub_df["vol_sma20"], name="Vol SMA 20"), row=3, col=1)
            fig_ind.update_layout(height=550, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
            st.plotly_chart(fig_ind, use_container_width=True)

            st.markdown("#### Key Fundamentals")
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Market Cap", _format_large_num(info["market_cap"], currency))
            f2.metric("Trailing P/E", f"{info['pe_ratio']:.2f}" if info["pe_ratio"] else "N/A")
            f3.metric("Price / Book", f"{info['pb_ratio']:.2f}" if info["pb_ratio"] else "N/A")
            f4.metric("ROE", f"{info['roe'] * 100:.1f}%" if info["roe"] else "N/A")

            f5, f6, f7, f8 = st.columns(4)
            f5.metric("52W High", f"{sym}{info['fifty_two_week_high']:,.2f}" if info["fifty_two_week_high"] else "N/A")
            f6.metric("52W Low", f"{sym}{info['fifty_two_week_low']:,.2f}" if info["fifty_two_week_low"] else "N/A")
            f7.metric("Beta", f"{info['beta']:.2f}" if info["beta"] else "N/A")
            f8.metric("Debt / Equity", f"{info['debt_to_equity']:.1f}" if info["debt_to_equity"] else "N/A")

            if info["summary"]:
                with st.expander("Company Business Summary"):
                    st.write(info["summary"])

    # ---------------- TAB 8: Walk-Forward Backtest ----------------
    with tab8:
        if ticker is None:
            st.info("Select a share in the sidebar to view its walk-forward out-of-sample backtest and feature importances.")
        elif share_err or share_bundle is None:
            st.error(f"Could not analyze `{ticker}`: {share_err}")
        else:
            forecast = share_bundle["forecast"]
            bt = forecast["backtest"]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Out-of-Sample Dir. Accuracy", f"{bt['dir_accuracy'] * 100:.1f}%")
            b2.metric("Strategy Return (OOS)", f"{bt['strategy_total_ret'] * 100:+.1f}%")
            b3.metric("Buy & Hold Return (OOS)", f"{bt['buy_hold_total_ret'] * 100:+.1f}%")
            b4.metric("Max Drawdown", f"{bt['max_drawdown'] * 100:.1f}%")

            eq_df = bt["equity_df"]
            if not eq_df.empty:
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["strategy_curve"], name="ML Long-Only Strategy"))
                fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["buy_hold_curve"], name="Buy & Hold"))
                fig_eq.update_layout(
                    height=360,
                    margin=dict(l=10, r=10, t=30, b=10),
                    title="Out-of-Sample Walk-Forward Equity Curve (Growth of 1.0)",
                )
                st.plotly_chart(fig_eq, use_container_width=True)

            fi = forecast["feature_importances"]
            if not fi.empty:
                st.markdown("#### Top Predictive Features (Random Forest)")
                top_fi = fi.head(10).sort_values()
                fig_fi = go.Figure(go.Bar(x=top_fi.values, y=top_fi.index, orientation="h"))
                fig_fi.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_fi, use_container_width=True)

    # ---------------- TAB 9: Zerodha & Angel One ----------------
    with tab9:
        _render_zerodha_tab()
        _render_angel_panel()


render_top_tabs()
