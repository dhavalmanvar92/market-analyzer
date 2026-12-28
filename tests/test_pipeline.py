from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.candlesticks import add_candlestick_features, analyze_candle_status, analyze_intraday_day_candles
from src.cloud_storage import export_all_user_data, import_all_user_data
from src.event_impact import analyze_past_events_and_impact
from src.fno_analysis import (
    black_scholes_greeks,
    build_recommended_fno_contract,
    compute_fno_metrics,
    compute_fundamental_stability,
    get_indian_fno_expiries,
    implied_volatility_from_price,
    suggest_fno_strategy,
)
from src.indicators import add_technical_indicators
from src.ipo_analyzer import _estimate_listing_gain_and_verdict, _extract_gmp_pct
from src.local_cache import is_stale, load_cache, save_cache
from src.market_data import normalize_ticker
from src.news_events import classify_event, score_headline
from src.predictor import train_and_predict
from src.watchlist import evaluate_snapshots_with_history
from src.zerodha_client import map_zerodha_symbol_to_yf


class TestPipeline(unittest.TestCase):
    def test_normalize_ticker(self) -> None:
        self.assertEqual(normalize_ticker("reliance"), "RELIANCE.NS")
        self.assertEqual(normalize_ticker("TCS.BO"), "TCS.BO")
        self.assertEqual(normalize_ticker("  infy.ns "), "INFY.NS")

    def test_news_scoring_and_event_classification(self) -> None:
        bull = score_headline("Reliance Industries beats Q3 profit estimates, declares dividend")
        self.assertEqual(bull["sentiment_label"], "Bullish")
        self.assertEqual(bull["event_type"], "Earnings / Results")

        bear = score_headline("SEBI imposes penalty and launches probe after share plunge")
        self.assertEqual(bear["sentiment_label"], "Bearish")
        self.assertEqual(bear["event_type"], "Regulatory / Policy")
        self.assertEqual(classify_event("Board approves bonus issue and buyback"), "Corporate Action / Deal")

    def test_indicators_and_predictor_on_synthetic_series(self) -> None:
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2024-01-01", periods=320)
        returns = rng.normal(0.0005, 0.015, size=len(dates))
        close = 2500.0 * np.cumprod(1.0 + returns)
        df = pd.DataFrame(
            {
                "Open": close * (1.0 - rng.uniform(-0.005, 0.005, size=len(dates))),
                "High": close * (1.0 + rng.uniform(0.002, 0.015, size=len(dates))),
                "Low": close * (1.0 - rng.uniform(0.002, 0.015, size=len(dates))),
                "Close": close,
                "Volume": rng.integers(500_000, 3_000_000, size=len(dates)),
            },
            index=dates,
        )
        df_ind = add_technical_indicators(df)
        res = train_and_predict(df_ind, horizon=1, weighted_sentiment=0.2)

        self.assertLessEqual(res["low_95"], res["low_80"])
        self.assertLessEqual(res["low_80"], res["predicted_price"])
        self.assertLessEqual(res["predicted_price"], res["high_80"])
        self.assertLessEqual(res["high_80"], res["high_95"])
        self.assertGreaterEqual(res["final_bullish_prob"], 0.05)
        self.assertLessEqual(res["final_bullish_prob"], 0.95)
        self.assertGreaterEqual(res["backtest"]["dir_accuracy"], 0.0)
        self.assertLessEqual(res["backtest"]["dir_accuracy"], 1.0)
        self.assertFalse(res["feature_importances"].empty)

        fno = compute_fno_metrics(df_ind)
        self.assertEqual(len(fno["expected_moves"]), 3)
        self.assertIn("Pivot (P)", fno["pivots"])

        impact = analyze_past_events_and_impact(
            "TEST.NS", "Test Co", df_ind, info=None, recent_news_df=None, fetch_historical_news=False
        )
        self.assertGreaterEqual(impact["sensitivity_multiplier"], 0.6)
        self.assertLessEqual(impact["sensitivity_multiplier"], 1.8)

    def test_black_scholes_and_zerodha_symbol_mapping(self) -> None:
        ce = black_scholes_greeks(spot=2500.0, strike=2500.0, days_to_expiry=14, volatility=0.22, option_type="CE")
        pe = black_scholes_greeks(spot=2500.0, strike=2500.0, days_to_expiry=14, volatility=0.22, option_type="PE")
        self.assertGreater(ce["price"], 0.0)
        self.assertGreater(ce["delta"], 0.4)
        self.assertLess(pe["delta"], 0.0)
        self.assertLess(ce["theta_daily"], 0.0)

        solved_iv = implied_volatility_from_price(ce["price"], 2500.0, 2500.0, 14, "CE")
        self.assertAlmostEqual(solved_iv, 0.22, delta=0.01)

        strat = suggest_fno_strategy("Bullish", "High Volatility")
        self.assertIn("Bull Put Spread", strat["strategy"])

        self.assertEqual(map_zerodha_symbol_to_yf("RELIANCE", "NSE"), "RELIANCE.NS")
        self.assertEqual(map_zerodha_symbol_to_yf("RELIANCE26DECFUT", "NFO"), "RELIANCE.NS")
        self.assertEqual(map_zerodha_symbol_to_yf("NIFTY26DEC24500CE", "NFO"), "^NSEI")
        self.assertEqual(map_zerodha_symbol_to_yf("BANKNIFTY26DECFUT", "NFO"), "^NSEBANK")

        from datetime import date
        exps = get_indian_fno_expiries(reference_date=date(2026, 12, 21))
        self.assertEqual(len(exps), 5)
        self.assertEqual(exps[0]["expiry_date"], date(2026, 12, 24))
        self.assertEqual(exps[2]["expiry_date"], date(2026, 12, 31))

        contract = build_recommended_fno_contract(
            ticker="RELIANCE.NS",
            company_name="Reliance Industries Limited",
            spot=1246.0,
            predicted_price=1260.0,
            signal="Bullish",
            expiry_date=date(2026, 12, 31),
            dte=10,
            hv_20=0.22,
            strike_override=1240.0,
            option_type_override="CE",
            current_option_ltp=35.0,
        )
        self.assertEqual(contract["Strike Price"], 1240.0)

        exp_day_contract = build_recommended_fno_contract(
            ticker="^NSEBANK",
            company_name="Nifty Bank",
            spot=62900.0,
            predicted_price=62930.0,
            signal="Bullish",
            expiry_date=date(2026, 12, 24),
            dte=0,
            hv_20=0.20,
            strike_override=62900.0,
            option_type_override="CE",
            current_option_ltp=150.0,
            predicted_price_10m=62945.0,
            predicted_price_15m=62955.0,
        )
        self.assertEqual(exp_day_contract["Option Price (Now)"], 150.0)
        self.assertIn("Next 5m Option", exp_day_contract)

        fund = compute_fundamental_stability({"roe": 0.18, "beta": 1.45, "debt_to_equity": 150, "pe_ratio": 25, "forward_pe": 20})
        self.assertGreaterEqual(fund["volatility_damping"], 0.55)
        self.assertLess(fund["volatility_damping"], 1.0)
        self.assertIn("CE", contract["Option Type"])
        self.assertEqual(contract["Contract"], "RELIANCE26DEC1240CE")
        self.assertEqual(contract["Option Price (Now)"], 35.0)
        self.assertGreater(contract["Option 5m Predicted"], 35.0)

    def test_watchlist_snapshot_evaluation(self) -> None:
        snapshots = [
            {
                "snapshot_date": "2026-12-17",
                "target_date": "2026-12-18",
                "ticker": "RELIANCE.NS",
                "horizon_days": 1,
                "base_close": 1250.0,
                "predicted_price": 1260.0,
                "expected_ret_pct": 0.8,
                "low_80": 1245.0,
                "high_80": 1275.0,
            }
        ]
        hist = {
            "RELIANCE.NS": pd.DataFrame(
                {"Close": [1250.0, 1265.0]},
                index=pd.to_datetime(["2026-12-17", "2026-12-18"]),
            )
        }
        eval_df, summary = evaluate_snapshots_with_history(snapshots, hist)
        self.assertEqual(summary["evaluated"], 1)
        self.assertEqual(summary["direction_hit_rate"], 100.0)
        self.assertEqual(eval_df["Latest / Actual Price"].iloc[0], "1,265.00")
        self.assertEqual(eval_df["Direction"].iloc[0], "✅ Hit")
        self.assertEqual(eval_df["In 80% Band"].iloc[0], "✅ Yes")

    def test_ipo_gmp_extraction_and_verdict(self) -> None:
        self.assertEqual(_extract_gmp_pct("XYZ IPO GMP jumps 28.5% ahead of listing"), 28.5)
        gain, verdict = _estimate_listing_gain_and_verdict(15.2, "Bullish", None, "Open Now")
        self.assertIn("+12% to +25%", gain)
        self.assertIn("Strong Interest", verdict)

    def test_local_disk_cache_roundtrip(self) -> None:
        saved_at = save_cache("_unit_test_key", {"val": 123})
        loaded_at, payload = load_cache("_unit_test_key")
        self.assertEqual(loaded_at, saved_at)
        self.assertEqual(payload, {"val": 123})
        self.assertFalse(is_stale(loaded_at, max_age_minutes=5))
        self.assertTrue(is_stale(None, max_age_minutes=5))

    def test_candlestick_pattern_detection(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=3)
        df = pd.DataFrame(
            {
                "Open": [105.0, 99.0, 100.0],
                "High": [106.0, 105.0, 102.0],
                "Low": [99.0, 98.5, 92.0],
                "Close": [100.0, 106.0, 101.0],
                "Volume": [1000, 1500, 1400],
                "volume_ratio": [1.0, 1.5, 1.4],
            },
            index=dates,
        )
        out = add_candlestick_features(df)
        self.assertEqual(int(out["pat_bull_engulfing"].iloc[1]), 1)
        self.assertEqual(int(out["pat_hammer"].iloc[2]), 1)
        summary = analyze_candle_status(out, ml_signal="Bullish", lookback=3)
        self.assertIn("Hammer", summary["latest_status"])
        self.assertIn("Confirms Bullish", summary["alignment"])
        day_res = analyze_intraday_day_candles(out)
        self.assertIn("day_candle_score", day_res)
        self.assertGreaterEqual(day_res["day_candle_score"], -1.0)
        self.assertLessEqual(day_res["day_candle_score"], 1.0)

    def test_cloud_backup_export_import(self) -> None:
        raw = export_all_user_data()
        self.assertIn("watchlist.json", raw)
        self.assertIn("prediction_log.json", raw)
        import_all_user_data(raw)


if __name__ == "__main__":
    unittest.main()
