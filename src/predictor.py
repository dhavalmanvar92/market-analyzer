from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "close_sma20_ratio",
    "close_sma50_ratio",
    "sma20_sma50_ratio",
    "rsi_14",
    "rsi_slope_3",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_hist_slope",
    "bb_width",
    "bb_pos",
    "atr_pct",
    "vol_10d",
    "vol_20d",
    "volume_ratio",
    "hl_range_pct",
    "oc_change_pct",
    "gap_pct",
    "ret_zscore",
    "days_since_shock",
    "last_shock_dir",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "candle_pattern_score",
    "candle_score_3bar",
    "candle_vol_score",
    "wick_imbalance",
    "close_pos_in_range",
    "candle_streak",
    "pat_doji",
    "pat_inside_bar",
    "day_of_week",
    "month",
]


def _build_regressors(random_state: int = 42, fast_mode: bool = False) -> list[tuple[str, Any]]:
    n_est = 60 if fast_mode else 150
    max_it = 80 if fast_mode else 150
    mlp_layers = (32, 16) if fast_mode else (64, 32)
    return [
        (
            "DeepMLP",
            make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=mlp_layers,
                    activation="relu",
                    solver="adam",
                    alpha=0.02,
                    max_iter=180 if fast_mode else 300,
                    early_stopping=True,
                    n_iter_no_change=10,
                    random_state=random_state,
                ),
            ),
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(
                max_depth=4, learning_rate=0.06 if fast_mode else 0.05, max_iter=max_it, random_state=random_state
            ),
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=n_est, max_depth=6, min_samples_leaf=5, random_state=random_state, n_jobs=1
            ),
        ),
        ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=5.0))),
    ]


def _build_classifiers(random_state: int = 42, fast_mode: bool = False) -> list[tuple[str, Any]]:
    n_est = 60 if fast_mode else 150
    max_it = 80 if fast_mode else 150
    mlp_layers = (32, 16) if fast_mode else (64, 32)
    return [
        (
            "DeepMLP",
            make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=mlp_layers,
                    activation="relu",
                    solver="adam",
                    alpha=0.02,
                    max_iter=180 if fast_mode else 300,
                    early_stopping=True,
                    n_iter_no_change=10,
                    random_state=random_state,
                ),
            ),
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.06 if fast_mode else 0.05, max_iter=max_it, random_state=random_state
            ),
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=n_est, max_depth=6, min_samples_leaf=5, random_state=random_state, n_jobs=1
            ),
        ),
        ("LogisticRegression", make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500 if fast_mode else 1000))),
    ]


def _max_drawdown(equity_curve: pd.Series) -> float:
    peak = equity_curve.cummax()
    dd = equity_curve / peak - 1.0
    return float(dd.min()) if not dd.empty else 0.0


def train_and_predict(
    df_ind: pd.DataFrame,
    horizon: int = 1,
    weighted_sentiment: float = 0.0,
    event_sensitivity: float = 1.0,
    bars_per_day: int = 1,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Run walk-forward backtest and produce ensemble forecast for `horizon` bars."""
    data = df_ind.copy()
    data["target_ret"] = data["Close"].shift(-horizon) / data["Close"] - 1.0
    data["target_dir"] = (data["target_ret"] > 0).astype(int)

    # Latest row (used for live prediction, where target is unknown)
    latest_valid = data.dropna(subset=FEATURE_COLUMNS)
    if latest_valid.empty:
        raise ValueError("Not enough historical rows to compute technical features.")

    latest_row = latest_valid.iloc[[-1]]
    last_close = float(latest_row["Close"].iloc[0])
    last_date = latest_row.index[0]
    atr_pct = float(latest_row["atr_pct"].iloc[0]) if pd.notna(latest_row["atr_pct"].iloc[0]) else 0.015

    # Training rows with known future targets
    train_df = data.dropna(subset=FEATURE_COLUMNS + ["target_ret"]).copy()
    if len(train_df) < 120:
        raise ValueError(
            f"Need at least 120 valid trading days for walk-forward ML training (got {len(train_df)})."
        )

    X = train_df[FEATURE_COLUMNS]
    y_reg = train_df["target_ret"]
    y_cls = train_df["target_dir"]

    # Walk-forward out-of-sample evaluation (tracking per-model performance for smart weighting)
    tscv = TimeSeriesSplit(n_splits=3 if fast_mode else 5)
    oos_dates: list[pd.Timestamp] = []
    oos_actual_ret: list[float] = []
    oos_pred_ret: list[float] = []
    oos_actual_dir: list[int] = []
    oos_pred_dir: list[int] = []

    per_model_reg_preds: dict[str, list[float]] = {}
    per_model_cls_probs: dict[str, list[float]] = {}

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_reg_tr, y_reg_te = y_reg.iloc[train_idx], y_reg.iloc[test_idx]
        y_cls_tr, y_cls_te = y_cls.iloc[train_idx], y_cls.iloc[test_idx]

        fold_reg_preds = []
        for m_name, model in _build_regressors(fast_mode=fast_mode):
            model.fit(X_tr, y_reg_tr)
            p_r = model.predict(X_te)
            fold_reg_preds.append(p_r)
            per_model_reg_preds.setdefault(m_name, []).extend(p_r.tolist())
        avg_reg_pred = np.mean(fold_reg_preds, axis=0)

        fold_cls_probs = []
        for c_name, clf in _build_classifiers(fast_mode=fast_mode):
            clf.fit(X_tr, y_cls_tr)
            p_c = clf.predict_proba(X_te)[:, 1]
            fold_cls_probs.append(p_c)
            per_model_cls_probs.setdefault(c_name, []).extend(p_c.tolist())
        avg_cls_prob = np.mean(fold_cls_probs, axis=0)
        avg_cls_pred = (avg_cls_prob >= 0.5).astype(int)

        oos_dates.extend(X_te.index.tolist())
        oos_actual_ret.extend(y_reg_te.values.tolist())
        oos_pred_ret.extend(avg_reg_pred.tolist())
        oos_actual_dir.extend(y_cls_te.values.tolist())
        oos_pred_dir.extend(avg_cls_pred.tolist())

    # Compute walk-forward performance weights per model
    reg_weights: dict[str, float] = {}
    for m_name, preds_list in per_model_reg_preds.items():
        m_rmse = float(np.sqrt(mean_squared_error(oos_actual_ret, preds_list)))
        reg_weights[m_name] = 1.0 / max(m_rmse, 1e-6)
    reg_w_sum = sum(reg_weights.values()) or 1.0
    reg_weights = {k: v / reg_w_sum for k, v in reg_weights.items()}

    cls_weights: dict[str, float] = {}
    for c_name, probs_list in per_model_cls_probs.items():
        c_acc = float(accuracy_score(oos_actual_dir, (np.array(probs_list) >= 0.5).astype(int)))
        cls_weights[c_name] = max(0.05, c_acc - 0.35)
    cls_w_sum = sum(cls_weights.values()) or 1.0
    cls_weights = {k: v / cls_w_sum for k, v in cls_weights.items()}

    oos_df = pd.DataFrame(
        {
            "actual_ret": oos_actual_ret,
            "pred_ret": oos_pred_ret,
            "actual_dir": oos_actual_dir,
            "pred_dir": oos_pred_dir,
        },
        index=pd.DatetimeIndex(oos_dates),
    )

    dir_accuracy = float(accuracy_score(oos_df["actual_dir"], oos_df["pred_dir"]))
    mae = float(mean_absolute_error(oos_df["actual_ret"], oos_df["pred_ret"]))
    rmse = float(np.sqrt(mean_squared_error(oos_df["actual_ret"], oos_df["pred_ret"])))

    # Non-overlapping step-sampled strategy evaluation for realistic equity curve
    sampled = oos_df.iloc[::horizon].copy()
    sampled["signal"] = (sampled["pred_ret"] > 0).astype(float)
    sampled["strategy_ret"] = sampled["signal"] * sampled["actual_ret"]
    sampled["buy_hold_curve"] = (1.0 + sampled["actual_ret"]).cumprod()
    sampled["strategy_curve"] = (1.0 + sampled["strategy_ret"]).cumprod()

    periods_per_year = (252.0 * max(1, bars_per_day)) / max(1, horizon)
    strat_std = float(sampled["strategy_ret"].std())
    sharpe = (
        float((sampled["strategy_ret"].mean() / strat_std) * np.sqrt(periods_per_year))
        if strat_std > 1e-9
        else 0.0
    )

    # Fit final ensemble on all available labeled data
    X_latest = latest_row[FEATURE_COLUMNS]
    model_reg_outputs: dict[str, float] = {}
    rf_importances: pd.Series | None = None

    for name, model in _build_regressors(fast_mode=fast_mode):
        model.fit(X, y_reg)
        model_reg_outputs[name] = float(model.predict(X_latest)[0])
        if name == "RandomForest":
            rf_importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)

    model_cls_probs: dict[str, float] = {}
    for name, clf in _build_classifiers(fast_mode=fast_mode):
        clf.fit(X, y_cls)
        model_cls_probs[name] = float(clf.predict_proba(X_latest)[0, 1])

    ml_expected_ret = float(
        sum(model_reg_outputs[k] * reg_weights.get(k, 1.0 / len(model_reg_outputs)) for k in model_reg_outputs)
    )
    ml_bullish_prob = float(
        sum(model_cls_probs[k] * cls_weights.get(k, 1.0 / len(model_cls_probs)) for k in model_cls_probs)
    )

    # Shrink raw ML return by out-of-sample directional edge; intraday bars use tighter bounds
    is_intraday = bars_per_day >= 10
    if is_intraday:
        shrinkage = float(np.clip((dir_accuracy - 0.48) * 3.0, 0.08, 0.45))
    else:
        shrinkage = float(np.clip((dir_accuracy - 0.45) * 4.0, 0.25, 0.85))
    ml_expected_ret_shrunk = ml_expected_ret * shrinkage

    # Blend live news/event sentiment + volume-confirmed candle pressure, scaled to bar timeframe
    sent_scale = (0.10 * atr_pct) if is_intraday else 0.003
    sentiment_ret_nudge = float(weighted_sentiment) * sent_scale * np.sqrt(horizon) * float(event_sensitivity)
    sentiment_prob_nudge = float(weighted_sentiment) * 0.07 * float(event_sensitivity)

    candle_vol = float(latest_row["candle_vol_score"].iloc[0]) if "candle_vol_score" in latest_row else 0.0
    candle_norm = float(np.clip(candle_vol / 4.0, -1.0, 1.0))
    candle_scale = 0.06 if is_intraday else 0.10
    candle_ret_nudge = candle_norm * candle_scale * atr_pct * np.sqrt(horizon)
    candle_prob_nudge = candle_norm * 0.04

    cap_mult = 0.75 if is_intraday else 1.5
    cap_floor = 0.0002 if is_intraday else 0.002
    max_ret_cap = max(cap_floor, cap_mult * atr_pct * np.sqrt(horizon))
    final_expected_ret = float(
        np.clip(ml_expected_ret_shrunk + sentiment_ret_nudge + candle_ret_nudge, -max_ret_cap, max_ret_cap)
    )
    final_bullish_prob = float(
        np.clip(ml_bullish_prob + sentiment_prob_nudge + candle_prob_nudge, 0.05, 0.95)
    )

    # Confidence interval from out-of-sample RMSE and ATR volatility floor
    vol_band = max(rmse, atr_pct * np.sqrt(horizon))
    predicted_price = last_close * (1.0 + final_expected_ret)
    low_80 = last_close * (1.0 + final_expected_ret - 1.28 * vol_band)
    high_80 = last_close * (1.0 + final_expected_ret + 1.28 * vol_band)
    low_95 = last_close * (1.0 + final_expected_ret - 1.96 * vol_band)
    high_95 = last_close * (1.0 + final_expected_ret + 1.96 * vol_band)

    if final_bullish_prob >= 0.58 and final_expected_ret > 0:
        signal = "Bullish"
    elif final_bullish_prob <= 0.42 and final_expected_ret < 0:
        signal = "Bearish"
    else:
        signal = "Neutral / Sideways"

    return {
        "last_date": last_date,
        "last_close": last_close,
        "horizon": horizon,
        "predicted_price": predicted_price,
        "ml_expected_ret": ml_expected_ret,
        "sentiment_ret_nudge": sentiment_ret_nudge,
        "final_expected_ret": final_expected_ret,
        "ml_bullish_prob": ml_bullish_prob,
        "final_bullish_prob": final_bullish_prob,
        "signal": signal,
        "low_80": low_80,
        "high_80": high_80,
        "low_95": low_95,
        "high_95": high_95,
        "model_reg_outputs": model_reg_outputs,
        "model_cls_probs": model_cls_probs,
        "feature_importances": rf_importances if rf_importances is not None else pd.Series(dtype=float),
        "backtest": {
            "dir_accuracy": dir_accuracy,
            "mae": mae,
            "rmse": rmse,
            "strategy_total_ret": float(sampled["strategy_curve"].iloc[-1] - 1.0) if not sampled.empty else 0.0,
            "buy_hold_total_ret": float(sampled["buy_hold_curve"].iloc[-1] - 1.0) if not sampled.empty else 0.0,
            "sharpe": sharpe,
            "max_drawdown": _max_drawdown(sampled["strategy_curve"]) if not sampled.empty else 0.0,
            "equity_df": sampled[["buy_hold_curve", "strategy_curve"]],
            "oos_df": oos_df,
        },
    }
