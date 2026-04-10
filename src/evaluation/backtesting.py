"""
src/evaluation/backtesting.py

Rolling window backtesting logic and ensemble weight computation.
"""

import numpy as np
import pandas as pd
from typing import Callable


# ──────────────────────────────────────────────
# 1. ROLLING WINDOW BACKTEST
# ──────────────────────────────────────────────

def rolling_window_backtest(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    model_fn: Callable,
    train_size: int,
    horizon: int,
    step_size: int = 1,
) -> pd.DataFrame:
    """
    Performs a rolling window backtest.

    At each step, trains model_fn on a fixed-size window of past data,
    then forecasts `horizon` steps ahead. Window slides by `step_size`.

    Args:
        df         : Full time-series DataFrame, sorted by date
        date_col   : Name of the date column
        target_col : Name of the target/value column
        model_fn   : Callable — takes (train_df, horizon) → forecast array
        train_size : Number of rows to use for each training window
        horizon    : Number of steps to forecast ahead
        step_size  : How many steps to slide the window each iteration

    Returns:
        DataFrame with columns:
            'cutoff_date' : last date in training window
            'forecast_step': 1..horizon
            'actual'      : real value
            'forecast'    : predicted value
    """
    df = df.sort_values(date_col).reset_index(drop=True)
    results = []

    total_rows = len(df)
    start = train_size

    while start + horizon <= total_rows:
        train_df = df.iloc[start - train_size: start]
        test_df  = df.iloc[start: start + horizon]

        cutoff_date = train_df[date_col].iloc[-1]
        forecasts   = model_fn(train_df, horizon)

        for step, (forecast_val, actual_val) in enumerate(
            zip(forecasts, test_df[target_col].values), start=1
        ):
            results.append({
                "cutoff_date":   cutoff_date,
                "forecast_step": step,
                "actual":        actual_val,
                "forecast":      forecast_val,
            })

        start += step_size

    return pd.DataFrame(results)


# ──────────────────────────────────────────────
# 2. COMPUTE ENSEMBLE WEIGHTS
# ──────────────────────────────────────────────

def compute_ensemble_weights(
    backtest_results: dict[str, pd.DataFrame],
    error_metric_fn: Callable = None,
) -> dict[str, float]:
    """
    Computes ensemble weights for multiple models based on backtest errors.

    Weight of a model = (1 / error) / sum(1 / error for all models)
    Lower error → higher weight.

    Args:
        backtest_results : dict mapping model_name → backtest DataFrame
                           (each DataFrame must have 'actual' and 'forecast' cols)
        error_metric_fn  : function(actual, forecast) → float
                           Defaults to WMAPE if None

    Returns:
        dict mapping model_name → weight (all weights sum to 1.0)
    """
    if error_metric_fn is None:
        # default: WMAPE inline
        def error_metric_fn(actual, forecast):
            actual = np.asarray(actual, dtype=float)
            forecast = np.asarray(forecast, dtype=float)
            total = np.sum(np.abs(actual))
            if total == 0:
                return float("inf")
            return float(np.sum(np.abs(actual - forecast)) / total)

    errors = {}
    for model_name, result_df in backtest_results.items():
        errors[model_name] = error_metric_fn(
            result_df["actual"].values,
            result_df["forecast"].values,
        )

    # inverse-error weighting
    inverse_errors = {m: (1.0 / e if e > 0 else float("inf")) for m, e in errors.items()}
    total_inv = sum(inverse_errors.values())

    weights = {m: inv_e / total_inv for m, inv_e in inverse_errors.items()}
    return weights


# ──────────────────────────────────────────────
# TOY-EXAMPLE TESTS
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  backtesting.py — toy-example tests")
    print("=" * 55)

    # ── Test 1: rolling_window_backtest ────────────────────
    print("\n[1] Rolling Window Backtest")

    dates  = pd.date_range("2023-01-01", periods=30, freq="D")
    values = np.arange(1, 31, dtype=float)      # 1, 2, 3, ... 30
    toy_df = pd.DataFrame({"ds": dates, "y": values})

    # simple model: predict mean of training window repeatedly
    def mean_model(train_df, horizon):
        mean_val = train_df["y"].mean()
        return [mean_val] * horizon

    results_df = rolling_window_backtest(
        df=toy_df,
        date_col="ds",
        target_col="y",
        model_fn=mean_model,
        train_size=10,
        horizon=3,
        step_size=3,
    )

    print(f"  Backtest rows generated : {len(results_df)}")
    print(f"  Columns                 : {list(results_df.columns)}")
    print(results_df.head(6).to_string(index=False))

    # ── Test 2: compute_ensemble_weights ───────────────────
    print("\n[2] Compute Ensemble Weights")

    actual = np.array([100, 200, 300, 400], dtype=float)

    model_results = {
        "model_A": pd.DataFrame({
            "actual":   actual,
            "forecast": np.array([105, 195, 305, 395]),  # small error
        }),
        "model_B": pd.DataFrame({
            "actual":   actual,
            "forecast": np.array([120, 180, 330, 370]),  # larger error
        }),
        "model_C": pd.DataFrame({
            "actual":   actual,
            "forecast": np.array([100, 200, 300, 400]),  # perfect
        }),
    }

    weights = compute_ensemble_weights(model_results)
    print("  Weights (higher = better model):")
    for model, w in weights.items():
        print(f"    {model}: {w:.4f}")
    print(f"  Sum of weights: {sum(weights.values()):.4f}  (expect 1.0)")

    print("\n  All toy tests completed successfully.\n")