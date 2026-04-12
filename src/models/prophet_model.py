"""
src/models/prophet_model.py

Prophet model — train and forecast functions.
Execute training only AFTER master_features.parquet exists (~Hour 6).
"""

import numpy as np
import pandas as pd
from prophet import Prophet


# ──────────────────────────────────────────────
# 1. TRAIN
# ──────────────────────────────────────────────

def train_prophet(series_df: pd.DataFrame, regressors: list[str]) -> Prophet:
    """
    Train a Prophet model on a single item-store time series.

    Args:
        series_df  : DataFrame with columns — 'ds' (datetime), 'y' (sales),
                     plus one column per regressor name in `regressors`
        regressors : List of additional regressor column names to include

    Returns:
        Fitted Prophet model
    """
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,      # data already aggregated to weekly
        seasonality_mode="multiplicative",  # retail demand is multiplicative
        interval_width=0.8,            # produces P10 / P90 bounds
        uncertainty_samples=200,
    )

    model.add_country_holidays(country_name="US")

    for reg in regressors:
        model.add_regressor(reg)

    model.fit(series_df)
    return model


# ──────────────────────────────────────────────
# 2. FORECAST
# ──────────────────────────────────────────────

def forecast_prophet(
    model: Prophet,
    future_df: pd.DataFrame,
    regressors: list[str],
) -> pd.DataFrame:
    """
    Generate forecasts from a trained Prophet model.

    Args:
        model      : Fitted Prophet model (from train_prophet)
        future_df  : DataFrame with 'ds' + all regressor columns for future weeks
        regressors : List of regressor names (used for documentation / validation)

    Returns:
        DataFrame with columns: ds, yhat (P50), yhat_lower (P10), yhat_upper (P90)
        All yhat values clipped to >= 0.
    """
    preds = model.predict(future_df)

    # Clip negatives — Prophet can produce negative yhat on zero-inflated series
    preds["yhat"]       = preds["yhat"].clip(lower=0)
    preds["yhat_lower"] = preds["yhat_lower"].clip(lower=0)
    preds["yhat_upper"] = preds["yhat_upper"].clip(lower=0)

    return preds[["ds", "yhat", "yhat_lower", "yhat_upper"]]


# ──────────────────────────────────────────────
# 3. RUN FOR ONE STORE (full loop)
# ──────────────────────────────────────────────

def run_prophet_for_store(
    train_df: pd.DataFrame,
    store_id: str,
    horizon: int = 12,
    regressors: list[str] = [],
    output_path: str = "data/processed/prophet_forecasts.parquet",
) -> None:
    """
    Train Prophet per item for a given store and save combined forecasts.

    For each item in the store:
      1. Build ds/y DataFrame (+ regressor columns)
      2. Train Prophet model
      3. Build future DataFrame for next `horizon` weeks
      4. Forecast and collect results

    Saves combined DataFrame to `output_path` as parquet.

    Args:
        train_df    : master_features DataFrame (all stores, all items)
        store_id    : Store to process (e.g. "CA_1")
        horizon     : Number of weeks to forecast ahead (default 12)
        regressors  : List of regressor column names present in train_df
        output_path : Where to save parquet output
    """
    store_df = train_df[train_df["store_id"] == store_id].copy()
    all_results = []

    item_ids = store_df["item_id"].unique()
    print(f"[Prophet] Store {store_id} — {len(item_ids)} items")

    for item_id in item_ids:
        item_df = store_df[store_df["item_id"] == item_id].copy()
        item_df = item_df.sort_values("date").reset_index(drop=True)

        # Build ds/y + regressors
        series_cols = ["date", "sales"] + [r for r in regressors if r in item_df.columns]
        series = item_df[series_cols].rename(columns={"date": "ds", "sales": "y"})

        try:
            model = train_prophet(series, regressors=[r for r in regressors if r in item_df.columns])
        except Exception as e:
            print(f"  [WARN] Failed to train {item_id}: {e}")
            continue

        # Build future DataFrame: horizon weeks after last training date
        last_date = series["ds"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),
            periods=horizon,
            freq="W",
        )
        future_df = pd.DataFrame({"ds": future_dates})

        # Fill regressor values in future_df using last known value (carry-forward)
        for reg in regressors:
            if reg in item_df.columns:
                future_df[reg] = item_df[reg].iloc[-1]

        preds = forecast_prophet(model, future_df, regressors)
        preds["item_id"]  = item_id
        preds["store_id"] = store_id
        all_results.append(preds)

    if not all_results:
        print(f"[Prophet] No results for store {store_id}. Nothing saved.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_parquet(output_path, index=False)
    print(f"[Prophet] Saved {len(combined)} forecast rows → {output_path}")


# ──────────────────────────────────────────────
# TOY-EXAMPLE TESTS (single-series verification)
# Run BEFORE the full store loop to catch broken functions early.
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  prophet_model.py — single-series verification")
    print("=" * 55)

    # Build a synthetic weekly series (3 years)
    dates  = pd.date_range("2013-01-07", periods=156, freq="W")
    np.random.seed(42)
    sales  = (
        50
        + 10 * np.sin(2 * np.pi * np.arange(156) / 52)  # yearly seasonality
        + np.random.normal(0, 3, 156)
    ).clip(0)

    series_df = pd.DataFrame({"ds": dates, "y": sales})

    print("\n[1] Training Prophet (no regressors) ...")
    model = train_prophet(series_df, regressors=[])
    print("    Training complete.")

    # Future 12 weeks
    future_dates = pd.date_range(
        start=dates[-1] + pd.Timedelta(weeks=1), periods=12, freq="W"
    )
    future_df = pd.DataFrame({"ds": future_dates})

    print("\n[2] Forecasting 12 weeks ahead ...")
    preds = forecast_prophet(model, future_df, regressors=[])

    print(f"    Forecast rows : {len(preds)}")
    print(f"    Columns       : {list(preds.columns)}")
    print(preds.to_string(index=False))

    # Verification assertions
    assert len(preds) == 12, "Expected 12 forecast rows"
    assert (preds["yhat"] >= 0).all(),        "yhat must be >= 0"
    assert (preds["yhat_lower"] >= 0).all(),  "yhat_lower must be >= 0"
    assert (preds["yhat_upper"] >= 0).all(),  "yhat_upper must be >= 0"
    assert (preds["yhat_lower"] <= preds["yhat"]).all(),       "yhat_lower <= yhat violated"
    assert (preds["yhat"]       <= preds["yhat_upper"]).all(), "yhat <= yhat_upper violated"

    print("\n  All assertions passed. prophet_model.py is ready.\n")