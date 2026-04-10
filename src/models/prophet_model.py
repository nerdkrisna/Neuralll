"""
src/models/prophet_model.py

Prophet model — train and forecast functions.
No training is executed at import time; functions only.
"""

import pandas as pd
from prophet import Prophet


# ──────────────────────────────────────────────
# 1. TRAIN
# ──────────────────────────────────────────────

def train_prophet(
    df: pd.DataFrame,
    date_col: str = "ds",
    target_col: str = "y",
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = False,
    changepoint_prior_scale: float = 0.05,
    extra_regressors: list[str] = None,
) -> Prophet:
    """
    Trains a Prophet model on the given time-series data.

    Args:
        df                      : DataFrame with at least date and target columns
        date_col                : Name of the date column (Prophet expects 'ds')
        target_col              : Name of the target column (Prophet expects 'y')
        yearly_seasonality      : Whether to model yearly seasonality
        weekly_seasonality      : Whether to model weekly seasonality
        daily_seasonality       : Whether to model daily seasonality
        changepoint_prior_scale : Flexibility of trend changepoints (higher = more flexible)
        extra_regressors        : List of additional regressor column names to include

    Returns:
        Fitted Prophet model object
    """
    train_df = df[[date_col, target_col]].rename(
        columns={date_col: "ds", target_col: "y"}
    )

    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        changepoint_prior_scale=changepoint_prior_scale,
    )

    if extra_regressors:
        for reg in extra_regressors:
            model.add_regressor(reg)
            reg_series = df[reg].rename(reg)
            train_df = pd.concat([train_df, reg_series], axis=1)

    model.fit(train_df)
    return model


# ──────────────────────────────────────────────
# 2. FORECAST
# ──────────────────────────────────────────────

def forecast_prophet(
    model: Prophet,
    horizon: int,
    freq: str = "D",
    extra_regressors_future: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Generates future forecasts from a trained Prophet model.

    Args:
        model                   : A fitted Prophet model (output of train_prophet)
        horizon                 : Number of future periods to forecast
        freq                    : Frequency string — 'D' daily, 'W' weekly, 'M' monthly
        extra_regressors_future : DataFrame with future values of extra regressors
                                  (required if model was trained with extra_regressors)

    Returns:
        DataFrame with columns:
            'ds'     : future dates
            'yhat'   : point forecast
            'yhat_lower': lower bound of uncertainty interval
            'yhat_upper': upper bound of uncertainty interval
    """
    future = model.make_future_dataframe(periods=horizon, freq=freq)

    if extra_regressors_future is not None:
        future = pd.concat([future, extra_regressors_future.reset_index(drop=True)], axis=1)

    forecast = model.predict(future)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon).reset_index(drop=True)


# ──────────────────────────────────────────────
# TOY-EXAMPLE TESTS
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    print("=" * 55)
    print("  prophet_model.py — toy-example tests")
    print("=" * 55)

    # Generate synthetic daily data — 2 years
    print("\n[1] Training Prophet model...")
    dates  = pd.date_range("2022-01-01", periods=730, freq="D")
    values = (
        50
        + np.sin(np.linspace(0, 4 * np.pi, 730)) * 10   # seasonality
        + np.random.randn(730) * 2                        # noise
    )
    df = pd.DataFrame({"ds": dates, "y": values})

    model = train_prophet(df, date_col="ds", target_col="y")
    print("  Model trained successfully.")

    print("\n[2] Forecasting 30 days ahead...")
    forecast_df = forecast_prophet(model, horizon=30, freq="D")

    print(f"  Forecast rows : {len(forecast_df)}  (expect 30)")
    print(f"  Columns       : {list(forecast_df.columns)}")
    print(forecast_df.head(5).to_string(index=False))

    print("\n  All toy tests completed successfully.\n")