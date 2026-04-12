"""
src/models/lightgbm_model.py
ForecastIQ — LightGBM quantile model training.
Three separate models: P10 (alpha=0.1), P50 (alpha=0.5), P90 (alpha=0.9).
Strongest model in ensemble (~55% weight).

Write functions anytime. Execute training ONLY after master_features.parquet exists (~Hour 6).

Outputs: models/lgb_p10.txt, lgb_p50.txt, lgb_p90.txt
"""

import os
import numpy as np
import pandas as pd
import lightgbm as lgb


# ── Feature columns (exact list — do NOT add 'sales' or 'date') ──────────────

FEATURE_COLS = [
    # Time
    "week_of_year", "month", "quarter", "year", "is_month_start", "is_month_end", "day_of_week",
    # Lag
    "sales_lag_1w", "sales_lag_2w", "sales_lag_4w", "sales_lag_8w",
    "sales_lag_13w", "sales_lag_26w", "sales_lag_52w",
    # Rolling mean
    "sales_roll_mean_4w", "sales_roll_mean_8w", "sales_roll_mean_13w", "sales_roll_mean_26w",
    # Rolling std
    "sales_roll_std_4w", "sales_roll_std_8w", "sales_roll_std_13w", "sales_roll_std_26w",
    # Price
    "sell_price", "price_relative", "price_change_pct",
    # Events
    "is_holiday", "is_sporting_event", "is_national_event", "is_religious_event", "snap_flag",
    # External signals
    "avg_temp_f", "precipitation_inches", "severe_weather_flag",
    "trend_index", "cpi", "unemployment_rate", "fuel_price_usd",
    "commodity_index", "consumer_confidence", "news_sentiment_index",
    # Flags
    "is_promo", "outlier_flag", "covid_flag",
]

# Categorical features — MUST be cast to pandas "category" dtype before LightGBM call
CAT_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

# LightGBM base params (alpha injected per model)
_LGB_BASE_PARAMS = {
    "objective":             "quantile",
    "metric":                "quantile",
    "num_leaves":            128,
    "learning_rate":         0.05,
    "n_estimators":          1000,
    "early_stopping_rounds": 50,
    "verbose":               -1,
    "n_jobs":                -1,
}


# ── Core training function ────────────────────────────────────────────────────

def train_lgb_quantile(
    train_df: pd.DataFrame,
    feature_cols: list,
    cat_cols: list,
    alpha: float,
    recency_bias: bool = True,
    outlier_suppression: bool = True,
) -> lgb.Booster:
    """
    Train a single LightGBM quantile model.

    Args:
        train_df:             Full training DataFrame (master_features.parquet).
        feature_cols:         Numeric feature column names. Must NOT contain 'sales' or 'date'.
        cat_cols:             Categorical column names — will be cast to 'category' dtype.
        alpha:                Quantile target — 0.1 (P10), 0.5 (P50), or 0.9 (P90).
        recency_bias:         If True, last 26 weeks get sample weight 3.0; rest get 1.0.
        outlier_suppression:  If True, rows where outlier_flag==1 are excluded from training.

    Returns:
        Trained lgb.Booster.

    Critical rules:
        - 'sales' must NOT be in feature_cols — call verify_no_leakage() before training.
        - 'date' must NOT be in feature_cols.
        - cat_cols must be cast to 'category' dtype — LightGBM crashes on object dtype.
        - Do NOT fake P10/P90 by scaling P50. Train 3 SEPARATE models.
    """
    # ── Leakage guard ─────────────────────────────────────────────────────
    assert "sales" not in feature_cols, \
        "LEAKAGE: 'sales' found in feature_cols. Remove it immediately."
    assert "date" not in feature_cols, \
        "LEAKAGE: 'date' found in feature_cols. Use derived time features instead."
    assert alpha in (0.1, 0.5, 0.9), \
        f"alpha must be 0.1, 0.5, or 0.9 — got {alpha}"

    df = train_df.copy()

    # ── Outlier suppression ───────────────────────────────────────────────
    if outlier_suppression and "outlier_flag" in df.columns:
        n_before = len(df)
        df = df[df["outlier_flag"] != 1].copy()
        n_removed = n_before - len(df)
        print(f"[lgb] Outlier suppression: removed {n_removed} rows ({n_removed/n_before:.1%})")

    # ── Cast categoricals to 'category' dtype ────────────────────────────
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # ── Recency bias sample weights ───────────────────────────────────────
    sample_weights = np.ones(len(df), dtype=np.float32)
    if recency_bias and "date" in df.columns:
        max_date = pd.to_datetime(df["date"]).max()
        cutoff   = max_date - pd.Timedelta(weeks=26)
        recent_mask = pd.to_datetime(df["date"]) >= cutoff
        sample_weights[recent_mask] = 3.0
        print(f"[lgb] Recency bias: {recent_mask.sum()} recent rows weighted 3.0x")

    # ── Prepare X / y ─────────────────────────────────────────────────────
    all_cols = feature_cols + [c for c in cat_cols if c in df.columns]
    X_train  = df[all_cols]
    y_train  = df["sales"].values

    # ── Build LightGBM Dataset ────────────────────────────────────────────
    lgb_train = lgb.Dataset(
        X_train,
        label=y_train,
        weight=sample_weights,
        categorical_feature=[c for c in cat_cols if c in df.columns],
        free_raw_data=False,
    )

    # ── Train ─────────────────────────────────────────────────────────────
    params = {**_LGB_BASE_PARAMS, "alpha": alpha}
    print(f"[lgb] Training quantile model alpha={alpha} on {len(df):,} rows ...")

    booster = lgb.train(
        params,
        lgb_train,
        num_boost_round=params["n_estimators"],
        valid_sets=[lgb_train],
        callbacks=[
            lgb.early_stopping(stopping_rounds=params["early_stopping_rounds"], verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )

    print(f"[lgb] Done. Best iteration: {booster.best_iteration}")
    return booster


# ── Convenience wrappers ──────────────────────────────────────────────────────

def train_all_quantiles(
    train_df: pd.DataFrame,
    feature_cols: list = None,
    cat_cols: list = None,
    recency_bias: bool = True,
    outlier_suppression: bool = True,
) -> dict:
    """
    Train P10, P50, P90 models in one call.

    Returns:
        {"p10": booster, "p50": booster, "p90": booster}
    """
    feature_cols = feature_cols or FEATURE_COLS
    cat_cols     = cat_cols     or CAT_COLS

    return {
        "p10": train_lgb_quantile(train_df, feature_cols, cat_cols, alpha=0.1,
                                  recency_bias=recency_bias, outlier_suppression=outlier_suppression),
        "p50": train_lgb_quantile(train_df, feature_cols, cat_cols, alpha=0.5,
                                  recency_bias=recency_bias, outlier_suppression=outlier_suppression),
        "p90": train_lgb_quantile(train_df, feature_cols, cat_cols, alpha=0.9,
                                  recency_bias=recency_bias, outlier_suppression=outlier_suppression),
    }


# ── Forecasting ───────────────────────────────────────────────────────────────

def generate_lgb_forecasts(
    model_p10: lgb.Booster,
    model_p50: lgb.Booster,
    model_p90: lgb.Booster,
    test_df: pd.DataFrame,
    feature_cols: list = None,
    cat_cols: list = None,
) -> pd.DataFrame:
    """
    Run all 3 quantile models on test_df.

    Returns:
        DataFrame with columns: item_id, store_id, date, lgb_p10, lgb_p50, lgb_p90
    """
    feature_cols = feature_cols or FEATURE_COLS
    cat_cols     = cat_cols     or CAT_COLS

    df = test_df.copy()

    # Cast categoricals
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    all_cols = feature_cols + [c for c in cat_cols if c in df.columns]
    X_test   = df[all_cols]

    preds_p10 = np.clip(model_p10.predict(X_test), 0, None)
    preds_p50 = np.clip(model_p50.predict(X_test), 0, None)
    preds_p90 = np.clip(model_p90.predict(X_test), 0, None)

    result = pd.DataFrame({
        "item_id":  df["item_id"].values,
        "store_id": df["store_id"].values,
        "date":     df["date"].values,
        "lgb_p10":  preds_p10,
        "lgb_p50":  preds_p50,
        "lgb_p90":  preds_p90,
    })

    # Verification: quantile ordering
    crossing = (~(result["lgb_p10"] <= result["lgb_p50"]) |
                ~(result["lgb_p50"] <= result["lgb_p90"])).sum()
    if crossing > 0:
        print(f"[lgb] WARNING: {crossing} rows have quantile crossings — applying monotone clip")
        result["lgb_p10"] = np.minimum(result["lgb_p10"], result["lgb_p50"])
        result["lgb_p90"] = np.maximum(result["lgb_p50"], result["lgb_p90"])

    return result


# ── Persistence ───────────────────────────────────────────────────────────────

def save_models(
    model_p10: lgb.Booster,
    model_p50: lgb.Booster,
    model_p90: lgb.Booster,
    output_dir: str = "models",
) -> None:
    """Save all 3 model files. Asserts all 3 exist after saving."""
    os.makedirs(output_dir, exist_ok=True)

    paths = {
        "p10": os.path.join(output_dir, "lgb_p10.txt"),
        "p50": os.path.join(output_dir, "lgb_p50.txt"),
        "p90": os.path.join(output_dir, "lgb_p90.txt"),
    }
    model_p10.save_model(paths["p10"])
    model_p50.save_model(paths["p50"])
    model_p90.save_model(paths["p90"])

    for name, path in paths.items():
        assert os.path.exists(path), f"Model file missing after save: {path}"
        print(f"[lgb] Saved {name} → {path}")


def load_models(output_dir: str = "models") -> dict:
    """Load all 3 saved model files. Returns {"p10": booster, "p50": booster, "p90": booster}."""
    return {
        "p10": lgb.Booster(model_file=os.path.join(output_dir, "lgb_p10.txt")),
        "p50": lgb.Booster(model_file=os.path.join(output_dir, "lgb_p50.txt")),
        "p90": lgb.Booster(model_file=os.path.join(output_dir, "lgb_p90.txt")),
    }


# ── Verification helpers ──────────────────────────────────────────────────────

def verify_no_leakage(feature_cols: list) -> None:
    """Assert 'sales' and 'date' are not in feature_cols. Call before any training."""
    assert "sales" not in feature_cols, "LEAKAGE: 'sales' in feature_cols"
    assert "date"  not in feature_cols, "LEAKAGE: 'date' in feature_cols"
    print("[lgb] Leakage check passed — 'sales' and 'date' not in feature_cols")


def verify_categorical_dtypes(df: pd.DataFrame, cat_cols: list = None) -> None:
    """Assert all categorical columns are dtype 'category', not 'object'."""
    cat_cols = cat_cols or CAT_COLS
    for col in cat_cols:
        if col in df.columns:
            dtype = str(df[col].dtype)
            assert dtype == "category", \
                f"Column '{col}' is dtype '{dtype}' — must be 'category'. Cast with df['{col}'].astype('category')"
    print(f"[lgb] Categorical dtype check passed for: {[c for c in cat_cols if c in df.columns]}")


def verify_forecast_output(forecast_df: pd.DataFrame) -> None:
    """Run all post-forecast sanity checks."""
    # Quantile ordering
    crossings = (~(forecast_df["lgb_p10"] <= forecast_df["lgb_p50"]) |
                 ~(forecast_df["lgb_p50"] <= forecast_df["lgb_p90"])).sum()
    assert crossings == 0, f"{crossings} rows with quantile crossings"

    # No negatives
    assert forecast_df["lgb_p50"].min() >= 0, "lgb_p50 has negative values"

    # Sanity ceiling
    assert forecast_df["lgb_p50"].max() < 10_000, \
        f"lgb_p50 max={forecast_df['lgb_p50'].max():.0f} — suspiciously high"

    print("[lgb] Forecast verification passed ✓")
    print(forecast_df[["lgb_p10", "lgb_p50", "lgb_p90"]].describe().round(2))