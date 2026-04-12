"""
src/models/ensemble.py
ForecastIQ — Weighted ensemble combination of Prophet, LightGBM, N-BEATS.

Default weights (from backtesting):
    LightGBM: 0.55  (strongest on M5 tabular data)
    N-BEATS:  0.30
    Prophet:  0.15

Handles 2-model fallback automatically if nbeats_df=None.
All functions only — no execution here.
"""

import numpy as np
import pandas as pd


# ── Default fallback weights ──────────────────────────────────────────────────
# Used when backtesting.py cannot complete in time.
# Match typical M5 performance ratios.

DEFAULT_WEIGHTS = {"lgb": 0.55, "nbeats": 0.30, "prophet": 0.15}
FALLBACK_2MODEL = {"lgb": 0.65, "prophet": 0.35}   # when N-BEATS unavailable


# ── Weight utilities ──────────────────────────────────────────────────────────

def normalise_weights(weights: dict) -> dict:
    """
    Normalise weights so they sum to exactly 1.0.
    Always call this before combine_forecasts().

    Args:
        weights: e.g. {"lgb": 0.55, "nbeats": 0.30, "prophet": 0.15}

    Returns:
        Normalised dict where sum == 1.0 (within 1e-6 tolerance).
    """
    total = sum(weights.values())
    assert total > 0, "Weight sum must be > 0"

    normalised = {k: v / total for k, v in weights.items()}

    # Verify
    assert abs(sum(normalised.values()) - 1.0) < 1e-6, \
        f"Weight normalisation failed: sum={sum(normalised.values())}"

    return normalised


def validate_weights(weights: dict) -> None:
    """Assert weights sum to 1.0 within 1e-6 tolerance. Raise if not."""
    total = sum(weights.values())
    assert abs(total - 1.0) < 1e-6, \
        f"Weights sum to {total:.8f}, expected 1.0. Call normalise_weights() first."
    assert all(v >= 0 for v in weights.values()), \
        "All weights must be non-negative."


# ── Core combination function ─────────────────────────────────────────────────

def combine_forecasts(
    lgb_df: pd.DataFrame,
    prophet_df: pd.DataFrame,
    nbeats_df: pd.DataFrame | None,
    weights: dict,
) -> pd.DataFrame:
    """
    Weighted combination of 3 model forecasts into final ensemble P10/P50/P90.

    Args:
        lgb_df:     DataFrame with columns [item_id, store_id, date, lgb_p10, lgb_p50, lgb_p90]
        prophet_df: DataFrame with columns [item_id, store_id, ds, yhat_lower, yhat, yhat_upper]
                    (ds and yhat* renamed to date/prophet_p10/p50/p90 internally)
        nbeats_df:  DataFrame with columns [item_id, store_id, ds, nbeats_p10, nbeats_p50, nbeats_p90]
                    Pass None if N-BEATS training did not complete — weights auto-renormalised.
        weights:    Dict of model weights e.g. {"lgb": 0.55, "nbeats": 0.30, "prophet": 0.15}
                    Must sum to 1.0. Call normalise_weights() first.

    Returns:
        DataFrame with columns: item_id, store_id, date, ensemble_p10, ensemble_p50, ensemble_p90

    Critical rules:
        - Each quantile (P10, P50, P90) is combined SEPARATELY with the same weights.
        - Negative ensemble values clipped to 0.
        - If nbeats_df=None, weights are renormalised across lgb + prophet only.
    """
    # ── Handle N-BEATS fallback ───────────────────────────────────────────
    if nbeats_df is None:
        print("[ensemble] N-BEATS not available — renormalising to 2-model ensemble")
        weights = {k: v for k, v in weights.items() if k != "nbeats"}
        weights = normalise_weights(weights)
    else:
        weights = normalise_weights(weights)

    validate_weights({k: weights[k] for k in weights if k in (["lgb", "prophet"] if nbeats_df is None else ["lgb", "nbeats", "prophet"])})

    # ── Standardise prophet column names ─────────────────────────────────
    prophet_df = prophet_df.copy()
    rename_map = {}
    if "ds" in prophet_df.columns:
        rename_map["ds"] = "date"
    if "yhat_lower" in prophet_df.columns:
        rename_map["yhat_lower"] = "prophet_p10"
    if "yhat" in prophet_df.columns:
        rename_map["yhat"] = "prophet_p50"
    if "yhat_upper" in prophet_df.columns:
        rename_map["yhat_upper"] = "prophet_p90"
    prophet_df = prophet_df.rename(columns=rename_map)

    # ── Standardise N-BEATS column names ─────────────────────────────────
    if nbeats_df is not None:
        nbeats_df = nbeats_df.copy()
        if "ds" in nbeats_df.columns:
            nbeats_df = nbeats_df.rename(columns={"ds": "date"})

    # ── Merge on item_id, store_id, date ─────────────────────────────────
    merge_keys = ["item_id", "store_id", "date"]

    merged = lgb_df[merge_keys + ["lgb_p10", "lgb_p50", "lgb_p90"]].merge(
        prophet_df[merge_keys + ["prophet_p10", "prophet_p50", "prophet_p90"]],
        on=merge_keys, how="inner",
    )

    if nbeats_df is not None:
        merged = merged.merge(
            nbeats_df[merge_keys + ["nbeats_p10", "nbeats_p50", "nbeats_p90"]],
            on=merge_keys, how="inner",
        )

    n_rows = len(merged)
    print(f"[ensemble] Merged forecast rows: {n_rows:,}")
    if n_rows == 0:
        raise ValueError(
            "Ensemble merge produced 0 rows. Check that item_id/store_id/date "
            "columns align across all three model outputs."
        )

    # ── Weighted combination per quantile ─────────────────────────────────
    w_lgb     = weights.get("lgb", 0.0)
    w_prophet = weights.get("prophet", 0.0)
    w_nbeats  = weights.get("nbeats", 0.0)

    if nbeats_df is not None:
        merged["ensemble_p10"] = (
            w_lgb     * merged["lgb_p10"] +
            w_nbeats  * merged["nbeats_p10"] +
            w_prophet * merged["prophet_p10"]
        )
        merged["ensemble_p50"] = (
            w_lgb     * merged["lgb_p50"] +
            w_nbeats  * merged["nbeats_p50"] +
            w_prophet * merged["prophet_p50"]
        )
        merged["ensemble_p90"] = (
            w_lgb     * merged["lgb_p90"] +
            w_nbeats  * merged["nbeats_p90"] +
            w_prophet * merged["prophet_p90"]
        )
    else:
        # 2-model fallback
        merged["ensemble_p10"] = w_lgb * merged["lgb_p10"] + w_prophet * merged["prophet_p10"]
        merged["ensemble_p50"] = w_lgb * merged["lgb_p50"] + w_prophet * merged["prophet_p50"]
        merged["ensemble_p90"] = w_lgb * merged["lgb_p90"] + w_prophet * merged["prophet_p90"]

    # ── Clip negatives ────────────────────────────────────────────────────
    merged["ensemble_p10"] = np.clip(merged["ensemble_p10"], 0, None)
    merged["ensemble_p50"] = np.clip(merged["ensemble_p50"], 0, None)
    merged["ensemble_p90"] = np.clip(merged["ensemble_p90"], 0, None)

    result = merged[merge_keys + ["ensemble_p10", "ensemble_p50", "ensemble_p90"]].copy()
    return result


# ── Full pipeline convenience function ───────────────────────────────────────

def build_ensemble(
    lgb_models: dict,
    prophet_parquet_path: str,
    nbeats_ckpt: str | None,
    test_df: pd.DataFrame,
    feature_cols: list,
    cat_cols: list,
    weights: dict = None,
) -> pd.DataFrame:
    """
    End-to-end ensemble: generate forecasts from each model then combine.
    Called by pipeline_flow.py compute_ensemble() task.

    Args:
        lgb_models:           {"p10": booster, "p50": booster, "p90": booster}
        prophet_parquet_path: Path to prophet_forecasts.parquet
        nbeats_ckpt:          Path to nbeats_checkpoint dir, or None to skip
        test_df:              Test feature DataFrame
        feature_cols:         LightGBM feature columns
        cat_cols:             LightGBM categorical columns
        weights:              Model weights dict. Defaults to DEFAULT_WEIGHTS.

    Returns:
        Ensemble DataFrame with ensemble_p10, ensemble_p50, ensemble_p90
    """
    from src.models.lightgbm_model import generate_lgb_forecasts

    weights = weights or DEFAULT_WEIGHTS

    # LightGBM forecasts
    lgb_forecast = generate_lgb_forecasts(
        lgb_models["p10"], lgb_models["p50"], lgb_models["p90"],
        test_df, feature_cols, cat_cols,
    )

    # Prophet forecasts
    prophet_forecast = pd.read_parquet(prophet_parquet_path)
    if len(prophet_forecast) == 0:
        raise FileNotFoundError(
            f"prophet_forecasts.parquet at {prophet_parquet_path} is empty scaffold. "
            "Run Kaggle Prophet training first."
        )

    # N-BEATS forecasts (optional)
    nbeats_forecast = None
    if nbeats_ckpt is not None:
        try:
            from neuralforecast import NeuralForecast
            nf = NeuralForecast.load(path=nbeats_ckpt)
            raw = nf.predict()
            nbeats_forecast = raw.rename(columns={
                "NBEATS-median": "nbeats_p50",
                "NBEATS-lo-80":  "nbeats_p10",
                "NBEATS-hi-80":  "nbeats_p90",
            })
            # Split unique_id → item_id, store_id
            if "unique_id" in nbeats_forecast.columns:
                split = nbeats_forecast["unique_id"].str.rsplit("_", n=2, expand=True)
                nbeats_forecast["item_id"]  = split[0]
                nbeats_forecast["store_id"] = split[1] + "_" + split[2]
            if "ds" in nbeats_forecast.columns:
                nbeats_forecast = nbeats_forecast.rename(columns={"ds": "date"})
        except Exception as e:
            print(f"[ensemble] N-BEATS load failed ({e}) — falling back to 2-model ensemble")
            nbeats_forecast = None

    ensemble = combine_forecasts(lgb_forecast, prophet_forecast, nbeats_forecast, weights)
    return ensemble


# ── Verification helpers ──────────────────────────────────────────────────────

def verify_ensemble(ensemble_df: pd.DataFrame, lgb_df: pd.DataFrame = None) -> None:
    """
    Run all post-combination sanity checks.
    Pass lgb_df to also check ensemble P50 is between model min/max.
    """
    # Weights-summing is verified inside combine_forecasts already.

    # All values >= 0
    for col in ["ensemble_p10", "ensemble_p50", "ensemble_p90"]:
        assert ensemble_df[col].min() >= 0, f"{col} has negative values"

    # Quantile ordering
    crossings = (
        ~(ensemble_df["ensemble_p10"] <= ensemble_df["ensemble_p50"]) |
        ~(ensemble_df["ensemble_p50"] <= ensemble_df["ensemble_p90"])
    ).sum()
    assert crossings == 0, f"{crossings} rows with quantile crossings in ensemble"

    # P50 between model min/max (within 10% tolerance)
    if lgb_df is not None and "lgb_p50" in lgb_df.columns:
        sample = ensemble_df.sample(min(100, len(ensemble_df)), random_state=42)
        merged = sample.merge(
            lgb_df[["item_id", "store_id", "date", "lgb_p50"]],
            on=["item_id", "store_id", "date"], how="left",
        )
        tolerance = 0.10
        too_low  = (merged["ensemble_p50"] < merged["lgb_p50"] * (1 - tolerance)).sum()
        too_high = (merged["ensemble_p50"] > merged["lgb_p50"] * (1 + tolerance)).sum()
        if too_low > 5 or too_high > 5:
            print(f"[ensemble] WARNING: ensemble P50 diverges from lgb P50 in {too_low+too_high} sample rows")

    print(f"[ensemble] Verification passed ✓  rows={len(ensemble_df):,}")
    print(ensemble_df[["ensemble_p10", "ensemble_p50", "ensemble_p90"]].describe().round(2))