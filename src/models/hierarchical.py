# src/models/hierarchical.py
import pandas as pd
import numpy as np
from scipy.stats import norm
from hierarchicalforecast.utils import aggregate
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace


def build_summing_matrix(hierarchy_map: pd.DataFrame) -> list:
    """
    Returns the spec list that defines the 6-level hierarchy for
    hierarchicalforecast's aggregate() function.
    Levels bottom → top: item → dept → cat → store → state → national
    """
    spec = [
        ["national"],
        ["national", "state_id"],
        ["national", "state_id", "cat_id"],
        ["national", "state_id", "store_id"],
        ["national", "state_id", "store_id", "dept_id"],
        ["national", "state_id", "store_id", "dept_id", "item_id"],
    ]
    return spec


def reconcile(
    ensemble_df: pd.DataFrame,
    hierarchy_map: pd.DataFrame,
    train_actuals_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Applies MinT (shrinkage) reconciliation to item-level ensemble forecasts.
    Returns reconciled forecasts at all six levels.

    Parameters
    ----------
    ensemble_df     : columns → item_id, store_id, ds, ensemble_p10, ensemble_p50, ensemble_p90
    hierarchy_map   : columns → item_id, dept_id, cat_id, store_id, state_id
    train_actuals_df: columns → item_id, store_id, ds, y  (historical actuals for residuals)
    """
    # Merge hierarchy info onto ensemble forecasts
    merged = ensemble_df.merge(hierarchy_map, on=["item_id", "store_id"], how="left")
    merged["national"] = "national"

    spec = build_summing_matrix(hierarchy_map)

    results = {}
    for quantile_col, tag in [
        ("ensemble_p50", "p50"),
        ("ensemble_p10", "p10"),
        ("ensemble_p90", "p90"),
    ]:
        # Rename y column for this quantile
        df_q = merged[["national", "state_id", "cat_id", "store_id",
                        "dept_id", "item_id", "ds", quantile_col]].copy()
        df_q = df_q.rename(columns={quantile_col: "y"})
        df_q["unique_id"] = df_q["item_id"] + "_" + df_q["store_id"]

        # Build actuals in required format
        Y_df, S_df, tags = aggregate(df_q, spec)
        Y_df = Y_df.reset_index()

        # Build actuals matrix (needed for MinT shrinkage estimator)
        act = train_actuals_df.copy()
        act["unique_id"] = act["item_id"] + "_" + act["store_id"]
        act_wide = act.pivot(index="ds", columns="unique_id", values="y").fillna(0)

        hrec = HierarchicalReconciliation(reconcilers=[MinTrace(method="mint_shrink")])
        reconciled = hrec.reconcile(Y_hat_df=Y_df, Y_df=act_wide, S=S_df, tags=tags)

        results[tag] = reconciled

    # Merge all three quantiles back into one DataFrame
    out = results["p50"].rename(columns={"MinTrace(method='mint_shrink')": "reconciled_p50"})
    out["reconciled_p10"] = results["p10"]["MinTrace(method='mint_shrink')"].values
    out["reconciled_p90"] = results["p90"]["MinTrace(method='mint_shrink')"].values

    # Clip negatives
    out["reconciled_p10"] = out["reconciled_p10"].clip(lower=0)
    out["reconciled_p50"] = out["reconciled_p50"].clip(lower=0)
    out["reconciled_p90"] = out["reconciled_p90"].clip(lower=0)

    return out


def compute_safety_stock(
    forecast_df: pd.DataFrame,
    service_level: float = 0.95,
    lead_time_weeks: int = 2,
) -> pd.DataFrame:
    """
    Safety Stock = Z * sigma * sqrt(lead_time)
    sigma is derived from the P10/P90 interval.
    """
    Z = norm.ppf(service_level)          # 1.645 for 95%
    sigma = (forecast_df["reconciled_p90"] - forecast_df["reconciled_p10"]) / (2 * 1.645)
    forecast_df = forecast_df.copy()
    forecast_df["safety_stock"] = Z * sigma * np.sqrt(lead_time_weeks)
    forecast_df["safety_stock"] = forecast_df["safety_stock"].clip(lower=0)
    return forecast_df