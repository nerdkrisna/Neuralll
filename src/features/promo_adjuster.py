"""
src/features/promo_adjuster.py

Apply promotional lift multipliers to forecast.
Called at dashboard runtime from Benchmarking Mode.
Pure multiplier logic — no data dependencies.
"""

import pandas as pd

# ──────────────────────────────────────────────
# LIFT FACTORS
# ──────────────────────────────────────────────

PROMO_LIFT = {
    "BOGO":         1.35,
    "20%_discount": 1.20,
    "10%_discount": 1.10,
    "flash_sale":   1.25,
    "clearance":    1.45,
    "default":      1.20,
}


# ──────────────────────────────────────────────
# APPLY PROMO
# ──────────────────────────────────────────────

def apply_promo(baseline_df: pd.DataFrame, promo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply promotional lift to matching item-store-week rows in baseline_df.

    Args:
        baseline_df : Forecast DataFrame with columns —
                      item_id, store_id, forecast_week, p10, p50, p90
        promo_df    : Promo calendar with columns —
                      store_id, item_id, promo_type, start_week, end_week

    Returns:
        Adjusted baseline_df (copy) with p10/p50/p90 modified for promo weeks.
    """
    result = baseline_df.copy()

    for _, promo in promo_df.iterrows():
        lift = PROMO_LIFT.get(promo["promo_type"], PROMO_LIFT["default"])

        mask = (
            (result["store_id"]     == promo["store_id"]) &
            (result["item_id"]      == promo["item_id"])  &
            (result["forecast_week"] >= promo["start_week"]) &
            (result["forecast_week"] <= promo["end_week"])
        )

        result.loc[mask, "p50"] *= lift
        result.loc[mask, "p10"] *= lift * 0.9   # promo widens downside uncertainty
        result.loc[mask, "p90"] *= lift * 1.1   # promo widens upside uncertainty

    # Ensure ordering is preserved after multipliers
    result["p10"] = result[["p10", "p50"]].min(axis=1)
    result["p90"] = result[["p90", "p50"]].max(axis=1)

    return result


# ──────────────────────────────────────────────
# TOY TEST
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    baseline = pd.DataFrame({
        "item_id":       ["FOODS_1_001"] * 4,
        "store_id":      ["CA_1"] * 4,
        "forecast_week": [1, 2, 3, 4],
        "p10":           [80.0, 80.0, 80.0, 80.0],
        "p50":           [100.0, 100.0, 100.0, 100.0],
        "p90":           [120.0, 120.0, 120.0, 120.0],
    })

    promo = pd.DataFrame({
        "store_id":   ["CA_1"],
        "item_id":    ["FOODS_1_001"],
        "promo_type": ["BOGO"],
        "start_week": [2],
        "end_week":   [3],
    })

    adjusted = apply_promo(baseline, promo)
    print(adjusted.to_string(index=False))

    # Weeks 2-3 should be lifted, weeks 1 and 4 unchanged
    assert adjusted.loc[adjusted["forecast_week"] == 1, "p50"].values[0] == 100.0, "Week 1 should be unchanged"
    assert adjusted.loc[adjusted["forecast_week"] == 2, "p50"].values[0] == 135.0, "Week 2 BOGO lift failed"
    assert adjusted.loc[adjusted["forecast_week"] == 4, "p50"].values[0] == 100.0, "Week 4 should be unchanged"
    assert (adjusted["p10"] <= adjusted["p50"]).all(), "P10 <= P50 violated"
    assert (adjusted["p50"] <= adjusted["p90"]).all(), "P50 <= P90 violated"

    print("\n  All assertions passed.\n")