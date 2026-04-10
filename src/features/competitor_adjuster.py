"""
src/features/competitor_adjuster.py

Apply cross-elasticity demand adjustment from competitor pricing.
Called at dashboard runtime from Benchmarking Mode.
Pure multiplier logic — no data dependencies.
"""

import pandas as pd


# ──────────────────────────────────────────────
# APPLY COMPETITOR ADJUSTMENT
# ──────────────────────────────────────────────

def apply_competitor(
    baseline_df: pd.DataFrame,
    competitor_df: pd.DataFrame,
    elasticity: float = -0.3,
) -> pd.DataFrame:
    """
    Adjust forecast based on competitor pricing via cross-price elasticity.

    Logic:
      - Compute median price per product_category across all dates in competitor_df
      - For each date: discount_relative = (median_price - price) / median_price
        (positive = competitor cheaper than usual → they pull demand away from you)
      - demand_adjustment = elasticity × discount_relative
        (negative elasticity × positive discount = demand decrease for you)
      - P50 *= (1 + demand_adjustment) for matching weeks and categories

    Args:
        baseline_df   : Forecast DataFrame with columns —
                        cat_id, forecast_date, p10, p50, p90
        competitor_df : Competitor pricing with columns —
                        date, competitor_name, product_category, price
        elasticity    : Cross-price elasticity coefficient (default -0.3)

    Returns:
        Adjusted baseline_df (copy) with p50 modified; p10/p90 clipped to >= 0.
    """
    result = baseline_df.copy()

    # Median price per category (reference point)
    median_prices = (
        competitor_df.groupby("product_category")["price"]
        .median()
        .to_dict()
    )

    for category, median_price in median_prices.items():
        cat_rows = competitor_df[competitor_df["product_category"] == category].copy()
        cat_rows["discount_relative"] = (median_price - cat_rows["price"]) / median_price
        cat_rows["demand_adjustment"] = elasticity * cat_rows["discount_relative"]
        cat_rows["multiplier"] = 1 + cat_rows["demand_adjustment"]

        # Match baseline rows by category and date
        for _, comp_row in cat_rows.iterrows():
            mask = (
                (result["cat_id"] == category) &
                (result["forecast_date"] == comp_row["date"])
            )
            if mask.any():
                result.loc[mask, "p50"] *= comp_row["multiplier"]

    # Clip all values to >= 0
    result["p10"] = result["p10"].clip(lower=0)
    result["p50"] = result["p50"].clip(lower=0)
    result["p90"] = result["p90"].clip(lower=0)

    return result


# ──────────────────────────────────────────────
# TOY TEST
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    dates = pd.date_range("2024-01-01", periods=4, freq="W")

    baseline = pd.DataFrame({
        "cat_id":        ["FOODS"] * 4,
        "forecast_date": dates,
        "p10":           [80.0] * 4,
        "p50":           [100.0] * 4,
        "p90":           [120.0] * 4,
    })

    # Competitor running a deep discount (price = 2.50 vs median ~3.50)
    competitor = pd.DataFrame({
        "date":               dates,
        "competitor_name":    ["RivalMart"] * 4,
        "product_category":   ["FOODS"] * 4,
        "price":              [3.50, 2.50, 2.50, 3.50],  # discount in weeks 2-3
    })

    adjusted = apply_competitor(baseline, competitor)
    print(adjusted.to_string(index=False))

    # Weeks with competitor discount should have lower p50
    week1_p50 = adjusted.loc[adjusted["forecast_date"] == dates[0], "p50"].values[0]
    week2_p50 = adjusted.loc[adjusted["forecast_date"] == dates[1], "p50"].values[0]

    assert week2_p50 < week1_p50, "Competitor discount should reduce your demand"
    assert (adjusted["p50"] >= 0).all(), "p50 must be >= 0"
    assert (adjusted["p10"] >= 0).all(), "p10 must be >= 0"
    assert (adjusted["p90"] >= 0).all(), "p90 must be >= 0"

    print("\n  All assertions passed.\n")