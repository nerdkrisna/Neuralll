"""
src/evaluation/metrics.py

Metric functions for forecast evaluation:
  - WMAPE: Weighted Mean Absolute Percentage Error
  - Calibration Score: Coverage accuracy of P10-P90 prediction intervals
  - Hierarchical Coherence Score: Consistency across aggregation levels
"""

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────
# 1. WMAPE
# ──────────────────────────────────────────────

def wmape(actuals_df: pd.DataFrame, forecast_df: pd.DataFrame) -> float:
    """
    Weighted Mean Absolute Percentage Error.

    WMAPE = sum(|actual - forecast|) / sum(actual)

    Volume-weighted — high-selling items contribute more to the score.
    This is NOT a simple average of per-item MAPEs.

    Args:
        actuals_df  : DataFrame with column 'actual'
        forecast_df : DataFrame with column 'forecast' (P50)

    Returns:
        WMAPE as a float (0.0 = perfect, higher = worse)

    Raises:
        ValueError: if sum of actuals is 0
    """
    actual   = np.asarray(actuals_df["actual"],   dtype=float)
    forecast = np.asarray(forecast_df["forecast"], dtype=float)

    total_actual = np.sum(actual)
    if total_actual == 0:
        raise ValueError("Sum of actual is 0 — WMAPE is undefined.")

    return float(np.sum(np.abs(actual - forecast)) / total_actual)


# ──────────────────────────────────────────────
# 2. CALIBRATION SCORE
# ──────────────────────────────────────────────

def calibration_score(
    actuals_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    expected_coverage: float = 0.80,
) -> float:
    """
    Calibration score for P10-P90 prediction intervals.

    Measures how close the empirical coverage (fraction of actuals that
    fall inside [p10, p90]) is to the nominal expected_coverage of 80%.

    Score = 1 - |empirical_coverage - expected_coverage|
    Perfect score: 1.0 (exactly 80% of actuals inside interval)

    Args:
        actuals_df        : DataFrame with column 'actual'
        forecast_df       : DataFrame with columns 'p10' and 'p90'
        expected_coverage : nominal coverage level (default 0.80 for P10-P90)

    Returns:
        Calibration score as float (1.0 = perfect)
    """
    actual = np.asarray(actuals_df["actual"], dtype=float)
    lower  = np.asarray(forecast_df["p10"],   dtype=float)
    upper  = np.asarray(forecast_df["p90"],   dtype=float)

    if not (0.0 < expected_coverage < 1.0):
        raise ValueError("expected_coverage must be in (0, 1).")

    empirical_coverage = np.mean((actual >= lower) & (actual <= upper))
    return float(1.0 - abs(float(empirical_coverage) - expected_coverage))


# ──────────────────────────────────────────────
# 3. HIERARCHICAL COHERENCE SCORE
# ──────────────────────────────────────────────

def hierarchical_coherence_score(reconciled_df: pd.DataFrame) -> float:
    """
    Hierarchical Coherence Score.

    Checks that item-level P50 forecasts sum correctly to department-level
    P50 forecasts across all store-department-week combinations.

    Formula: mean(|sum(item_p50) - dept_p50| / dept_p50)
             for all dept-store-week groups

    After MinT reconciliation this should be < 0.001.

    Args:
        reconciled_df : DataFrame with columns —
                        item_id, dept_id, store_id, forecast_date,
                        level ('item' or 'dept'), p50

    Returns:
        Mean absolute percentage coherence error as float.
        0.0 = perfectly coherent.
    """
    # Split into item-level and dept-level rows
    item_df = reconciled_df[reconciled_df["level"] == "item"].copy()
    dept_df = reconciled_df[reconciled_df["level"] == "dept"].copy()

    # Sum item-level p50 up to dept-store-week
    item_sums = (
        item_df
        .groupby(["dept_id", "store_id", "forecast_date"])["p50"]
        .sum()
        .reset_index()
        .rename(columns={"p50": "item_sum"})
    )

    # Merge with dept-level p50
    merged = item_sums.merge(
        dept_df[["dept_id", "store_id", "forecast_date", "p50"]],
        on=["dept_id", "store_id", "forecast_date"],
        how="inner",
    )

    if merged.empty:
        raise ValueError(
            "No matching dept-store-week groups found. "
            "Check that reconciled_df has both 'item' and 'dept' level rows."
        )

    # Mean absolute percentage deviation
    errors = np.abs(merged["item_sum"] - merged["p50"]) / merged["p50"].replace(0, np.nan)
    return float(np.nanmean(errors))


# ──────────────────────────────────────────────
# TOY-EXAMPLE TESTS
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  metrics.py — toy-example tests")
    print("=" * 55)

    # ── Test 1: WMAPE ──────────────────────────────────────
    print("\n[1] WMAPE")

    # Manual: |100-110| + |200-190| + |300-320| + |400-380|
    #       = 10 + 10 + 20 + 20 = 60
    # sum(actual) = 1000
    # WMAPE = 60/1000 = 0.06
    actuals_df  = pd.DataFrame({"actual":   [100, 200, 300, 400]})
    forecast_df = pd.DataFrame({"forecast": [110, 190, 320, 380]})

    result = wmape(actuals_df, forecast_df)
    print(f"  WMAPE = {result:.6f}  (expect 0.060000)")
    assert abs(result - 0.06) < 1e-6, f"WMAPE mismatch: {result}"

    perfect_df = pd.DataFrame({"forecast": [100, 200, 300, 400]})
    assert wmape(actuals_df, perfect_df) == 0.0, "Perfect forecast should give WMAPE=0"
    print("  Perfect forecast WMAPE = 0.0 ✓")

    # ── Test 2: Calibration Score ──────────────────────────
    print("\n[2] Calibration Score (P10-P90 = 80% interval)")

    # All actuals inside interval → empirical_coverage = 1.0
    # score = 1 - |1.0 - 0.80| = 1 - 0.20 = 0.80
    actuals_all_inside = pd.DataFrame({"actual": [50, 60, 70, 80]})
    forecast_wide      = pd.DataFrame({"p10": [40, 50, 60, 70], "p90": [60, 70, 80, 90]})

    score_all_inside = calibration_score(actuals_all_inside, forecast_wide)
    print(f"  All inside  → score = {score_all_inside:.4f}  (expect 0.8000)")
    assert abs(score_all_inside - 0.80) < 1e-6, f"Calibration mismatch: {score_all_inside}"

    # Exactly 80% inside → score = 1.0
    actuals_80pct  = pd.DataFrame({"actual": [55, 65, 75, 200, 300]})  # last 2 outside
    forecast_80pct = pd.DataFrame({"p10": [40]*5, "p90": [80]*5})

    score_80 = calibration_score(actuals_80pct, forecast_80pct)
    print(f"  80%  inside → score = {score_80:.4f}  (expect 1.0000)")
    assert abs(score_80 - 1.0) < 1e-6, f"Calibration mismatch: {score_80}"

    # ── Test 3: Hierarchical Coherence Score ───────────────
    print("\n[3] Hierarchical Coherence Score")

    # Two items that sum exactly to dept → coherence should be ~0.0
    reconciled = pd.DataFrame({
        "item_id":       ["I1",   "I2",   "I1",   "I2",   "DEPT1", "DEPT1"],
        "dept_id":       ["DEPT1","DEPT1","DEPT1","DEPT1","DEPT1", "DEPT1"],
        "store_id":      ["CA_1"] * 6,
        "forecast_date": ["2024-01-01","2024-01-01","2024-01-08","2024-01-08",
                          "2024-01-01","2024-01-08"],
        "level":         ["item","item","item","item","dept","dept"],
        "p50":           [400.0, 600.0, 450.0, 550.0, 1000.0, 1000.0],
    })

    score_coherent = hierarchical_coherence_score(reconciled)
    print(f"  Coherent   → score = {score_coherent:.6f}  (expect 0.000000)")
    assert score_coherent < 0.001, f"Coherence score too high: {score_coherent}"

    # Incoherent: items sum to 1050 but dept says 1000 → error = 50/1000 = 0.05
    reconciled_bad = reconciled.copy()
    reconciled_bad.loc[reconciled_bad["item_id"] == "I2", "p50"] = 650.0  # now sums to 1050

    score_bad = hierarchical_coherence_score(reconciled_bad)
    print(f"  Incoherent → score = {score_bad:.6f}  (expect 0.050000)")
    assert score_bad > 0.001, "Incoherent case should have non-zero error"

    print("\n  All toy tests completed successfully.\n")