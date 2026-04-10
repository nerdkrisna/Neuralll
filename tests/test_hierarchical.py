import pandas as pd
import numpy as np

def test_sum_coherence(reconciled_df):
    """Item-level P50s must sum to dept-level within 0.01."""
    item_level  = reconciled_df[reconciled_df["level"] == "item"]
    dept_level  = reconciled_df[reconciled_df["level"] == "dept"]
    item_sums   = item_level.groupby(["store_id", "dept_id", "ds"])["reconciled_p50"].sum()
    dept_vals   = dept_level.groupby(["store_id", "dept_id", "ds"])["reconciled_p50"].sum()
    deviation   = (item_sums - dept_vals).abs().max()
    assert deviation < 0.01, f"Coherence violation: max deviation = {deviation:.4f}"
    print(f"Sum test passed. Max deviation: {deviation:.6f}")

def test_levels_present(reconciled_df):
    """All six hierarchy levels must be present."""
    expected = {"item", "dept", "cat", "store", "state", "national"}
    actual   = set(reconciled_df["level"].unique())
    assert expected == actual, f"Missing levels: {expected - actual}"
    print("All six levels present.")

def test_quantile_ordering(reconciled_df):
    """P10 <= P50 <= P90 for every row."""
    violations_lo = (reconciled_df["reconciled_p10"] > reconciled_df["reconciled_p50"]).sum()
    violations_hi = (reconciled_df["reconciled_p50"] > reconciled_df["reconciled_p90"]).sum()
    assert violations_lo == 0, f"{violations_lo} rows where P10 > P50"
    assert violations_hi == 0, f"{violations_hi} rows where P50 > P90"
    print("Quantile ordering passed.")