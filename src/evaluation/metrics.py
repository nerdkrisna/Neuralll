"""
src/evaluation/metrics.py

Metric functions for forecast evaluation:
  - WMAPE: Weighted Mean Absolute Percentage Error
  - Calibration Score: Coverage accuracy of prediction intervals
  - Hierarchical Coherence Score: Consistency across aggregation levels
"""

import numpy as np


# ──────────────────────────────────────────────
# 1. WMAPE
# ──────────────────────────────────────────────

def wmape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Weighted Mean Absolute Percentage Error.

    WMAPE = sum(|actual - forecast|) / sum(|actual|)

    Args:
        actual   : 1-D array of ground-truth values
        forecast : 1-D array of predicted values

    Returns:
        WMAPE as a float (0.0 = perfect, higher = worse)

    Raises:
        ValueError: if arrays differ in shape or actual sums to 0
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    if actual.shape != forecast.shape:
        raise ValueError(
            f"Shape mismatch: actual={actual.shape}, forecast={forecast.shape}"
        )

    total_actual = np.sum(np.abs(actual))
    if total_actual == 0:
        raise ValueError("Sum of |actual| is 0 — WMAPE is undefined.")

    return float(np.sum(np.abs(actual - forecast)) / total_actual)


# ──────────────────────────────────────────────
# 2. Calibration Score
# ──────────────────────────────────────────────

def calibration_score(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    expected_coverage: float = 0.90,
) -> dict:
    """
    Calibration score for prediction intervals.

    Measures how close the empirical coverage (fraction of actuals that
    fall inside [lower, upper]) is to the nominal expected_coverage.

    Score = 1 - |empirical_coverage - expected_coverage|
    A score of 1.0 is perfect; lower means the interval is over/under-confident.

    Args:
        actual            : 1-D array of ground-truth values
        lower             : 1-D array of lower bound predictions
        upper             : 1-D array of upper bound predictions
        expected_coverage : nominal coverage level (default 0.90 = 90 %)

    Returns:
        dict with keys:
            'empirical_coverage' : fraction of actuals inside the interval
            'expected_coverage'  : the nominal level passed in
            'calibration_score'  : 1 - |empirical - expected|
    """
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not (actual.shape == lower.shape == upper.shape):
        raise ValueError("actual, lower, upper must have the same shape.")
    if not (0.0 < expected_coverage < 1.0):
        raise ValueError("expected_coverage must be in (0, 1).")

    inside = np.mean((actual >= lower) & (actual <= upper))
    score = 1.0 - abs(float(inside) - expected_coverage)

    return {
        "empirical_coverage": float(inside),
        "expected_coverage": expected_coverage,
        "calibration_score": score,
    }


# ──────────────────────────────────────────────
# 3. Hierarchical Coherence Score
# ──────────────────────────────────────────────

def hierarchical_coherence_score(
    parent_forecast: np.ndarray,
    children_forecasts: list[np.ndarray],
) -> dict:
    """
    Hierarchical Coherence Score.

    Checks that the parent-level forecast equals the sum of
    child-level forecasts at every time step.

    Coherence error (per step) = |parent - sum(children)|
    Score = 1 - (mean coherence error / mean |parent|)
          = 1 - WMAPE(parent, sum_of_children)

    A score of 1.0 means perfectly coherent.
    Negative scores are possible when errors are very large.

    Args:
        parent_forecast   : 1-D array (T,) of top-level forecasts
        children_forecasts: list of 1-D arrays, each of shape (T,)

    Returns:
        dict with keys:
            'mean_coherence_error' : mean |parent - sum(children)|
            'coherence_score'      : 1 - normalised mean error
            'max_coherence_error'  : max  |parent - sum(children)|
    """
    parent = np.asarray(parent_forecast, dtype=float)
    children_sum = np.sum(
        [np.asarray(c, dtype=float) for c in children_forecasts], axis=0
    )

    if parent.shape != children_sum.shape:
        raise ValueError(
            "parent_forecast and the element-wise sum of children_forecasts "
            "must have the same shape."
        )

    errors = np.abs(parent - children_sum)
    mean_error = float(np.mean(errors))
    max_error = float(np.max(errors))

    parent_scale = np.mean(np.abs(parent))
    if parent_scale == 0:
        coherence = 1.0 if mean_error == 0 else 0.0
    else:
        coherence = 1.0 - mean_error / parent_scale

    return {
        "mean_coherence_error": mean_error,
        "max_coherence_error": max_error,
        "coherence_score": coherence,
    }


# ──────────────────────────────────────────────
# TOY-EXAMPLE TESTS
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  metrics.py — toy-example tests")
    print("=" * 55)

    # ── Test 1: WMAPE ──────────────────────────────────────
    print("\n[1] WMAPE")

    actual_vals   = np.array([100, 200, 300, 400])
    perfect_fc    = np.array([100, 200, 300, 400])
    imperfect_fc  = np.array([110, 190, 320, 380])

    print(f"  Perfect forecast  → WMAPE = {wmape(actual_vals, perfect_fc):.4f}  (expect 0.0)")
    print(f"  Imperfect forecast→ WMAPE = {wmape(actual_vals, imperfect_fc):.4f}")

    # ── Test 2: Calibration Score ──────────────────────────
    print("\n[2] Calibration Score (90 % intervals)")

    np.random.seed(42)
    n = 200
    true_vals = np.random.randn(n) * 10 + 50   # mean=50, std=10

    # Well-calibrated: true 90 % interval for N(50,10)
    lower_good = true_vals - 1.645 * 10
    upper_good = true_vals + 1.645 * 10

    # Over-confident: too narrow
    lower_narrow = true_vals - 0.5 * 10
    upper_narrow = true_vals + 0.5 * 10

    res_good   = calibration_score(true_vals, lower_good,   upper_good)
    res_narrow = calibration_score(true_vals, lower_narrow, upper_narrow)

    print(f"  Good interval  → empirical={res_good['empirical_coverage']:.2f}, "
          f"score={res_good['calibration_score']:.4f}  (expect ≈1.0)")
    print(f"  Narrow interval→ empirical={res_narrow['empirical_coverage']:.2f}, "
          f"score={res_narrow['calibration_score']:.4f}  (expect <1.0)")

    # ── Test 3: Hierarchical Coherence Score ───────────────
    print("\n[3] Hierarchical Coherence Score")

    parent   = np.array([1000, 1200, 1100, 900], dtype=float)
    child_A  = np.array([ 400,  500,  450, 350], dtype=float)
    child_B  = np.array([ 600,  700,  650, 550], dtype=float)

    # Perfect: A + B = parent
    res_coherent = hierarchical_coherence_score(parent, [child_A, child_B])
    print(f"  Coherent   → score={res_coherent['coherence_score']:.4f}, "
          f"mean_error={res_coherent['mean_coherence_error']:.2f}  (expect 1.0 / 0.0)")

    # Incoherent: children don't sum to parent
    child_B_bad = child_B + 50          # adds 50 at every step → mismatch
    res_bad = hierarchical_coherence_score(parent, [child_A, child_B_bad])
    print(f"  Incoherent → score={res_bad['coherence_score']:.4f}, "
          f"mean_error={res_bad['mean_coherence_error']:.2f}  (expect <1.0 / 50.0)")

    print("\n  All toy tests completed successfully.\n")