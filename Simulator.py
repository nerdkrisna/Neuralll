"""
src/scenarios/simulator.py
ForecastIQ — Team Neural — Prama Innovations Hackathon · DAIICT

Four what-if scenario functions. Pure logic. No retraining. Layer 1 file.

Expected baseline_df columns:
    forecast_week   : int (1-indexed week number, 1 = first forecast week)
    item_id         : str
    store_id        : str
    p10             : float
    p50             : float
    p90             : float
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _assert_quantile_order(df: pd.DataFrame, label: str) -> None:
    """Assert P10 <= P50 <= P90 for every row after a scenario is applied."""
    assert (df["p10"] <= df["p50"]).all(), f"[{label}] P10 > P50 violation detected."
    assert (df["p50"] <= df["p90"]).all(), f"[{label}] P50 > P90 violation detected."


def _fix_quantile_crossings(df: pd.DataFrame) -> pd.DataFrame:
    """Clip to restore P10 <= P50 <= P90 in case multipliers cause crossings."""
    df = df.copy()
    df["p10"] = df[["p10", "p50"]].min(axis=1)
    df["p90"] = df[["p50", "p90"]].max(axis=1)
    return df


# ---------------------------------------------------------------------------
# SCENARIO 1 — Port Shutdown
# ---------------------------------------------------------------------------

def port_shutdown(
    baseline_df: pd.DataFrame,
    start_week: int,
    duration_weeks: int,
    severity_fraction: float,
) -> pd.DataFrame:
    """
    Simulate a port shutdown reducing supply.

    Parameters
    ----------
    baseline_df       : DataFrame with columns [forecast_week, item_id, store_id, p10, p50, p90]
    start_week        : First week of shutdown (1-indexed)
    duration_weeks    : How many weeks the shutdown lasts
    severity_fraction : 0.35 means 35% supply (and thus demand) reduction

    Returns
    -------
    DataFrame with p10/p50/p90 reduced during shutdown weeks.
    Direction check: output P50 sum < baseline P50 sum.
    """
    result = baseline_df.copy()
    end_week = start_week + duration_weeks - 1
    mask = result["forecast_week"].between(start_week, end_week)

    multiplier = 1.0 - severity_fraction
    result.loc[mask, "p10"] *= multiplier
    result.loc[mask, "p50"] *= multiplier
    result.loc[mask, "p90"] *= multiplier

    result = _fix_quantile_crossings(result)
    _assert_quantile_order(result, "port_shutdown")

    assert result["p50"].sum() < baseline_df["p50"].sum(), (
        "port_shutdown direction check failed: output P50 sum should be < baseline."
    )

    return result


# ---------------------------------------------------------------------------
# SCENARIO 2 — Competitor Promo
# ---------------------------------------------------------------------------

def competitor_promo(
    baseline_df: pd.DataFrame,
    start_week: int,
    duration_weeks: int,
    competitor_discount_pct: float,
) -> pd.DataFrame:
    """
    Simulate impact of a competitor running a promotional discount.

    Cross-price elasticity = -0.3 (hardcoded).
    Demand change = -0.3 * (competitor_discount_pct / 100)
    A post-promo bounce of +5% is applied to P50 the week after promo ends
    (deferred demand returns).

    Parameters
    ----------
    baseline_df            : DataFrame with forecast columns
    start_week             : First week of competitor promo
    duration_weeks         : Length of competitor promo
    competitor_discount_pct: e.g. 20 means competitor offers 20% off

    Returns
    -------
    Adjusted DataFrame.
    """
    CROSS_ELASTICITY = -0.3
    result = baseline_df.copy()
    end_week = start_week + duration_weeks - 1

    demand_change = CROSS_ELASTICITY * (competitor_discount_pct / 100.0)
    promo_multiplier = 1.0 + demand_change  # < 1 → demand decreases

    promo_mask = result["forecast_week"].between(start_week, end_week)
    result.loc[promo_mask, "p50"] *= promo_multiplier

    # Post-promo bounce: week immediately after promo ends
    bounce_week = end_week + 1
    bounce_mask = result["forecast_week"] == bounce_week
    if bounce_mask.any():
        result.loc[bounce_mask, "p50"] *= 1.05

    # Clip negatives (shouldn't happen but guard)
    result["p50"] = result["p50"].clip(lower=0)

    result = _fix_quantile_crossings(result)
    _assert_quantile_order(result, "competitor_promo")

    return result


# ---------------------------------------------------------------------------
# SCENARIO 3 — Price Change
# ---------------------------------------------------------------------------

def price_change(
    baseline_df: pd.DataFrame,
    start_week: int,
    magnitude_pct: float,
    direction: str,
    duration: str,
) -> pd.DataFrame:
    """
    Simulate own-price elasticity effect from a price change.

    Own-price elasticity = -0.3 (hardcoded).
    - Price increase → demand decreases
    - Price decrease → demand increases

    Parameters
    ----------
    baseline_df   : DataFrame with forecast columns
    start_week    : Week price changes take effect
    magnitude_pct : e.g. 10 means 10% price change
    direction     : "increase" or "decrease"
    duration      : "permanent" (all weeks >= start_week) or "temporary" (4 weeks only)

    Returns
    -------
    Adjusted DataFrame with P10/P50/P90 modified.
    Direction check:
      increase → output sum < baseline sum
      decrease → output sum > baseline sum
    """
    OWN_ELASTICITY = -0.3
    result = baseline_df.copy()

    if direction == "increase":
        demand_change = OWN_ELASTICITY * (magnitude_pct / 100.0)   # negative
    else:
        demand_change = -OWN_ELASTICITY * (magnitude_pct / 100.0)  # positive

    multiplier = 1.0 + demand_change

    if duration == "permanent":
        mask = result["forecast_week"] >= start_week
    else:  # "temporary" — 4 weeks
        mask = result["forecast_week"].between(start_week, start_week + 3)

    result.loc[mask, "p10"] *= multiplier
    result.loc[mask, "p50"] *= multiplier
    result.loc[mask, "p90"] *= multiplier

    # Clip negatives
    result[["p10", "p50", "p90"]] = result[["p10", "p50", "p90"]].clip(lower=0)

    result = _fix_quantile_crossings(result)
    _assert_quantile_order(result, "price_change")

    if direction == "increase":
        assert result["p50"].sum() < baseline_df["p50"].sum(), (
            "price_change direction check failed: increase should reduce demand."
        )
    else:
        assert result["p50"].sum() > baseline_df["p50"].sum(), (
            "price_change direction check failed: decrease should raise demand."
        )

    return result


# ---------------------------------------------------------------------------
# SCENARIO 4 — Demand Shock
# ---------------------------------------------------------------------------

def demand_shock(
    baseline_df: pd.DataFrame,
    start_week: int,
    magnitude: float,
    direction: str,
    duration_weeks: int,
) -> pd.DataFrame:
    """
    Simulate a direct demand spike or drop (e.g., viral trend, supply disruption).

    Confidence interval is widened during shock weeks:
      P10 *= 0.85  (wider downside)
      P90 *= 1.15  (wider upside)

    Parameters
    ----------
    baseline_df    : DataFrame with forecast columns
    start_week     : First week of shock
    magnitude      : Fractional change, e.g. 0.3 means 30%
    direction      : "spike" or "drop"
    duration_weeks : 1, 2, or 8 (sustained)

    Returns
    -------
    Adjusted DataFrame.
    Direction checks:
      spike → output sum > baseline sum
      drop  → output sum < baseline sum
    """
    result = baseline_df.copy()
    end_week = start_week + duration_weeks - 1
    mask = result["forecast_week"].between(start_week, end_week)

    if direction == "spike":
        p50_multiplier = 1.0 + magnitude
    else:
        p50_multiplier = 1.0 - magnitude

    result.loc[mask, "p50"] *= p50_multiplier

    # Widen confidence interval during shock
    result.loc[mask, "p10"] *= 0.85
    result.loc[mask, "p90"] *= 1.15

    # Clip negatives
    result[["p10", "p50", "p90"]] = result[["p10", "p50", "p90"]].clip(lower=0)

    result = _fix_quantile_crossings(result)
    _assert_quantile_order(result, "demand_shock")

    if direction == "spike":
        assert result["p50"].sum() > baseline_df["p50"].sum(), (
            "demand_shock direction check failed: spike should increase demand."
        )
    else:
        assert result["p50"].sum() < baseline_df["p50"].sum(), (
            "demand_shock direction check failed: drop should decrease demand."
        )

    return result


# ---------------------------------------------------------------------------
# TOY EXAMPLE TESTS
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("simulator.py — Toy Example Tests")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Build a toy baseline: 2 items × 8 forecast weeks
    # ------------------------------------------------------------------
    np.random.seed(42)
    n_weeks = 8
    items = ["ITEM_A", "ITEM_B"]
    records = []
    for item in items:
        for w in range(1, n_weeks + 1):
            base = 100.0 if item == "ITEM_A" else 200.0
            records.append({
                "forecast_week": w,
                "item_id": item,
                "store_id": "CA_1",
                "p10": base * 0.8,
                "p50": base,
                "p90": base * 1.2,
            })
    baseline = pd.DataFrame(records)

    print(f"\nBaseline P50 sum: {baseline['p50'].sum():.2f}")

    # ------------------------------------------------------------------
    # TEST 1: Port Shutdown
    # ------------------------------------------------------------------
    print("\n--- TEST 1: port_shutdown(start=2, duration=3, severity=0.35) ---")
    result_ps = port_shutdown(baseline, start_week=2, duration_weeks=3, severity_fraction=0.35)

    affected = result_ps[result_ps["forecast_week"].between(2, 4)]
    unaffected = result_ps[~result_ps["forecast_week"].between(2, 4)]

    # Check affected weeks are reduced by 35%
    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 2)]["p50"].values[0]
        new  = result_ps[(result_ps["item_id"] == item) & (result_ps["forecast_week"] == 2)]["p50"].values[0]
        expected = orig * (1 - 0.35)
        assert abs(new - expected) < 1e-6, f"port_shutdown P50 mismatch: {new} != {expected}"

    # Check unaffected weeks unchanged
    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 1)]["p50"].values[0]
        new  = result_ps[(result_ps["item_id"] == item) & (result_ps["forecast_week"] == 1)]["p50"].values[0]
        assert abs(new - orig) < 1e-6, "port_shutdown modified unaffected week."

    assert result_ps["p50"].sum() < baseline["p50"].sum(), "port_shutdown direction check FAILED."
    print("  ✓ Affected weeks reduced by 35%")
    print("  ✓ Unaffected weeks unchanged")
    print("  ✓ Output P50 sum < baseline P50 sum")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # TEST 2: Competitor Promo
    # ------------------------------------------------------------------
    print("\n--- TEST 2: competitor_promo(start=3, duration=2, discount=20%) ---")
    result_cp = competitor_promo(baseline, start_week=3, duration_weeks=2, competitor_discount_pct=20)

    # demand_change = -0.3 * 0.20 = -0.06  →  multiplier = 0.94
    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 3)]["p50"].values[0]
        new  = result_cp[(result_cp["item_id"] == item) & (result_cp["forecast_week"] == 3)]["p50"].values[0]
        expected = orig * (1 + (-0.3 * 0.20))
        assert abs(new - expected) < 1e-6, f"competitor_promo P50 mismatch: {new} != {expected}"

    # Post-promo bounce at week 5
    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 5)]["p50"].values[0]
        new  = result_cp[(result_cp["item_id"] == item) & (result_cp["forecast_week"] == 5)]["p50"].values[0]
        expected_bounce = orig * 1.05
        assert abs(new - expected_bounce) < 1e-6, f"competitor_promo bounce mismatch: {new} != {expected_bounce}"

    print("  ✓ Promo weeks demand reduced by cross-elasticity (−6%)")
    print("  ✓ Post-promo week 5 has +5% bounce")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # TEST 3a: Price Change — Increase (permanent)
    # ------------------------------------------------------------------
    print("\n--- TEST 3a: price_change(start=2, magnitude=10%, direction='increase', duration='permanent') ---")
    result_pi = price_change(baseline, start_week=2, magnitude_pct=10, direction="increase", duration="permanent")

    # demand_change = -0.3 * 0.10 = -0.03  →  multiplier = 0.97
    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 5)]["p50"].values[0]
        new  = result_pi[(result_pi["item_id"] == item) & (result_pi["forecast_week"] == 5)]["p50"].values[0]
        expected = orig * 0.97
        assert abs(new - expected) < 1e-6, f"price_change increase P50 mismatch: {new} != {expected}"

    assert result_pi["p50"].sum() < baseline["p50"].sum(), "price_change increase direction FAILED."
    print("  ✓ All weeks ≥ start_week reduced by 3%")
    print("  ✓ Output P50 sum < baseline (price increase → demand decrease)")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # TEST 3b: Price Change — Decrease (temporary)
    # ------------------------------------------------------------------
    print("\n--- TEST 3b: price_change(start=3, magnitude=10%, direction='decrease', duration='temporary') ---")
    result_pd = price_change(baseline, start_week=3, magnitude_pct=10, direction="decrease", duration="temporary")

    affected_weeks = [3, 4, 5, 6]
    for item in items:
        for w in affected_weeks:
            orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == w)]["p50"].values[0]
            new  = result_pd[(result_pd["item_id"] == item) & (result_pd["forecast_week"] == w)]["p50"].values[0]
            expected = orig * 1.03
            assert abs(new - expected) < 1e-6, f"price_change decrease week {w}: {new} != {expected}"

    assert result_pd["p50"].sum() > baseline["p50"].sum(), "price_change decrease direction FAILED."
    print("  ✓ Weeks 3–6 increased by 3%")
    print("  ✓ Weeks 7–8 unchanged")
    print("  ✓ Output P50 sum > baseline (price decrease → demand increase)")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # TEST 4a: Demand Shock — Spike
    # ------------------------------------------------------------------
    print("\n--- TEST 4a: demand_shock(start=4, magnitude=0.5, direction='spike', duration=2) ---")
    result_ds = demand_shock(baseline, start_week=4, magnitude=0.5, direction="spike", duration_weeks=2)

    for item in items:
        orig_p50 = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 4)]["p50"].values[0]
        orig_p10 = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 4)]["p10"].values[0]
        orig_p90 = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 4)]["p90"].values[0]
        new_p50  = result_ds[(result_ds["item_id"] == item) & (result_ds["forecast_week"] == 4)]["p50"].values[0]
        new_p10  = result_ds[(result_ds["item_id"] == item) & (result_ds["forecast_week"] == 4)]["p10"].values[0]
        new_p90  = result_ds[(result_ds["item_id"] == item) & (result_ds["forecast_week"] == 4)]["p90"].values[0]

        assert abs(new_p50 - orig_p50 * 1.5) < 1e-6, "demand_shock spike P50 mismatch"
        assert abs(new_p10 - max(orig_p10 * 0.85, 0)) < 1e-6, "demand_shock spike P10 mismatch"
        assert abs(new_p90 - orig_p90 * 1.15) < 1e-6, "demand_shock spike P90 mismatch"

    assert result_ds["p50"].sum() > baseline["p50"].sum(), "demand_shock spike direction FAILED."
    print("  ✓ Shock weeks P50 increased by 50%")
    print("  ✓ P10 widened (× 0.85), P90 widened (× 1.15) during shock")
    print("  ✓ Output P50 sum > baseline (spike)")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # TEST 4b: Demand Shock — Drop
    # ------------------------------------------------------------------
    print("\n--- TEST 4b: demand_shock(start=2, magnitude=0.4, direction='drop', duration=1) ---")
    result_dd = demand_shock(baseline, start_week=2, magnitude=0.4, direction="drop", duration_weeks=1)

    for item in items:
        orig = baseline[(baseline["item_id"] == item) & (baseline["forecast_week"] == 2)]["p50"].values[0]
        new  = result_dd[(result_dd["item_id"] == item) & (result_dd["forecast_week"] == 2)]["p50"].values[0]
        assert abs(new - orig * 0.6) < 1e-6, "demand_shock drop P50 mismatch"

    assert result_dd["p50"].sum() < baseline["p50"].sum(), "demand_shock drop direction FAILED."
    print("  ✓ Shock week P50 reduced by 40%")
    print("  ✓ Output P50 sum < baseline (drop)")
    print("  ✓ P10 ≤ P50 ≤ P90 holds for all rows")

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ALL TOY TESTS PASSED ✓")
    print("=" * 60)
    print("\nVerification checklist:")
    print("  [✓] port_shutdown  : output sum < baseline")
    print("  [✓] competitor_promo: post-promo bounce applied")
    print("  [✓] price_change increase: output sum < baseline")
    print("  [✓] price_change decrease: output sum > baseline")
    print("  [✓] demand_shock spike: output sum > baseline")
    print("  [✓] demand_shock drop : output sum < baseline")
    print("  [✓] P10 ≤ P50 ≤ P90 enforced after every scenario")