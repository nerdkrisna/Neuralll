"""
ForecastIQ — Scenario Simulator Tab
Embedded in Standard Mode Tab 2.
Four what-if scenarios with controls → dual-line chart + impact summary cards.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path resolution so src/ imports work when called from dashboard/ ──────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



try:
    from src.scenarios.simulator import (
        port_shutdown,
        competitor_promo,
        price_change,
        demand_shock,
    )
    _SIM_AVAILABLE = True
except ImportError:
    _SIM_AVAILABLE = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _risk_label(delta_pct: float) -> tuple[str, str]:
    """Return (label, colour) based on absolute demand delta."""
    abs_delta = abs(delta_pct)
    if abs_delta < 5:
        return "Low", "#16a34a"
    elif abs_delta < 15:
        return "Medium", "#d97706"
    else:
        return "High", "#dc2626"


def _impact_cards(baseline_df: pd.DataFrame, scenario_df: pd.DataFrame) -> None:
    """Render the three impact summary metric cards."""
    baseline_total = baseline_df["p50"].sum()
    scenario_total = scenario_df["p50"].sum()
    delta_pct = ((scenario_total - baseline_total) / baseline_total * 100) if baseline_total else 0
    risk, risk_color = _risk_label(delta_pct)

    # Safety stock change (rough estimate from interval width)
    if "p10" in baseline_df.columns and "p90" in baseline_df.columns:
        ss_baseline = ((baseline_df["p90"] - baseline_df["p10"]) / (2 * 1.645) * 1.645 * (2 ** 0.5)).sum()
        ss_scenario = ((scenario_df["p90"] - scenario_df["p10"]) / (2 * 1.645) * 1.645 * (2 ** 0.5)).sum()
        ss_delta = ss_scenario - ss_baseline
        ss_str = f"{ss_delta:+,.0f} units"
    else:
        ss_str = "N/A"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Baseline Total", f"{baseline_total:,.0f} units")
    with c2:
        st.metric("Scenario Total", f"{scenario_total:,.0f} units", delta=f"{delta_pct:+.1f}%")
    with c3:
        st.metric("Safety Stock Δ", ss_str)
    with c4:
        st.markdown(
            f"""<div style="
                background:{risk_color}18;
                border:1px solid {risk_color}55;
                border-radius:8px;
                padding:0.6rem 1rem;
                text-align:center;
            ">
            <p style="margin:0; font-size:0.7rem; color:#6b7280; font-weight:600;
                      text-transform:uppercase; letter-spacing:0.06em;">Risk Level</p>
            <p style="margin:0; font-size:1.5rem; font-weight:800;
                      color:{risk_color};">{risk}</p>
            </div>""",
            unsafe_allow_html=True,
        )


def _fallback_apply(baseline_df: pd.DataFrame, scenario_type: str, params: dict) -> pd.DataFrame:
    """
    Pure-math fallback when simulator.py is unavailable.
    Applies the same logic inline so the dashboard always works.
    """
    import numpy as np
    df = baseline_df.copy()

    if scenario_type == "Port / Logistics Shutdown":
        start = params["start_week"] - 1
        end = start + params["duration_weeks"]
        factor = 1 - params["severity_pct"] / 100
        mask = (df.index >= start) & (df.index < end)
        for col in ["p10", "p50", "p90"]:
            if col in df.columns:
                df.loc[mask, col] *= factor

    elif scenario_type == "Competitor Promotion":
        start = params["start_week"] - 1
        end = start + params["duration_weeks"]
        demand_change = -0.3 * (params["discount_pct"] / 100)
        mask = (df.index >= start) & (df.index < end)
        df.loc[mask, "p50"] = df.loc[mask, "p50"] * (1 + demand_change)
        # Post-promo bounce
        if end < len(df):
            df.loc[end, "p50"] = df.loc[end, "p50"] * 1.05
        df["p50"] = df["p50"].clip(lower=0)

    elif scenario_type == "Price Change":
        start = params["start_week"] - 1
        elasticity = -0.3
        pct = params["magnitude_pct"] / 100
        demand_change = elasticity * pct if params["direction"] == "increase" else -elasticity * pct
        if params["duration"] == "permanent":
            mask = df.index >= start
        else:
            mask = (df.index >= start) & (df.index < start + 4)
        df.loc[mask, "p50"] = df.loc[mask, "p50"] * (1 + demand_change)
        df["p50"] = df["p50"].clip(lower=0)

    elif scenario_type == "Demand Shock":
        start = params["start_week"] - 1
        dur_map = {"1 week": 1, "2 weeks": 2, "8 weeks (sustained)": 8}
        duration = dur_map.get(params["duration_weeks"], 1)
        end = start + duration
        mag = params["magnitude"] / 100
        factor = (1 + mag) if params["direction"] == "spike" else (1 - mag)
        mask = (df.index >= start) & (df.index < end)
        for col in ["p10", "p50", "p90"]:
            if col in df.columns:
                df.loc[mask, col] *= factor
        # Widen interval during shock
        if "p10" in df.columns and "p90" in df.columns:
            df.loc[mask, "p10"] *= 0.85
            df.loc[mask, "p90"] *= 1.15

    # Enforce P10 ≤ P50 ≤ P90
    for col in ["p10", "p50", "p90"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    if all(c in df.columns for c in ["p10", "p50", "p90"]):
        df["p50"] = df["p50"].clip(lower=df["p10"])
        df["p90"] = df["p90"].clip(lower=df["p50"])

    return df


# ── Main render function ───────────────────────────────────────────────────────

def render_scenario_tab(baseline_df: pd.DataFrame, date_col: str = "forecast_date") -> None:
    """
    Render the full scenario simulator UI.

    Parameters
    ----------
    baseline_df : the current forecast DataFrame (from DuckDB or dummy)
                  must have columns [date_col, p50] and ideally [p10, p90]
    date_col    : name of the date column
    """
    st.markdown("### 🔀 What-If Scenario Simulator")
    st.caption(
        "Simulate supply chain disruptions, competitor actions, or demand shocks "
        "against the current forecast. No model retraining — applied analytically."
    )

    # ── Scenario type selector ────────────────────────────────────────────────
    scenario_types = [
        "Port / Logistics Shutdown",
        "Competitor Promotion",
        "Price Change",
        "Demand Shock",
    ]
    scenario_type = st.selectbox(
        "Scenario Type",
        scenario_types,
        index=scenario_types.index(
            st.session_state.get("scenario_type", "Port / Logistics Shutdown")
        ),
        key="scenario_type_select",
    )
    st.session_state["scenario_type"] = scenario_type

    st.markdown("---")

    # ── Per-scenario controls ─────────────────────────────────────────────────
    params: dict = {}
    n_weeks = len(baseline_df) if baseline_df is not None and not baseline_df.empty else 12

    if scenario_type == "Port / Logistics Shutdown":
        col1, col2, col3 = st.columns(3)
        with col1:
            params["start_week"] = st.slider("Start Week", 1, n_weeks, 1, key="sc_start_1")
        with col2:
            params["duration_weeks"] = st.slider("Duration (weeks)", 1, 8, 3, key="sc_dur_1")
        with col3:
            params["severity_pct"] = st.slider("Severity (%)", 0, 100, 35, key="sc_sev_1",
                                                help="Supply reduction percentage.")
        st.caption(
            f"Simulates a {params['severity_pct']}% supply reduction starting week "
            f"{params['start_week']} for {params['duration_weeks']} week(s)."
        )

    elif scenario_type == "Competitor Promotion":
        col1, col2, col3 = st.columns(3)
        with col1:
            params["start_week"] = st.slider("Start Week", 1, n_weeks, 1, key="sc_start_2")
        with col2:
            params["duration_weeks"] = st.slider("Duration (weeks)", 1, 8, 2, key="sc_dur_2")
        with col3:
            params["discount_pct"] = st.slider("Competitor Discount (%)", 0, 50, 20, key="sc_disc_2",
                                                help="Cross-price elasticity = −0.3")
        st.caption(
            "A competitor offering a deeper discount pulls demand away. "
            "Includes a small post-promo bounce (deferred demand returns)."
        )

    elif scenario_type == "Price Change":
        col1, col2 = st.columns(2)
        with col1:
            params["start_week"] = st.slider("Start Week", 1, n_weeks, 1, key="sc_start_3")
            params["magnitude_pct"] = st.slider("Magnitude (%)", 0, 50, 10, key="sc_mag_3")
        with col2:
            params["direction"] = st.radio(
                "Direction", ["increase", "decrease"],
                format_func=str.capitalize, key="sc_dir_3", horizontal=True,
            )
            params["duration"] = st.radio(
                "Duration", ["permanent", "4-week temporary"],
                key="sc_dur_3", horizontal=True,
            )
        st.caption("Own-price elasticity = −0.3. Price increase → demand decrease.")

    elif scenario_type == "Demand Shock":
        col1, col2 = st.columns(2)
        with col1:
            params["start_week"] = st.slider("Start Week", 1, n_weeks, 1, key="sc_start_4")
            params["magnitude"] = st.slider("Magnitude (%)", 0, 100, 30, key="sc_mag_4",
                                            help="Direct demand multiplier.")
        with col2:
            params["direction"] = st.radio(
                "Direction", ["spike", "drop"],
                format_func=str.capitalize, key="sc_dir_4", horizontal=True,
            )
            params["duration_weeks"] = st.radio(
                "Duration", ["1 week", "2 weeks", "8 weeks (sustained)"],
                key="sc_dur_4",
            )
        st.caption("Confidence interval widens during shock weeks (P10 × 0.85, P90 × 1.15).")

    # ── Run button ────────────────────────────────────────────────────────────
    st.markdown("")
    run_col, clear_col = st.columns([1, 5])
    with run_col:
        run_clicked = st.button("▶  Run Scenario", type="primary", use_container_width=True)
    with clear_col:
        if st.button("✕  Clear", use_container_width=False):
            st.session_state["scenario_result"] = None
            st.session_state["scenario_baseline"] = None
            st.rerun()

    if run_clicked and baseline_df is not None and not baseline_df.empty:
        with st.spinner("Computing scenario…"):
            # Reset index so integer-based masking works correctly
            bl = baseline_df.reset_index(drop=True)
            try:
                if _SIM_AVAILABLE:
                    sim_fn_map = {
                        "Port / Logistics Shutdown": lambda df: port_shutdown(
                            df, params["start_week"], params["duration_weeks"],
                            params["severity_pct"] / 100,
                        ),
                        "Competitor Promotion": lambda df: competitor_promo(
                            df, params["start_week"], params["duration_weeks"],
                            params["discount_pct"],
                        ),
                        "Price Change": lambda df: price_change(
                            df, params["start_week"], params["magnitude_pct"],
                            params["direction"], params["duration"],
                        ),
                        "Demand Shock": lambda df: demand_shock(
                            df, params["start_week"], params["magnitude"],
                            params["direction"], params["duration_weeks"],
                        ),
                    }
                    scenario_result = sim_fn_map[scenario_type](bl)
                else:
                    scenario_result = _fallback_apply(bl, scenario_type, params)

                st.session_state["scenario_result"] = scenario_result
                st.session_state["scenario_baseline"] = bl
            except Exception as e:
                st.error(f"Scenario computation failed: {e}")

    # ── Results ───────────────────────────────────────────────────────────────
    if (
        st.session_state.get("scenario_result") is not None
        and st.session_state.get("scenario_baseline") is not None
    ):
        bl = st.session_state["scenario_baseline"]
        sc = st.session_state["scenario_result"]

        st.markdown("#### Scenario Results")
        _impact_cards(bl, sc)

        fig = render_dual_line_chart(
            baseline_df=bl,
            scenario_df=sc,
            label_baseline="Baseline P50",
            label_scenario=f"{scenario_type} P50",
            chart_title=f"Impact: {scenario_type}",
            date_col=date_col,
            scenario_color="#EF4444",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif baseline_df is None or baseline_df.empty:
        st.info("Load a forecast first — select a store and category in the sidebar, then switch to Standard Mode.")