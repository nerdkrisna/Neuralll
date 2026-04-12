"""
dashboard/modes/demo_mode.py
ForecastIQ — Zero-interaction demo mode.
Pre-loads CA_1 FOODS ensemble forecast with hardcoded dummy data (Layer 1).
Swap dummy DataFrames for real DuckDB queries at Layer 7.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import date, timedelta


# ── Dummy data (Layer 1) ─────────────────────────────────────────────────────
# Replace these with DuckDB queries at Layer 7:
#   SELECT * FROM forecasts
#   WHERE store_id='CA_1' AND cat_id='FOODS' AND model='ensemble'
#   ORDER BY forecast_date

def _make_dummy_forecast() -> pd.DataFrame:
    """12-week ahead forecast with P10/P50/P90 + safety stock."""
    start = date(2016, 3, 28)
    weeks = [start + timedelta(weeks=i) for i in range(12)]
    np.random.seed(42)
    p50 = 4200 + np.cumsum(np.random.randn(12) * 80)
    spread = np.abs(np.random.randn(12) * 300 + 400)
    return pd.DataFrame({
        "forecast_date":  weeks,
        "p10":            np.clip(p50 - spread * 0.8, 0, None),
        "p50":            p50,
        "p90":            p50 + spread,
        "safety_stock":   p50 * 0.12 + 200,
    })


def _make_dummy_actuals() -> pd.DataFrame:
    """Last 12 weeks of historical actuals before forecast start."""
    start = date(2016, 1, 4)
    weeks = [start + timedelta(weeks=i) for i in range(12)]
    np.random.seed(7)
    return pd.DataFrame({
        "date":  weeks,
        "sales": 4000 + np.cumsum(np.random.randn(12) * 60),
    })


def _make_dummy_metrics() -> dict:
    """Hardcoded metric card values — replace with DuckDB backtest_results at Layer 7."""
    return {
        "wmape":       0.198,   # target 0.16–0.24
        "calibration": 0.812,   # target ~0.8
        "coherence":   0.00043, # target <0.001
    }


# ── Chart ────────────────────────────────────────────────────────────────────

def _build_forecast_chart(forecast_df: pd.DataFrame, actuals_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    # Historical actuals (grey solid)
    fig.add_trace(go.Scatter(
        x=actuals_df["date"], y=actuals_df["sales"],
        name="Historical Actuals",
        line=dict(color="#6B7280", width=2),
        mode="lines",
    ))

    # P10–P90 confidence band (light blue fill)
    fig.add_trace(go.Scatter(
        x=list(forecast_df["forecast_date"]) + list(forecast_df["forecast_date"])[::-1],
        y=list(forecast_df["p90"]) + list(forecast_df["p10"])[::-1],
        fill="toself",
        fillcolor="rgba(59,130,246,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="P10–P90 Band",
        showlegend=True,
        hoverinfo="skip",
    ))

    # P50 forecast (blue solid)
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"], y=forecast_df["p50"],
        name="P50 Forecast (Ensemble)",
        line=dict(color="#2563EB", width=2.5),
        mode="lines",
        customdata=np.stack([forecast_df["p10"], forecast_df["p90"], forecast_df["safety_stock"]], axis=-1),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "P50: %{y:.0f}<br>"
            "P10: %{customdata[0]:.0f}<br>"
            "P90: %{customdata[1]:.0f}<br>"
            "Safety Stock: %{customdata[2]:.0f}<extra></extra>"
        ),
    ))

    # Safety stock line (dashed orange)
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"], y=forecast_df["safety_stock"],
        name="Safety Stock",
        line=dict(color="#F97316", width=1.8, dash="dash"),
        mode="lines",
    ))

    # Vertical line at forecast start
    import datetime
    forecast_start = forecast_df["forecast_date"].iloc[0]
    if isinstance(forecast_start, datetime.date):
        forecast_start = str(forecast_start)
    fig.add_vrect(
        x0=forecast_start, x1=forecast_start,
        line_width=1, line_dash="dot", line_color="#9CA3AF",
    )

    fig.update_layout(
        title="CA_1 · FOODS · Ensemble Forecast — 12 Weeks Ahead",
        xaxis_title="Week",
        yaxis_title="Weekly Sales Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
        yaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
    )
    return fig


# ── Main render ──────────────────────────────────────────────────────────────

def render() -> None:
    """Entry point called by app.py when active_mode == 'Demo'."""

    st.title("🏪 ForecastIQ — Demo Mode")
    st.caption("CA_1 · FOODS · Ensemble · 12-week forecast  |  Hardcoded demo data")

    # Mode switch buttons
    col_a, col_b, _ = st.columns([2, 2, 4])
    with col_a:
        if st.button("⚡ Standard Mode", use_container_width=True, type="secondary"):
            st.session_state["active_mode"] = "Standard"
            st.rerun()
    with col_b:
        if st.button("📊 Benchmarking Mode", use_container_width=True, type="secondary"):
            st.session_state["active_mode"] = "Benchmarking"
            st.rerun()

    st.divider()

    # ── Forecast chart ────────────────────────────────────────────────────
    forecast_df = _make_dummy_forecast()
    actuals_df  = _make_dummy_actuals()
    fig = _build_forecast_chart(forecast_df, actuals_df)
    st.plotly_chart(fig, use_container_width=True)

    # ── Metric cards ──────────────────────────────────────────────────────
    metrics = _make_dummy_metrics()
    st.subheader("Model Performance")
    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            label="WMAPE",
            value=f"{metrics['wmape']:.3f}",
            delta="Target: 0.16–0.24",
            delta_color="off",
            help="Weighted Mean Absolute Percentage Error across all SKU-location pairs",
        )
    with m2:
        st.metric(
            label="Calibration Score",
            value=f"{metrics['calibration']:.3f}",
            delta="Target: ~0.800",
            delta_color="off",
            help="% of actuals falling inside P10–P90 interval (target = 80%)",
        )
    with m3:
        st.metric(
            label="Hierarchical Coherence",
            value=f"{metrics['coherence']:.5f}",
            delta="Target: < 0.001",
            delta_color="off",
            help="Mean absolute % deviation from coherence after MinT reconciliation",
        )

    st.divider()
    st.info(
        "**Demo Mode** shows hardcoded data. Switch to **Standard Mode** for live DuckDB queries "
        "and interactive controls, or **Benchmarking Mode** to upload promo/competitor CSVs.",
        icon="ℹ️",
    )