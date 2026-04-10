"""
dashboard/components/forecast_chart.py
ForecastIQ — Main Plotly forecast chart used across all modes.

Renders:
  - P10/P90 shaded confidence band (light blue, 40% opacity)
  - P50 forecast line (solid blue)
  - Historical actuals line (grey)
  - Safety stock line (dashed orange)
  - Optional promo period shading (light green)
  - Hover tooltip with all values

All dummy data built-in for Layer 1. Caller passes real DataFrames at Layer 7.
Usage:
    from dashboard.components.forecast_chart import render_forecast_chart, make_dummy_data
    forecast_df, actuals_df, safety_df = make_dummy_data()
    fig = render_forecast_chart(forecast_df, actuals_df, safety_df, active_signals=[])
    st.plotly_chart(fig, use_container_width=True)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import date, timedelta


# ── Dummy data factory ────────────────────────────────────────────────────────

def make_dummy_data(
    store_id: str = "CA_1",
    category: str = "FOODS",
    horizon_weeks: int = 12,
    history_weeks: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate dummy forecast, actuals, and safety stock DataFrames.
    Used for Layer 1 rendering and unit tests.

    Returns:
        (forecast_df, actuals_df, safety_stock_df)

    forecast_df columns:  forecast_date, p10, p50, p90
    actuals_df columns:   date, sales
    safety_stock_df cols: forecast_date, safety_stock
    """
    np.random.seed(42)
    forecast_start = date(2016, 3, 28)

    # Forecast
    forecast_dates = [forecast_start + timedelta(weeks=i) for i in range(horizon_weeks)]
    p50 = 4200 + np.cumsum(np.random.randn(horizon_weeks) * 80)
    spread = np.abs(np.random.randn(horizon_weeks) * 280 + 380)
    forecast_df = pd.DataFrame({
        "forecast_date": forecast_dates,
        "p10": np.clip(p50 - spread * 0.85, 0, None),
        "p50": p50,
        "p90": p50 + spread,
    })

    # Historical actuals
    actuals_dates = [forecast_start - timedelta(weeks=history_weeks - i) for i in range(history_weeks)]
    actuals_df = pd.DataFrame({
        "date":  actuals_dates,
        "sales": 3900 + np.cumsum(np.random.randn(history_weeks) * 60),
    })

    # Safety stock
    safety_stock_df = pd.DataFrame({
        "forecast_date": forecast_dates,
        "safety_stock":  forecast_df["p50"] * 0.12 + 180,
    })

    return forecast_df, actuals_df, safety_stock_df


# ── Main chart function ───────────────────────────────────────────────────────

def render_forecast_chart(
    forecast_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    safety_stock_df: pd.DataFrame,
    active_signals: list,
    promo_periods: list[dict] | None = None,
    title: str | None = None,
    store_id: str = "CA_1",
    category: str = "FOODS",
    model: str = "ensemble",
    agg_level: str = "Store",
) -> go.Figure:
    """
    Render the main ForecastIQ Plotly forecast chart.

    Args:
        forecast_df:      DataFrame with [forecast_date, p10, p50, p90]
        actuals_df:       DataFrame with [date, sales]
        safety_stock_df:  DataFrame with [forecast_date, safety_stock]
        active_signals:   List of active signal names (from session state).
                          Not used for rendering here — passed for consistency with SHAP chart.
        promo_periods:    Optional list of dicts: [{"start": date, "end": date, "label": str}]
                          Each dict shades that date range in light green.
        title:            Chart title. Auto-generated from store/category/model if None.
        store_id:         For dynamic title generation.
        category:         For dynamic title generation.
        model:            For dynamic title generation.
        agg_level:        For dynamic title generation.

    Returns:
        go.Figure — caller renders with st.plotly_chart(fig, use_container_width=True)
    """
    fig = go.Figure()

    # ── Promo shading (light green) — render first so it sits behind lines ──
    if promo_periods:
        for promo in promo_periods:
            fig.add_vrect(
                x0=str(promo["start"]),
                x1=str(promo["end"]),
                fillcolor="rgba(34,197,94,0.15)",
                layer="below",
                line_width=0,
                annotation_text=promo.get("label", "Promo"),
                annotation_position="top left",
                annotation=dict(font_size=11, font_color="#15803D"),
            )

    # ── Historical actuals (grey solid) ──────────────────────────────────
    if actuals_df is not None and len(actuals_df) > 0:
        fig.add_trace(go.Scatter(
            x=actuals_df["date"],
            y=actuals_df["sales"],
            name="Historical Actuals",
            line=dict(color="#6B7280", width=2),
            mode="lines",
            hovertemplate="<b>%{x}</b><br>Actuals: %{y:,.0f}<extra></extra>",
        ))

    # ── P10–P90 confidence band (light blue fill, 40% opacity) ───────────
    fig.add_trace(go.Scatter(
        x=list(forecast_df["forecast_date"]) + list(forecast_df["forecast_date"])[::-1],
        y=list(forecast_df["p90"]) + list(forecast_df["p10"])[::-1],
        fill="toself",
        fillcolor="rgba(59,130,246,0.12)",
        line=dict(color="rgba(255,255,255,0)"),
        name="P10–P90 Confidence Band",
        showlegend=True,
        hoverinfo="skip",
    ))

    # ── P10 boundary line (thin, faint blue) ─────────────────────────────
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p10"],
        name="P10",
        line=dict(color="rgba(59,130,246,0.4)", width=1, dash="dot"),
        mode="lines",
        showlegend=False,
        hoverinfo="skip",
    ))

    # ── P90 boundary line (thin, faint blue) ─────────────────────────────
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p90"],
        name="P90",
        line=dict(color="rgba(59,130,246,0.4)", width=1, dash="dot"),
        mode="lines",
        showlegend=False,
        hoverinfo="skip",
    ))

    # ── P50 forecast line (solid blue) ───────────────────────────────────
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p50"],
        name=f"P50 Forecast ({model.title()})",
        line=dict(color="#2563EB", width=2.5),
        mode="lines",
        customdata=np.stack([
            forecast_df["p10"].values,
            forecast_df["p90"].values,
            safety_stock_df["safety_stock"].values if safety_stock_df is not None else np.zeros(len(forecast_df)),
        ], axis=-1),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "P50: %{y:,.0f}<br>"
            "P10: %{customdata[0]:,.0f}<br>"
            "P90: %{customdata[1]:,.0f}<br>"
            "Safety Stock: %{customdata[2]:,.0f}"
            "<extra></extra>"
        ),
    ))

    # ── Safety stock line (dashed orange) ────────────────────────────────
    if safety_stock_df is not None and len(safety_stock_df) > 0:
        fig.add_trace(go.Scatter(
            x=safety_stock_df["forecast_date"],
            y=safety_stock_df["safety_stock"],
            name="Safety Stock",
            line=dict(color="#F97316", width=1.8, dash="dash"),
            mode="lines",
            hovertemplate="<b>%{x}</b><br>Safety Stock: %{y:,.0f}<extra></extra>",
        ))

    # ── Forecast start vertical marker ────────────────────────────────────
    forecast_start_x = forecast_df["forecast_date"].iloc[0]
    fig.add_shape(
        type="line",
        x0=str(forecast_start_x), x1=str(forecast_start_x),
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="#9CA3AF", width=1, dash="dot"),
    )
    fig.add_annotation(
        x=str(forecast_start_x), y=1,
        xref="x", yref="paper",
        text="Forecast Start",
        showarrow=False,
        font=dict(size=11, color="#6B7280"),
        xanchor="left", yanchor="bottom",
    )

    # ── Dynamic title ─────────────────────────────────────────────────────
    if title is None:
        title = f"{store_id} · {category} · {model.title()} Forecast"

    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#111827")),
        xaxis_title="Week",
        yaxis_title="Weekly Sales Units",
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            font=dict(size=12),
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        height=430,
        margin=dict(l=20, r=20, t=70, b=30),
        xaxis=dict(
            showgrid=True, gridcolor="#F3F4F6",
            tickformat="%b %d",
        ),
        yaxis=dict(
            showgrid=True, gridcolor="#F3F4F6",
            rangemode="tozero",
        ),
    )

    return fig