"""
ForecastIQ — Main Plotly forecast chart used across all modes.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import date, timedelta


def make_dummy_data(
    store_id: str = "CA_1",
    category: str = "FOODS",
    horizon_weeks: int = 12,
    history_weeks: int = 12,
) -> tuple:
    np.random.seed(42)
    forecast_start = date(2016, 3, 28)

    forecast_dates = [forecast_start + timedelta(weeks=i) for i in range(horizon_weeks)]
    p50 = 4200 + np.cumsum(np.random.randn(horizon_weeks) * 80)
    spread = np.abs(np.random.randn(horizon_weeks) * 280 + 380)
    forecast_df = pd.DataFrame({
        "forecast_date": forecast_dates,
        "p10": np.clip(p50 - spread * 0.85, 0, None),
        "p50": p50,
        "p90": p50 + spread,
    })

    actuals_dates = [forecast_start - timedelta(weeks=history_weeks - i) for i in range(history_weeks)]
    actuals_df = pd.DataFrame({
        "date": actuals_dates,
        "sales": 3900 + np.cumsum(np.random.randn(history_weeks) * 60),
    })

    safety_stock_df = pd.DataFrame({
        "forecast_date": forecast_dates,
        "safety_stock": forecast_df["p50"] * 0.12 + 180,
    })

    return forecast_df, actuals_df, safety_stock_df


def render_forecast_chart(
    forecast_df,
    actuals_df,
    safety_stock_df,
    active_signals: list,
    promo_periods=None,
    title: str = None,
    chart_title: str = None,   # alias used by demo_mode.py
    store_id: str = "CA_1",
    category: str = "FOODS",
    model: str = "ensemble",
    agg_level: str = "Store",
) -> go.Figure:
    """
    Render the main ForecastIQ Plotly forecast chart.
    Accepts both `title` and `chart_title` — chart_title takes precedence.
    Falls back to dummy data if forecast_df is None or empty.
    """
    # Resolve title — chart_title wins if provided
    resolved_title = chart_title or title

    # Fall back to dummy data if nothing passed
    if forecast_df is None or (hasattr(forecast_df, "empty") and forecast_df.empty):
        forecast_df, actuals_df, safety_stock_df = make_dummy_data(store_id, category)

    fig = go.Figure()

    # Promo shading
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

    # Historical actuals
    if actuals_df is not None and len(actuals_df) > 0:
        fig.add_trace(go.Scatter(
            x=actuals_df["date"],
            y=actuals_df["sales"],
            name="Historical Actuals",
            line=dict(color="#6B7280", width=2),
            mode="lines",
            hovertemplate="<b>%{x}</b><br>Actuals: %{y:,.0f}<extra></extra>",
        ))

    # P10–P90 band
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

    # P10 line
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p10"],
        name="P10",
        line=dict(color="rgba(59,130,246,0.4)", width=1, dash="dot"),
        mode="lines",
        showlegend=False,
        hoverinfo="skip",
    ))

    # P90 line
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p90"],
        name="P90",
        line=dict(color="rgba(59,130,246,0.4)", width=1, dash="dot"),
        mode="lines",
        showlegend=False,
        hoverinfo="skip",
    ))

    # P50 line
    safety_vals = (
        safety_stock_df["safety_stock"].values
        if safety_stock_df is not None and len(safety_stock_df) == len(forecast_df)
        else np.zeros(len(forecast_df))
    )
    fig.add_trace(go.Scatter(
        x=forecast_df["forecast_date"],
        y=forecast_df["p50"],
        name=f"P50 Forecast ({model.title()})",
        line=dict(color="#2563EB", width=2.5),
        mode="lines",
        customdata=np.stack([
            forecast_df["p10"].values,
            forecast_df["p90"].values,
            safety_vals,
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

    # Safety stock line
    if safety_stock_df is not None and len(safety_stock_df) > 0:
        fig.add_trace(go.Scatter(
            x=safety_stock_df["forecast_date"],
            y=safety_stock_df["safety_stock"],
            name="Safety Stock",
            line=dict(color="#F97316", width=1.8, dash="dash"),
            mode="lines",
            hovertemplate="<b>%{x}</b><br>Safety Stock: %{y:,.0f}<extra></extra>",
        ))

    # Forecast start marker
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

    if resolved_title is None:
        resolved_title = f"{store_id} · {category} · {model.title()} Forecast"

    fig.update_layout(
        title=dict(text=resolved_title, font=dict(size=16, color="#111827")),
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
        xaxis=dict(showgrid=True, gridcolor="#F3F4F6", tickformat="%b %d"),
        yaxis=dict(showgrid=True, gridcolor="#F3F4F6", rangemode="tozero"),
    )

    return fig


def render_dual_line_chart(
    baseline_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    label_baseline: str = "Baseline P50",
    label_scenario: str = "Scenario P50",
    chart_title: str = "Scenario Comparison",
    date_col: str = "forecast_date",
    baseline_color: str = "#2563EB",
    scenario_color: str = "#EF4444",
) -> go.Figure:
    """
    Render a dual-line comparison chart for scenario analysis.
    Used by scenario_tab.py and benchmarking_mode.py.
    """
    fig = go.Figure()

    # Baseline P10–P90 band
    if all(c in baseline_df.columns for c in ["p10", "p90"]):
        fig.add_trace(go.Scatter(
            x=list(baseline_df[date_col]) + list(baseline_df[date_col])[::-1],
            y=list(baseline_df["p90"]) + list(baseline_df["p10"])[::-1],
            fill="toself",
            fillcolor="rgba(37,99,235,0.08)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Baseline P10–P90",
            showlegend=True,
            hoverinfo="skip",
        ))

    # Baseline P50
    fig.add_trace(go.Scatter(
        x=baseline_df[date_col],
        y=baseline_df["p50"],
        name=label_baseline,
        line=dict(color=baseline_color, width=2.5),
        mode="lines",
        hovertemplate="<b>%{x}</b><br>" + label_baseline + ": %{y:,.0f}<extra></extra>",
    ))

    # Scenario P10–P90 band
    if all(c in scenario_df.columns for c in ["p10", "p90"]):
        fig.add_trace(go.Scatter(
            x=list(scenario_df[date_col]) + list(scenario_df[date_col])[::-1],
            y=list(scenario_df["p90"]) + list(scenario_df["p10"])[::-1],
            fill="toself",
            fillcolor="rgba(239,68,68,0.08)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Scenario P10–P90",
            showlegend=True,
            hoverinfo="skip",
        ))

    # Scenario P50
    fig.add_trace(go.Scatter(
        x=scenario_df[date_col],
        y=scenario_df["p50"],
        name=label_scenario,
        line=dict(color=scenario_color, width=2.5, dash="dash"),
        mode="lines",
        hovertemplate="<b>%{x}</b><br>" + label_scenario + ": %{y:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=16, color="#111827")),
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
        xaxis=dict(showgrid=True, gridcolor="#F3F4F6", tickformat="%b %d"),
        yaxis=dict(showgrid=True, gridcolor="#F3F4F6", rangemode="tozero"),
    )

    return fig