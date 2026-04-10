"""
dashboard/components/model_comparison_chart.py
ForecastIQ — Four-model comparison chart.

Renders when model selector = "All Models".
Shows Prophet, LightGBM, N-BEATS, and Ensemble P50 lines on one chart.

Usage:
    from dashboard.components.model_comparison_chart import (
        render_model_comparison, make_dummy_model_forecasts
    )
    forecasts = make_dummy_model_forecasts()
    fig = render_model_comparison(forecasts)
    st.plotly_chart(fig, use_container_width=True)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import date, timedelta


# ── Model styling ─────────────────────────────────────────────────────────────

MODEL_STYLE = {
    "prophet":  {"color": "#F59E0B", "dash": "dot",    "width": 2.0, "label": "Prophet"},
    "lgb":      {"color": "#10B981", "dash": "dash",   "width": 2.0, "label": "LightGBM"},
    "nbeats":   {"color": "#8B5CF6", "dash": "dashdot","width": 2.0, "label": "N-BEATS"},
    "ensemble": {"color": "#2563EB", "dash": "solid",  "width": 2.8, "label": "Ensemble"},
}

# Render order — ensemble on top
MODEL_ORDER = ["prophet", "lgb", "nbeats", "ensemble"]


# ── Dummy data factory ────────────────────────────────────────────────────────

def make_dummy_model_forecasts(horizon_weeks: int = 12) -> dict:
    """
    Generate dummy forecast DataFrames for all 4 models.
    Each DataFrame has columns: forecast_date, p50

    Returns:
        {"prophet": df, "lgb": df, "nbeats": df, "ensemble": df}
    """
    np.random.seed(99)
    start = date(2016, 3, 28)
    dates = [start + timedelta(weeks=i) for i in range(horizon_weeks)]

    # Simulate realistic spread between models — ensemble sits in the middle
    base   = 4200 + np.linspace(0, 150, horizon_weeks)
    noise  = np.random.randn(horizon_weeks)

    forecasts = {
        "lgb":      pd.DataFrame({"forecast_date": dates, "p50": base + noise * 60  + 80}),
        "prophet":  pd.DataFrame({"forecast_date": dates, "p50": base + noise * 120 - 120}),
        "nbeats":   pd.DataFrame({"forecast_date": dates, "p50": base + noise * 90  + 30}),
        "ensemble": pd.DataFrame({"forecast_date": dates, "p50": base + noise * 50}),
    }
    # Clip negatives
    for df in forecasts.values():
        df["p50"] = np.clip(df["p50"], 0, None)

    return forecasts


# ── Main chart function ───────────────────────────────────────────────────────

def render_model_comparison(
    forecasts_by_model: dict,
    store_id: str = "CA_1",
    category: str = "FOODS",
    actuals_df: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Render four-model P50 comparison chart.

    Args:
        forecasts_by_model: Dict {"prophet": df, "lgb": df, "nbeats": df, "ensemble": df}
                            Each df must have columns [forecast_date, p50].
                            N-BEATS key is optional — omitted if training not complete.
        store_id:           For chart title.
        category:           For chart title.
        actuals_df:         Optional historical actuals DataFrame [date, sales].
                            Plotted as grey line before forecast start if provided.

    Returns:
        go.Figure — caller renders with st.plotly_chart(fig, use_container_width=True)
    """
    fig = go.Figure()

    # ── Historical actuals (optional) ─────────────────────────────────────
    if actuals_df is not None and len(actuals_df) > 0:
        fig.add_trace(go.Scatter(
            x=actuals_df["date"],
            y=actuals_df["sales"],
            name="Historical Actuals",
            line=dict(color="#6B7280", width=1.8),
            mode="lines",
            hovertemplate="<b>%{x}</b><br>Actuals: %{y:,.0f}<extra></extra>",
        ))

    # ── One line per model ────────────────────────────────────────────────
    available_models = [m for m in MODEL_ORDER if m in forecasts_by_model]

    if not available_models:
        fig.add_annotation(
            text="No model forecasts available.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14, color="#6B7280"),
        )
        return fig

    for model_key in available_models:
        df    = forecasts_by_model[model_key]
        style = MODEL_STYLE.get(model_key, {"color": "#94A3B8", "dash": "solid", "width": 2.0, "label": model_key.title()})

        fig.add_trace(go.Scatter(
            x=df["forecast_date"],
            y=df["p50"],
            name=style["label"],
            line=dict(
                color=style["color"],
                dash=style["dash"],
                width=style["width"],
            ),
            mode="lines",
            hovertemplate=f"<b>%{{x}}</b><br>{style['label']} P50: %{{y:,.0f}}<extra></extra>",
        ))

    # ── Forecast start marker ─────────────────────────────────────────────
    first_df = forecasts_by_model[available_models[0]]
    forecast_start_x = str(first_df["forecast_date"].iloc[0])

    fig.add_shape(
        type="line",
        x0=forecast_start_x, x1=forecast_start_x,
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="#D1D5DB", width=1, dash="dot"),
    )

    # ── Model count label ─────────────────────────────────────────────────
    n_models = len(available_models)
    missing  = [m for m in MODEL_ORDER if m not in forecasts_by_model]
    subtitle = f"{n_models} models" + (f" · {', '.join(missing)} not available" if missing else "")

    fig.update_layout(
        title=dict(
            text=f"{store_id} · {category} · Model Comparison — {subtitle}",
            font=dict(size=15, color="#111827"),
        ),
        xaxis_title="Week",
        yaxis_title="P50 Forecast (Weekly Sales Units)",
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            font=dict(size=12),
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=70, b=30),
        xaxis=dict(showgrid=True, gridcolor="#F3F4F6", tickformat="%b %d"),
        yaxis=dict(showgrid=True, gridcolor="#F3F4F6", rangemode="tozero"),
    )

    return fig


# ── WMAPE delta annotations (optional enhancement) ───────────────────────────

def add_wmape_annotations(fig: go.Figure, wmape_scores: dict) -> go.Figure:
    """
    Add WMAPE score labels to the legend area of a model comparison chart.
    Call after render_model_comparison() if backtest scores are available.

    Args:
        fig:           Figure returned by render_model_comparison()
        wmape_scores:  {"prophet": 0.31, "lgb": 0.18, "nbeats": 0.22, "ensemble": 0.16}

    Returns:
        Annotated go.Figure
    """
    y_pos = 0.98
    for model_key, wmape in wmape_scores.items():
        style = MODEL_STYLE.get(model_key, {"color": "#94A3B8", "label": model_key.title()})
        fig.add_annotation(
            xref="paper", yref="paper",
            x=1.01, y=y_pos,
            text=f"{style['label']}: WMAPE {wmape:.3f}",
            showarrow=False,
            font=dict(size=10, color=style["color"]),
            xanchor="left",
        )
        y_pos -= 0.07

    return fig