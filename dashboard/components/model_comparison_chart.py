"""
ForecastIQ — Model Comparison Chart
Four-line chart for Prophet / LightGBM / N-BEATS / Ensemble.
Rendered when user selects "All Models" in model selector.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

FONT_FAMILY = "'DM Sans', 'Inter', sans-serif"

MODEL_STYLES: dict[str, dict] = {
    "prophet":  dict(color="#8B5CF6", dash="dot",    name="Prophet"),
    "lgb":      dict(color="#F59E0B", dash="dashdot", name="LightGBM"),
    "nbeats":   dict(color="#10B981", dash="longdash",name="N-BEATS"),
    "ensemble": dict(color="#2563EB", dash="solid",   name="Ensemble"),
}


def _make_dummy_comparison() -> dict[str, pd.DataFrame]:
    """Return dummy DataFrames for all 4 models for Layer 1 rendering."""
    rng = pd.date_range("2016-04-18", periods=12, freq="W-MON")
    np.random.seed(99)
    base = 430.0
    result = {}
    offsets = {"prophet": -15, "lgb": 8, "nbeats": -5, "ensemble": 0}
    for model, offset in offsets.items():
        noise = np.cumsum(np.random.randn(12) * 9)
        p50 = (base + offset + noise).clip(min=0)
        result[model] = pd.DataFrame({"forecast_date": rng, "p50": p50})
    return result


def render_model_comparison(
    forecasts_by_model: dict[str, pd.DataFrame] | None = None,
    chart_title: str = "Model Comparison — P50 Forecast",
    date_col: str = "forecast_date",
) -> go.Figure:
    """
    Render a 4-line comparison chart.

    Parameters
    ----------
    forecasts_by_model : {"prophet": df, "lgb": df, "nbeats": df, "ensemble": df}
                         Each df must have [date_col, p50] columns.
    chart_title        : chart title string
    date_col           : date column name in each dataframe
    """
    if not forecasts_by_model:
        forecasts_by_model = _make_dummy_comparison()

    fig = go.Figure()

    # Draw ensemble last so it sits on top
    draw_order = [m for m in ["prophet", "lgb", "nbeats", "ensemble"] if m in forecasts_by_model]

    for model_key in draw_order:
        df = forecasts_by_model[model_key]
        if df is None or df.empty:
            continue
        style = MODEL_STYLES.get(model_key, dict(color="#6B7280", dash="solid", name=model_key))
        is_ensemble = model_key == "ensemble"

        fig.add_trace(go.Scatter(
            x=df[date_col],
            y=df["p50"],
            mode="lines+markers",
            name=style["name"],
            line=dict(
                color=style["color"],
                width=3 if is_ensemble else 1.8,
                dash=style["dash"],
            ),
            marker=dict(
                size=6 if is_ensemble else 4,
                color=style["color"],
                symbol="circle" if is_ensemble else "diamond",
            ),
            hovertemplate=f"{style['name']} P50: " + "%{y:.0f}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(
            text=chart_title,
            font=dict(size=15, family=FONT_FAMILY, color="#111827"),
            x=0,
            xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#374151"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=52, b=40),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#E5E7EB",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=11),
            linecolor="#E5E7EB",
        ),
        yaxis=dict(
            title="Units Sold (P50)",
            title_font=dict(size=11),
            showgrid=True,
            gridcolor="#F3F4F6",
            zeroline=False,
            tickfont=dict(size=11),
        ),
    )

    return fig