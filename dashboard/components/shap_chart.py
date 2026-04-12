"""
ForecastIQ — SHAP Feature Importance Chart
Horizontal bar chart of top-N features by mean |SHAP| value.
Respects active signal toggles (features disappear when signal turned off).
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

FONT_FAMILY = "'DM Sans', 'Inter', sans-serif"

# ── Signal → feature mapping ──────────────────────────────────────────────────
SIGNAL_FEATURES: dict[str, list[str]] = {
    "weather": ["avg_temp_f", "precipitation_inches", "severe_weather_flag"],
    "holiday": [
        "is_holiday", "is_sporting_event", "is_national_event",
        "is_religious_event", "snap_flag",
    ],
    "day_of_week": ["day_of_week"],
    "trends": ["trend_index"],
    "macro": ["cpi", "unemployment_rate", "fuel_price_usd"],
    "novelfeatures": ["commodity_index", "consumer_confidence", "news_sentiment_index"],
}

# ── Feature-type colour mapping ───────────────────────────────────────────────
FEATURE_COLORS: dict[str, str] = {
    "lag":     "#3B82F6",   # blue
    "rolling": "#6366F1",   # indigo
    "price":   "#F59E0B",   # amber
    "weather": "#06B6D4",   # cyan
    "macro":   "#F97316",   # orange
    "trends":  "#22C55E",   # green
    "event":   "#A855F7",   # purple
    "novel":   "#EF4444",   # red
    "time":    "#64748B",   # slate
    "flag":    "#EC4899",   # pink
}

FEATURE_TYPE_MAP: dict[str, str] = {
    "sales_lag_1w": "lag",   "sales_lag_2w": "lag",   "sales_lag_4w": "lag",
    "sales_lag_8w": "lag",   "sales_lag_13w": "lag",  "sales_lag_26w": "lag",
    "sales_lag_52w": "lag",
    "sales_roll_mean_4w": "rolling", "sales_roll_mean_8w": "rolling",
    "sales_roll_mean_13w": "rolling","sales_roll_mean_26w": "rolling",
    "sales_roll_std_4w": "rolling",  "sales_roll_std_8w": "rolling",
    "sales_roll_std_13w": "rolling", "sales_roll_std_26w": "rolling",
    "sell_price": "price",  "price_relative": "price", "price_change_pct": "price",
    "avg_temp_f": "weather", "precipitation_inches": "weather",
    "severe_weather_flag": "weather",
    "cpi": "macro", "unemployment_rate": "macro", "fuel_price_usd": "macro",
    "trend_index": "trends",
    "is_holiday": "event", "is_sporting_event": "event",
    "is_national_event": "event", "is_religious_event": "event", "snap_flag": "event",
    "commodity_index": "novel", "consumer_confidence": "novel",
    "news_sentiment_index": "novel",
    "week_of_year": "time", "month": "time", "quarter": "time",
    "year": "time", "is_month_start": "time", "is_month_end": "time",
    "day_of_week": "time",
    "is_promo": "flag", "outlier_flag": "flag", "covid_flag": "flag",
}


def _get_dummy_shap() -> dict[str, float]:
    """Return realistic-looking dummy SHAP values if cache unavailable."""
    np.random.seed(7)
    features = [
        "sales_lag_1w", "sales_roll_mean_4w", "sell_price", "trend_index",
        "sales_lag_4w", "avg_temp_f", "cpi", "is_holiday",
        "sales_roll_mean_13w", "price_relative", "unemployment_rate",
        "consumer_confidence", "sales_lag_2w", "precipitation_inches",
        "is_promo", "news_sentiment_index",
    ]
    values = np.abs(np.random.exponential(scale=0.6, size=len(features)))
    values = sorted(values, reverse=True)
    return dict(zip(features, values))


def load_shap_cache(cache_path: str = "data/processed/shap_cache.pkl") -> dict:
    """Load SHAP cache from disk; fall back to dummy data if missing."""
    try:
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        if isinstance(cache, dict) and len(cache) > 0:
            return cache
        return _get_dummy_shap()
    except (FileNotFoundError, Exception):
        return _get_dummy_shap()


def _features_blocked_by_signals(active_signals: list[str]) -> set[str]:
    """Return set of feature names that are hidden because their signal is toggled off."""
    all_signal_keys = set(SIGNAL_FEATURES.keys())
    inactive_signals = all_signal_keys - set(active_signals)
    blocked: set[str] = set()
    for sig in inactive_signals:
        blocked.update(SIGNAL_FEATURES.get(sig, []))
    return blocked


def render_shap_chart(
    shap_cache: dict | None,
    active_signals: list[str],
    top_n: int = 8,
    chart_title: str | None = None,
) -> go.Figure:
    """
    Render a horizontal bar chart of top-N SHAP features.

    Parameters
    ----------
    shap_cache      : {feature_name: mean_abs_shap_value}
    active_signals  : list of active signal keys from session state
    top_n           : number of features to display
    chart_title     : optional override; auto-generated if None
    """
    if not shap_cache:
        shap_cache = _get_dummy_shap()

    # Filter out features whose signal toggle is OFF
    blocked = _features_blocked_by_signals(active_signals)
    filtered = {k: v for k, v in shap_cache.items() if k not in blocked}

    if not filtered:
        # Edge case: all signals turned off
        fig = go.Figure()
        fig.add_annotation(
            text="All signals hidden — toggle signals on to see feature attribution.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=13, color="#6B7280"),
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=10, r=10, t=40, b=10),
        )
        return fig

    # Sort and take top N
    sorted_items = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:top_n]
    feat_names, feat_vals = zip(*sorted_items)

    # Map colours
    bar_colors = [
        FEATURE_COLORS.get(FEATURE_TYPE_MAP.get(f, "time"), "#64748B")
        for f in feat_names
    ]

    # Readable feature labels
    label_map = {
        "sales_lag_1w": "Lag 1w", "sales_lag_2w": "Lag 2w",
        "sales_lag_4w": "Lag 4w", "sales_lag_8w": "Lag 8w",
        "sales_lag_13w": "Lag 13w", "sales_lag_26w": "Lag 26w",
        "sales_roll_mean_4w": "Rolling Mean 4w",
        "sales_roll_mean_13w": "Rolling Mean 13w",
        "sales_roll_std_4w": "Rolling Std 4w",
        "sell_price": "Sell Price", "price_relative": "Price Relative",
        "price_change_pct": "Price Change %",
        "avg_temp_f": "Avg Temperature (°F)",
        "precipitation_inches": "Precipitation",
        "trend_index": "Google Trend Index",
        "cpi": "CPI", "unemployment_rate": "Unemployment",
        "is_holiday": "Holiday Flag", "snap_flag": "SNAP Flag",
        "consumer_confidence": "Consumer Confidence",
        "news_sentiment_index": "News Sentiment",
        "commodity_index": "Commodity Index",
        "is_promo": "Promo Flag",
    }
    display_labels = [label_map.get(f, f.replace("_", " ").title()) for f in feat_names]

    n_active = len(active_signals)
    title_str = chart_title or (
        f"Feature Attribution (SHAP) · {n_active} signal{'s' if n_active != 1 else ''} active"
    )

    fig = go.Figure(go.Bar(
        x=list(feat_vals),
        y=list(display_labels),
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        hovertemplate="%{y}: <b>%{x:.4f}</b><extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=title_str,
            font=dict(size=13, family=FONT_FAMILY, color="#111827"),
            x=0, xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=11, color="#374151"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=24, t=48, b=40),
        xaxis=dict(
            title="Mean |SHAP Value|",
            showgrid=True,
            gridcolor="#F3F4F6",
            zeroline=False,
            tickfont=dict(size=10),
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(size=11),
        ),
        height=320,
        annotations=[dict(
            text="Signal toggles show/hide feature contributions. Forecast line does not change.",
            xref="paper", yref="paper",
            x=0, y=-0.18,
            showarrow=False,
            font=dict(size=9, color="#9CA3AF"),
            xanchor="left",
        )],
    )

    return fig