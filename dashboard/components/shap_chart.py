"""
dashboard/components/shap_chart.py
ForecastIQ — SHAP feature importance horizontal bar chart.

Renders top-8 features by mean absolute SHAP value.
Bars colour-coded by signal type.
Signal toggles filter which features are shown (forecast line unchanged).

Usage:
    from dashboard.components.shap_chart import render_shap_chart, make_dummy_shap_cache
    fig = render_shap_chart(make_dummy_shap_cache(), active_signals=["weather","holiday"])
    st.plotly_chart(fig, use_container_width=True)
"""

import pickle
import numpy as np
import plotly.graph_objects as go


# ── Signal → feature mapping (for toggle filtering) ──────────────────────────

SIGNAL_FEATURES = {
    "weather":       ["avg_temp_f", "precipitation_inches", "severe_weather_flag"],
    "holiday":       ["is_holiday", "is_national_event", "is_religious_event", "is_sporting_event"],
    "day_of_week":   ["day_of_week", "week_of_year"],
    "trends":        ["trend_index"],
    "macro":         ["cpi", "unemployment_rate", "fuel_price_usd"],
    "novelfeatures": ["commodity_index", "consumer_confidence", "news_sentiment_index"],
    "outlier_suppression": ["outlier_flag"],
    "recency_bias":  [],   # not a feature — training weight only
    "covid_exclusion": ["covid_flag"],
}

# ── Feature → colour (by signal type) ────────────────────────────────────────

FEATURE_COLORS = {
    # Lag features → blue
    "sales_lag_1w":   "#3B82F6", "sales_lag_2w":  "#3B82F6", "sales_lag_4w":   "#3B82F6",
    "sales_lag_8w":   "#3B82F6", "sales_lag_13w": "#3B82F6", "sales_lag_26w":  "#3B82F6",
    "sales_lag_52w":  "#3B82F6",
    # Rolling → indigo
    "sales_roll_mean_4w":  "#6366F1", "sales_roll_mean_8w":  "#6366F1",
    "sales_roll_mean_13w": "#6366F1", "sales_roll_mean_26w": "#6366F1",
    "sales_roll_std_4w":   "#6366F1", "sales_roll_std_8w":   "#6366F1",
    "sales_roll_std_13w":  "#6366F1", "sales_roll_std_26w":  "#6366F1",
    # Price → yellow
    "sell_price": "#EAB308", "price_relative": "#EAB308", "price_change_pct": "#EAB308",
    # Weather → teal
    "avg_temp_f": "#14B8A6", "precipitation_inches": "#14B8A6", "severe_weather_flag": "#14B8A6",
    # Macro → orange
    "cpi": "#F97316", "unemployment_rate": "#F97316", "fuel_price_usd": "#F97316",
    # Trends → green
    "trend_index": "#22C55E",
    # Events → purple
    "is_holiday": "#A855F7", "is_national_event": "#A855F7",
    "is_religious_event": "#A855F7", "is_sporting_event": "#A855F7",
    "snap_flag": "#A855F7", "is_promo": "#A855F7",
    # Novel → red
    "commodity_index": "#EF4444", "consumer_confidence": "#EF4444",
    "news_sentiment_index": "#EF4444",
    # Time → slate
    "week_of_year": "#64748B", "month": "#64748B", "quarter": "#64748B",
    "year": "#64748B", "is_month_start": "#64748B", "is_month_end": "#64748B",
    "day_of_week": "#64748B",
    # Flags → grey
    "outlier_flag": "#9CA3AF", "covid_flag": "#9CA3AF",
}

DEFAULT_COLOR = "#94A3B8"

# ── Dummy SHAP cache ──────────────────────────────────────────────────────────

def make_dummy_shap_cache() -> dict:
    """
    Returns a dummy shap_cache dict {feature_name: mean_abs_shap_value}.
    Mirrors what shap.TreeExplainer produces on the LightGBM P50 model.
    Replace with real pickle load at Layer 5+.
    """
    return {
        "sales_lag_1w":          0.812,
        "sales_lag_4w":          0.634,
        "sales_roll_mean_4w":    0.571,
        "sell_price":            0.438,
        "sales_lag_13w":         0.401,
        "is_holiday":            0.287,
        "avg_temp_f":            0.241,
        "trend_index":           0.198,
        "sales_roll_mean_13w":   0.187,
        "week_of_year":          0.165,
        "cpi":                   0.143,
        "snap_flag":             0.131,
        "unemployment_rate":     0.118,
        "price_relative":        0.109,
        "news_sentiment_index":  0.097,
        "consumer_confidence":   0.088,
        "sales_lag_52w":         0.076,
        "precipitation_inches":  0.064,
        "commodity_index":       0.052,
        "outlier_flag":          0.041,
        "covid_flag":            0.019,
    }


def load_shap_cache(pkl_path: str = "data/processed/shap_cache.pkl") -> dict:
    """
    Load shap_cache from disk. Falls back to dummy data if file missing.
    Store result in st.session_state["shap_cache"] to avoid re-loading.
    """
    try:
        with open(pkl_path, "rb") as f:
            cache = pickle.load(f)
        print(f"[shap] Loaded real SHAP cache from {pkl_path} ({len(cache)} features)")
        return cache
    except FileNotFoundError:
        print(f"[shap] {pkl_path} not found — using dummy SHAP values")
        return make_dummy_shap_cache()


# ── Main chart function ───────────────────────────────────────────────────────

def render_shap_chart(
    shap_cache: dict,
    active_signals: list,
    top_n: int = 8,
) -> go.Figure:
    """
    Render horizontal bar chart of top-N features by mean absolute SHAP value.

    Args:
        shap_cache:     Dict {feature_name: mean_abs_shap_value}
        active_signals: List of active signal names from session state.
                        Features belonging to inactive signals are hidden.
        top_n:          Number of top features to display (default 8).

    Returns:
        go.Figure — caller renders with st.plotly_chart(fig, use_container_width=True)

    Note:
        Signal toggles show/hide feature contributions.
        The forecast P50 line does NOT change — SHAP is attribution only.
    """
    # ── Build set of allowed features based on active signals ─────────────
    # Features with no signal mapping are always shown (lag, rolling, time)
    signal_controlled = set()
    for features in SIGNAL_FEATURES.values():
        signal_controlled.update(features)

    active_features = set()
    for signal in active_signals:
        active_features.update(SIGNAL_FEATURES.get(signal, []))

    def is_visible(feature: str) -> bool:
        if feature not in signal_controlled:
            return True   # lag/rolling/time — always shown
        return feature in active_features

    # ── Filter and sort ───────────────────────────────────────────────────
    filtered = {k: v for k, v in shap_cache.items() if is_visible(k)}

    if not filtered:
        # All signals toggled off — show empty chart with message
        fig = go.Figure()
        fig.update_layout(
            title="Feature Importance (SHAP) — No signals active",
            height=300,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.add_annotation(
            text="Enable at least one signal toggle to see feature contributions.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=13, color="#6B7280"),
        )
        return fig

    sorted_features = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features = [f for f, _ in sorted_features]
    values   = [v for _, v in sorted_features]
    colors   = [FEATURE_COLORS.get(f, DEFAULT_COLOR) for f in features]

    # Plotly horizontal bar: reverse so highest is at top
    features_display = features[::-1]
    values_display   = values[::-1]
    colors_display   = colors[::-1]

    # Clean feature names for display
    labels = [f.replace("_", " ").replace("sales ", "").title() for f in features_display]

    # ── Build figure ──────────────────────────────────────────────────────
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=values_display,
        y=labels,
        orientation="h",
        marker=dict(color=colors_display, line=dict(width=0)),
        text=[f"{v:.3f}" for v in values_display],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))

    active_labels = ", ".join(active_signals) if active_signals else "none"

    fig.update_layout(
        title=dict(
            text=f"Feature Importance (SHAP) — Top {len(features)} · Active: {active_labels}",
            font=dict(size=14, color="#111827"),
        ),
        xaxis=dict(
            title="Mean |SHAP Value|",
            showgrid=True, gridcolor="#F3F4F6",
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=12)),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=60 + len(features_display) * 36,
        margin=dict(l=10, r=80, t=60, b=30),
        showlegend=False,
    )

    fig.add_annotation(
        text="Signal toggles show/hide feature contributions. Forecast line does not change.",
        xref="paper", yref="paper",
        x=0, y=-0.08,
        showarrow=False,
        font=dict(size=10, color="#9CA3AF"),
        xanchor="left",
    )

    return fig