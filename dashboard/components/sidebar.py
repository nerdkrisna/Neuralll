"""
dashboard/components/sidebar.py
ForecastIQ — Sidebar controls. All dropdowns hardcoded to dummy values (Layer 1).
Wire to DuckDB at Layer 7.
"""

import streamlit as st


# Dummy data for Layer 1 — replace with DuckDB queries at Layer 7
_STATES      = ["CA", "TX", "WI"]
_STORES      = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
_CATEGORIES  = ["FOODS", "HOBBIES", "HOUSEHOLD"]
_DEPARTMENTS = ["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"]
_SKUS        = ["FOODS_1_001_CA_1", "FOODS_1_002_CA_1", "FOODS_2_001_CA_1", "HOBBIES_1_001_CA_1"]
_MODELS      = ["Ensemble", "Prophet", "LightGBM", "N-BEATS", "All Models"]
_AGG_LEVELS  = ["National", "State", "Store", "Category", "Department", "SKU"]


def render_sidebar() -> dict:
    """
    Render all sidebar controls. Returns dict of current selections.
    All values currently hardcoded — wire to DuckDB at Layer 7.
    """
    with st.sidebar:
        st.image("https://img.icons8.com/color/48/combo-chart.png", width=40)
        st.title("ForecastIQ")
        st.caption("Predictive Demand Forecasting")
        st.divider()

        # ── Aggregation level ─────────────────────────────────────────────
        st.subheader("📊 Aggregation")
        agg_level = st.selectbox(
            "Level",
            options=_AGG_LEVELS,
            index=_AGG_LEVELS.index(st.session_state.get("agg_level", "Store")),
            key="agg_level_select",
        )
        st.session_state["agg_level"] = agg_level

        # Conditional dropdowns based on aggregation level
        agg_idx = _AGG_LEVELS.index(agg_level)

        selected_state = st.session_state.get("selected_state", "CA")
        selected_store = st.session_state.get("selected_store", "CA_1")
        selected_category = st.session_state.get("selected_category", "FOODS")
        selected_dept = st.session_state.get("selected_dept", "FOODS_1")
        selected_sku = st.session_state.get("selected_sku", "FOODS_1_001_CA_1")

        if agg_idx >= 1:   # State and below
            selected_state = st.selectbox("State", _STATES,
                index=_STATES.index(selected_state))
        if agg_idx >= 2:   # Store and below
            selected_store = st.selectbox("Store", _STORES,
                index=_STORES.index(selected_store))
        if agg_idx >= 3:   # Category and below
            selected_category = st.selectbox("Category", _CATEGORIES,
                index=_CATEGORIES.index(selected_category))
        if agg_idx >= 4:   # Department and below
            selected_dept = st.selectbox("Department", _DEPARTMENTS,
                index=_DEPARTMENTS.index(selected_dept))
        if agg_idx >= 5:   # SKU
            selected_sku = st.selectbox("SKU", _SKUS,
                index=_SKUS.index(selected_sku))

        # Update session state
        st.session_state.update({
            "selected_state":    selected_state,
            "selected_store":    selected_store,
            "selected_category": selected_category,
            "selected_dept":     selected_dept,
            "selected_sku":      selected_sku,
        })

        st.divider()

        # ── Forecast horizon slider ───────────────────────────────────────
        st.subheader("📅 Horizon")
        horizon_weeks = st.slider(
            "Forecast weeks",
            min_value=1, max_value=12,
            value=st.session_state.get("horizon_weeks", 12),
            key="horizon_slider",
        )
        st.session_state["horizon_weeks"] = horizon_weeks

        st.divider()

        # ── Model selector ────────────────────────────────────────────────
        st.subheader("🤖 Model")
        selected_model = st.selectbox(
            "Model",
            options=_MODELS,
            index=0,  # Ensemble default
            key="model_select",
        )
        st.session_state["selected_model"] = selected_model.lower().replace("-", "").replace(" ", "_")

        st.divider()

        # ── Signal toggles ────────────────────────────────────────────────
        st.subheader("🔧 Signal Toggles")

        active_signals = list(st.session_state.get("active_signals", []))

        def _toggle(label: str, key: str, signal_name: str) -> None:
            val = st.toggle(label, value=(signal_name in active_signals), key=key)
            if val and signal_name not in active_signals:
                active_signals.append(signal_name)
            elif not val and signal_name in active_signals:
                active_signals.remove(signal_name)

        _toggle("🌤️ Weather",           "tog_weather",    "weather")
        _toggle("📅 Holiday Calendar",  "tog_holiday",    "holiday")
        _toggle("📆 Day of Week",       "tog_dow",        "day_of_week")
        _toggle("📈 Google Trends",     "tog_trends",     "trends")
        _toggle("💰 Macroeconomic",     "tog_macro",      "macro")
        _toggle("🧪 Novel Features",    "tog_novel",      "novelfeatures")
        _toggle("🦠 COVID Exclusion",   "tog_covid",      "covid_exclusion")
        _toggle("📉 Outlier Suppress",  "tog_outlier",    "outlier_suppression")
        _toggle("⏱️ Recency Bias",      "tog_recency",    "recency_bias")

        st.session_state["active_signals"] = active_signals

        st.divider()
        st.caption("ForecastIQ · Team Neural · DAIICT Hackathon")

    return {
        "agg_level":        agg_level,
        "selected_state":   selected_state,
        "selected_store":   selected_store,
        "selected_category":selected_category,
        "selected_dept":    selected_dept,
        "selected_sku":     selected_sku,
        "horizon_weeks":    horizon_weeks,
        "selected_model":   st.session_state["selected_model"],
        "active_signals":   active_signals,
    }