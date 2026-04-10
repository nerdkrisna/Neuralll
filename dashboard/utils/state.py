"""
dashboard/utils/state.py
ForecastIQ — Centralised session state initialisation.
Prevents key-not-found errors across all modes and components.
"""

import streamlit as st


def init_session_state() -> None:
    """Set default values for all session state keys if they don't exist."""
    defaults = {
        "active_mode":          "Demo",
        "selected_store":       "CA_1",
        "selected_category":    "FOODS",
        "selected_model":       "ensemble",
        "agg_level":            "Store",
        "active_signals":       ["weather", "holiday", "day_of_week", "trends", "macro", "novelfeatures"],
        "recency_bias":         True,
        "outlier_suppression":  True,
        "covid_exclusion":      False,
        "duckdb_path":          "data/warehouse/forecasts.duckdb",
        "shap_cache":           None,
        "chat_history":         [],
        # Sidebar selections (populated by sidebar.py)
        "horizon_weeks":        12,
        "selected_state":       "CA",
        "selected_dept":        "FOODS_1",
        "selected_sku":         "FOODS_1_001_CA_1",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v