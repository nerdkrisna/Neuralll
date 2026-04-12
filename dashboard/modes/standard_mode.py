"""
ForecastIQ — Standard Mode
Full interactive dashboard. All controls wired to DuckDB.
Tab 1: Forecast chart + SHAP chart.
Tab 2: Scenario simulator.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.forecast_chart import render_forecast_chart
from dashboard.components.shap_chart import render_shap_chart, load_shap_cache
from dashboard.components.model_comparison_chart import render_model_comparison
from dashboard.components.scenario_tab import render_scenario_tab

# ── DuckDB helpers ─────────────────────────────────────────────────────────────

def _build_forecast_query(level: str) -> tuple[str, list]:
    """
    Build a parameterised DuckDB query based on aggregation level.
    Returns (sql_string, params_list).
    """
    ss = st.session_state
    model = ss.get("selected_model", "ensemble")
    horizon = ss.get("forecast_horizon", 12)

    base_select = """
        SELECT forecast_date,
               SUM(p10) as p10, SUM(p50) as p50, SUM(p90) as p90,
               model, level
        FROM forecasts
        WHERE 1=1
    """
    conditions = []
    params = []

    if model != "All Models":
        conditions.append("AND model = ?")
        params.append(model)
    else:
        conditions.append("AND model = 'ensemble'")  # fetch separately per model

    level_map = {
        "National": None,
        "State":    ("state_id",  ss.get("selected_state", "CA")),
        "Store":    ("store_id",  ss.get("selected_store", "CA_1")),
        "Category": ("cat_id",    ss.get("selected_category", "FOODS")),
        "Department": ("dept_id", ss.get("selected_department", "FOODS_1")),
        "SKU":      ("item_id",   ss.get("selected_item", "")),
    }

    filter_info = level_map.get(level)
    if filter_info:
        col, val = filter_info
        if val:
            conditions.append(f"AND {col} = ?")
            params.append(val)

    # Also filter category if store-level or below
    if level in ("Store", "Department", "SKU"):
        cat = ss.get("selected_category", "FOODS")
        conditions.append("AND cat_id = ?")
        params.append(cat)

    group_by = "GROUP BY forecast_date, model, level ORDER BY forecast_date"

    # Limit to horizon
    limit_clause = f"LIMIT {horizon}"

    sql = base_select + "\n" + "\n".join(conditions) + "\n" + group_by + "\n" + limit_clause
    return sql, params


@st.cache_data(ttl=60, show_spinner=False)
def _load_forecast(duckdb_path: str, sql: str, params: tuple) -> pd.DataFrame:
    conn = duckdb.connect(duckdb_path, read_only=True)
    try:
        df = conn.execute(sql, list(params)).df()
    finally:
        conn.close()
    return df


@st.cache_data(ttl=60, show_spinner=False)
def _load_actuals(duckdb_path: str, store_id: str, cat_id: str, tail: int = 16) -> pd.DataFrame:
    conn = duckdb.connect(duckdb_path, read_only=True)
    try:
        df = conn.execute(
            """SELECT forecast_date as date, SUM(actual_sales) as sales
               FROM actuals
               WHERE store_id = ? AND cat_id = ?
               GROUP BY forecast_date ORDER BY forecast_date""",
            [store_id, cat_id],
        ).df()
    finally:
        conn.close()
    return df.tail(tail) if not df.empty else df


@st.cache_data(ttl=60, show_spinner=False)
def _load_safety_stock(duckdb_path: str, store_id: str) -> pd.DataFrame:
    conn = duckdb.connect(duckdb_path, read_only=True)
    try:
        df = conn.execute(
            """SELECT forecast_date, AVG(safety_stock) as safety_stock
               FROM safety_stock WHERE store_id = ?
               GROUP BY forecast_date ORDER BY forecast_date""",
            [store_id],
        ).df()
    finally:
        conn.close()
    return df


@st.cache_data(ttl=60, show_spinner=False)
def _load_all_models(duckdb_path: str, store_id: str, cat_id: str, horizon: int) -> dict:
    """Load P50 for all 4 models for model comparison chart."""
    conn = duckdb.connect(duckdb_path, read_only=True)
    result = {}
    try:
        for model in ["ensemble", "lgb", "nbeats", "prophet"]:
            df = conn.execute(
                """SELECT forecast_date, SUM(p50) as p50
                   FROM forecasts
                   WHERE store_id = ? AND cat_id = ? AND model = ?
                   GROUP BY forecast_date ORDER BY forecast_date
                   LIMIT ?""",
                [store_id, cat_id, model, horizon],
            ).df()
            result[model] = df
    finally:
        conn.close()
    return result


# ── Chart title builder ────────────────────────────────────────────────────────

def _build_title() -> str:
    ss = st.session_state
    level = ss.get("agg_level", "Store")
    model = ss.get("selected_model", "ensemble")
    model_label = model if model != "All Models" else "All Models"

    loc_parts = []
    if level in ("State", "Store", "Category", "Department", "SKU"):
        loc_parts.append(ss.get("selected_store", "CA_1"))
    if level in ("Category", "Department", "SKU"):
        loc_parts.append(ss.get("selected_category", "FOODS"))
    if level in ("Department", "SKU"):
        loc_parts.append(ss.get("selected_department", "FOODS_1"))
    if level == "SKU" and ss.get("selected_item"):
        loc_parts.append(ss["selected_item"])
    if level == "National":
        loc_parts = ["National"]

    location = " · ".join(loc_parts) if loc_parts else level
    return f"{model_label.title()} Forecast — {location} ({level} Level)"


# ── Main render ────────────────────────────────────────────────────────────────

def render_standard_mode() -> None:
    """Entry point called by app.py when active_mode == 'Standard'."""

    ss = st.session_state
    duckdb_path = ss.get("duckdb_path", "data/warehouse/forecasts.duckdb")
    level       = ss.get("agg_level", "Store")
    store_id    = ss.get("selected_store", "CA_1")
    cat_id      = ss.get("selected_category", "FOODS")
    model       = ss.get("selected_model", "ensemble")
    horizon     = ss.get("forecast_horizon", 12)

    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(135deg,#065f46 0%,#047857 60%,#059669 100%);
            border-radius:12px; padding:1.2rem 1.8rem; margin-bottom:1.2rem; color:white;
        ">
            <h2 style="margin:0;font-size:1.35rem;font-weight:800;letter-spacing:-0.02em;">
                🔬 Standard Mode
            </h2>
            <p style="margin:0.2rem 0 0;font-size:0.82rem;opacity:0.85;">
                Interactive forecast explorer · Use sidebar to filter
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Load data ───────────────────────────────────────────────────────────────
    sql, params = _build_forecast_query(level)

    with st.spinner("Querying forecast warehouse…"):
        try:
            forecast_df = _load_forecast(duckdb_path, sql, tuple(params))
            actuals_df  = _load_actuals(duckdb_path, store_id, cat_id)
            safety_df   = _load_safety_stock(duckdb_path, store_id)
        except Exception as e:
            st.error(f"DuckDB query failed: {e}")
            forecast_df = pd.DataFrame()
            actuals_df  = pd.DataFrame()
            safety_df   = pd.DataFrame()

    if forecast_df.empty:
        st.warning(
            "No forecast data found for the current selection. "
            "Try changing the store, category, or aggregation level in the sidebar."
        )

    # ── Tabs ────────────────────────────────────────────────────────────────────
    tab_forecast, tab_scenario = st.tabs(["📈  Forecast & Attribution", "🔀  Scenario Simulator"])

    with tab_forecast:
        _render_forecast_tab(
            forecast_df, actuals_df, safety_df,
            duckdb_path, store_id, cat_id, model, horizon,
        )

    with tab_scenario:
        render_scenario_tab(baseline_df=forecast_df, date_col="forecast_date")


def _render_forecast_tab(
    forecast_df, actuals_df, safety_df,
    duckdb_path, store_id, cat_id, model, horizon,
) -> None:
    """Render Tab 1: forecast chart + SHAP."""

    # ── Model comparison or single model ──────────────────────────────────────
    if model == "All Models":
        with st.spinner("Loading all model forecasts…"):
            try:
                all_models = _load_all_models(duckdb_path, store_id, cat_id, horizon)
            except Exception:
                all_models = None

        if all_models:
            fig = render_model_comparison(
                forecasts_by_model=all_models,
                chart_title=f"Model Comparison — {store_id} · {cat_id}",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Could not load individual model forecasts for comparison.")

        # Also show ensemble with bands below the comparison
        st.markdown("**Ensemble Probabilistic Bands**")

    # Always show main probabilistic chart
    fig = render_forecast_chart(
        forecast_df=forecast_df if not forecast_df.empty else None,
        actuals_df=actuals_df if not actuals_df.empty else None,
        safety_stock_df=safety_df if not safety_df.empty else None,
        active_signals=st.session_state.get("active_signals", []),
        chart_title=_build_title(),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── SHAP attribution ───────────────────────────────────────────────────────
    st.markdown("---")
    if st.session_state.get("shap_cache") is None:
        st.session_state["shap_cache"] = load_shap_cache()

    shap_fig = render_shap_chart(
        shap_cache=st.session_state["shap_cache"],
        active_signals=st.session_state.get("active_signals", []),
    )
    st.plotly_chart(shap_fig, use_container_width=True)