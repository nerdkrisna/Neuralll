"""
ForecastIQ — Sidebar
Controls shown depend on active mode.
Demo:         mode switcher only
Standard:     all controls
Benchmarking: store/category only
"""
import streamlit as st


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## ⚡ ForecastIQ")
        st.markdown("---")

        # ── Mode selector (always visible) ────────────────────────────────────
        mode = st.radio(
            "Mode",
            ["Demo", "Standard", "Benchmarking"],
            index=["Demo", "Standard", "Benchmarking"].index(
                st.session_state.get("active_mode", "Demo")
            ),
            key="mode_radio",
        )
        if mode != st.session_state.get("active_mode"):
            st.session_state["active_mode"] = mode
            st.rerun()

        st.markdown("---")
        active_mode = st.session_state.get("active_mode", "Demo")

        if active_mode == "Demo":
            st.caption("Demo mode uses preset defaults: CA_1 · FOODS · Ensemble.")
            return

        st.markdown("#### 📍 Location & Product")

        agg_levels = ["National", "State", "Store", "Category", "Department", "SKU"]

        if active_mode == "Standard":
            agg_level = st.selectbox(
                "Aggregation Level",
                agg_levels,
                index=agg_levels.index(st.session_state.get("agg_level", "Store")),
                key="agg_level_select",
            )
            st.session_state["agg_level"] = agg_level
        else:
            agg_level = "Store"

        # State
        if active_mode == "Standard" and agg_level in ("State", "Store", "Category", "Department", "SKU"):
            st.session_state["selected_state"] = st.selectbox(
                "State", ["CA", "TX", "WI"],
                index=["CA", "TX", "WI"].index(st.session_state.get("selected_state", "CA")),
                key="state_select",
            )

        # Store — only CA_1 and CA_2 in the database
        if agg_level in ("Store", "Category", "Department", "SKU") or active_mode == "Benchmarking":
            stores = ["CA_1", "CA_2"]
            current_store = st.session_state.get("selected_store", "CA_1")
            st.session_state["selected_store"] = st.selectbox(
                "Store",
                stores,
                index=stores.index(current_store) if current_store in stores else 0,
                key="store_select",
            )

        # Category
        if agg_level in ("Category", "Department", "SKU") or active_mode == "Benchmarking":
            cats = ["FOODS", "HOBBIES", "HOUSEHOLD"]
            current_cat = st.session_state.get("selected_category", "FOODS")
            st.session_state["selected_category"] = st.selectbox(
                "Category",
                cats,
                index=cats.index(current_cat) if current_cat in cats else 0,
                key="cat_select",
            )

        # Department
        if active_mode == "Standard" and agg_level in ("Department", "SKU"):
            depts = ["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"]
            current_dept = st.session_state.get("selected_department", "FOODS_1")
            st.session_state["selected_department"] = st.selectbox(
                "Department",
                depts,
                index=depts.index(current_dept) if current_dept in depts else 0,
                key="dept_select",
            )

        # Item
        if active_mode == "Standard" and agg_level == "SKU":
            st.session_state["selected_item"] = st.text_input(
                "Item ID",
                value=st.session_state.get("selected_item") or "",
                placeholder="e.g. FOODS_1_001_CA_1",
                key="item_input",
            )

        # ── Standard-only controls ────────────────────────────────────────────
        if active_mode == "Standard":
            st.markdown("---")
            st.markdown("#### 🤖 Model Settings")

            models = ["ensemble", "lgb", "nbeats", "prophet", "All Models"]
            current_model = st.session_state.get("selected_model", "ensemble")
            st.session_state["selected_model"] = st.selectbox(
                "Model",
                models,
                index=models.index(current_model) if current_model in models else 0,
                key="model_select",
            )

            st.session_state["forecast_horizon"] = st.slider(
                "Forecast Horizon (weeks)",
                min_value=4, max_value=52,
                value=st.session_state.get("forecast_horizon", 12),
                step=4,
                key="horizon_slider",
            )

            st.markdown("---")
            st.markdown("#### 📡 Signal Toggles")

            signal_labels = {
                "weather":       "🌦 Weather",
                "holiday":       "🎉 Holidays",
                "day_of_week":   "📅 Day of Week",
                "trends":        "📈 Trends",
                "macro":         "💹 Macro",
                "novelfeatures": "🧪 Novel Features",
            }

            # Initialise active_signals only once — never overwrite mid-session
            if "active_signals" not in st.session_state:
                st.session_state["active_signals"] = list(signal_labels.keys())

            new_signals = []
            for key, label in signal_labels.items():
                # Use session state as the source of truth for each checkbox
                checked = st.checkbox(
                    label,
                    value=key in st.session_state["active_signals"],
                    key=f"sig_{key}",
                )
                if checked:
                    new_signals.append(key)
            st.session_state["active_signals"] = new_signals

            st.markdown("---")
            st.markdown("#### ⚙️ Model Flags")
            st.session_state["recency_bias"]        = st.toggle("Recency Bias",        value=st.session_state.get("recency_bias", True),       key="tog_recency")
            st.session_state["outlier_suppression"] = st.toggle("Outlier Suppression", value=st.session_state.get("outlier_suppression", True), key="tog_outlier")
            st.session_state["covid_exclusion"]     = st.toggle("COVID Exclusion",     value=st.session_state.get("covid_exclusion", False),    key="tog_covid")

        st.markdown("---")
        st.caption("ForecastIQ v1.0 · Neural Files")