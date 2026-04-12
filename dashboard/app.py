"""
dashboard/app.py
ForecastIQ — Streamlit entry point.
Routing only — no chart or data logic in this file.

Run:
    cd forecastiq/
    streamlit run dashboard/app.py
"""

import streamlit as st

# Must be first Streamlit call
st.set_page_config(
    page_title="ForecastIQ",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session state init (always first, before any other st.* calls)
from utils.state import init_session_state
init_session_state()

# Sidebar — renders on every page, updates session state
from components.sidebar import render_sidebar
render_sidebar()

# ── Mode routing ─────────────────────────────────────────────────────────────
# active_mode is set by:
#   1. init_session_state() default → "Demo"
#   2. Sidebar radio (below)
#   3. Mode-switch buttons inside demo_mode.py / standard_mode.py

with st.sidebar:
    st.divider()
    mode = st.radio(
        "Mode",
        options=["Demo", "Standard", "Benchmarking"],
        index=["Demo", "Standard", "Benchmarking"].index(
            st.session_state.get("active_mode", "Demo")
        ),
        key="mode_radio",
        label_visibility="collapsed",
    )
    st.session_state["active_mode"] = mode

# Route to the correct mode module
active_mode = st.session_state["active_mode"]

if active_mode == "Demo":
    from modes.demo_mode import render
    render()

elif active_mode == "Standard":
    try:
        from modes.standard_mode import render
        render()
    except ImportError:
        st.warning("standard_mode.py not yet implemented — M4 task (Layer 7).")
        st.info("Switch to **Demo Mode** to see the working chart.")

elif active_mode == "Benchmarking":
    try:
        from modes.benchmarking_mode import render
        render()
    except ImportError:
        st.warning("benchmarking_mode.py not yet implemented — M4 task (Layer 7).")
        st.info("Switch to **Demo Mode** to see the working chart.")