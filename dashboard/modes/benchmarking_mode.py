"""
ForecastIQ — Benchmarking Mode
CSV upload mode for promotional and competitor pricing adjustments.
Panel 1: Promo Calendar upload → green adjusted line.
Panel 2: Competitor Pricing upload → red adjusted line.
Combined view if both uploaded.
"""
import sys
from pathlib import Path
from io import StringIO

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.forecast_chart import render_dual_line_chart

try:
    from src.features.promo_adjuster import apply_promo
    _PROMO_AVAILABLE = True
except ImportError:
    _PROMO_AVAILABLE = False

try:
    from src.features.competitor_adjuster import apply_competitor
    _COMP_AVAILABLE = True
except ImportError:
    _COMP_AVAILABLE = False

# ── Hardcoded PROMO_LIFT (fallback if promo_adjuster not importable) ───────────
PROMO_LIFT = {
    "BOGO":         1.35,
    "20%_discount": 1.20,
    "10%_discount": 1.10,
    "flash_sale":   1.25,
    "clearance":    1.45,
    "default":      1.20,
}

# ── DuckDB helpers ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=120, show_spinner=False)
def _load_baseline(duckdb_path: str, store_id: str, cat_id: str, item_ids: list | None = None) -> pd.DataFrame:
    conn = duckdb.connect(duckdb_path, read_only=True)
    try:
        if item_ids:
            placeholders = ",".join(["?"] * len(item_ids))
            df = conn.execute(
                f"""SELECT item_id, store_id, forecast_date, p10, p50, p90
                    FROM forecasts
                    WHERE store_id = ? AND cat_id = ? AND model = 'ensemble'
                      AND item_id IN ({placeholders})
                    ORDER BY item_id, forecast_date""",
                [store_id, cat_id] + item_ids,
            ).df()
        else:
            df = conn.execute(
                """SELECT forecast_date,
                          SUM(p10) as p10, SUM(p50) as p50, SUM(p90) as p90
                   FROM forecasts
                   WHERE store_id = ? AND cat_id = ? AND model = 'ensemble'
                   GROUP BY forecast_date ORDER BY forecast_date""",
                [store_id, cat_id],
            ).df()
    finally:
        conn.close()
    return df


# ── Inline fallback adjusters ──────────────────────────────────────────────────

def _inline_apply_promo(baseline_df: pd.DataFrame, promo_df: pd.DataFrame) -> pd.DataFrame:
    """Pure-Python fallback promo adjuster."""
    df = baseline_df.copy()
    if "forecast_date" not in df.columns:
        return df

    dates = pd.to_datetime(df["forecast_date"].unique())
    date_to_week = {d: i + 1 for i, d in enumerate(sorted(dates))}
    df["_week"] = pd.to_datetime(df["forecast_date"]).map(date_to_week)

    for _, row in promo_df.iterrows():
        promo_type = row["promo_type"] if "promo_type" in row.index else "default"
        start_week = int(row["start_week"]) if "start_week" in row.index else 1
        end_week   = int(row["end_week"])   if "end_week"   in row.index else 12
        lift = PROMO_LIFT.get(str(promo_type), PROMO_LIFT["default"])
        mask = (df["_week"] >= start_week) & (df["_week"] <= end_week)
        df.loc[mask, "p50"] *= lift
        if "p10" in df.columns:
            df.loc[mask, "p10"] *= lift * 0.9
        if "p90" in df.columns:
            df.loc[mask, "p90"] *= lift * 1.1

    df.drop(columns=["_week"], inplace=True, errors="ignore")
    return df


def _inline_apply_competitor(baseline_df: pd.DataFrame, competitor_df: pd.DataFrame, elasticity: float = -0.3) -> pd.DataFrame:
    """Pure-Python fallback competitor adjuster."""
    df = baseline_df.copy()
    if not {"product_category", "price"}.issubset(competitor_df.columns):
        return df

    for cat in competitor_df["product_category"].unique():
        cat_prices = competitor_df[competitor_df["product_category"] == cat]["price"]
        median_price = cat_prices.median()
        for _, row in competitor_df[competitor_df["product_category"] == cat].iterrows():
            discount_relative = (median_price - row["price"]) / median_price if median_price else 0
            demand_adj = elasticity * discount_relative
            df["p50"] = (df["p50"] * (1 + demand_adj)).clip(lower=0)

    return df


# ── CSV schema helpers ─────────────────────────────────────────────────────────

def _validate_promo_csv(df: pd.DataFrame) -> tuple[bool, str]:
    required = {"store_id", "item_id", "promo_type", "start_week", "end_week"}
    missing = required - set(df.columns)
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    return True, ""


def _validate_competitor_csv(df: pd.DataFrame) -> tuple[bool, str]:
    required = {"date", "competitor_name", "product_category", "price"}
    missing = required - set(df.columns)
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    return True, ""


def _impact_summary(baseline_df: pd.DataFrame, adjusted_df: pd.DataFrame, label: str) -> None:
    baseline_total = baseline_df["p50"].sum()
    adjusted_total = adjusted_df["p50"].sum()
    delta_pct = ((adjusted_total - baseline_total) / baseline_total * 100) if baseline_total else 0
    direction = "increase" if delta_pct >= 0 else "decrease"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Baseline Units", f"{baseline_total:,.0f}")
    with c2:
        st.metric(f"{label} Units", f"{adjusted_total:,.0f}", delta=f"{delta_pct:+.1f}%")
    with c3:
        colour = "#16a34a" if delta_pct >= 0 else "#dc2626"
        st.markdown(
            f"""<div style="background:{colour}15;border:1px solid {colour}44;
                border-radius:8px;padding:0.6rem 1rem;text-align:center;">
                <p style="margin:0;font-size:0.7rem;color:#6b7280;font-weight:600;
                          text-transform:uppercase;letter-spacing:0.06em;">Demand Impact</p>
                <p style="margin:0;font-size:1.4rem;font-weight:800;color:{colour};">
                {delta_pct:+.1f}%</p>
                <p style="margin:0;font-size:0.72rem;color:#6b7280;">{direction}</p>
            </div>""",
            unsafe_allow_html=True,
        )


# ── Template CSV generators ────────────────────────────────────────────────────

def _promo_template_csv() -> str:
    return (
        "store_id,item_id,promo_type,start_week,end_week\n"
        "CA_1,FOODS_1_001_CA_1,BOGO,2,4\n"
        "CA_1,FOODS_1_002_CA_1,20%_discount,3,5\n"
        "TX_1,FOODS_2_001_TX_1,flash_sale,1,2\n"
    )


def _competitor_template_csv() -> str:
    return (
        "date,competitor_name,product_category,price\n"
        "2016-04-18,WholeFoods,FOODS,2.85\n"
        "2016-04-25,WholeFoods,FOODS,2.70\n"
        "2016-05-02,WholeFoods,FOODS,2.60\n"
    )


# ── Main render ────────────────────────────────────────────────────────────────

def render_benchmarking_mode() -> None:
    """Entry point called by app.py when active_mode == 'Benchmarking'."""

    ss = st.session_state
    duckdb_path = ss.get("duckdb_path", "data/warehouse/forecasts.duckdb")
    store_id    = ss.get("selected_store", "CA_1")
    cat_id      = ss.get("selected_category", "FOODS")

    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="
            background:linear-gradient(135deg,#7c3aed 0%,#6d28d9 60%,#5b21b6 100%);
            border-radius:12px;padding:1.2rem 1.8rem;margin-bottom:1.2rem;color:white;
        ">
            <h2 style="margin:0;font-size:1.35rem;font-weight:800;letter-spacing:-0.02em;">
                📊 Benchmarking Mode
            </h2>
            <p style="margin:0.2rem 0 0;font-size:0.82rem;opacity:0.85;">
                Upload promo or competitor pricing CSVs to see adjusted forecasts
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Load baseline ───────────────────────────────────────────────────────────
    with st.spinner("Loading baseline forecast…"):
        try:
            baseline_df = _load_baseline(duckdb_path, store_id, cat_id)
            baseline_ok = not baseline_df.empty
        except Exception as e:
            st.error(f"Could not load baseline forecast: {e}")
            baseline_df = pd.DataFrame()
            baseline_ok = False

    if not baseline_ok:
        st.warning("No baseline data. Set Store and Category in the sidebar.")
        return

    # ── Panel 1: Promotional Calendar ──────────────────────────────────────────
    with st.expander("🟢  Panel 1 — Promotional Calendar", expanded=True):
        col_up, col_tmpl = st.columns([3, 1])
        with col_tmpl:
            st.download_button(
                "⬇ Download Template",
                data=_promo_template_csv(),
                file_name="promo_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_up:
            promo_file = st.file_uploader(
                "Upload Promo Calendar CSV",
                type="csv",
                key="promo_uploader",
                help="Required columns: store_id, item_id, promo_type, start_week, end_week",
            )

        if promo_file is not None:
            try:
                promo_df = pd.read_csv(promo_file)
                valid, err = _validate_promo_csv(promo_df)
                if not valid:
                    st.error(f"Invalid CSV: {err}")
                else:
                    # Auto-detect info
                    detected_store = promo_df["store_id"].iloc[0] if "store_id" in promo_df.columns else store_id
                    detected_items = promo_df["item_id"].unique().tolist() if "item_id" in promo_df.columns else []
                    detected_cat = detected_items[0].split("_")[0] if detected_items else cat_id

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.info(f"**Store detected:** {detected_store}")
                    with c2:
                        st.info(f"**Category detected:** {detected_cat}")
                    with c3:
                        st.info(f"**SKUs affected:** {len(detected_items)}")

                    # Apply adjustment
                    promo_adjusted = _inline_apply_promo(baseline_df.copy(), promo_df)

                    # Aggregate to date-level for chart
                    def _agg(df):
                        if "item_id" in df.columns:
                            return df.groupby("forecast_date", as_index=False).agg(
                                p10=("p10", "sum"), p50=("p50", "sum"), p90=("p90", "sum")
                            )
                        return df

                    bl_agg = _agg(baseline_df)
                    pr_agg = _agg(promo_adjusted)

                    # Promo periods for shading
                    all_dates = sorted(pd.to_datetime(bl_agg["forecast_date"].unique()))
                    promo_periods = []
                    for _, row in promo_df.iterrows():
                        sw, ew = int(row["start_week"]) - 1, int(row["end_week"]) - 1
                        if sw < len(all_dates) and ew < len(all_dates):
                            promo_periods.append((all_dates[sw], all_dates[min(ew, len(all_dates) - 1)]))

                    st.session_state["promo_df"] = promo_df
                    st.session_state["promo_adjusted_df"] = pr_agg

                    st.markdown("#### Promo Impact")
                    _impact_summary(bl_agg, pr_agg, "Promo-Adjusted")

                    fig = render_dual_line_chart(
                        baseline_df=bl_agg,
                        scenario_df=pr_agg,
                        label_baseline="Baseline P50",
                        label_scenario="Promo-Adjusted P50",
                        chart_title=f"Promotional Lift — {detected_store} · {detected_cat}",
                        scenario_color="#16a34a",
                    )
                    # Shade promo weeks
                    for start, end in promo_periods:
                        fig.add_vrect(
                            x0=str(start), x1=str(end),
                            fillcolor="rgba(34,197,94,0.10)",
                            layer="below", line_width=0,
                            annotation_text="Promo", annotation_position="top left",
                            annotation_font=dict(size=9, color="#16a34a"),
                        )
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                import traceback
                st.error(f"Error processing promo CSV: {e}")
                st.code(traceback.format_exc())

    # ── Panel 2: Competitor Pricing ─────────────────────────────────────────────
    with st.expander("🔴  Panel 2 — Competitor Pricing", expanded=True):
        col_up2, col_tmpl2 = st.columns([3, 1])
        with col_tmpl2:
            st.download_button(
                "⬇ Download Template",
                data=_competitor_template_csv(),
                file_name="competitor_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_up2:
            comp_file = st.file_uploader(
                "Upload Competitor Pricing CSV",
                type="csv",
                key="comp_uploader",
                help="Required columns: date, competitor_name, product_category, price",
            )

        if comp_file is not None:
            try:
                comp_df = pd.read_csv(comp_file)
                valid, err = _validate_competitor_csv(comp_df)
                if not valid:
                    st.error(f"Invalid CSV: {err}")
                else:
                    detected_cat = comp_df["product_category"].iloc[0] if not comp_df.empty else cat_id
                    detected_comp = comp_df["competitor_name"].iloc[0] if not comp_df.empty else "Competitor"

                    c1, c2 = st.columns(2)
                    with c1:
                        st.info(f"**Category affected:** {detected_cat}")
                    with c2:
                        st.info(f"**Competitor:** {detected_comp}")

                    comp_adjusted = _inline_apply_competitor(baseline_df.copy(), comp_df)

                    def _agg(df):
                        if "item_id" in df.columns:
                            return df.groupby("forecast_date", as_index=False).agg(
                                p10=("p10", "sum"), p50=("p50", "sum"), p90=("p90", "sum")
                            )
                        return df

                    bl_agg = _agg(baseline_df)
                    cp_agg = _agg(comp_adjusted)

                    st.session_state["competitor_df"] = comp_df
                    st.session_state["competitor_adjusted_df"] = cp_agg

                    st.markdown("#### Competitor Impact")
                    _impact_summary(bl_agg, cp_agg, "Competitor-Adjusted")

                    fig = render_dual_line_chart(
                        baseline_df=bl_agg,
                        scenario_df=cp_agg,
                        label_baseline="Baseline P50",
                        label_scenario="Competitor-Adjusted P50",
                        chart_title=f"Competitor Pricing Impact — {detected_comp} on {detected_cat}",
                        scenario_color="#EF4444",
                    )
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error processing competitor CSV: {e}")

    # ── Combined view ───────────────────────────────────────────────────────────
    promo_adj  = ss.get("promo_adjusted_df")
    comp_adj   = ss.get("competitor_adjusted_df")

    if promo_adj is not None and comp_adj is not None:
        st.markdown("---")
        st.markdown("### 🔀 Combined Impact View")
        st.caption("All three lines: Baseline (blue) · Promo-Adjusted (green) · Competitor-Adjusted (red)")

        bl_agg = baseline_df
        if "item_id" in bl_agg.columns:
            bl_agg = bl_agg.groupby("forecast_date", as_index=False).agg(
                p10=("p10", "sum"), p50=("p50", "sum"), p90=("p90", "sum")
            )

        import plotly.graph_objects as go
        FONT_FAMILY = "'DM Sans', 'Inter', sans-serif"
        fig = go.Figure()
        for df, label, color, dash in [
            (bl_agg, "Baseline", "#2563EB", "solid"),
            (promo_adj, "Promo-Adjusted", "#16a34a", "dash"),
            (comp_adj, "Competitor-Adjusted", "#EF4444", "dot"),
        ]:
            fig.add_trace(go.Scatter(
                x=df["forecast_date"], y=df["p50"],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.2, dash=dash),
                marker=dict(size=5, color=color),
                hovertemplate=f"{label}: %{{y:.0f}}<extra></extra>",
            ))

        fig.update_layout(
            title=dict(text="Combined Adjustments — Promo + Competitor",
                       font=dict(size=15, family=FONT_FAMILY), x=0, xanchor="left"),
            font=dict(family=FONT_FAMILY, size=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=16, r=16, t=52, b=40),
            hovermode="x unified",
            legend=dict(orientation="h", y=1.02, x=1, xanchor="right",
                        bgcolor="rgba(255,255,255,0.85)", bordercolor="#E5E7EB", borderwidth=1),
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6", zeroline=False, title="Units Sold"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Combined impact numbers
        total_base  = bl_agg["p50"].sum()
        total_promo = promo_adj["p50"].sum()
        total_comp  = comp_adj["p50"].sum()
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Baseline", f"{total_base:,.0f}")
        with c2:
            st.metric("After Promo", f"{total_promo:,.0f}",
                      delta=f"{(total_promo-total_base)/total_base*100:+.1f}%")
        with c3:
            st.metric("After Competitor", f"{total_comp:,.0f}",
                      delta=f"{(total_comp-total_base)/total_base*100:+.1f}%")
                      