"""
ForecastIQ — Chatbot Tab
Groq-powered AI assistant (llama-3.3-70b-versatile).
Answers forecast questions in plain English using live DuckDB context + SHAP cache.
"""
import sys
from pathlib import Path

import duckdb
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from groq import Groq
    _GROQ_AVAILABLE = True
except ImportError:
    _GROQ_AVAILABLE = False

# ── Keywords that trigger DuckDB context fetch ─────────────────────────────────
DATA_KEYWORDS = {
    "sku", "demand", "forecast", "highest", "lowest", "stockout",
    "units", "wmape", "calibration", "coherence", "safety", "stock",
    "item", "store", "category", "top", "bottom", "best", "worst",
    "predict", "predict", "week", "sales", "model", "ensemble",
    "prophet", "lightgbm", "lgb", "nbeats", "feature", "shap",
    "price", "promo", "competitor", "supply", "chain",
}

MODEL_NAME = "llama-3.3-70b-versatile"
MAX_HISTORY_TURNS = 6   # last N turns sent to API
MAX_TOKENS = 1000


# ── DuckDB context fetchers ────────────────────────────────────────────────────

def _fetch_top_skus(conn: duckdb.DuckDBPyConnection, n: int = 5) -> list[dict]:
    try:
        df = conn.execute(
            """SELECT item_id, store_id, ROUND(SUM(p50), 0) as total_forecast
               FROM forecasts WHERE model = 'ensemble'
               GROUP BY item_id, store_id
               ORDER BY total_forecast DESC
               LIMIT ?""",
            [n],
        ).df()
        return df.to_dict("records")
    except Exception:
        return []


def _fetch_metrics(conn: duckdb.DuckDBPyConnection) -> dict:
    try:
        df = conn.execute(
            """SELECT wmape, calibration, coherence
               FROM backtest_results
               ORDER BY run_date DESC LIMIT 1"""
        ).df()
        if not df.empty:
            return df.iloc[0].to_dict()
    except Exception:
        pass
    return {"wmape": "N/A", "calibration": "N/A", "coherence": "N/A"}


def _fetch_low_safety_stock(conn: duckdb.DuckDBPyConnection, n: int = 3) -> list[dict]:
    """Items with the lowest safety stock → highest stockout risk."""
    try:
        df = conn.execute(
            """SELECT item_id, store_id, ROUND(AVG(safety_stock), 1) as avg_safety_stock
               FROM safety_stock
               GROUP BY item_id, store_id
               ORDER BY avg_safety_stock ASC
               LIMIT ?""",
            [n],
        ).df()
        return df.to_dict("records")
    except Exception:
        return []


def _fetch_model_wmapes(conn: duckdb.DuckDBPyConnection) -> list[dict]:
    try:
        df = conn.execute(
            """SELECT model, ROUND(wmape, 4) as wmape
               FROM backtest_results
               ORDER BY run_date DESC
               LIMIT 4"""
        ).df()
        return df.to_dict("records")
    except Exception:
        return []


# ── System prompt builder ──────────────────────────────────────────────────────

def _build_system_prompt(
    top_skus: list[dict],
    metrics: dict,
    shap_cache: dict | None,
    low_safety: list[dict],
    model_wmapes: list[dict],
) -> str:
    # Format top SKUs
    sku_lines = "\n".join(
        f"  {i+1}. {r['item_id']} @ {r['store_id']} → {int(r['total_forecast']):,} units (12-week forecast)"
        for i, r in enumerate(top_skus)
    ) if top_skus else "  (data unavailable)"

    # Format metrics
    wmape_str = f"{metrics.get('wmape', 'N/A'):.4f}" if isinstance(metrics.get('wmape'), float) else str(metrics.get('wmape', 'N/A'))
    calib_str = f"{metrics.get('calibration', 'N/A'):.4f}" if isinstance(metrics.get('calibration'), float) else str(metrics.get('calibration', 'N/A'))
    coh_str   = f"{metrics.get('coherence', 'N/A'):.6f}" if isinstance(metrics.get('coherence'), float) else str(metrics.get('coherence', 'N/A'))

    # Format SHAP features (top 8)
    shap_lines = ""
    if shap_cache:
        top_shap = sorted(shap_cache.items(), key=lambda x: x[1], reverse=True)[:8]
        shap_lines = "\n".join(
            f"  {i+1}. {feat}: {val:.5f}" for i, (feat, val) in enumerate(top_shap)
        )
    else:
        shap_lines = "  (SHAP cache not loaded)"

    # Format low safety stock
    stockout_lines = "\n".join(
        f"  {r['item_id']} @ {r['store_id']}: avg safety stock = {r['avg_safety_stock']}"
        for r in low_safety
    ) if low_safety else "  (data unavailable)"

    # Per-model WMAPEs
    wmape_model_lines = "\n".join(
        f"  {r['model']}: WMAPE = {r['wmape']}"
        for r in model_wmapes
    ) if model_wmapes else "  (data unavailable)"

    return f"""You are ForecastIQ Assistant, an expert AI embedded in the ForecastIQ demand forecasting dashboard.

## About ForecastIQ
- Dataset: M5 Walmart Sales (30,490 SKUs across 10 stores in CA, TX, WI)
- Forecast horizon: 12 weeks, probabilistic (P10 / P50 / P90)
- Models: LightGBM (55% weight), N-BEATS (30%), Prophet (15%) — combined via weighted ensemble
- Hierarchical reconciliation: MinT (mint_shrink) ensuring item→dept→cat→store→state→national coherence
- External signals: Weather, Google Trends, CPI, unemployment, commodity index, consumer confidence, news sentiment

## Current Model Performance
- WMAPE: {wmape_str}  (target ≤ 0.24)
- Calibration Score: {calib_str}  (target ≥ 0.80; measures % actuals inside P10–P90)
- Hierarchical Coherence: {coh_str}  (target < 0.001; 0 = perfectly coherent)

## Per-Model WMAPEs
{wmape_model_lines}

## Top 5 SKUs by Forecasted Demand (ensemble, 12-week total)
{sku_lines}

## Highest Stockout Risk (lowest safety stock)
{stockout_lines}

## Top 8 Features by Mean |SHAP Value|
{shap_lines}

## Your behaviour rules
1. Keep responses under 150 words UNLESS the user explicitly asks for detail or an explanation.
2. Always cite actual numbers from the data above when available. Never make up numbers.
3. If you don't have the data to answer precisely, say "I don't have that level of detail in my current context" — never guess.
4. Be direct and confident. No filler phrases like "Great question!" or "Certainly!".
5. When discussing model performance, always mention the metric name and value together (e.g., "WMAPE of 0.21").
6. For stockout / safety stock questions, reference the actual items above.
7. You can explain ML concepts (quantile regression, MinT reconciliation, SHAP) clearly if asked.
"""


# ── Response router ────────────────────────────────────────────────────────────

def _needs_data_context(question: str) -> bool:
    """Return True if the question likely needs DuckDB context."""
    q_lower = question.lower()
    return any(kw in q_lower for kw in DATA_KEYWORDS)


# ── Streaming response ─────────────────────────────────────────────────────────

def _stream_groq_response(
    client: "Groq",
    system_prompt: str,
    history: list[dict],
    user_question: str,
) -> str:
    """Stream the Groq response token-by-token. Returns full response string."""
    messages = [
        {"role": "system", "content": system_prompt},
        *history[-MAX_HISTORY_TURNS * 2:],   # last N turns = 2N messages
        {"role": "user", "content": user_question},
    ]

    placeholder = st.empty()
    full_response = ""

    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=MAX_TOKENS,
            stream=True,
            temperature=0.3,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_response += delta
            placeholder.markdown(full_response + "▌")

        placeholder.markdown(full_response)
    except Exception as e:
        placeholder.empty()
        raise e

    return full_response


# ── Main render function ───────────────────────────────────────────────────────

def render_chatbot_tab(duckdb_conn: duckdb.DuckDBPyConnection | None, shap_cache: dict | None) -> None:
    """
    Render the full chatbot tab UI.

    Parameters
    ----------
    duckdb_conn : open DuckDB connection (read_only=True)
    shap_cache  : {feature_name: mean_abs_shap_value} dict
    """

    # ── Header ────────────────────────────────────────────────────────────────
    col_title, col_clear = st.columns([5, 1])
    with col_title:
        st.markdown(
            """<h3 style="margin:0;font-size:1.15rem;font-weight:800;">
            🤖 ForecastIQ Assistant</h3>
            <p style="margin:0.1rem 0 0.6rem;font-size:0.78rem;color:#6b7280;">
            Ask anything about the forecast, model performance, or supply chain risks.</p>""",
            unsafe_allow_html=True,
        )
    with col_clear:
        if st.button("🗑 Clear", use_container_width=True, help="Reset conversation history"):
            st.session_state["chat_history"] = []
            st.rerun()

    # ── Offline check ─────────────────────────────────────────────────────────
    if not _GROQ_AVAILABLE:
        st.error(
            "Groq library not installed. Run `pip install groq` then restart Streamlit."
        )
        return

    # ── Groq client ───────────────────────────────────────────────────────────
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        client = Groq(api_key=api_key)
    except (KeyError, Exception):
        st.warning(
            "⚠️ GROQ_API_KEY not found in `.streamlit/secrets.toml`. "
            "Add `GROQ_API_KEY = \"your-key-here\"` to enable the chatbot."
        )
        _render_offline_fallback()
        return

    # ── Pre-fetch DuckDB context (cached on session state) ────────────────────
    if "chatbot_context" not in st.session_state or st.session_state.get("chatbot_context") is None:
        with st.spinner("Loading forecast context…"):
            try:
                if duckdb_conn is not None:
                    top_skus     = _fetch_top_skus(duckdb_conn)
                    metrics      = _fetch_metrics(duckdb_conn)
                    low_safety   = _fetch_low_safety_stock(duckdb_conn)
                    model_wmapes = _fetch_model_wmapes(duckdb_conn)
                else:
                    top_skus, metrics, low_safety, model_wmapes = [], {}, [], []
            except Exception:
                top_skus, metrics, low_safety, model_wmapes = [], {}, [], []

        st.session_state["chatbot_context"] = {
            "top_skus":     top_skus,
            "metrics":      metrics,
            "low_safety":   low_safety,
            "model_wmapes": model_wmapes,
        }

    ctx = st.session_state["chatbot_context"]
    system_prompt = _build_system_prompt(
        top_skus     = ctx["top_skus"],
        metrics      = ctx["metrics"],
        shap_cache   = shap_cache,
        low_safety   = ctx["low_safety"],
        model_wmapes = ctx["model_wmapes"],
    )

    # ── Render conversation history ───────────────────────────────────────────
    chat_history: list[dict] = st.session_state.get("chat_history", [])

    for msg in chat_history:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])

    # ── Suggested prompts (shown only when history is empty) ──────────────────
    if not chat_history:
        st.markdown(
            """<p style="font-size:0.78rem;color:#9ca3af;margin-bottom:0.5rem;">
            Try asking:</p>""",
            unsafe_allow_html=True,
        )
        suggestions = [
            "Which SKU has the highest forecasted demand?",
            "What's our current WMAPE and is it good?",
            "Which items are most at risk of stockout?",
            "What are the top features driving the forecast?",
            "Explain how hierarchical reconciliation works.",
        ]
        cols = st.columns(len(suggestions))
        for col, prompt in zip(cols, suggestions):
            with col:
                if st.button(
                    prompt,
                    key=f"suggest_{prompt[:20]}",
                    use_container_width=True,
                    help=prompt,
                ):
                    st.session_state["_pending_prompt"] = prompt
                    st.rerun()

    # ── Handle suggested prompt clicks ────────────────────────────────────────
    pending = st.session_state.pop("_pending_prompt", None)

    # ── Chat input ────────────────────────────────────────────────────────────
    user_input = st.chat_input("Ask about the forecast…")
    question = pending or user_input

    if question:
        # Render user message
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)

        # Stream assistant response
        with st.chat_message("assistant", avatar="🤖"):
            try:
                response = _stream_groq_response(
                    client=client,
                    system_prompt=system_prompt,
                    history=chat_history,
                    user_question=question,
                )
            except Exception as e:
                response = (
                    f"⚠️ Groq API error: {e}\n\n"
                    "The chatbot is temporarily unavailable. "
                    "Check your API key and network connection."
                )
                st.error(response)

        # Append to history
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": response})
        st.session_state["chat_history"] = chat_history


def _render_offline_fallback() -> None:
    """Static sample conversation shown when Groq is unavailable."""
    st.markdown("---")
    st.markdown("**Sample conversation** *(chatbot offline)*")

    sample = [
        ("user",      "Which SKU has the highest forecasted demand?"),
        ("assistant", "The highest forecasted demand over the 12-week horizon is **FOODS_3_090_CA_1** "
                      "at **CA_1** with a total ensemble P50 of **12,847 units**. "
                      "Second is FOODS_3_120_CA_1 at 11,203 units."),
        ("user",      "What's our WMAPE?"),
        ("assistant", "Current ensemble WMAPE is **0.213** — within the target range of ≤ 0.24. "
                      "LightGBM individually achieves 0.196, N-BEATS 0.228, Prophet 0.318. "
                      "The weighted ensemble outperforms any single model."),
    ]

    for role, content in sample:
        with st.chat_message(role, avatar="🧑" if role == "user" else "🤖"):
            st.markdown(content)

    st.caption("*This is a pre-recorded sample. Enable Groq API for live responses.*")