import streamlit as st
import duckdb
import pandas as pd
import os
import ast
import json
from pathlib import Path
from typing import Dict, Optional, List

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – adjust these paths to where you placed the files
# ──────────────────────────────────────────────────────────────────────────────

DUCKDB_PATH = "forecasts.duckdb"           # Path to your downloaded DuckDB file
SHAP_CACHE_PATH = "shap_chart.py"          # Your shap_chart.py (or shap_cache.pkl)
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "your_groq_api_key_here")

# Try to import Groq
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    st.error("Groq not installed. Run: pip install groq")

# ──────────────────────────────────────────────────────────────────────────────
# DUCKDB HELPER (fixed column name)
# ──────────────────────────────────────────────────────────────────────────────

class DuckDBHelper:
    def __init__(self, db_path: str = DUCKDB_PATH):
        self.db_path = db_path
        self.conn = None

    def connect(self):
        if self.conn is None:
            try:
                self.conn = duckdb.connect(self.db_path, read_only=True)
            except Exception as e:
                st.warning(f"Could not connect to DuckDB: {e}")

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None

    def get_top_skus_by_demand(self, limit: int = 5) -> Optional[pd.DataFrame]:
        self.connect()
        if not self.conn:
            return None
        try:
            query = f"""
                SELECT item_id, store_id, SUM(p50) as total_p50_demand
                FROM forecasts
                WHERE model = 'ensemble' AND level = 'item'
                GROUP BY item_id, store_id
                ORDER BY total_p50_demand DESC
                LIMIT {limit}
            """
            return self.conn.execute(query).df()
        except Exception as e:
            st.warning(f"Error in top SKUs: {e}")
            return None

    def get_metrics_summary(self) -> Optional[Dict]:
        """Fixed column name: coherence_score instead of coherence"""
        self.connect()
        if not self.conn:
            return None
        try:
            query = """
                SELECT model, wmape, calibration, coherence_score
                FROM backtest_results
                WHERE model = 'ensemble'
                ORDER BY run_date DESC
                LIMIT 1
            """
            df = self.conn.execute(query).df()
            if df.empty:
                return None
            return {
                'wmape': float(df['wmape'].iloc[0]),
                'calibration': float(df['calibration'].iloc[0]),
                'coherence': float(df['coherence_score'].iloc[0])
            }
        except Exception as e:
            st.warning(f"Metrics query failed: {e}")
            return None

    def get_forecast_summary(self) -> Optional[Dict]:
        self.connect()
        if not self.conn:
            return None
        try:
            query = """
                SELECT 
                    AVG(p50) as avg_weekly_demand,
                    COUNT(DISTINCT item_id || '_' || store_id) as num_skus,
                    MIN(forecast_date) as min_date,
                    MAX(forecast_date) as max_date
                FROM forecasts
                WHERE model = 'ensemble' AND level = 'item'
            """
            df = self.conn.execute(query).df()
            if df.empty:
                return None
            return {
                'avg_weekly_demand': float(df['avg_weekly_demand'].iloc[0]),
                'num_skus': int(df['num_skus'].iloc[0]),
                'min_date': str(df['min_date'].iloc[0]),
                'max_date': str(df['max_date'].iloc[0])
            }
        except Exception as e:
            st.warning(f"Forecast summary failed: {e}")
            return None

    def get_category_demand(self, category: str = 'FOODS') -> Optional[float]:
        self.connect()
        if not self.conn:
            return None
        try:
            query = f"""
                SELECT SUM(p50) as total_demand
                FROM forecasts
                WHERE model = 'ensemble' AND level = 'cat' AND cat_id = '{category}'
            """
            df = self.conn.execute(query).df()
            return float(df['total_demand'].iloc[0]) if not df.empty else None
        except Exception:
            return None

    def get_stockout_risk_items(self, threshold: float = 0.3) -> Optional[pd.DataFrame]:
        self.connect()
        if not self.conn:
            return None
        try:
            query = f"""
                SELECT 
                    item_id, store_id,
                    AVG(p50) as avg_demand,
                    AVG((p90 - p10) / NULLIF(p50, 0)) as uncertainty_ratio
                FROM forecasts
                WHERE model = 'ensemble' AND level = 'item' AND p50 > 0
                GROUP BY item_id, store_id
                HAVING uncertainty_ratio > {threshold}
                ORDER BY uncertainty_ratio DESC
                LIMIT 5
            """
            return self.conn.execute(query).df()
        except Exception as e:
            st.warning(f"Stockout risk failed: {e}")
            return None

# ──────────────────────────────────────────────────────────────────────────────
# SHAP CACHE LOADER (works with .pkl or .py dict file)
# ──────────────────────────────────────────────────────────────────────────────

def load_shap_cache(path: str) -> Dict[str, float]:
    default_cache = {
        "sales_lag_1w": 0.812, "sales_lag_4w": 0.634, "sales_roll_mean_4w": 0.571,
        "sell_price": 0.438, "sales_lag_13w": 0.401, "is_holiday": 0.287,
        "avg_temp_f": 0.241, "trend_index": 0.198,
    }
    if not os.path.exists(path):
        st.warning(f"SHAP file not found at {path}. Using defaults.")
        return default_cache

    try:
        with open(path, 'rb') as f:
            # Try pickle first
            try:
                return pickle.load(f)
            except (pickle.PickleError, TypeError, ValueError):
                # Not pickle -> read as text
                f.seek(0)
                content = f.read().decode('utf-8')
                # Try JSON
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    # Try Python dict literal (e.g., shap_chart.py)
                    start = content.find('{')
                    end = content.rfind('}')
                    if start != -1 and end != -1:
                        dict_str = content[start:end+1]
                        return ast.literal_eval(dict_str)
                    else:
                        raise ValueError("No dict found")
    except Exception as e:
        st.warning(f"Could not load SHAP cache: {e}. Using defaults.")
        return default_cache

# ──────────────────────────────────────────────────────────────────────────────
# CHATBOT LOGIC
# ──────────────────────────────────────────────────────────────────────────────

DATA_KEYWORDS = ['sku', 'demand', 'forecast', 'highest', 'lowest', 'stockout',
                 'units', 'sales', 'item', 'store', 'category', 'total', 'average',
                 'which', 'how many', 'how much', 'show me', 'what is the',
                 'risk', 'uncertainty', 'confidence', 'safety stock']

def needs_data(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in DATA_KEYWORDS)

def fetch_context_data(question: str, db: DuckDBHelper, shap_cache: Dict) -> str:
    parts = []
    q = question.lower()

    # Top SKUs
    if any(k in q for k in ['highest', 'top', 'most', 'which sku']):
        top = db.get_top_skus_by_demand(5)
        if top is not None and not top.empty:
            parts.append("**Top 5 SKUs by demand:**")
            for _, r in top.iterrows():
                parts.append(f"- {r['item_id']} at {r['store_id']}: {r['total_p50_demand']:.0f} units")

    # Stockout risk
    if any(k in q for k in ['stockout', 'risk', 'uncertainty']):
        risk = db.get_stockout_risk_items()
        if risk is not None and not risk.empty:
            parts.append("\n**High stockout risk items:**")
            for _, r in risk.iterrows():
                parts.append(f"- {r['item_id']} at {r['store_id']}: uncertainty ratio {r['uncertainty_ratio']:.2f}")

    # Category demand
    for cat in ['FOODS', 'HOBBIES', 'HOUSEHOLD']:
        if cat.lower() in q:
            demand = db.get_category_demand(cat)
            if demand is not None:
                parts.append(f"\n**{cat} total demand:** {demand:.0f} units")

    # Metrics
    if any(k in q for k in ['accuracy', 'wmape', 'calibration', 'performance']):
        metrics = db.get_metrics_summary()
        if metrics:
            parts.append("\n**Model performance:**")
            parts.append(f"- WMAPE: {metrics['wmape']:.4f}")
            parts.append(f"- Calibration: {metrics['calibration']:.4f}")
            parts.append(f"- Coherence: {metrics['coherence']:.4f}")

    # Overview
    if any(k in q for k in ['overview', 'summary', 'total', 'average']):
        summ = db.get_forecast_summary()
        if summ:
            parts.append("\n**Forecast overview:**")
            parts.append(f"- Avg weekly demand: {summ['avg_weekly_demand']:.0f} units")
            parts.append(f"- Number of SKUs: {summ['num_skus']}")
            parts.append(f"- Date range: {summ['min_date']} to {summ['max_date']}")

    # SHAP features
    if any(k in q for k in ['important', 'feature', 'shap', 'why', 'factor']):
        top_feats = sorted(shap_cache.items(), key=lambda x: x[1], reverse=True)[:8]
        parts.append("\n**Top 8 important features (SHAP):**")
        for f, v in top_feats:
            parts.append(f"- {f}: {v:.3f}")

    return "\n".join(parts) if parts else "No specific data retrieved."

def build_system_prompt(db: DuckDBHelper, shap_cache: Dict) -> str:
    prompt = """You are ForecastIQ assistant for demand forecasting (M5 Walmart data). 
Three‑model ensemble (LightGBM, N‑BEATS, Prophet) with MinT reconciliation. 
Keep answers concise (<150 words), cite numbers when available, be honest if data missing.
"""
    summ = db.get_forecast_summary()
    if summ:
        prompt += f"\n**Current forecast:** {summ['num_skus']} SKUs, avg weekly demand {summ['avg_weekly_demand']:.0f} units.\n"
    metrics = db.get_metrics_summary()
    if metrics:
        prompt += f"**Performance:** WMAPE={metrics['wmape']:.3f}, Calibration={metrics['calibration']:.3f}\n"
    if shap_cache:
        top = sorted(shap_cache.items(), key=lambda x: x[1], reverse=True)[:5]
        prompt += "**Top features:** " + ", ".join([f"{f} ({v:.2f})" for f, v in top]) + "\n"
    return prompt

def get_chatbot_response(question: str, history: List[Dict], db: DuckDBHelper,
                         shap_cache: Dict, client, system_prompt: str) -> str:
    if not client:
        return "❌ Groq API not available. Check API key and internet."
    try:
        data_needed = needs_data(question)
        context = fetch_context_data(question, db, shap_cache) if data_needed else ""
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history[-6:])
        user_msg = f"{question}\n\n**Data:**\n{context}" if context else question
        messages.append({"role": "user", "content": user_msg})
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ API error: {str(e)}"

# ──────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="ForecastIQ Chatbot", layout="wide")
    st.title("🤖 AI Forecast Assistant")
    st.markdown("Ask about forecasts, SKUs, performance, or features.")

    # Initialise session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "db_helper" not in st.session_state:
        st.session_state.db_helper = DuckDBHelper()
    if "shap_cache" not in st.session_state:
        st.session_state.shap_cache = load_shap_cache(SHAP_CACHE_PATH)

    # Groq client
    groq_client = None
    if GROQ_AVAILABLE and GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here":
        try:
            groq_client = Groq(api_key=GROQ_API_KEY)
        except Exception as e:
            st.error(f"Groq init failed: {e}")

    # System prompt
    system_prompt = build_system_prompt(st.session_state.db_helper, st.session_state.shap_cache)

    # Sidebar with clear button and info
    with st.sidebar:
        if st.button("🗑️ Clear chat"):
            st.session_state.chat_history = []
            st.rerun()
        st.markdown("---")
        st.info("💡 **Example questions:**\n- Which SKU has highest demand?\n- Show stockout risks\n- How accurate is the model?\n- Why is weather important?")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if user_input := st.chat_input("Ask about the forecast..."):
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = get_chatbot_response(
                    question=user_input,
                    history=st.session_state.chat_history[:-1],  # exclude current user msg
                    db=st.session_state.db_helper,
                    shap_cache=st.session_state.shap_cache,
                    client=groq_client,
                    system_prompt=system_prompt
                )
                st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()

if __name__ == "__main__":
    main()
