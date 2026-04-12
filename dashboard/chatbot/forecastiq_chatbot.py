#!/usr/bin/env python3
"""
ForecastIQ Chatbot — Standalone Terminal Script
Team Neural | Prama Innovations Hackathon | DAIICT

HOW TO RUN:
  1. pip install groq duckdb
  2. Set your Groq API key:
       export GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxx"
     OR just paste it when prompted on startup.
  3. Set your DB path (default: data/warehouse/forecasts.duckdb):
       export FORECASTIQ_DB_PATH="/path/to/your/forecasts.duckdb"
  4. python forecastiq_chatbot.py

COMMANDS IN CHAT:
  /help     — show example questions
  /stats    — print live DB summary
  /clear    — reset conversation history
  /quit     — exit
"""

import os
import sys
import duckdb
from groq import Groq
export GROQ_API_KEY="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"
export FORECASTIQ_DB_PATH="/home/netty/Documents/daict/Neural-files-/data/warehouse/forecasts.duckdb"

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

DEFAULT_DB_PATH = "data/warehouse/forecasts.duckdb"
MODEL_NAME      = "llama-3.3-70b-versatile"
MAX_HISTORY     = 6        # last N turns sent to API
MAX_TOKENS      = 512

COLORS = {
    "cyan":   "\033[96m",
    "green":  "\033[92m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "bold":   "\033[1m",
    "reset":  "\033[0m",
    "dim":    "\033[2m",
}

def c(color, text):
    return f"{COLORS.get(color,'')}{text}{COLORS['reset']}"


# ─────────────────────────────────────────────
# DATABASE QUERIES — build context snapshot
# ─────────────────────────────────────────────

def load_db_context(db_path: str) -> dict:
    """
    Query all 5 tables and return a structured context dict.
    This runs once at startup and is embedded into the system prompt.
    """
    try:
        conn = duckdb.connect(db_path, read_only=True)
    except Exception as e:
        print(c("red", f"[ERROR] Could not open database: {e}"))
        sys.exit(1)

    ctx = {}

    # ── forecasts table ──────────────────────────────────────────────
    # Top 5 item-level SKUs by total P50 forecast demand
    top_skus = conn.execute("""
        SELECT item_id, store_id, dept_id, cat_id, state_id,
               ROUND(SUM(p50), 1) AS total_p50,
               ROUND(SUM(p10), 1) AS total_p10,
               ROUND(SUM(p90), 1) AS total_p90,
               COUNT(*) AS weeks
        FROM forecasts
        WHERE model = 'ensemble' AND level = 'item'
        GROUP BY item_id, store_id, dept_id, cat_id, state_id
        ORDER BY total_p50 DESC
        LIMIT 5
    """).df()
    ctx["top_skus"] = top_skus

    # Date range
    date_range = conn.execute("""
        SELECT MIN(forecast_date) AS start_date,
               MAX(forecast_date) AS end_date,
               COUNT(DISTINCT forecast_date) AS n_weeks
        FROM forecasts
    """).fetchone()
    ctx["date_range"] = date_range

    # Distinct models and levels
    ctx["models"] = [r[0] for r in conn.execute("SELECT DISTINCT model FROM forecasts").fetchall()]
    ctx["levels"] = [r[0] for r in conn.execute("SELECT DISTINCT level FROM forecasts").fetchall()]
    ctx["total_forecast_rows"] = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]

    # National-level ensemble totals per week
    national = conn.execute("""
        SELECT forecast_date,
               ROUND(p10, 1) AS p10, ROUND(p50, 1) AS p50, ROUND(p90, 1) AS p90
        FROM forecasts
        WHERE model = 'ensemble' AND level = 'national'
        ORDER BY forecast_date
        LIMIT 5
    """).df()
    ctx["national_forecast"] = national

    # ── backtest_results table ──────────────────────────────────────
    backtest_summary = conn.execute("""
        SELECT model,
               ROUND(AVG(wmape), 4)           AS avg_wmape,
               ROUND(AVG(mape), 4)            AS avg_mape,
               ROUND(AVG(calibration), 4)     AS avg_calibration,
               ROUND(AVG(coherence_score), 6) AS avg_coherence
        FROM backtest_results
        GROUP BY model
        ORDER BY avg_wmape ASC
    """).df()
    ctx["backtest_summary"] = backtest_summary

    # Best model
    best_model = backtest_summary.iloc[0]
    ctx["best_model_name"] = best_model["model"]
    ctx["best_wmape"] = best_model["avg_wmape"]
    ctx["best_calibration"] = best_model["avg_calibration"]

    # Level breakdown for ensemble
    ensemble_by_level = conn.execute("""
        SELECT level,
               ROUND(AVG(wmape), 4)       AS avg_wmape,
               ROUND(AVG(calibration), 4) AS avg_calibration,
               ROUND(AVG(coherence_score), 6) AS avg_coherence
        FROM backtest_results
        WHERE model = 'ensemble'
        GROUP BY level
        ORDER BY avg_wmape ASC
    """).df()
    ctx["ensemble_by_level"] = ensemble_by_level

    # ── safety_stock table ─────────────────────────────────────────
    safety_summary = conn.execute("""
        SELECT COUNT(DISTINCT item_id || store_id) AS n_skus,
               ROUND(AVG(safety_stock), 1)         AS avg_safety_stock,
               ROUND(MIN(safety_stock), 1)         AS min_safety_stock,
               ROUND(MAX(safety_stock), 1)         AS max_safety_stock,
               ROUND(AVG(service_level), 3)        AS avg_service_level,
               ROUND(AVG(lead_time_weeks), 1)      AS avg_lead_time
        FROM safety_stock
    """).fetchone()
    ctx["safety_summary"] = safety_summary

    top_safety = conn.execute("""
        SELECT item_id, store_id,
               ROUND(safety_stock, 1)       AS safety_stock,
               ROUND(safety_stock_units, 0) AS units,
               ROUND(service_level, 2)      AS svc_level
        FROM safety_stock
        ORDER BY safety_stock DESC
        LIMIT 5
    """).df()
    ctx["top_safety"] = top_safety

    # ── scenario_results table ────────────────────────────────────
    scenarios = conn.execute("""
        SELECT DISTINCT scenario_type, scenario_label,
               parameter_name,
               ROUND(AVG(parameter_value), 2)  AS param_value,
               ROUND(AVG(delta_pct), 2)         AS avg_delta_pct,
               level
        FROM scenario_results
        WHERE level = 'national'
        GROUP BY scenario_type, scenario_label, parameter_name, level
        ORDER BY scenario_type
    """).df()
    ctx["scenarios"] = scenarios

    # ── actuals table ─────────────────────────────────────────────
    actuals_summary = conn.execute("""
        SELECT COUNT(*)                         AS n_rows,
               COUNT(DISTINCT item_id)          AS n_items,
               COUNT(DISTINCT store_id)         AS n_stores,
               ROUND(SUM(actual_sales), 0)      AS total_sales,
               ROUND(AVG(actual_sales), 2)      AS avg_weekly_sales,
               MIN(forecast_date)               AS earliest,
               MAX(forecast_date)               AS latest
        FROM actuals
    """).fetchone()
    ctx["actuals_summary"] = actuals_summary

    conn.close()
    return ctx


# ─────────────────────────────────────────────
# SYSTEM PROMPT BUILDER
# ─────────────────────────────────────────────

def build_system_prompt(ctx: dict) -> str:
    top_skus_str = "\n".join(
        f"  {i+1}. {row.item_id} @ {row.store_id} "
        f"(dept={row.dept_id}, cat={row.cat_id}, state={row.state_id}) "
        f"— total P50={row.total_p50:,.1f} units over {row.weeks} weeks "
        f"[P10={row.total_p10:,.1f}, P90={row.total_p90:,.1f}]"
        for i, row in ctx["top_skus"].iterrows()
    )

    backtest_str = "\n".join(
        f"  {row.model}: WMAPE={row.avg_wmape:.4f}, "
        f"Calibration={row.avg_calibration:.4f}, "
        f"Coherence={row.avg_coherence}"
        for _, row in ctx["backtest_summary"].iterrows()
    )

    level_str = "\n".join(
        f"  Level={row.level}: WMAPE={row.avg_wmape:.4f}, "
        f"Calibration={row.avg_calibration:.4f}, "
        f"Coherence={row.avg_coherence}"
        for _, row in ctx["ensemble_by_level"].iterrows()
    )

    ss = ctx["safety_summary"]
    safety_str = (
        f"  {ss[0]} SKUs tracked | avg safety stock={ss[1]} units | "
        f"min={ss[2]}, max={ss[3]} | "
        f"avg service level={ss[4]*100:.1f}% | avg lead time={ss[5]} weeks"
    )

    top_ss_str = "\n".join(
        f"  {row.item_id} @ {row.store_id}: {row.units:.0f} units "
        f"(svc_level={row.svc_level*100:.0f}%)"
        for _, row in ctx["top_safety"].iterrows()
    )

    scenario_str = "\n".join(
        f"  {row.scenario_label}: national avg delta = {row.avg_delta_pct:+.1f}%"
        for _, row in ctx["scenarios"].iterrows()
    )

    nat = ctx["national_forecast"]
    nat_str = "\n".join(
        f"  {str(row.forecast_date)[:10]}: P10={row.p10:,.1f}, "
        f"P50={row.p50:,.1f}, P90={row.p90:,.1f}"
        for _, row in nat.iterrows()
    )

    a = ctx["actuals_summary"]
    dr = ctx["date_range"]

    return f"""You are ForecastIQ, an intelligent supply chain demand forecasting assistant for Team Neural at the Prama Innovations Hackathon at DAIICT. You have full knowledge of the ForecastIQ system and its DuckDB warehouse.

═══════════════════════════════════════════════
PROJECT OVERVIEW
═══════════════════════════════════════════════
- Dataset: M5 Walmart Sales (30,490 SKUs across CA, TX, WI stores)
- Forecast horizon: 12 weeks ahead
- Models: 3-model ensemble — LightGBM (55%), N-BEATS (30%), Prophet (15%)
- Forecast type: Probabilistic — P10 (conservative), P50 (median), P90 (optimistic)
- Hierarchical reconciliation: MinT shrinkage (6 levels: item → dept → cat → store → state → national)
- Database: 5 tables (forecasts, backtest_results, safety_stock, scenario_results, actuals)
- Forecast date range: {str(dr[0])[:10]} to {str(dr[1])[:10]} ({dr[2]} weeks)
- Total forecast rows in DB: {ctx["total_forecast_rows"]:,}

═══════════════════════════════════════════════
FORECASTS TABLE — TOP 5 SKUS BY DEMAND (ensemble P50)
═══════════════════════════════════════════════
{top_skus_str}

NATIONAL-LEVEL ENSEMBLE FORECASTS (first 5 weeks):
{nat_str}

═══════════════════════════════════════════════
BACKTEST RESULTS — MODEL PERFORMANCE
═══════════════════════════════════════════════
By model (lower WMAPE = better):
{backtest_str}

Ensemble performance by hierarchy level:
{level_str}

Notes:
- Calibration target: ≥0.80 (80% of actuals should fall in P10–P90 band)
- WMAPE target: 0.16–0.24 for ensemble
- Coherence target: <0.001 after MinT reconciliation

═══════════════════════════════════════════════
SAFETY STOCK TABLE
═══════════════════════════════════════════════
Summary: {safety_str}

Top 5 SKUs by safety stock requirement:
{top_ss_str}

Formula: Safety_Stock = Z × sigma × sqrt(lead_time)
  where Z=1.645 (95% service level), sigma derived from (P90-P10)/(2×1.645)

═══════════════════════════════════════════════
SCENARIO SIMULATION RESULTS (national level)
═══════════════════════════════════════════════
{scenario_str}

Scenario types modelled: port_shutdown, demand_spike, weather_event, price_increase

═══════════════════════════════════════════════
ACTUALS TABLE
═══════════════════════════════════════════════
- Rows: {a[0]:,} | Items: {a[1]} | Stores: {a[2]}
- Total historical sales: {a[3]:,.0f} units
- Avg weekly sales per SKU: {a[4]:.1f} units
- Date range: {str(a[5])[:10]} to {str(a[6])[:10]}

═══════════════════════════════════════════════
RESPONSE RULES
═══════════════════════════════════════════════
1. Always cite SPECIFIC numbers from the data above when answering.
2. Keep responses under 150 words unless the user asks for detail.
3. If asked something not in the data above, say: "I don't have that data in the current snapshot — try querying the DB directly."
4. Use supply chain terminology correctly: WMAPE, P10/P50/P90, safety stock, service level, MinT reconciliation.
5. You can explain what each metric means if asked.
6. Be concise, confident, and data-driven. No fluff."""


# ─────────────────────────────────────────────
# CHAT ENGINE
# ─────────────────────────────────────────────

def chat(client: Groq, system_prompt: str, history: list, user_input: str) -> str:
    """Send a message and stream the response back."""
    messages = [{"role": "system", "content": system_prompt}]

    # include last N turns
    messages += history[-MAX_HISTORY * 2:]
    messages.append({"role": "user", "content": user_input})

    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            messages=messages,
            stream=True,
        )
        full_response = ""
        print(c("green", "\nForecastIQ: "), end="", flush=True)
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
            full_response += delta
        print("\n")
        return full_response

    except Exception as e:
        err = f"[API ERROR] {e}"
        print(c("red", f"\n{err}\n"))
        return err


# ─────────────────────────────────────────────
# HELPER COMMANDS
# ─────────────────────────────────────────────

HELP_TEXT = """
╔══════════════════════════════════════════════════════════════╗
║               ForecastIQ Chatbot — Example Questions         ║
╠══════════════════════════════════════════════════════════════╣
║  FORECASTS                                                   ║
║  • Which SKU has the highest forecasted demand?              ║
║  • What is the P50 forecast for FOODS_3_120 at CA_1?         ║
║  • What is the forecast uncertainty range (P10 vs P90)?      ║
║  • How many weeks of forecasts are in the database?          ║
║                                                              ║
║  PERFORMANCE METRICS                                         ║
║  • What is the ensemble WMAPE?                               ║
║  • How well-calibrated are the predictions?                  ║
║  • Which model performs best — LightGBM or Prophet?          ║
║  • What does WMAPE mean?                                     ║
║                                                              ║
║  SAFETY STOCK                                                ║
║  • Which SKU needs the most safety stock?                    ║
║  • What service level is the safety stock targeting?         ║
║  • How is safety stock calculated in this system?            ║
║                                                              ║
║  SCENARIOS                                                   ║
║  • What happens to demand in a port shutdown scenario?       ║
║  • How does a 15% price increase affect forecasts?           ║
║  • What is the impact of a demand spike?                     ║
║                                                              ║
║  SYSTEM                                                      ║
║  • How does the 3-model ensemble work?                       ║
║  • What is MinT hierarchical reconciliation?                 ║
║  • What is the M5 Walmart dataset?                           ║
╠══════════════════════════════════════════════════════════════╣
║  COMMANDS: /help  /stats  /clear  /quit                      ║
╚══════════════════════════════════════════════════════════════╝
"""

def print_stats(ctx: dict):
    print(c("cyan", "\n══ Live DB Snapshot ══════════════════════════════"))
    dr = ctx["date_range"]
    print(f"  Forecast range : {str(dr[0])[:10]} → {str(dr[1])[:10]} ({dr[2]} weeks)")
    print(f"  Forecast rows  : {ctx['total_forecast_rows']:,}")
    print(f"  Models         : {', '.join(ctx['models'])}")
    print(f"  Levels         : {', '.join(ctx['levels'])}")
    print(f"\n  Top SKU        : {ctx['top_skus'].iloc[0]['item_id']} @ "
          f"{ctx['top_skus'].iloc[0]['store_id']} "
          f"(P50={ctx['top_skus'].iloc[0]['total_p50']:,.1f} units)")
    bm = ctx["backtest_summary"]
    best = bm.iloc[0]
    print(f"  Best WMAPE     : {best['model']} = {best['avg_wmape']:.4f}")
    ss = ctx["safety_summary"]
    print(f"  Safety stock   : {ss[0]} SKUs | avg {ss[1]} units | {ss[4]*100:.0f}% svc level")
    scen = ctx["scenarios"]
    print(f"  Scenarios      : {len(scen)} types modelled")
    print(c("cyan", "══════════════════════════════════════════════════\n"))


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────

BANNER = r"""
 ______                                 _   _____  _____ 
|  ____|                               | | |_   _|/ __  \
| |__ ___  _ __ ___  ___ __ _ ___| |_  | |  | | | | | |
|  __/ _ \| '__/ _ \/ __/ _` / __| __| | |  | |  | | | |
| | | (_) | | |  __/ (_| (_| \__ \ |_ _| |_ | |__| |__| |
|_|  \___/|_|  \___|\___\__,_|___/\__|_____|\____/\____/ 
     Predictive Demand Forecasting · Team Neural · DAIICT
"""

def get_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        print(c("dim", "  ✓ Groq API key loaded from environment."))
        return key
    print(c("yellow", "\n  No GROQ_API_KEY environment variable found."))
    print(c("dim",    "  Get a free key at: https://console.groq.com"))
    key = input(c("bold", "  Paste your Groq API key here: ")).strip()
    if not key:
        print(c("red", "  No key provided. Exiting."))
        sys.exit(1)
    return key

def get_db_path() -> str:
    path = os.environ.get("FORECASTIQ_DB_PATH", "").strip()
    if not path:
        path = DEFAULT_DB_PATH
    if not os.path.exists(path):
        print(c("yellow", f"\n  DB not found at default path: {path}"))
        path = input(c("bold", "  Enter full path to forecasts.duckdb: ")).strip()
    if not os.path.exists(path):
        print(c("red", f"  File not found: {path}. Exiting."))
        sys.exit(1)
    return path


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def main():
    print(c("cyan", BANNER))

    # — Setup —
    db_path = get_db_path()
    api_key = get_api_key()

    print(c("dim", "\n  Loading database context..."), end="", flush=True)
    ctx = load_db_context(db_path)
    system_prompt = build_system_prompt(ctx)
    print(c("green", " done."))

    client = Groq(api_key=api_key)
    history = []

    print(c("dim", f"\n  Database : {db_path}"))
    print(c("dim",   f"  Model    : {MODEL_NAME}"))
    print(c("dim",   f"  History  : last {MAX_HISTORY} turns sent per request"))
    print(c("dim",   "\n  Type /help to see example questions. Type /quit to exit.\n"))
    print(c("cyan",  "━" * 60))

    while True:
        try:
            user_input = input(c("bold", "You: ")).strip()
        except (KeyboardInterrupt, EOFError):
            print(c("dim", "\n\n  Goodbye!\n"))
            break

        if not user_input:
            continue

        # — Built-in commands —
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print(c("dim", "\n  Goodbye!\n"))
            break

        elif user_input.lower() == "/help":
            print(HELP_TEXT)
            continue

        elif user_input.lower() == "/stats":
            print_stats(ctx)
            continue

        elif user_input.lower() == "/clear":
            history = []
            print(c("dim", "  Conversation history cleared.\n"))
            continue

        # — Call the LLM —
        response = chat(client, system_prompt, history, user_input)

        # — Update history —
        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant", "content": response})

        print(c("cyan", "─" * 60))


if __name__ == "__main__":
    main()
