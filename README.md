<div align="center">

# ⚡ ForecastIQ

### **Probabilistic Demand Forecasting & Supply Chain Resilience Platform**

*Enterprise-grade multi-model ML forecasting (LightGBM · N-BEATS · Prophet), MinT hierarchical reconciliation, SHAP explainability, what-if scenario simulation, embedded DuckDB analytics, and a dual-interface showcase (Streamlit + Next.js 16).*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Next.js](https://img.shields.io/badge/Next.js-16.2-000000?style=for-the-badge&logo=next.js&logoColor=white)](https://nextjs.org/)
[![React](https://img.shields.io/badge/React-19.2-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![DuckDB](https://img.shields.io/badge/DuckDB-OLAP%20Warehouse-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Quantile%20GBDT-9ACD32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/N--BEATS-PyTorch%20%2F%20NeuralForecast-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://nixtlaverse.nixtla.io/neuralforecast/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.3%2070B-F55036?style=for-the-badge)](https://groq.com/)

**Built by Team Neural · Prama Innovations Hackathon · DAIICT (26-Hour Sprint)**

[Architecture](#-system-architecture) · [Models & Math](#-ml-architecture--mathematical-foundations) · [Dual UI Showcase](#-dual-interface-showcase) · [One-Click Launch](#-one-click-local-showcase-windows) · [Repo Audit](#-engineering-transparency--current-status)

</div>

---

## Executive Summary

Modern supply chains break when teams rely on **point forecasts** ("we will sell 100 units") that ignore uncertainty, fail to reconcile across store-to-national hierarchies, and cannot react to external shocks.

**ForecastIQ** converts 5 years of **Walmart M5 retail demand** (~30,490 SKUs across 10 stores in CA, TX, WI) fused with **6 macroeconomic, weather, and behavioral signal streams** into **calibrated P10 / P50 / P90 probabilistic forecasts** for a 12-week horizon.

| Business Problem | ForecastIQ Solution |
|---|---|
| Point estimates hide stockout & overstock risk | **Quantile probabilistic bands (P10 / P50 / P90)** drive automated safety stock sizing |
| Bottom-up vs. top-down forecasts disagree | **MinT shrinkage reconciliation** guarantees mathematical coherence across 6 hierarchy levels |
| Black-box ML predictions lack planner trust | **SHAP feature attribution** + signal toggles expose exactly *why* demand shifts |
| Static spreadsheets break under disruptions | **Analytical what-if simulator** models port shutdowns, competitor promos, price changes, and demand shocks with zero retraining |
| Executives need instant answers, not SQL | **DuckDB-grounded AI Assistant** (`llama-3.3-70b-versatile` via Groq) answers natural-language forecast queries |

---

## One-Click Local Showcase (Windows)

Double-click either launcher to **automatically verify prerequisites**, **prompt to install anything missing**, verify the embedded **DuckDB warehouse**, and launch the apps locally with browser auto-open:

| Launcher | Location | What It Does |
|---|---|---|
| **`START_FORECASTIQ.bat`** | Root folder | Audits Python, pip, DuckDB, model artifacts, optional Groq key, Node.js, npm & `frontend/node_modules`. Lets you launch **Full Stack**, **Streamlit Analytics (`:8501`)**, or **Next.js Portal (`:3000`)**. |
| **`START_FRONTEND.bat`** | `frontend/` | Standalone launcher for the Next.js 16 web portal (`:3000`). Audits Node.js, npm & `node_modules` and installs missing dependencies on confirmation. |

> **No database server to install:** `data/warehouse/forecasts.duckdb` is an **embedded OLAP database** shipped directly in this repository (~780 KB).

---

## System Architecture

```mermaid
flowchart TB
    subgraph L1["1. Data Ingestion & External Signal Fusion"]
        M5["Walmart M5 Retail CSVs\n(sales, calendar, sell_prices)"]
        EXT["6 External Signal Streams\n(Weather, Google Trends, Macro CPI/Fuel,\nCommodity Index, Consumer Confidence, News Sentiment)"]
    end

    subgraph L2["2. Feature Engineering & Preprocessing"]
        PREP["Melt Wide -> Long (~58.3M rows)\nWeekly Aggregation (~8.3M rows)\nPrice Joins & Train/Test Split"]
        FEAT["Unified Feature Store\n43 Numeric + 5 Categorical Features\n(Lags, Rolling Stats, Events, SNAP, External Signals)"]
    end

    subgraph L3["3. Three-Tier Probabilistic ML Ensemble"]
        LGB["LightGBM Quantile (55%)\n3 Separate Boosters: P10 / P50 / P90\nGlobal Cross-SKU Patterns"]
        NBEATS["N-BEATS Deep Learning (30%)\nPyTorch + NeuralForecast MQLoss\n52w Lookback -> 12w Horizon"]
        PROPHET["Prophet Statistical (15%)\nMultiplicative Seasonality + US Holidays\n10 External Regressors"]
    end

    subgraph L4["4. Post-Processing & Storage"]
        ENS["Weighted Quantile Ensemble\n(Auto 2-Model Fallback: 65% LGB / 35% Prophet)"]
        MINT["MinT Shrinkage Reconciliation\n6 Levels: Item -> Dept -> Cat -> Store -> State -> National"]
        SS["Safety Stock Automation\nZ * sigma * sqrt(Lead Time)"]
        DB[("DuckDB OLAP Warehouse\nforecasts.duckdb")]
        SHAP["SHAP Attribution Cache\n(models/shap_cache.pkl)"]
    end

    subgraph L5["5. Dual Presentation Layer"]
        ST["Streamlit Analytics Workbench (:8501)\nDemo | Standard | Benchmarking + Scenario Sim"]
        NEXT["Next.js 16 Web Showcase (:3000)\nLanding | Data Hub | Forecasting | Planning | Chatbot UI"]
        BOT["AI Assistant Module\nGroq Llama 3.3 70B + DuckDB Context"]
    end

    M5 --> PREP
    PREP --> FEAT
    EXT --> FEAT
    FEAT --> LGB
    FEAT --> NBEATS
    FEAT --> PROPHET
    LGB --> ENS
    NBEATS --> ENS
    PROPHET --> ENS
    ENS --> MINT
    MINT --> SS
    MINT --> DB
    SS --> DB
    LGB --> SHAP
    DB --> ST
    SHAP --> ST
    DB --> BOT
    ST -. "Companion Web Portal" .-> NEXT
```

### Runtime Request & Showcase Flow

```mermaid
sequenceDiagram
    actor User as Presenter / Planner
    participant ST as Streamlit Dashboard (:8501)
    participant DB as DuckDB (forecasts.duckdb)
    participant Sim as Scenario & Adjuster Engine
    participant AI as Groq LLM (Optional)

    User->>ST: Open Demo / Standard / Benchmarking Mode
    ST->>DB: Parameterized SQL (read_only=True)
    DB-->>ST: P10/P50/P90 forecasts, actuals, safety stock, backtest metrics
    ST-->>User: Interactive Plotly bands + SHAP attribution chart

    User->>ST: Apply What-If Shock or Upload Promo/Competitor CSV
    ST->>Sim: Analytical multiplier / elasticity adjustment (no retraining)
    Sim-->>ST: Adjusted P10/P50/P90 + Risk Level + Safety Stock Delta
    ST-->>User: Dual-line baseline vs. scenario comparison

    User->>AI: Natural-language forecast query
    AI->>DB: Context snapshot (Top SKUs, WMAPE, low safety stock)
    AI-->>User: Grounded answer citing live DuckDB metrics
```

---

## ML Architecture & Mathematical Foundations

### 1. Three-Tier Model Comparison

| Model | File | Ensemble Weight | Paradigm | Strengths | Probabilistic Method |
|---|---|:---:|---|---|---|
| **LightGBM** | [`src/models/lightgbm_model.py`](src/models/lightgbm_model.py) | **55%** | Global Gradient Boosted Trees | Strongest on tabular M5 data; learns cross-SKU interactions across 43 numeric + 5 categorical features | 3 independent quantile boosters (`α ∈ {0.1, 0.5, 0.9}`), `num_leaves=128`, recency weighting (`3.0×` last 26 weeks), outlier suppression |
| **N-BEATS** | [`src/models/nbeats_model.py`](src/models/nbeats_model.py) | **30%** | Pure Deep Learning (PyTorch / NeuralForecast) | Captures non-linear temporal patterns directly from raw sales history without manual features | `MQLoss` with quantiles `[0.1, 0.5, 0.9]`, `input_size=52w`, `horizon=12w` |
| **Prophet** | [`src/models/prophet_model.py`](src/models/prophet_model.py) | **15%** | Additive / Multiplicative Statistical | Highly interpretable per-SKU trend, yearly seasonality, US holidays, and 10 regressors | `interval_width=0.80`, `uncertainty_samples=200`, `seasonality_mode="multiplicative"` |

> **Graceful Degradation:** If the N-BEATS checkpoint is unavailable, [`src/models/ensemble.py`](src/models/ensemble.py) automatically renormalizes weights to **`FALLBACK_2MODEL = {"lgb": 0.65, "prophet": 0.35}`** and enforces non-negativity + quantile ordering checks (`P10 ≤ P50 ≤ P90`).

### 2. Feature Engineering Inventory (LightGBM)

- **Calendar & Time (7):** `week_of_year`, `month`, `quarter`, `year`, `is_month_start`, `is_month_end`, `day_of_week`
- **Autoregressive Lags (7):** `1w`, `2w`, `4w`, `8w`, `13w`, `26w`, `52w`
- **Rolling Statistics (8):** Rolling **mean** & **std** over `4w`, `8w`, `13w`, `26w`
- **Pricing Dynamics (3):** `sell_price`, `price_relative`, `price_change_pct`
- **Events & Policy (5):** `is_holiday`, `is_sporting_event`, `is_national_event`, `is_religious_event`, `snap_flag`
- **External Signals (10):** `avg_temp_f`, `precipitation_inches`, `severe_weather_flag`, `trend_index`, `cpi`, `unemployment_rate`, `fuel_price_usd`, `commodity_index`, `consumer_confidence`, `news_sentiment_index`
- **Operational Flags (3):** `is_promo`, `outlier_flag`, `covid_flag`
- **Categoricals (5):** `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` *(strictly asserted free of `sales` and `date` leakage)*

### 3. Hierarchical Reconciliation (6 Levels)

Implemented in [`src/models/hierarchical.py`](src/models/hierarchical.py) using **MinT Shrinkage** (`MinTrace(method="mint_shrink")`) so SKU forecasts sum coherently at every business aggregation level:

```mermaid
flowchart LR
    NAT["National"] --> ST["State\n(CA, TX, WI)"]
    ST --> CAT["Category\n(FOODS, HOBBIES, HOUSEHOLD)"]
    CAT --> STR["Store\n(e.g. CA_1, CA_2)"]
    STR --> DEPT["Department\n(7 Depts)"]
    DEPT --> ITEM["SKU / Item\n(Individual Products)"]
```

### 4. Core Formulas & Design Targets

- **Weighted Mean Absolute Percentage Error (WMAPE)** — [`src/evaluation/metrics.py`](src/evaluation/metrics.py):

$$\text{WMAPE} = \frac{\sum_i \lvert y_i - \hat{y}_i \rvert}{\sum_i y_i}$$

- **Interval Calibration Score** (target nominal coverage = 80% for P10–P90):

$$\text{Calibration Score} = 1 - \left\lvert \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\!\left(\hat{y}_{i,0.1} \le y_i \le \hat{y}_{i,0.9}\right) - 0.80 \right\rvert$$

- **Hierarchical Coherence Error:**

$$\text{Coherence} = \text{mean}\!\left(\frac{\left\lvert \sum \text{item\_p50} - \text{dept\_p50} \right\rvert}{\text{dept\_p50}}\right)$$

- **Automated Safety Stock Sizing** — [`src/models/hierarchical.py`](src/models/hierarchical.py) (default 95% service level, $Z = 1.645$, lead time $L = 2$ weeks):

$$\sigma = \frac{P_{90} - P_{10}}{2 \times 1.645}, \qquad \text{Safety Stock} = Z \cdot \sigma \cdot \sqrt{L}$$

| KPI Metric | Design Target | What It Proves |
|---|:---:|---|
| **WMAPE** | `0.16 – 0.24` | Volume-weighted forecast accuracy across SKU-store-weeks |
| **Calibration Score** | `≥ 0.80` *(0.75+ baseline)* | Empirical coverage closely matches the P10–P90 band |
| **Hierarchical Coherence** | `< 0.001` | Item-level forecasts add up cleanly to department & store totals |

*(Target thresholds are taken directly from repository evaluation modules and dashboard metrics UI. Live warehouse values are queried directly from `data/warehouse/forecasts.duckdb` at runtime.)*

---

## Dual Interface Showcase

### A. Streamlit Analytics Workbench (`http://localhost:8501`)

Reads live data from `data/warehouse/forecasts.duckdb` (currently populated for stores `CA_1` and `CA_2`):

| Mode | File | Capabilities |
|---|---|---|
| **Demo Mode** | [`dashboard/modes/demo_mode.py`](dashboard/modes/demo_mode.py) | Zero-click executive view preloaded with `CA_1 · FOODS · Ensemble`, KPI cards (WMAPE, Calibration, Coherence), P10–P90 Plotly bands, safety stock overlay, and SHAP bar chart. |
| **Standard Mode** | [`dashboard/modes/standard_mode.py`](dashboard/modes/standard_mode.py) | Full interactive explorer across 6 hierarchy levels, single vs. **All Models** comparison, 4–52w horizon slider, signal toggles, model flags, and **What-If Scenario Simulator** tab (`Port / Logistics Shutdown`, `Competitor Promotion`, `Price Change`, `Demand Shock`). |
| **Benchmarking Mode** | [`dashboard/modes/benchmarking_mode.py`](dashboard/modes/benchmarking_mode.py) | Upload **Promotional Calendar CSV** (green lift curve + promo shading) and **Competitor Pricing CSV** (red cross-elasticity curve, default `elasticity = -0.3`) with downloadable templates and a combined 3-line view. |

### B. Next.js 16 Web Portal (`http://localhost:3000`)

Modern dark/light themed showcase built with **Next.js 16.2.3**, **React 19**, **Tailwind CSS v4**, **Framer Motion**, and **Lucide Icons**:

| Route | File | Experience |
|---|---|---|
| `/` | [`frontend/src/app/page.tsx`](frontend/src/app/page.tsx) | Cinematic product landing page with cursor-reactive glow cards, blur-reveal typography, and parallax grid |
| `/data` | [`frontend/src/app/data/page.tsx`](frontend/src/app/data/page.tsx) | Data Hub with M5 preview table, simulated CSV ingestion workflow, and parameter-driven SVG charts |
| `/forecasting` | [`frontend/src/app/forecasting/page.tsx`](frontend/src/app/forecasting/page.tsx) | Interactive forecasting sandbox toggling Line / Bar / Pie views across Baseline, Promo, Weather, Competitor & SNAP signals |
| `/planning` | [`frontend/src/app/planning/page.tsx`](frontend/src/app/planning/page.tsx) | Client-side CSV parser auto-detecting product/category columns and generating interactive day-by-day action alerts |
| `/chatbot` | [`frontend/src/app/chatbot/page.tsx`](frontend/src/app/chatbot/page.tsx) | AI supply-chain agent interface preview with prompt pills |
| `/login` · `/register` | [`frontend/src/app/login/page.tsx`](frontend/src/app/login/page.tsx) | Auth UI screens |

> **Integration Note:** The Next.js frontend currently runs as an interactive client-side showcase (mock/CSV-parsed data). Connecting it to the live DuckDB warehouse via a FastAPI layer is the top item on the [Production Roadmap](#-production-roadmap).

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend Showcase** | Next.js `16.2.3`, React `19.2.4`, TypeScript `5`, Tailwind CSS `4`, Framer Motion `12.38`, `next-themes`, Lucide React |
| **Analytics Dashboard** | Streamlit `1.28+`, Plotly `5.17+` |
| **ML & Deep Learning** | LightGBM `4.1`, Prophet `1.1.4`, PyTorch `2.1`, NeuralForecast `1.6.4` (N-BEATS), scikit-learn `1.3`, statsmodels `0.14`, SciPy `1.11` |
| **Explainability & Reconciliation** | SHAP `0.43`, HierarchicalForecast `0.3.4` (`MinTrace`) |
| **Data & Embedded OLAP DB** | Pandas `2.1`, NumPy `1.24`, PyArrow `13`, DuckDB `0.9.2+` |
| **Orchestration (Scaffold)** | Prefect `2.14` |
| **Conversational AI** | Groq SDK (`llama-3.3-70b-versatile`) |

---

## Verified Repository Structure

```text
Neuralll-main/
├── START_FORECASTIQ.bat                # One-click Windows launcher (full stack audit + run)
├── scripts/
│   └── launch_forecastiq.ps1           # Prerequisite checker, installer prompt & service launcher
├── requirements.txt                    # Pinned ML + dashboard Python dependencies
├── README.md                           # This document
│
├── dashboard/                          # Streamlit Analytics Workbench (:8501)
│   ├── app.py                          # Entry point & mode router
│   ├── utils/state.py                  # Centralized Streamlit session state
│   ├── components/
│   │   ├── sidebar.py                  # Mode, hierarchy, model, signal & flag controls
│   │   ├── forecast_chart.py           # Plotly P10-P90 forecast & dual-line comparison charts
│   │   ├── model_comparison_chart.py   # 4-model P50 comparison (Prophet / LGB / N-BEATS / Ensemble)
│   │   ├── shap_chart.py               # Signal-aware SHAP horizontal bar chart
│   │   └── scenario_tab.py             # What-if simulator UI (with inline analytical fallback)
│   ├── modes/
│   │   ├── demo_mode.py                # Zero-click executive showcase mode
│   │   ├── standard_mode.py            # Multi-level explorer + Scenario Simulator tab
│   │   └── benchmarking_mode.py        # Promo & competitor CSV upload adjuster
│   └── chatbot/
│       ├── chatbot_tab.py              # Streamlit Groq chatbot component (ready to mount)
│       └── forecastiq_chatbot.py       # Standalone CLI chatbot (see Security Note below)
│
├── frontend/                           # Next.js 16 Web Showcase Portal (:3000)
│   ├── START_FRONTEND.bat              # One-click Windows launcher (frontend only)
│   ├── package.json                    # Next 16.2.3, React 19, Tailwind v4, Framer Motion
│   └── src/
│       ├── app/                        # Routes: /, /data, /forecasting, /planning, /chatbot, /login, /register
│       └── components/                 # Navbar, Logo, ThemeProvider, ThemeToggle
│
├── src/                                # Modular ML & Forecasting Engine
│   ├── data/                           # ingest.py, preprocess.py, synthetic_signals.py, feature_engineering.py*
│   ├── features/                       # promo_adjuster.py, competitor_adjuster.py
│   ├── models/                         # lightgbm_model.py, prophet_model.py, nbeats_model.py, ensemble.py, hierarchical.py
│   ├── evaluation/                     # metrics.py, backtesting.py
│   └── scenarios/                      # simulator.py (0-byte placeholder; math runs inline in dashboard)
│
├── data/
│   ├── raw/external/                   # 6 committed synthetic signal CSVs (2011–2016 weekly)
│   ├── raw/m5/                         # calendar.csv (105 KB); large M5 CSVs excluded (0-byte placeholders)
│   ├── processed/                      # Train/test, forecasts, reconciled & safety stock Parquets*
│   └── warehouse/forecasts.duckdb      # Embedded DuckDB warehouse (~780 KB — ready to showcase!)
│
├── models/                             # Committed trained model artifacts (~47 MB total)
│   ├── lgb_p10.txt / lgb_p50.txt / lgb_p90.txt   # LightGBM quantile boosters (6.97 / 9.59 / 2.31 MB)
│   ├── shap_cache.pkl                            # Precomputed SHAP values (1.79 MB)
│   └── nbeats_checkpoint/                        # NBEATS_0.ckpt (13.27 MB), dataset & config pkls
│
├── flows/pipeline_flow.py              # Prefect orchestration DAG scaffold
├── tests/                              # test_hierarchical.py (+ 0-byte stubs for metrics/scenarios)
└── notebooks/kaggle_training.ipynb     # 0-byte placeholder (external Kaggle GPU training)
```

---

## Manual Setup & CLI Commands

### 1. Run Streamlit Analytics Dashboard + DuckDB (Lightweight Showcase Mode)

You do **not** need PyTorch/Prophet just to showcase the precomputed forecasts in DuckDB:

```bash
# Create & activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate

# Install lightweight showcase dependencies
pip install streamlit duckdb pandas numpy plotly groq

# Launch dashboard (must run from repository root so relative DuckDB path resolves)
streamlit run dashboard/app.py
```

### 2. Run Full ML Training Dependencies (Optional)

```bash
pip install -r requirements.txt
```

> **Note:** Pinned versions in `requirements.txt` (`pandas==2.1.0`, `numpy==1.24.0`, `torch==2.1.0`, `prophet==1.1.4`) target **Python 3.10 – 3.11**. For retraining from raw M5 CSVs, download `sales_train_validation.csv` and `sell_prices.csv` from the [M5 Forecasting – Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) Kaggle dataset into `data/raw/m5/`.

### 3. Run Next.js 16 Frontend

```bash
cd frontend
npm install
npm run dev
# Opens at http://localhost:3000
```

### 4. Enable Live AI Chatbot (Optional)

Create `.streamlit/secrets.toml` (never commit this file — it is `.gitignore`d):

```toml
GROQ_API_KEY = "your-groq-api-key-here"
```

---

## Engineering Transparency & Current Status

For technical reviewers and interviewers, here is an exact, audit-verified breakdown of what is **production-working**, **scaffolded**, and **flagged**:

| Component | Status | Audit Details |
|---|:---:|---|
| **DuckDB Warehouse & Trained Artifacts** | ✅ Ready | `forecasts.duckdb` (0.76 MB), 3 LightGBM quantile models, N-BEATS checkpoint, and `shap_cache.pkl` are present and ready. |
| **Streamlit Dashboard (3 Modes)** | ⚠️ Minor Mismatch | `dashboard/app.py` imports `render` (mode files define `render_*_mode`) and duplicates `mode_radio` with `sidebar.py`; `scenario_tab.py` uses `render_dual_line_chart` without importing it. Left unmodified to preserve original project code. |
| **Next.js 16 Web Portal** | ✅ UI-Ready | Complete multi-route interactive frontend; uses client-side mock data & CSV parsing rather than live backend REST calls. |
| **SHAP Cache Path** | ⚠️ Minor | `shap_chart.py` looks in `data/processed/shap_cache.pkl`, while the file sits in `models/shap_cache.pkl` (falls back gracefully to synthetic SHAP values). |
| **Pipeline Flow & Placeholders** | 🚧 Scaffold | `flows/pipeline_flow.py` tasks raise `NotImplementedError`; `src/data/feature_engineering.py` currently duplicates `preprocess.py`; `src/scenarios/simulator.py`, `master_features.parquet`, `tests/test_metrics.py`, `tests/test_scenarios.py`, and `kaggle_training.ipynb` are 0-byte placeholders. |
| **Security & Syntax Finding** | 🔴 Action Needed | `dashboard/chatbot/forecastiq_chatbot.py` lines 25–26 contain shell `export` lines (causing a Python `SyntaxError`) and a **hardcoded Groq API key**. **Revoke/rotate that key in Groq Console** and delete those lines immediately. |

---

## Production Roadmap

1. **Unified API Layer (FastAPI):** Expose `forecasts.duckdb`, MinT reconciliation, and scenario simulation as REST/JSON endpoints consumed by the Next.js 16 frontend.
2. **Real-Time Live Ingestion:** Replace synthetic external signal CSVs with scheduled fetchers (FRED API for macro, NOAA for weather, live news sentiment & search trends).
3. **Complete Prefect DAG & CI/CD:** Implement task bodies in `flows/pipeline_flow.py`, restore `feature_engineering.py`, and add `pytest` coverage across `metrics.py`, `hierarchical.py`, and `simulator.py`.
4. **Mount AI Chatbot in Dashboard:** Wire `dashboard/chatbot/chatbot_tab.py` directly into a dedicated tab in `dashboard/app.py` with secret validation.
5. **Containerization:** Package FastAPI + DuckDB + Streamlit + Next.js with `docker-compose.yml` for one-command cloud deployment (AWS ECS / GCP Cloud Run / Vercel).

---

## Team & Attribution

**Team Neural** · Built during the **Prama Innovations Hackathon** (26-hour continuous sprint) at **DAIICT**.

> If you are presenting ForecastIQ in an interview or demo, start with `START_FORECASTIQ.bat`, walk through **Demo Mode → Standard Mode (All Models + Scenario Simulator) → Benchmarking Mode (CSV Upload)**, then showcase the **Next.js `/planning` & `/forecasting`** experience — and finish with the **Architecture Mermaid diagram** and **Engineering Roadmap** above.
