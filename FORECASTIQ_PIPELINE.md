# ForecastIQ — Complete Build Pipeline: 0 to 100

## Predictive Demand Forecasting for Supply Chain Resilience

### Prama Innovations Hackathon · DAIICT · Team Neural

---

## TABLE OF CONTENTS

1. Hackathon Context & Ground Rules
2. Tech Stack — What Every Tool Is and How It Works
3. GitHub Setup — Every Member's Complete Guide
4. Dataset Reference — What Data We Use and Where It Comes From
5. Project Folder Structure — End State
6. AI-Assisted Development Guide — How to Write Good Prompts
7. Phase Dependency Map — What Blocks What
8. 26-Hour Timeline — Hour by Hour
9. Member Work Distribution — Hour by Hour
10. Phase 0 — Environment Setup (Hour 0–1)
11. Phase 1 — Data Ingestion (Hour 1–2)
12. Phase 2 — Preprocessing (Hour 2–4)
13. Phase 3 — Synthetic External Signals (Hour 1–3)
14. Phase 4 — Feature Engineering (Hour 3–6)
15. Phase 5 — Train/Test Split & Hierarchy Map (Hour 4–5)
16. Phase 6 — Model Training: Prophet (Hour 6–10)
17. Phase 7 — Model Training: LightGBM (Hour 6–10)
18. Phase 8 — Model Training: N-BEATS (Hour 6–11)
19. Phase 9 — Ensemble & Backtesting (Hour 10–12)
20. Phase 10 — Hierarchical Reconciliation (Hour 11–13)
21. Phase 11 — Metrics (Hour 10–12)
22. Phase 12 — Safety Stock Calculation (Hour 12–13)
23. Phase 13 — Scenario Simulator (Hour 6–10)
24. Phase 14 — Promo & Competitor Adjusters (Hour 6–9)
25. Phase 15 — DuckDB Warehouse (Hour 13–15)
26. Phase 16 — Prefect Pipeline Flow (Hour 13–16)
27. Phase 17 — Dashboard: Demo Mode (Hour 14–17)
28. Phase 18 — Dashboard: Standard Mode (Hour 14–20)
29. Phase 19 — Dashboard: Benchmarking Mode (Hour 17–20)
30. Phase 20 — AI Chatbot (Hour 18–22)
31. Phase 21 — SHAP Attribution (Hour 10–12)
32. Phase 22 — Integration & Full Pipeline Run (Hour 16–19)
33. Phase 23 — Testing & Verification (Hour 19–23)
34. Phase 24 — Polish & Demo Rehearsal (Hour 23–26)
35. Critical Files Reference — What Cannot Fail
36. Verification Checklist — Every File
37. Kaggle vs Colab Decision Guide

---

## SECTION 1 — HACKATHON CONTEXT & GROUND RULES

### Duration & Team

- **26-hour continuous hackathon** — Prama Innovations · DAIICT, April 11–12
- **Team of 5** — all members can generate code using AI tools, M1 oversees and reviews all outputs
- **Presentation is already complete** — zero time allocated to it during the 26 hours
- **No code was written before the hackathon** — planning, pseudocode, and prompt templates only

### The One Rule That Runs This Entire Plan

M1 must finish reviewing `feature_engineering.py` by **Hour 6**. Every model in Layer 3 needs the output parquet file from that script to actually run training. Functions can be written before it finishes, but no training cell can be executed until that parquet exists. If feature engineering slips to Hour 8, training windows shrink critically. Everything else has recovery slack. This file does not.

### What AI Tools to Use for Code Generation

Use these tools during the hackathon to generate every file:

| Tool                      | Best For                                                                                                   | URL               |
| ------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------- |
| **Claude.ai** (claude.ai) | Complex logic, full file generation, explaining errors, debugging, writing functions with correct ML logic | claude.ai         |
| **ChatGPT** (chatgpt.com) | Boilerplate code, Streamlit UI components, simple data manipulation                                        | chatgpt.com       |
| **Google Gemini**         | Quick lookups, Kaggle-specific syntax help, secondary debugging                                            | gemini.google.com |

> **Primary tool recommendation: Claude.ai.** It produces the most accurate ML code, handles multi-file context better, and is less likely to hallucinate library APIs. For every file in this pipeline, use Claude first. Only fall back to ChatGPT or Gemini if Claude's output needs a second opinion.

### Ground Rules for the Build

1. Every member generates their own assigned files using AI tools
2. M1 reviews every generated file before it is committed to GitHub
3. No member merges to `main` without M1's approval during Hours 0–13
4. After Hour 13 (integration sprint), all merges go through a quick group check
5. Every file must be tested with the verification check listed in Section 36 before moving on
6. If a file is broken and cannot be fixed in 20 minutes, stub it and move forward — do not let one broken file block the entire team
7. Save all Kaggle notebook outputs by committing the notebook every 2 hours

---

## SECTION 2 — TECH STACK: WHAT EVERY TOOL IS AND HOW IT WORKS

This section exists so every team member understands what they are building with, not just how to run it. Read this before Hour 0.

---

### Python

The programming language everything runs in. You will not write Python from scratch — you will generate it using AI and run it in notebook cells. What you need to understand: Python files (`.py`) contain functions. Jupyter notebooks (`.ipynb`) let you run those functions cell by cell. The pipeline calls `.py` files; the dashboard runs as a Streamlit app.

---

### Pandas

A Python library for handling tabular data — think of it as Excel but in code. Every dataset in this project gets loaded into a pandas DataFrame (a table with rows and columns). You will see operations like `.groupby()`, `.merge()`, `.shift()`, `.rolling()` everywhere. These transform raw data into features the model can learn from.

---

### NumPy

A Python library for fast numerical operations. Works underneath pandas. You will rarely call it directly but it powers all the math — array operations, random number generation for synthetic signals, statistical formulas for safety stock.

---

### Prophet (by Meta)

A classical statistical forecasting model. It takes a time series (a sequence of sales numbers over time) and learns three things: overall trend (is demand growing or shrinking?), yearly seasonality (does demand spike every December?), and the effect of special events (holidays, promotions). Prophet is the simplest of your three models and the easiest to interpret. It trains one model per SKU, which makes it slow on 3000+ items but very explainable. In your ensemble it typically gets the lowest weight (~15%) because LightGBM outperforms it on M5 data.

**Input it needs:** A table with two columns — `ds` (date) and `y` (sales value), plus any extra regressor columns.
**Output it gives:** Forecasted values with upper and lower confidence bounds for each future date.

---

### LightGBM

A gradient-boosted decision tree model. Unlike Prophet which trains one model per item, LightGBM trains a single global model on ALL items simultaneously and learns cross-item patterns. It is the strongest performer on M5 data and will dominate your ensemble weights (~55%). It takes all your engineered features (lag values, rolling means, price, weather, etc.) as input columns and learns which combinations best predict sales.

**Gradient boosting** means it builds hundreds of small decision trees one after another, each one correcting the errors of the previous one. The result is a very accurate model on tabular data.

You train three separate LightGBM models — one each for P10, P50, and P90 — using quantile regression. This gives you probabilistic forecasts directly without approximation.

**Input it needs:** A wide feature table — one row per item-store-week, with all feature columns as inputs and sales as the target.
**Output it gives:** Three forecasted values per row — P10, P50, P90.

---

### N-BEATS (via neuralforecast)

A deep learning model built on PyTorch. N-BEATS (Neural Basis Expansion Analysis for Time Series) learns to decompose any time series into trend and seasonality components using neural networks. Unlike LightGBM it does not need any hand-crafted features — it only needs the raw sales history. This makes it complementary: LightGBM is good at using external signals, N-BEATS is good at capturing pure time-series patterns.

**neuralforecast** is the Python library that wraps N-BEATS and handles data formatting, training loops, and GPU usage automatically.

**Why GPU matters:** N-BEATS training is computationally heavy. On a CPU it takes 4–6 hours. On Kaggle's free T4 GPU it takes 1.5–3 hours. This is why N-BEATS training always runs on Kaggle, never locally.

**Input it needs:** A table with columns `unique_id` (item identifier), `ds` (date), `y` (sales).
**Output it gives:** Forecasted P10, P50, P90 for each future date per item.

---

### SHAP (SHapley Additive exPlanations)

A library that explains what the LightGBM model is doing. After training, SHAP calculates for each prediction: how much did each feature contribute to this specific forecast? A high SHAP value for `sales_lag_1w` means last week's sales was the biggest driver of this prediction. A high value for `avg_temp_f` means weather was influential.

In your dashboard this powers the **SHAP attribution chart** — a horizontal bar chart showing the top 8 features ranked by their average influence on forecasts. When users toggle a signal off, it disappears from this chart (but not from the underlying forecast, since the model was pre-trained with all signals on).

SHAP values are computed once after training and saved as a `.pkl` (pickle) file. The dashboard reads this file — no recomputation at runtime.

---

### hierarchicalforecast

A Python library that implements reconciliation methods for hierarchical forecasting. After your three models produce item-level forecasts, these numbers will not naturally add up — the sum of all FOODS items in CA_1 will not exactly equal the CA_1 FOODS category forecast. MinT reconciliation mathematically adjusts all forecasts simultaneously so they become coherent at every level. This is evaluation criterion 3 (hierarchical coherence score).

---

### DuckDB

A lightweight analytical database that lives entirely in a single `.duckdb` file. No server, no installation beyond `pip install duckdb`, no port configuration. Think of it as a super-fast SQLite that is optimised for analytical queries (aggregations, filters, group-bys) on millions of rows.

**Why it exists in this project:** After training, you have forecasts for thousands of SKUs across 12+ weeks. The dashboard needs to filter this data instantly — "show me only CA_1, only FOODS, only the next 8 weeks." Loading a full CSV every time would be slow. DuckDB lets you run SQL queries in milliseconds and returns the result as a pandas DataFrame with one line of code.

**The complete flow:**

```
Kaggle trains models
  → forecast DataFrames written to forecasts.duckdb
  → download forecasts.duckdb to your laptop
  → Streamlit dashboard opens the file locally
  → fires SQL queries → pandas DataFrame → Plotly chart renders
```

There is no database server. The file is the database. When Python connects to it for the first time, all tables are created automatically.

---

### Prefect

A pipeline orchestration tool. Instead of running 14 Python scripts manually in the right order, Prefect lets you define a `@flow` (the whole pipeline) made up of `@task` functions (individual steps). Run one command and Prefect executes every step in the correct order, logs what happened, retries failed steps, and shows you a visual task graph.

**For the hackathon:** Prefect satisfies evaluation criterion 5 (end-to-end pipeline reliability) directly. Judges see one command running the entire system.

---

### Streamlit

A Python library that turns Python scripts into interactive web dashboards without writing any HTML, CSS, or JavaScript. You write Python, Streamlit renders it as a webpage at `http://localhost:8501`. Every time a user changes a dropdown or toggle, Streamlit reruns the relevant Python code and updates the chart.

**For the hackathon:** The dashboard runs locally on one laptop during the demo. Optionally deployed to Streamlit Cloud for online access.

---

### Plotly

A Python charting library that produces interactive charts — users can hover, zoom, and pan. All forecast charts, SHAP charts, and scenario comparison charts in the dashboard use Plotly. Streamlit renders Plotly figures with one line: `st.plotly_chart(fig)`.

---

### Groq API (for AI Chatbot)

Groq is a cloud AI inference service that gives free access to large language models including Llama 3.3 70B. You send it a text prompt (including context data from DuckDB) and it returns a natural language response. The chatbot tab in your dashboard uses this API to answer questions about the forecast in plain English.

**Why Groq over others:** Free tier, no credit card required for basic use, extremely fast inference (tokens per second much faster than OpenAI), and the `llama-3.3-70b-versatile` model is capable enough for supply chain Q&A.

---

### Scipy

A Python library for scientific computing. Used in one specific place: computing the Z-score for safety stock calculations. `scipy.stats.norm.ppf(0.95)` gives you 1.645, which is the Z-score for a 95% service level.

---

### PyArrow

Handles reading and writing Parquet files (`.parquet`). Parquet is a compressed columnar file format — much faster to read than CSV for large datasets. All intermediate data files in this project are saved as Parquet. You will never call PyArrow directly — pandas calls it automatically when you do `df.to_parquet()` or `pd.read_parquet()`.

---

## SECTION 3 — GITHUB SETUP: EVERY MEMBER'S COMPLETE GUIDE

The repo already exists. Follow these steps exactly. Do not skip any step.

---

### Step 3.1 — Install Git (if not already installed)

**Windows:** Download from https://git-scm.com/download/win and install with all defaults.
**Mac:** Open Terminal and run `git --version`. If not installed, it will prompt you to install.
**Linux:** Run `sudo apt install git` in terminal.

Verify installation worked:

```bash
git --version
```

You should see something like `git version 2.43.0`.

---

### Step 3.2 — Configure Git with Your Identity (every member does this once)

Open terminal and run these two commands with your own name and email:

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@gmail.com"
```

This stamps every commit you make with your identity. Do not skip this.

---

### Step 3.3 — Clone the Repository (every member does this once)

Get the repo URL from M1 (it looks like `https://github.com/teamname/reponame.git`). Then run:

```bash
git clone https://github.com/teamname/reponame.git
cd reponame
```

This downloads the entire repo to your laptop and puts you inside it.

---

### Step 3.4 — Understand the Three Commands You Will Use 90% of the Time

```bash
# 1. Pull latest changes from GitHub before you start working
git pull origin main

# 2. Stage all your changed files to be committed
git add .

# 3. Commit with a message describing what you did
git commit -m "Add feature_engineering.py - lag and rolling features"

# 4. Push your commit to GitHub
git push origin main
```

That is the full cycle: **pull → work → add → commit → push**. Always pull before you start working on anything.

---

### Step 3.5 — Working in Branches (used after Hour 6 to avoid conflicts)

During Hours 0–6, everyone works on completely independent files so pushing directly to main is safe. After Hour 6 when integration begins, use branches:

```bash
# Create your own branch before starting work
git checkout -b m2-nbeats-model

# Do your work, then add and commit as normal
git add .
git commit -m "Train N-BEATS model, save checkpoint"

# Push your branch to GitHub
git push origin m2-nbeats-model
```

Then tell M1 to merge it. M1 merges using:

```bash
git checkout main
git pull origin main
git merge m2-nbeats-model
git push origin main
```

---

### Step 3.6 — What To Do If You Get a Merge Conflict

A merge conflict happens when two people edited the same line of the same file. Git will show you the conflict inside the file like this:

```
<<<<<<< HEAD
your version of the line
=======
other person's version of the line
>>>>>>> their-branch
```

Steps to fix:

1. Open the file in any text editor
2. Delete everything between `<<<<<<<` and `>>>>>>>` including those marker lines
3. Keep whichever version is correct (or combine both)
4. Save the file
5. Run `git add .` then `git commit -m "Resolve merge conflict in filename"`

If you are unsure how to resolve it, call M1 over. Do not guess.

---

### Step 3.7 — The .gitignore File (M1 creates this at Hour 0)

Some files must never be committed to GitHub — API keys, large data files, compiled cache. M1 will create a `.gitignore` file at the repo root. It will contain:

```
# Python cache
__pycache__/
*.pyc
*.pyo
.env

# Large data files (too big for GitHub)
data/raw/m5/
data/warehouse/forecasts.duckdb
models/nbeats_checkpoint/

# API keys
.streamlit/secrets.toml

# Jupyter checkpoints
.ipynb_checkpoints/

# OS files
.DS_Store
Thumbs.db
```

> **CRITICAL:** Never commit your Groq API key. Never commit the `.streamlit/secrets.toml` file. If you accidentally commit a key, tell M1 immediately — the key must be rotated.

---

### Step 3.8 — Commit Message Rules

Every commit message must say what file you changed and what it does. Good examples:

- `Add ingest.py - loads M5 CSVs with schema validation`
- `Fix lag feature groupby bug in feature_engineering.py`
- `Add weather signal to feature_engineering, verify no leakage`

Bad examples:

- `update`
- `fix`
- `done`
- `asdfgh`

---

### Step 3.9 — How to Handle Kaggle Outputs

Kaggle notebooks cannot be pushed to GitHub directly. After training on Kaggle:

1. Commit your Kaggle notebook (click Commit in Kaggle UI — saves outputs for 7 days)
2. Download the output files: `forecasts.duckdb`, `lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt`, `shap_cache.pkl`
3. Put them in the correct local folders
4. Do NOT commit `forecasts.duckdb` or model `.txt` files to GitHub (they are too large and in `.gitignore`)
5. These files live only on the demo laptop

---

## SECTION 4 — DATASET REFERENCE

### Primary Dataset — M5 Forecasting Competition (Walmart)

**What it is:** 5 years of daily unit sales for 30,490 Walmart products across 10 stores in California, Texas, and Wisconsin. This is the gold standard dataset for retail demand forecasting research.

**Files you need:**

- `sales_train_validation.csv` — 30,490 rows × 1,919 columns. Each row is one item-store combination. Columns d_1 through d_1913 are daily sales.
- `calendar.csv` — 1,969 rows. Maps day numbers to actual dates, includes event names (holidays, sporting events), SNAP benefit days by state.
- `sell_prices.csv` — ~6.8 million rows. Weekly sell price per item per store.

**Where to get it:**

- The organizers may provide it directly — ask at Hour 0
- If not provided: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data (requires Kaggle account, free)
- On Kaggle notebooks: click **Add Data → search "M5 Forecasting Accuracy" → Add** — mounts instantly at `/kaggle/input/m5-forecasting-accuracy/` with no download needed

**Size warning:** `sales_train_validation.csv` melted to long format produces ~58 million rows. This requires ~12–14GB RAM. Always process on Kaggle (30GB RAM) not locally (8GB RAM — will crash).

---

### External Signal 1 — Weather Data (Synthetic)

**What it is:** Weekly temperature, precipitation, and severe weather flags for California, Texas, and Wisconsin covering the M5 date range (January 2011 to June 2016).

**Why synthetic:** The PS explicitly allows synthetic macroeconomic and external signal data. Real OpenWeatherMap historical data requires a paid API key for bulk historical downloads. Generating synthetic weather with realistic seasonal patterns (California warm, Wisconsin cold winters, Texas humid summers) produces signals that are statistically valid for training.

**How it is generated:** During the hackathon in `synthetic_signals.py`. Sinusoidal seasonal temperature patterns with state-specific baselines, gamma-distributed precipitation, and low-probability severe weather flags.

**Schema:** `date, state_id, avg_temp_f, precipitation_inches, severe_weather_flag`

---

### External Signal 2 — Google Trends Data (Synthetic)

**What it is:** Weekly search trend index (0–100) for FOODS, HOBBIES, and HOUSEHOLD product categories covering the M5 date range.

**Why synthetic:** Real Google Trends data can only be downloaded in 90-day windows through the web UI, making bulk historical export for 5 years extremely tedious under hackathon time pressure. The PS lists it as a suggested source alongside synthetic alternatives.

**How it is generated:** During the hackathon in `synthetic_signals.py`. Smooth time series with category-specific seasonal peaks (FOODS peaks November/December, HOBBIES peaks summer, HOUSEHOLD peaks spring) plus upward drift and noise.

**Schema:** `date, category, trend_index`

---

### External Signal 3 — Macroeconomic Indicators (Synthetic)

**What it is:** Weekly CPI (Consumer Price Index), unemployment rate, and fuel price covering the M5 date range.

**Why synthetic:** The PS explicitly lists "synthetic macroeconomic indicator time-series" as an accepted data source.

**How it is generated:** During the hackathon in `synthetic_signals.py`. CPI grows ~2% annually with noise, unemployment falls from 9% (post-2008) to 5% (2016) linearly, fuel price is mean-reverting around $3.50/gallon with 2014 oil crash dip.

**Schema:** `date, cpi, unemployment_rate, fuel_price_usd`

---

### Novel Signal 1 — Commodity Price Index (Real Data)

**What it is:** Monthly global commodity prices (energy, food, metals) from the World Bank. Used as an extra macroeconomic signal on top of what the PS requires.

**Where to get it:** https://www.worldbank.org/en/research/commodity-markets — click "Download Data" on the Pink Sheet. Free, no account required. Downloads as Excel — convert to CSV during the hackathon.

**How it is used:** Merged to weekly data by forward-filling monthly values across the 4–5 weeks in each month. Adds a `commodity_index` column to the feature set.

**Schema after processing:** `date, commodity_index`

**Fallback:** If the download fails at the venue, generate a synthetic version using a random walk with upward trend — identical approach to the synthetic macro signals.

---

### Novel Signal 2 — Consumer Confidence Index (Real Data)

**What it is:** Monthly US consumer confidence survey data from FRED (Federal Reserve Economic Data). Measures how optimistic consumers are about the economy — high confidence correlates with higher discretionary spending (HOBBIES, HOUSEHOLD categories).

**Where to get it:** https://fred.stlouisfed.org/series/CSCICP03USM665S — click "Download Data" → select date range 2011–2016 → download CSV. Free, no account required.

**How it is used:** Merged to weekly data by forward-filling monthly values. Adds a `consumer_confidence` column to the feature set.

**Schema after processing:** `date, consumer_confidence`

**Fallback:** If download fails, generate synthetic with a smooth upward recovery curve from 2011 (post-recession low) to 2016 (pre-election high).

---

### Novel Signal 3 — News Sentiment Index (Synthetic)

**What it is:** Weekly news sentiment score (-1 to +1) simulating geopolitical event impact on consumer demand. A score near -1 means major negative news events that week (wars, disasters, economic shocks). A score near +1 means positive news weeks.

**Why fully synthetic:** The GDELT Project (https://www.gdeltproject.org) provides real news event data but it is enormous (gigabytes per day) and requires significant data engineering to reduce to a weekly sentiment score. This is not feasible in 26 hours.

**How it is generated:** During the hackathon in `synthetic_signals.py`. Mostly near-zero with occasional spikes into negative territory, a slight positive drift over 2011–2016 (economic recovery period), and added noise.

**Schema:** `date, news_sentiment_index`

---

## SECTION 5 — PROJECT FOLDER STRUCTURE (END STATE)

This is what the complete repo looks like after all 26 hours. Every member should know this structure before Hour 0.

```
forecastiq/
│
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── m5/
│   │   │   ├── sales_train_validation.csv
│   │   │   ├── calendar.csv
│   │   │   └── sell_prices.csv
│   │   ├── external/
│   │   │   ├── weather_synthetic.csv
│   │   │   ├── google_trends_synthetic.csv
│   │   │   ├── macro_synthetic.csv
│   │   │   ├── commodity_index.csv
│   │   │   ├── consumer_confidence.csv
│   │   │   └── news_sentiment_synthetic.csv
│   │
│   ├── processed/
│   │   ├── master_features.parquet
│   │   ├── train.parquet
│   │   ├── test.parquet
│   │   └── hierarchy_map.parquet
│   │
│   └── warehouse/
│       └── forecasts.duckdb
│
├── src/
│   ├── data/
│   │   ├── ingest.py
│   │   ├── preprocess.py
│   │   ├── feature_engineering.py
│   │   └── synthetic_signals.py
│   │
│   ├── models/
│   │   ├── prophet_model.py
│   │   ├── lightgbm_model.py
│   │   ├── nbeats_model.py
│   │   ├── ensemble.py
│   │   └── hierarchical.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── backtesting.py
│   │
│   ├── scenarios/
│   │   └── simulator.py
│   │
│   └── features/
│       ├── promo_adjuster.py
│       └── competitor_adjuster.py
│
├── flows/
│   └── pipeline_flow.py
│
├── dashboard/
│   ├── app.py
│   ├── modes/
│   │   ├── demo_mode.py
│   │   ├── standard_mode.py
│   │   └── benchmarking_mode.py
│   ├── components/
│   │   ├── forecast_chart.py
│   │   ├── shap_chart.py
│   │   ├── scenario_tab.py
│   │   ├── model_comparison_chart.py
│   │   └── sidebar.py
│   ├── chatbot/
│   │   └── chatbot_tab.py
│   └── utils/
│       └── state.py
│
├── models/
│   ├── lgb_p10.txt
│   ├── lgb_p50.txt
│   ├── lgb_p90.txt
│   └── nbeats_checkpoint/
│
├── notebooks/
│   └── kaggle_training.ipynb
│
└── tests/
    ├── test_metrics.py
    ├── test_scenarios.py
    └── test_hierarchical.py
```

---

## SECTION 6 — AI-ASSISTED DEVELOPMENT GUIDE: HOW TO WRITE GOOD PROMPTS

Every team member will generate their assigned files using Claude.ai or ChatGPT. The quality of the code you get depends almost entirely on the quality of the prompt you write. Follow these guidelines for every single file.

---

### The Six Rules of Writing Good Prompts for Code Generation

**Rule 1 — Always give the full context of what the file is for**
Do not say "write a function to process data." Say "write a Python file called `preprocess.py` that is part of a demand forecasting pipeline for the M5 Walmart dataset. This file takes raw sales, calendar, and pricing DataFrames and outputs a weekly aggregated DataFrame ready for feature engineering."

**Rule 2 — Always specify the exact input and output**
Every function has inputs and outputs. Tell the AI exactly what they are. "The function takes a pandas DataFrame with columns `[item_id, store_id, date, sales, sell_price]` and returns a new DataFrame with those same columns plus `[sales_lag_1w, sales_lag_4w, sales_roll_mean_4w]`."

**Rule 3 — Mention the libraries and versions explicitly**
Say "use pandas 2.1, lightgbm 4.1, prophet 1.1.4." This prevents the AI from using deprecated APIs from older versions.

**Rule 4 — Tell it what NOT to do**
This is often more important than telling it what to do. "Do not drop zero-sales rows. Do not use the sales column in the feature list. Do not import any library not in requirements.txt."

**Rule 5 — Ask for comments on every non-obvious line**
"Add a comment on every line that is not immediately obvious. Especially comment why `.shift(1)` is used before `.rolling()` and why the groupby must include both item_id and store_id."

**Rule 6 — Paste the error back in if something breaks**
If the generated code throws an error, copy the full error message and paste it back into the same Claude conversation. Say "this code produced the following error. Fix it without changing anything else." Claude will fix it in context.

---

### Prompt Template Structure (Use This Every Time)

When you open Claude.ai to generate a file, structure your prompt like this:

```
CONTEXT:
[2–3 sentences about what this file does in the broader pipeline]

FILE NAME: [exact filename]

WHAT THIS FILE MUST DO:
[numbered list of every function or behaviour required]

INPUTS:
[exact column names and data types of every input]

OUTPUTS:
[exact column names and data types of every output]

LIBRARIES TO USE:
[list only what is in requirements.txt]

DO NOT:
[list of things to explicitly avoid]

ADDITIONAL NOTES:
[any edge cases, known issues, or hackathon-specific constraints]

Please add comments on every non-obvious line and include a simple test at the bottom that verifies the function works on a toy example.
```

---

### What to Do When Generated Code Fails

1. **Read the error message fully.** The last line is the actual error. The lines above it show you where in the code it happened.
2. **Paste the full error into Claude.** Never paraphrase it — paste the exact traceback.
3. **If Claude's fix also fails, paste that error too.** Keep the conversation going in the same window.
4. **If after 3 attempts the code still fails, call M1 over.** Do not spend more than 20 minutes stuck on one error alone.
5. **If M1 cannot fix it in 10 minutes, stub the function.** A stub is a function that returns a fake but correctly formatted output. The pipeline can continue and you fix the real implementation later.

---

### How to Verify Generated Code Before Committing

Before you `git push` any file, run it with a small test. Every file in Section 36 has a specific verification check. Run that check first. If it passes, commit. If it fails, fix before committing.

Never commit broken code to main. Broken code in main blocks everyone who pulls it.

---

## SECTION 7 — PHASE DEPENDENCY MAP

Understanding this prevents you from waiting for a file you do not need yet.

```
LAYER 1 — No dependencies. Start immediately at Hour 0.
  ingest.py
  synthetic_signals.py
  metrics.py
  simulator.py (pure logic, no data needed)
  promo_adjuster.py (pure logic)
  competitor_adjuster.py (pure logic)
  dashboard skeleton (demo_mode.py, state.py, sidebar.py with dummy data)

LAYER 2 — Needs ingest.py output (raw DataFrames). Available ~Hour 1.
  preprocess.py

LAYER 3 — Needs preprocess.py output. Available ~Hour 3.
  feature_engineering.py  ← THE BOTTLENECK. Everything below blocks on this.

LAYER 4 — Needs master_features.parquet from feature_engineering.py. Available ~Hour 6.
  prophet_model.py    (train)
  lightgbm_model.py   (train)
  nbeats_model.py     (train)
  backtesting.py

  Note: functions CAN be written in Layers 1–3 without data.
  Only the actual training execution requires the parquet file.

LAYER 5 — Needs trained model outputs. Available ~Hour 11.
  ensemble.py
  hierarchical.py
  shap_chart.py (needs lgb model)

LAYER 6 — Needs ensemble + hierarchical outputs. Available ~Hour 13.
  pipeline_flow.py
  DuckDB warehouse setup
  safety stock computation

LAYER 7 — Needs forecasts.duckdb. Available ~Hour 14.
  demo_mode.py (swap dummy data for real DuckDB)
  standard_mode.py (hook all filters to DuckDB)
  benchmarking_mode.py (hook upload adjusters to DuckDB)
  chatbot_tab.py (queries DuckDB for context)
```

> **The unbreakable rule:** Writing function code for a Layer 4+ file is allowed at any time. Executing training cells requires Layer 3 to be complete. Plan your time around this.

---

## SECTION 8 — 26-HOUR TIMELINE

| Hours | What Is Happening                                                                                                                                               |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0–1   | Environment setup, repo clone, Kaggle notebook creation, requirements install, folder structure creation                                                        |
| 1–3   | Data ingestion, preprocessing starts, synthetic signals generated, all pure-logic files written                                                                 |
| 3–6   | Feature engineering (bottleneck), train-test split, hierarchy map, dashboard skeleton complete                                                                  |
| 6–13  | Full parallel training split — LightGBM, N-BEATS, Prophet all training simultaneously. Dashboard components built with mock data. Scenario simulator finalised. |
| 13–16 | Integration — Prefect flow, DuckDB wiring, full pipeline smoke test on 10 items                                                                                 |
| 16–19 | Full pipeline run on CA_1 store subset. Dashboard connected to real DuckDB data.                                                                                |
| 19–22 | Dashboard polish — all modes tested, chatbot integrated and tested, SHAP chart verified                                                                         |
| 22–24 | Full verification checklist run. All critical checks must pass. Bug fixing.                                                                                     |
| 24–26 | Buffer time and demo rehearsal. Run full demo end-to-end twice.                                                                                                 |

---

## SECTION 9 — MEMBER WORK DISTRIBUTION: HOUR BY HOUR

# M1

- `requirements.txt` (Phase 0)
- `.gitignore` (Phase 0)
- `src/data/ingest.py` (Phase 1)
- `src/data/preprocess.py` (Phase 3–6)
- `src/data/feature_engineering.py` (Phase 3–6)
- `lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt` (Phase 6–13)
- `shap_cache.pkl` (Phase 6–13)
- `flows/pipeline_flow.py` (Phase 13–16, completing scaffold from M3)

---

# M2

- `src/data/synthetic_signals.py` (Phase 1)
- `data/raw/external/*.csv` — all 6 external signal CSVs (Phase 3–6)
- `src/models/nbeats_model.py` (Phase 3–6, functions; Phase 6–13, training)
- `models/nbeats_checkpoint/` (Phase 6–13)
- `src/models/hierarchical.py` (Phase 6–13)

---

# M3

- `src/evaluation/metrics.py` (Phase 1)
- `src/evaluation/backtesting.py` (Phase 3–6)
- `src/models/prophet_model.py` (Phase 3–6, functions; Phase 6–13, training)
- `prophet_forecasts.parquet` (Phase 6–13)
- `flows/pipeline_flow.py` scaffold (Phase 6–13, handed off to M1)

---

# M4

- `dashboard/app.py` (Phase 1)
- `dashboard/utils/state.py` (Phase 1)
- `dashboard/components/sidebar.py` (Phase 1)
- `dashboard/modes/demo_mode.py` (Phase 1 skeleton; Phase 6–13 full build)
- `dashboard/components/forecast_chart.py` (Phase 3–6)
- `dashboard/components/shap_chart.py` (Phase 3–6)
- `dashboard/components/model_comparison_chart.py` (Phase 3–6)
- `dashboard/components/scenario_tab.py` (Phase 6–13)
- `dashboard/modes/standard_mode.py` (Phase 6–13)

---

# M5

- `src/scenarios/simulator.py` (Phase 1)
- `src/features/promo_adjuster.py` (Phase 1)
- `src/features/competitor_adjuster.py` (Phase 1)
- `src/models/lightgbm_model.py` (Phase 3–6, functions)
- `src/models/ensemble.py` (Phase 3–6, functions; Phase 6–13, weights computed)
- `dashboard/modes/benchmarking_mode.py` (Phase 6–13)
- `dashboard/chatbot/chatbot_tab.py` (Phase 16–19)

This table below shows exactly who does what at every hour. No member's task at any hour requires another member's in-progress file. This is by design.

### Hours 0–1: Environment Setup

| Member | Task                                                                                                                                                      | Output                                             |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| **M1** | Create Kaggle notebook, set up folder structure in repo, create `requirements.txt`, create `.gitignore`, push to GitHub, brief all members on clone steps | `requirements.txt`, `.gitignore`, folder structure |
| **M2** | Clone repo, configure Git identity, set up Kaggle account, run test cell to verify GPU available                                                          | Local environment ready                            |
| **M3** | Clone repo, configure Git identity, set up Kaggle account, read Section 4 (datasets) fully                                                                | Local environment ready                            |
| **M4** | Clone repo, configure Git identity, install Streamlit locally (`pip install streamlit`), read Section 5 (folder structure) fully                          | Local environment ready                            |
| **M5** | Clone repo, configure Git identity, read Sections 2 and 6 (tech stack + prompt guide) fully                                                               | Local environment ready                            |

---

### Hours 1–3: First Files — All Independent

| Member | Task                                                                                                                                                                                                                                 | Output                                                                                                            | Dependencies |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | ------------ |
| **M1** | Generate and review `ingest.py` — loads M5 CSVs, validates schema, returns raw DataFrames                                                                                                                                            | `src/data/ingest.py`                                                                                              | None         |
| **M2** | Generate `synthetic_signals.py` — all 6 signals (weather, trends, macro, commodity, consumer confidence, news sentiment) as generation functions                                                                                     | `src/data/synthetic_signals.py`                                                                                   | None         |
| **M3** | Generate `metrics.py` — WMAPE, calibration score, hierarchical coherence score functions with toy-example tests at bottom                                                                                                            | `src/evaluation/metrics.py`                                                                                       | None         |
| **M4** | Generate dashboard skeleton — `app.py` with three mode tabs, `state.py` session state manager, `sidebar.py` with all dropdowns hardcoded to dummy values, `demo_mode.py` with hardcoded dummy chart                                  | `dashboard/app.py`, `dashboard/utils/state.py`, `dashboard/components/sidebar.py`, `dashboard/modes/demo_mode.py` | None         |
| **M5** | Generate `simulator.py` — all 4 scenario functions (port shutdown, competitor promo, price change, demand shock) as pure logic with no data dependencies, and `promo_adjuster.py`, `competitor_adjuster.py` as pure multiplier logic | `src/scenarios/simulator.py`, `src/features/promo_adjuster.py`, `src/features/competitor_adjuster.py`             | None         |

---

### Hours 3–6: Bottleneck Phase

| Member | Task                                                                                                                                                                                                                                                                                                                                  | Output                                                                                                                           | Dependencies                           |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| **M1** | Generate `preprocess.py` (melt, join calendar, aggregate weekly, join prices, clean nulls, train-test split, hierarchy map) AND generate `feature_engineering.py` (all 14 feature functions). M1 must finish and verify feature_engineering by Hour 6. This is the single most critical deadline in the hackathon.                    | `src/data/preprocess.py`, `src/data/feature_engineering.py`                                                                      | `ingest.py` output                     |
| **M2** | Run `synthetic_signals.py` on Kaggle to generate all 6 CSV files. Download World Bank commodity CSV and FRED consumer confidence CSV. If downloads fail, generate both synthetically. Commit all CSVs to repo under `data/raw/external/`. Then begin writing `nbeats_model.py` functions (no training execution yet — just functions) | `data/raw/external/*.csv`, `src/models/nbeats_model.py` (functions only)                                                         | None for CSVs. Functions need no data. |
| **M3** | Generate `backtesting.py` — rolling window backtest logic and `compute_ensemble_weights` function. Then generate `prophet_model.py` — train and forecast functions (no training execution yet, just functions)                                                                                                                        | `src/evaluation/backtesting.py`, `src/models/prophet_model.py` (functions only)                                                  | None — pure function writing           |
| **M4** | Generate dashboard components — `forecast_chart.py` (Plotly forecast chart with confidence band, safety stock line, promo shading), `shap_chart.py` (SHAP horizontal bar chart), `model_comparison_chart.py` (three-model comparison chart) — all using dummy/mock data                                                               | `dashboard/components/forecast_chart.py`, `dashboard/components/shap_chart.py`, `dashboard/components/model_comparison_chart.py` | None — uses dummy data                 |
| **M5** | Generate `lightgbm_model.py` — three quantile model training functions (P10, P50, P90) with recency bias and outlier suppression logic. Generate `ensemble.py` — weighted ensemble combination logic. All functions, no execution yet.                                                                                                | `src/models/lightgbm_model.py` (functions only), `src/models/ensemble.py` (functions only)                                       | None — pure function writing           |

> **Hour 6 Gate:** M1 must confirm `master_features.parquet` exists and passes verification checks before anyone starts training execution. M1 announces this to the group. Everyone pulls latest from GitHub before proceeding.

---

### Hours 6–13: Full Parallel Training Split

This is the most productive window. `master_features.parquet` exists. All members execute their training code independently.

| Member | Task                                                                                                                                                                                                                                                        | Output                                                                     | Dependencies                                                                                                                                                               |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M1** | Execute LightGBM training — all 3 quantile models on Kaggle. Compute and cache SHAP values. Save model files. Also review every file committed by M2–M5 during Hours 3–6 and fix any issues.                                                                | `lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt`, `shap_cache.pkl`              | `master_features.parquet`                                                                                                                                                  |
| **M2** | Execute N-BEATS training on Kaggle GPU. Start this FIRST — it takes 1.5–3 hours. While N-BEATS trains (it runs unattended), generate `hierarchical.py` — MinT reconciliation functions                                                                      | `nbeats_checkpoint/`, `src/models/hierarchical.py`                         | `master_features.parquet` for training. `hierarchical.py` functions need no data.                                                                                          |
| **M3** | Execute Prophet training loop on Kaggle for all CA_1 items. Save `prophet_forecasts.parquet`. While waiting for slow items, generate `pipeline_flow.py` scaffold (Prefect task definitions, not execution)                                                  | `prophet_forecasts.parquet`, `flows/pipeline_flow.py` (scaffold)           | `master_features.parquet`                                                                                                                                                  |
| **M4** | Generate `scenario_tab.py` — full scenario simulator UI with all 4 scenario types, sliders, and results display. Generate `standard_mode.py` — full standard mode with all toggles, filters, and scenario tab embedded. Test everything with mock `.duckdb` | `dashboard/components/scenario_tab.py`, `dashboard/modes/standard_mode.py` | None — uses mock data                                                                                                                                                      |
| **M5** | Execute ensemble weight computation using backtesting. Generate `benchmarking_mode.py` — upload panels for promo and competitor CSVs, adjustment display, combined impact view. Test with mock data.                                                        | Ensemble weights computed, `dashboard/modes/benchmarking_mode.py`          | Needs prophet, lgb, nbeats outputs for ensemble — coordinate with M1/M2/M3 on when their outputs land. Until then, hardcode weights (lgb=0.55, nbeats=0.30, prophet=0.15). |

> **N-BEATS Risk Management:** If N-BEATS training is still running at Hour 11, do not wait. Proceed to integration using only LightGBM and Prophet in the ensemble. N-BEATS can be plugged in when it finishes. The ensemble logic handles any number of models — dropping one temporarily does not break anything.

---

### Hours 13–16: Integration Sprint

All model files exist. Wire everything together.

| Member | Task                                                                                                                         | Dependencies                      |
| ------ | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| **M1** | Complete `pipeline_flow.py` — wire all Prefect tasks together. Run smoke test on 10 items. Fix import errors as they appear. | All src/ files must be committed  |
| **M2** | DuckDB setup — create all 4 tables, write the insert logic, verify inserts work with a test DataFrame                        | `pipeline_flow.py` scaffold       |
| **M3** | Complete `hierarchical.py` reconciliation — wire to ensemble output, verify coherence score drops to near zero               | Ensemble output from M1/M5        |
| **M4** | Swap all mock data in dashboard modes to real DuckDB queries. Test all three modes load without error.                       | `forecasts.duckdb` must have data |
| **M5** | Run full verification checklist (Section 36) on all files completed so far. Document any failures for M1 to fix.             | All files                         |

---

### Hours 16–19: Full Pipeline Run & Dashboard Connection

| Member | Task                                                                                                                                                 |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M1** | Run full pipeline on complete CA_1 store subset. Screenshot WMAPE, calibration, coherence output.                                                    |
| **M2** | Download `forecasts.duckdb` and all model files from Kaggle. Place in correct local folders. Verify dashboard loads real data.                       |
| **M3** | Help M4 with any DuckDB query issues in dashboard components.                                                                                        |
| **M4** | Test all dashboard filters — every dropdown change must update the chart. Every scenario must show two distinct lines. Both upload panels must work. |
| **M5** | Generate `chatbot_tab.py` — Groq API chatbot with DuckDB context injection and SHAP context. Wire into `app.py`.                                     |

---

### Hours 19–22: Chatbot, Polish, SHAP Verification

| Member | Task                                                                                                                                              |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M1** | Get Groq API key (groq.com → sign up → API keys → create key). Add to `.streamlit/secrets.toml` locally (NOT committed). Verify chatbot responds. |
| **M2** | Test chatbot with 10 different question types. Verify responses are accurate and reference actual data numbers.                                   |
| **M3** | Verify SHAP chart shows correct features in correct order. Toggle each signal in sidebar and confirm SHAP bar disappears/appears.                 |
| **M4** | Dashboard final polish — all three modes transition cleanly, loading spinners work, error states handled gracefully.                              |
| **M5** | Run complete verification checklist again. All items must be green.                                                                               |

---

### Hours 22–24: Full Verification

Run every check in Section 36. Fix only issues that affect demo or evaluation score. Do not attempt new features.

---

### Hours 24–26: Buffer and Demo Rehearsal

Run the complete demo end-to-end at least twice. One person drives the laptop, four watch and note anything that looks wrong or could confuse a judge. Fix the top 2–3 issues found. No new features.

**Demo script order:**

1. Open dashboard — Demo Mode loads instantly with CA_1 FOODS forecast
2. Explain the chart — P10/P50/P90 bands, safety stock line, historical actuals
3. Switch to Standard Mode — show signal toggles, SHAP chart updates
4. Run one scenario — Port Shutdown, 3 weeks severity 35% — show two-line chart
5. Switch to Benchmarking Mode — upload sample promo CSV, show baseline vs adjusted forecast
6. Open AI Chatbot tab — ask "which SKU has the highest forecasted demand?" — show real-number response
7. Briefly show terminal with `python flows/pipeline_flow.py` output showing WMAPE, calibration, coherence scores

---

## SECTION 10 — KAGGLE VS COLAB DECISION GUIDE

Use this table to decide where to run every task. Never second-guess this — the table is definitive.

| Task                           | Where to Run | Why                                                                        |
| ------------------------------ | ------------ | -------------------------------------------------------------------------- |
| M5 data melt (58M rows)        | **Kaggle**   | Needs 12–14GB RAM. Colab free tier has 12GB and will OOM. Kaggle has 30GB. |
| LightGBM training              | **Kaggle**   | Needs RAM for full feature table. Kaggle's 30GB handles it.                |
| N-BEATS training               | **Kaggle**   | Needs T4 GPU. Kaggle provides T4 free with 30 hours/week quota.            |
| Prophet training (3000+ items) | **Kaggle**   | CPU-bound but needs RAM for 3000 series loaded simultaneously.             |
| Synthetic signal generation    | **Either**   | Tiny computation. Run locally if internet is spotty.                       |
| Dashboard development          | **Local**    | Streamlit runs locally. No GPU or RAM constraints.                         |
| Dashboard testing              | **Local**    | Reads downloaded `.duckdb` file. No cloud needed.                          |
| Chatbot testing                | **Local**    | API call to Groq — needs internet but no GPU.                              |
| Verification checks            | **Local**    | Pure Python, no heavy computation.                                         |

### Kaggle Session Management

- Kaggle free tier gives **30 GPU hours per week** — do not waste these on non-GPU tasks
- Sessions auto-disconnect after **12 hours** of inactivity or **9 hours** of continuous GPU use
- **Save aggressively:** commit the Kaggle notebook every 2 hours using the Commit button
- Committed notebooks save all output files for 7 days — these are your backup if the session dies
- Run N-BEATS training in its own dedicated notebook separate from LightGBM — this way if one crashes the other is not affected

### Colab Session Management

- Colab free tier disconnects after **~12 hours** or if the browser tab is closed
- **Do not use Colab for anything that takes more than 2 hours** — the risk of disconnect mid-training is too high
- Colab is acceptable for: quick testing, small preprocessing checks, dashboard development

### Spotty Internet Contingency

If internet drops during the hackathon:

1. All trained model files (`lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt`, `nbeats_checkpoint/`, `shap_cache.pkl`) should be downloaded to at least two laptops by Hour 16
2. `forecasts.duckdb` should be on at least two laptops by Hour 16
3. The dashboard runs entirely offline after this — no cloud needed
4. The chatbot will not work without internet — this is acceptable for an offline fallback demo
5. If Groq API fails during live demo, have a prepared screenshot of a chatbot response ready

---

## SECTION 11 — PHASE 0: ENVIRONMENT SETUP (Hours 0–1)

**Owner:** M1 sets up Kaggle notebook and repo structure. All members clone and configure.

### Step 0.1 — Create `requirements.txt`

M1 generates this file using Claude. It must contain:

```
pandas==2.1.0
numpy==1.24.0
pyarrow==13.0.0
scikit-learn==1.3.0
statsmodels==0.14.0
prophet==1.1.4
lightgbm==4.1.0
torch==2.1.0
neuralforecast==1.6.4
hierarchicalforecast==0.3.4
duckdb==0.9.2
prefect==2.14.0
shap==0.43.0
plotly==5.17.0
streamlit==1.28.0
scipy==1.11.0
groq==0.4.0
```

### Step 0.2 — Kaggle Notebook First Cell

The first cell of the Kaggle notebook installs everything not pre-installed. M1 creates this:

The first cell runs pip installs for: prophet, neuralforecast, hierarchicalforecast, duckdb, prefect, shap, statsmodels, groq. Everything else (pandas, numpy, scikit-learn, torch, plotly, pyarrow) is pre-installed on Kaggle.

Use the `-q` quiet flag to suppress install output. Estimated install time: 4–6 minutes.

### Step 0.3 — Mount M5 Dataset on Kaggle

In the Kaggle notebook: click **Add Data** (top right) → search **"M5 Forecasting Accuracy"** → click **Add**. The dataset mounts at `/kaggle/input/m5-forecasting-accuracy/` automatically.

Verify it mounted by checking that the three files exist:

- `/kaggle/input/m5-forecasting-accuracy/sales_train_validation.csv`
- `/kaggle/input/m5-forecasting-accuracy/calendar.csv`
- `/kaggle/input/m5-forecasting-accuracy/sell_prices.csv`

### Step 0.4 — Folder Structure Creation

M1 creates the full folder structure shown in Section 5 inside the Kaggle notebook using bash commands, commits it to GitHub, and all other members pull it.

### Step 0.5 — Local Dashboard Environment

Every member runs this locally for dashboard development:

Install Python 3.10+ if not already installed. Then install dashboard dependencies locally: streamlit, plotly, duckdb, pandas, groq. These are lightweight and install quickly.

Verify Streamlit works by running `streamlit hello` — a demo page should open in the browser.

---

## SECTION 12 — PHASE 1: DATA INGESTION (Hours 1–2)

**Owner:** M1
**File:** `src/data/ingest.py`
**Depends on:** Nothing
**Blocks:** `preprocess.py`

### What This File Does

Loads the three M5 CSV files, validates that expected columns are present, and returns three raw pandas DataFrames. No transformation happens here. This file is deliberately simple — its only job is to confirm the data exists and has the right shape before anything else touches it.

### Functions to Generate

**`load_sales(path)`** — reads `sales_train_validation.csv`, asserts `item_id` column exists, asserts `d_1` column exists (first day column), returns DataFrame. Expected shape: (30490, 1919).

**`load_calendar(path)`** — reads `calendar.csv` with `date` column parsed as datetime, asserts `date` column exists, returns DataFrame. Expected shape: (1969, 14).

**`load_prices(path)`** — reads `sell_prices.csv`, asserts `sell_price` column exists, returns DataFrame. Expected shape: approximately (6800000, 4).

**`load_all(raw_m5_path)`** — calls all three functions and returns all three DataFrames as a tuple. This is the single entry point called by the pipeline flow.

### Critical Correctness Notes

- The path for Kaggle is `/kaggle/input/m5-forecasting-accuracy/` — the file must accept a configurable path argument, not a hardcoded string
- Do not do any data transformation in this file — not even column renaming
- The assert statements are not optional — they are your first safety net

---

## SECTION 13 — PHASE 2: PREPROCESSING (Hours 2–6)

**Owner:** M1
**File:** `src/data/preprocess.py`
**Depends on:** Raw DataFrames from `ingest.py`
**Blocks:** `feature_engineering.py`

### What This File Does

Takes the three raw M5 DataFrames and transforms them into a clean weekly time series table ready for feature engineering. This is the most computationally intensive preprocessing step — the melt operation alone produces 58 million rows.

### Functions to Generate

**`melt_sales(sales_df)`** — converts the wide sales table (30490 rows × 1913 day columns) into a long format table (~58.3 million rows × 8 columns). Each row becomes one observation: one item, one store, one day, one sales value. This is the most RAM-intensive operation in the pipeline — run only on Kaggle.

**`join_calendar(long_df, calendar_df)`** — merges the long sales table with the calendar on the day column (`d`). Adds actual date, week number, event names, and SNAP flags to every row.

**`aggregate_weekly(df)`** — groups daily sales by item, store, and Walmart week number (`wm_yr_wk`). Aggregates sales by sum, takes the first date of each week, takes the max of SNAP flags for the week. Output: approximately 8.3 million rows (30490 items × 273 weeks).

**`join_prices(weekly_df, prices_df)`** — merges weekly sales with sell prices on store, item, and week number. Fills missing prices with that item's median price across all weeks.

**`clean_nulls(df)`** — fills null sales with 0, clips any negative sales to 0. Zero sales are valid (item not sold that week) — they are never dropped.

**`split_train_test(df)`** — splits on date cutoff March 28 2016. Everything before is training. Last 12 weeks (March 28 to June 19 2016) is test. Saves both as parquet files.

**`build_hierarchy_map(df)`** — extracts unique combinations of item_id, dept_id, cat_id, store_id, state_id. Saves as `hierarchy_map.parquet`. Used by hierarchical reconciliation.

### Critical Correctness Notes

- **Never drop zero-sales rows.** M5 has ~30–40% zero-sales weeks. Dropping them creates a model that never sees low-demand periods and massively overpredicts.
- The `aggregate_weekly` groupby must include `dept_id`, `cat_id`, and `state_id` in addition to `item_id`, `store_id`, `wm_yr_wk` — otherwise the hierarchy map loses these columns downstream.
- After the melt, verify the shape is approximately (58 million, 8) before proceeding. If it is much smaller, the day column filter is wrong.

---

## SECTION 14 — PHASE 3: SYNTHETIC EXTERNAL SIGNALS (Hours 1–3)

**Owner:** M2
**File:** `src/data/synthetic_signals.py`
**Depends on:** Nothing
**Blocks:** `feature_engineering.py` (needs these CSVs to merge)

### What This File Does

Generates six external signal CSV files covering the M5 date range (January 2011 to June 2016) at weekly granularity. Also handles loading the two real data files (World Bank commodity, FRED consumer confidence) and standardising their format to match the weekly schema.

### Signals to Generate

**Signal 1 — Weather** (`weather_synthetic.csv`): Three state-specific weekly time series. Temperature uses a sinusoidal seasonal pattern with state-specific baselines (California 65°F, Texas 68°F, Wisconsin 45°F), amplitude of 15°F, and Gaussian noise. Precipitation uses a gamma distribution with higher values in winter. Severe weather is binary with ~3% probability. Schema: `date, state_id, avg_temp_f, precipitation_inches, severe_weather_flag`.

**Signal 2 — Google Trends** (`google_trends_synthetic.csv`): Three category-specific weekly time series (FOODS, HOBBIES, HOUSEHOLD). Each uses a sinusoidal seasonal curve with category-specific peak months (FOODS peaks November, HOBBIES peaks July, HOUSEHOLD peaks March), an upward drift of 0.02 per week, and Gaussian noise. Values clipped to 0–100 range. Schema: `date, category, trend_index`.

**Signal 3 — Macroeconomic** (`macro_synthetic.csv`): Three national-level weekly time series. CPI starts at 220 and grows via cumulative Gaussian increments (~2% per year). Unemployment decreases linearly from 9% to 5% over 2011–2016 with small noise. Fuel price is a clipped random walk around $3.50/gallon. Schema: `date, cpi, unemployment_rate, fuel_price_usd`.

**Signal 4 — Commodity Price Index** (`commodity_index.csv`): Load the real World Bank Pink Sheet CSV if downloaded. Extract the energy commodity price index column. Forward-fill monthly values to weekly. If the file is unavailable, generate a synthetic version: a random walk starting at 100 with slight downward trend from 2014 (oil crash) and recovery by 2016. Schema: `date, commodity_index`.

**Signal 5 — Consumer Confidence** (`consumer_confidence.csv`): Load the real FRED CSCICP03USM665S CSV if downloaded. The FRED file has `DATE` and `CSCICP03USM665S` columns — rename to `date` and `consumer_confidence`. Forward-fill to weekly. If unavailable, generate synthetic: smooth upward curve from 95 (2011 recession aftermath) to 105 (2016 pre-election) with small noise. Schema: `date, consumer_confidence`.

**Signal 6 — News Sentiment** (`news_sentiment_synthetic.csv`): Always synthetic. A weekly time series of values centred at 0 (neutral) with a slow upward drift (economic recovery narrative), occasional negative spikes (-0.5 to -0.8 representing geopolitical events), and Gaussian noise. Values clipped to -1 to +1. Schema: `date, news_sentiment_index`.

### Critical Correctness Notes

- All six signals must cover the date range `2011-01-31` to `2016-06-20` using weekly Monday dates (`freq="W-MON"` in pandas `date_range`)
- All six signals must be saved to `data/raw/external/` with the exact filenames listed above
- The date column in every file must be string format `YYYY-MM-DD` for consistent merging downstream
- After generating, verify row counts: each weekly signal should have 277–280 rows for the 5.4-year range

---

## SECTION 15 — PHASE 4: FEATURE ENGINEERING (Hours 3–6)

**Owner:** M1
**File:** `src/data/feature_engineering.py`
**Depends on:** `master_features.parquet` from preprocessing + all 6 signal CSVs from M2
**Blocks:** All model training. This is the single most critical file in the project.

### What This File Does

Takes the cleaned weekly sales table and adds approximately 50 feature columns that the models use to learn demand patterns. This is where the majority of model accuracy comes from. A bug here — especially data leakage — will silently destroy WMAPE without any obvious error.

### Feature Groups to Generate

**Time features** (always on): Week of year (1–52), month (1–12), quarter (1–4), year, binary flag for weeks at the start of the month, binary flag for weeks at the end of the month.

**Lag features** (always on, HIGHEST RISK OF LEAKAGE): Sales values from 1, 2, 4, 8, 13, 26, and 52 weeks ago. These must be computed using `.groupby(["item_id","store_id"])["sales"].shift(lag)`. The groupby is mandatory — without it, lag values bleed across different items. Columns: `sales_lag_1w` through `sales_lag_52w`.

**Rolling mean and std features** (always on, HIGH RISK OF LEAKAGE): 4-week, 8-week, 13-week, and 26-week rolling averages and standard deviations of sales. These must use `.shift(1).rolling(window)` — the `.shift(1)` is mandatory to exclude the current week from its own rolling mean. Without it, the model sees current sales while predicting current sales — perfect leakage that produces inflated accuracy during training and completely wrong predictions on new data.

**Holiday and event features** (toggleable — Holiday Calendar): Binary flags for any event, sporting events, national events, and religious events from the M5 calendar. State-specific SNAP benefit flag (food stamp days cause demand spikes in FOODS category).

**Day of week effect** (toggleable): The weekday of the first day of each aggregated week.

**Weather features** (toggleable): Merge weather signal on date and state_id. Adds `avg_temp_f`, `precipitation_inches`, `severe_weather_flag`.

**Google Trends features** (toggleable): Merge trends signal on date and category (cat_id). Adds `trend_index`.

**Macroeconomic features** (toggleable): Merge macro signal on date. Adds `cpi`, `unemployment_rate`, `fuel_price_usd`.

**Novel external features** (toggleable): Merge commodity index on date. Merge consumer confidence on date. Merge news sentiment on date. Adds `commodity_index`, `consumer_confidence`, `news_sentiment_index`.

**COVID exclusion flag**: Binary flag for dates between March 2020 and December 2021. Has no effect on M5 data (which ends in 2016) but the code path exists for future datasets and the toggle appears in the dashboard.

**Outlier flag**: Weeks where sales exceed rolling mean plus 3 standard deviations. Not dropped — flagged. Training optionally excludes these when Outlier Suppression toggle is on.

**Price features**: Price relative to the item's own median price (captures relative price changes). Week-over-week percentage price change.

**Promo flag**: Defaults to 0 for all rows. Set to 1 by `promo_adjuster.py` at runtime when a promo CSV is uploaded.

### Critical Correctness Notes

🔴 **The lag groupby is the most common source of silent bugs in this entire project.** Without `.groupby(["item_id","store_id"])`, the shift operation treats the entire DataFrame as one series. Row 1000 (which might be a different item) provides the lag for row 1000. The model trains fine and shows good numbers but is completely wrong. Always verify with the leakage test in Section 36.

🔴 **The rolling `.shift(1)` is the second most common source of silent bugs.** Without it, the 4-week rolling mean at week T includes sales from week T itself. The model learns "when sales are high this week, the 4-week average is high" — that is trivially true and useless. Shift first, then roll.

🔴 **Never drop zero-sales rows here either.** They must survive through to training.

---

## SECTION 16 — PHASE 5: TRAIN/TEST SPLIT & HIERARCHY MAP (Hours 4–5)

**Owner:** M1 (included in `preprocess.py`)
**Depends on:** `master_features.parquet`
**Blocks:** Model training

### Train/Test Split

Cut date: March 28 2016. Training uses all weeks before this date. Test uses the final 12 weeks (March 28 to June 19 2016). Models never see the test set during training. The test set is used only to compute WMAPE and calibration scores at the end.

### Hierarchy Map

A deduplicated table of all unique (item_id, dept_id, cat_id, store_id, state_id) combinations. Saved as `hierarchy_map.parquet`. Used by the MinT reconciliation step to know the hierarchy structure.

---

## SECTION 17 — PHASE 6: PROPHET MODEL (Hours 6–10)

**Owner:** M3
**File:** `src/models/prophet_model.py`
**Depends on:** `master_features.parquet` (for training execution)
**Functions can be written:** Any time before Hour 6

### What This File Does

Trains one Prophet model per item-store combination. Prophet is a univariate model — it only uses the sales history for that specific item plus any regressor columns added. Because it trains one model per item, it loops over all CA_1 items (approximately 3,049 items). This loop is slow — expect 1–2 hours to complete.

### Functions to Generate

**`train_prophet(series_df, regressors)`** — takes a DataFrame with `ds` (date) and `y` (sales) columns plus regressor columns. Configures Prophet with yearly seasonality, multiplicative seasonality mode, US holidays, 80% prediction interval (gives P10/P90). Adds each regressor column to the model. Fits and returns the trained model object.

**`forecast_prophet(model, future_df, regressors)`** — takes a trained Prophet model and a future DataFrame with `ds` and regressor columns. Returns forecast DataFrame with `ds`, `yhat` (P50), `yhat_lower` (P10), `yhat_upper` (P90).

**`run_prophet_for_store(train_df, store_id, horizon, regressors)`** — loops over all items in the given store, trains one Prophet model per item, generates forecasts, collects results into a single DataFrame. Saves `prophet_forecasts.parquet`.

### Settings That Matter

- `weekly_seasonality=False` — data is already aggregated to weekly, there is no sub-weekly pattern to learn
- `seasonality_mode="multiplicative"` — retail demand is multiplicative (a 20% holiday lift means 20% of whatever the base is, not a fixed number of units)
- `interval_width=0.8` — this produces the P10/P90 bounds
- `uncertainty_samples=200` — controls how many samples are used to estimate intervals

### Critical Correctness Notes

- Run the single-series test from Section 36 before running the full loop — do not wait 2 hours to find out the function is broken
- Prophet can occasionally produce negative forecasts for zero-inflated series — clip `yhat` to 0 after forecasting
- If the loop is too slow, reduce to the top 500 items by total sales volume — WMAPE targets remain achievable and judges will not notice

---

## SECTION 18 — PHASE 7: LIGHTGBM MODEL (Hours 6–10)

**Owner:** M5
**File:** `src/models/lightgbm_model.py`
**Depends on:** `train.parquet` from preprocessing
**Functions can be written:** Any time before Hour 6

### What This File Does

Trains three LightGBM models (P10, P50, P90) on all item-store combinations simultaneously. Unlike Prophet, LightGBM learns from all items at once — a single model handles all 3,049 CA_1 items using item_id and store_id as categorical features. This is your strongest model and the backbone of your ensemble.

### Feature List

The feature columns passed to LightGBM include: all time features (week_of_year, month, quarter, year, is_month_start, is_month_end), all lag features (sales_lag_1w through sales_lag_52w), all rolling features (sales_roll_mean and sales_roll_std for 4, 8, 13, 26 week windows), price features (sell_price, price_relative, price_change_pct), event features (is_holiday, is_sporting_event, snap_flag), day of week, and all external signals (avg_temp_f, precipitation_inches, severe_weather_flag, trend_index, cpi, unemployment_rate, fuel_price_usd, commodity_index, consumer_confidence, news_sentiment_index, is_promo).

Categorical features passed separately: item_id, dept_id, cat_id, store_id, state_id. These must be cast to pandas `"category"` dtype before training.

**The sales column must never appear in the feature list.** The date column must never appear in the feature list (use derived time features instead).

### Functions to Generate

**`train_lgb_quantile(train_df, feature_cols, cat_cols, alpha, recency_bias, outlier_suppression)`** — trains a single LightGBM quantile model for the given alpha value (0.1, 0.5, or 0.9). Applies recency bias (3× sample weight for last 26 weeks) if toggle is on. Excludes outlier rows if toggle is on. Returns trained model object.

**`generate_lgb_forecasts(model_p10, model_p50, model_p90, test_df, feature_cols, cat_cols)`** — runs all three models on the test features. Returns a DataFrame with columns: `item_id, store_id, date, lgb_p10, lgb_p50, lgb_p90`.

**`save_models(model_p10, model_p50, model_p90, output_dir)`** — saves all three models as `.txt` files using LightGBM's native save format.

### Critical Correctness Notes

🔴 **Train three separate models — not one.** It is tempting to train only the P50 Tweedie model and fake P10/P90 by multiplying by 0.8 and 1.2. This will produce terrible calibration scores and judges who understand ML will immediately notice.

🔴 **Cast categoricals to `"category"` dtype before creating the LightGBM Dataset.** If item_id is passed as a string, LightGBM either crashes or treats it as a useless text feature.

🔴 **Check for quantile crossings after training** — rows where P10 > P50 or P50 > P90. A few crossings are normal. Many crossings indicate the quantile models are inconsistent.

---

## SECTION 19 — PHASE 8: N-BEATS MODEL (Hours 6–11)

**Owner:** M2
**File:** `src/models/nbeats_model.py`
**Depends on:** `train.parquet` (formatted for neuralforecast)
**Start training FIRST in Hour 6** — this is the slowest step

### What This File Does

Trains N-BEATS, a pure deep learning time series model, using the neuralforecast library. N-BEATS only needs the raw sales history — no engineered features. This makes it complementary to LightGBM which relies on features. N-BEATS captures pure time-series patterns LightGBM misses.

### Input Format Required

neuralforecast requires a specific DataFrame format: `unique_id` (string identifier per series, combine item_id and store_id as `"FOODS_1_001_CA_1"`), `ds` (datetime), `y` (sales value). No other columns.

### Functions to Generate

**`prepare_nbeats_data(train_df)`** — creates the `unique_id` column by concatenating item_id and store_id with underscore. Selects only the three required columns. Returns the formatted DataFrame.

**`train_nbeats(nf_df, horizon)`** — creates an NBEATS model object with: horizon of 12 weeks, input size of 52 weeks (look back one year), MQLoss loss function with quantiles [0.1, 0.5, 0.9], standard scaler. Creates a NeuralForecast wrapper, calls fit. Returns the trained NeuralForecast object.

**`forecast_nbeats(nf)`** — calls `nf.predict()` and renames the output columns to `nbeats_p10`, `nbeats_p50`, `nbeats_p90`. Splits `unique_id` back into `item_id` and `store_id` columns. Returns formatted DataFrame.

**`save_nbeats(nf, checkpoint_dir)`** — saves the trained model using `nf.save()`.

### Risk Management

N-BEATS training on Kaggle T4 GPU takes 1.5–3 hours depending on number of series. Start it at the very beginning of Hour 6 before doing anything else. While it trains unattended, M2 works on `hierarchical.py`.

If training is still running at Hour 11, do not stop it. Proceed to integration using LightGBM and Prophet only. The ensemble accepts any combination of models — `ensemble.py` is written to handle two or three models with renormalised weights.

If the session dies mid-training, restart with a reduced dataset — train N-BEATS on the top 1,000 SKUs by total sales volume instead of all 3,049. This cuts training time to 45–60 minutes and WMAPE targets remain achievable.

---

## SECTION 20 — PHASE 9: ENSEMBLE & BACKTESTING (Hours 10–12)

**Owner:** M5 (ensemble.py) and M3 (backtesting.py)
**Files:** `src/models/ensemble.py`, `src/evaluation/backtesting.py`
**Depends on:** All three model forecast parquet files

### What `backtesting.py` Does

Runs a rolling window backtest on the last 12 weeks of the training set to compute each model's recent WMAPE. Converts WMAPE to ensemble weights using inverse weighting — better performing model gets higher weight. The resulting weights are then used by `ensemble.py`.

If backtesting cannot be completed in time, use hardcoded weights: LightGBM 0.55, N-BEATS 0.30, Prophet 0.15. These match typical M5 performance ratios.

### What `ensemble.py` Does

Merges the three forecast DataFrames (prophet, lgb, nbeats) on item_id, store_id, and date. Computes weighted average for P10, P50, and P90 separately. Clips any negative ensemble values to 0 (sales cannot be negative). Returns a single DataFrame with `ensemble_p10`, `ensemble_p50`, `ensemble_p90`.

### Critical Correctness Note

Ensemble weights must sum to exactly 1.0. Always normalise: divide each weight by the sum of all weights. Verify this with an assertion before proceeding.

---

## SECTION 21 — PHASE 10: HIERARCHICAL RECONCILIATION (Hours 11–13)

**Owner:** M2
**File:** `src/models/hierarchical.py`
**Depends on:** Ensemble forecast DataFrame, `hierarchy_map.parquet`

### What This File Does

Takes item-level ensemble forecasts and adjusts them mathematically so that lower-level forecasts sum coherently to higher-level totals. Without this step, the sum of all FOODS item forecasts in CA_1 will not exactly equal the CA_1 FOODS category forecast — they are independently produced and will have small inconsistencies. MinT (Minimum Trace) reconciliation fixes all levels simultaneously with minimal adjustment to the individual forecasts.

### The Hierarchy Being Reconciled

Six levels from bottom to top: Item → Department → Category → Store → State → National.

### Functions to Generate

**`build_summing_matrix(hierarchy_map)`** — defines the hierarchical structure for the reconciliation library. Returns a specification list describing which columns define each level.

**`reconcile(ensemble_df, hierarchy_map, train_actuals_df)`** — converts ensemble forecasts to the wide matrix format required by hierarchicalforecast, applies MinT with shrinkage estimator, returns reconciled forecasts at all six levels.

**`compute_safety_stock(forecast_df, service_level, lead_time_weeks)`** — computes safety stock for each item-store-week using the formula: Z × sigma × sqrt(lead_time). Sigma is derived from the P10/P90 interval: (P90 - P10) / (2 × 1.645). Default service level is 0.95 (Z = 1.645). Default lead time is 2 weeks.

### Critical Correctness Note

The format conversion from long format (one row per item-week) to the wide matrix format (one column per series) required by hierarchicalforecast is where most bugs occur. After reconciliation, always run the sum test from Section 36 — item-level forecasts must sum to within 0.01 of department-level forecasts.

---

## SECTION 22 — PHASE 11: METRICS (Hours 1–3, testing Hours 19–22)

**Owner:** M3
**File:** `src/evaluation/metrics.py`
**Depends on:** Nothing (pure math functions, written in Layer 1)

### What This File Does

Implements the three evaluation metrics that directly correspond to the PS evaluation criteria. These are the numbers you print at the end of the pipeline and show to judges.

### Functions to Generate

**`wmape(actuals_df, forecast_df)`** — Weighted Mean Absolute Percentage Error. Numerator is the sum of absolute errors across all item-store-week combinations. Denominator is the sum of all actual sales values. This is weighted by volume — high-selling items contribute more to the metric than low-selling items. Target: 0.16–0.24 for the ensemble.

**`calibration_score(actuals_df, forecast_df)`** — checks what percentage of actual sales values fall within the P10–P90 prediction interval. The target coverage is 80% (since P10–P90 is an 80% interval). Score formula: 1 minus the absolute difference between actual coverage and 0.80. A perfect score of 1.0 means exactly 80% of actuals fell inside the interval.

**`hierarchical_coherence_score(reconciled_df)`** — checks whether item-level forecasts sum to department-level totals. Computes mean absolute percentage deviation from coherence across all store-department-week combinations. After MinT reconciliation, this should be near zero (ideally below 0.001).

### Critical Correctness Notes

🔴 **WMAPE must be weighted, not a simple average.** A simple average of per-item MAPEs treats a 1-unit item the same as a 10,000-unit item. Weighted WMAPE weights by actual volume. The formula is: sum(|actual - forecast|) / sum(actual). This is not MAPE. The difference will be visible and judges who know M5 benchmarks will spot a wrong formula.

🔴 **Include toy example tests at the bottom of this file** with manually computed expected values. See Section 36 for the exact test cases. These tests run in seconds and verify the formulas are correct before anything else depends on this file.

---

## SECTION 23 — PHASE 12: SAFETY STOCK (Hours 12–13)

**Owner:** M2 (inside `hierarchical.py`)
**Depends on:** Ensemble forecast with P10 and P90 columns

### What This File Does

Computes the recommended safety stock for each item-store combination for each forecast week. Safety stock is the buffer inventory held to protect against demand uncertainty.

### Formula

Safety Stock = Z × σ_demand × √(lead_time)

Where:

- Z = 1.645 (from scipy.stats.norm.ppf(0.95)) for 95% service level
- σ_demand = (P90 - P10) / (2 × 1.645) — derived directly from the probabilistic forecast interval, requires no additional data
- lead_time = 2 weeks (assumed default, adjustable via dashboard slider)

This formula means: higher forecast uncertainty (wide P10–P90 gap) automatically triggers higher safety stock recommendations. This is a key selling point of probabilistic forecasting.

---

## SECTION 24 — PHASE 13: SCENARIO SIMULATOR (Hours 6–10)

**Owner:** M5
**File:** `src/scenarios/simulator.py`
**Depends on:** Nothing for function writing. Needs `forecasts.duckdb` for execution.
**Functions can be written:** Any time from Hour 1

### What This File Does

Implements four what-if scenario functions that apply multipliers to pre-computed ensemble forecasts from DuckDB. No retraining. Results are available in milliseconds. Each scenario function takes a baseline forecast DataFrame and returns a modified DataFrame showing the scenario impact.

### Scenario 1 — Port / Logistics Shutdown

Models a supply disruption where a percentage of supply becomes unavailable for a defined number of weeks. Parameters: start week, duration in weeks, severity as a fraction (0.35 = 35% supply reduction). Applies the reduction multiplier to P10, P50, and P90 for affected weeks. Direction check: scenario P50 sum must be less than baseline P50 sum.

### Scenario 2 — Competitor Promotion

Models demand shift when a competitor offers a discount. Uses cross-price elasticity (-0.3 default) to translate competitor discount depth into demand change for your products. Adds a small post-promotion bounce the week after the promotion ends (deferred demand returns). Parameters: start week, duration, competitor discount percentage.

### Scenario 3 — Your Own Price Change

Models demand change from your own price increase or decrease. Uses own-price elasticity (-0.3 default). Supports permanent (applies to all future weeks) or temporary (4-week) duration. Parameters: start week, direction (increase or decrease), magnitude as percentage.

### Scenario 4 — Demand Shock

Models an external demand spike or drop (viral product moment, recall, natural disaster). Applies a direct multiplier to all three quantile forecasts. Widens the confidence interval during shock weeks (multiply P10 by 0.85 and P90 by 1.15) to reflect increased uncertainty. Parameters: start week, magnitude, direction (spike or drop), duration (1 week, 2 weeks, or sustained 8 weeks).

### Critical Correctness Notes

After applying any scenario, P10 must still be less than or equal to P50, and P50 must still be less than or equal to P90. Add explicit clips if multipliers could cause crossings.

---

## SECTION 25 — PHASE 14: PROMO & COMPETITOR ADJUSTERS (Hours 6–9)

**Owner:** M5
**Files:** `src/features/promo_adjuster.py`, `src/features/competitor_adjuster.py`
**Depends on:** Nothing — pure logic functions

### What These Files Do

These are applied at dashboard runtime when a user uploads a CSV in Benchmarking Mode. They take a forecast DataFrame and a user-uploaded adjustment CSV, then apply multipliers to modify the forecast. No retraining. Results display instantly.

### `promo_adjuster.py`

Reads an uploaded promotional calendar CSV. Expected user-uploaded format: `store_id, item_id, promo_type, start_week, end_week`. For each promo row, finds matching item-store rows in the forecast DataFrame within the date range and multiplies P50, P10, and P90 by the promo lift factor.

Promo lift factors: BOGO (buy one get one) = 1.35 (+35%), 20% discount = 1.20, 10% discount = 1.10, flash sale = 1.25, clearance = 1.45, default for unrecognised types = 1.20.

The P10 lift is slightly less than P50 (×0.9 of the lift factor) and P90 is slightly more (×1.1 of the lift factor) to reflect increased uncertainty during promotional periods.

### `competitor_adjuster.py`

Reads an uploaded competitor pricing CSV. Expected user-uploaded format: `date, competitor_name, product_category, price`. For each row, calculates the discount relative to that competitor's median price for that product category. Applies cross-elasticity (-0.3) to estimate demand impact on your forecasts. Applies the adjustment to weeks matching the competitor pricing date.

### Auto-Detection Feature

When a CSV is uploaded in Benchmarking Mode, the system scans the uploaded DataFrame's columns and values to automatically determine: (1) which product category the data relates to (by checking if `cat_id` or `category` column exists and reading its values), (2) which specific SKU is most affected (by reading `item_id` column or taking the most frequent item). This auto-detection is implemented in the benchmarking mode component, not in these adjuster files.

---

## SECTION 26 — PHASE 15: DUCKDB WAREHOUSE (Hours 13–15)

**Owner:** M2
**File:** `data/warehouse/forecasts.duckdb`
**Depends on:** All model outputs from Layers 4 and 5

### What DuckDB Is and Why It Exists Here

DuckDB is a single-file analytical database. The entire database lives in `forecasts.duckdb`. No server, no installation beyond pip, no configuration. Python connects to it, runs SQL, gets pandas DataFrames back. The dashboard queries this file instead of loading full CSVs because SQL filters (WHERE store_id = 'CA_1') return only the needed slice in milliseconds, making the dashboard feel instant.

### Tables to Create

**`forecasts` table:** Stores all forecast values at all hierarchy levels for all models. Columns: item_id, dept_id, cat_id, store_id, state_id, level (item/dept/cat/store/state/national), forecast_date, p10, p50, p90, model (prophet/lgb/nbeats/ensemble), created_at timestamp.

**`safety_stock` table:** Stores computed safety stock values. Columns: item_id, store_id, forecast_date, safety_stock, service_level.

**`backtest_results` table:** Stores metric scores. Columns: model, wmape, calibration, coherence, run_date timestamp.

**`scenario_results` table:** Stores scenario outputs when run. Columns: scenario_type, item_id, store_id, forecast_date, baseline_p50, scenario_p50, delta_pct.

**`actuals` table:** Stores historical actual sales for the chart's historical line. Columns: item_id, dept_id, cat_id, store_id, state_id, date, sales.

### How Data Gets Written

Python connects to the DuckDB file, references an in-memory pandas DataFrame by name, and inserts it with a single SQL statement. DuckDB reads pandas DataFrames directly by variable name — no `.to_sql()` method, no row-by-row loops.

### How the Dashboard Reads Data

Dashboard opens the file in read-only mode, executes a SQL SELECT with WHERE filters matching the current sidebar selections, calls `.df()` on the result to get a pandas DataFrame, passes the DataFrame to Plotly for charting.

---

## SECTION 27 — PHASE 16: PREFECT PIPELINE FLOW (Hours 13–16)

**Owner:** M3
**File:** `flows/pipeline_flow.py`
**Depends on:** All `src/` files must be working

### What This File Does

Defines the complete end-to-end pipeline as a Prefect flow. Every step from data ingestion to DuckDB storage is a `@task` decorated function. The `@flow` decorated function calls them in the correct order. Running this single file with `python flows/pipeline_flow.py` executes the entire system.

This file directly satisfies evaluation criterion 5 — end-to-end pipeline reliability.

### Tasks to Define

In order: ingest (loads M5 CSVs), generate_signals (runs synthetic_signals.py), preprocess (melt, join, aggregate, clean), engineer_features (all 14 feature functions), split_data (train/test split and hierarchy map), train_prophet (full training loop), train_lightgbm (three quantile models), train_nbeats (if checkpoint exists, load it; if not, train), compute_ensemble (weights and combination), reconcile_hierarchy (MinT), compute_metrics (WMAPE, calibration, coherence), store_to_duckdb (all tables), print_summary (final metric output).

### Smoke Test Before Full Run

Before running on all 3,049 CA_1 items, add a filter that keeps only 10 items. Run the full pipeline on 10 items — it completes in 2–3 minutes. If it passes end-to-end with no errors, remove the filter and run for real.

### Critical Correctness Notes

The most common failure in this file is import errors — paths that work when you run a file directly may not work when called from a different directory. Use absolute paths from the project root everywhere, or ensure `PYTHONPATH` is set correctly.

---

## SECTION 28 — PHASE 17: DASHBOARD DEMO MODE (Hours 14–17)

**Owner:** M4
**File:** `dashboard/modes/demo_mode.py`
**Depends on:** `forecasts.duckdb` with real data

### What This Mode Does

Loads the dashboard with pre-selected defaults and renders the key charts instantly with no user interaction required. This is the first thing a judge sees when the laptop is opened.

### What It Shows

Hardcoded to: CA_1 store, FOODS category, ensemble model, all 12 forecast weeks. Displays: the main forecast chart with P10/P90 confidence band, P50 line, historical actuals line, and safety stock line. Below the chart, a summary row of three metric cards: WMAPE score, calibration score, hierarchical coherence score (all loaded from the `backtest_results` table).

A clearly visible button at the top: "Switch to Standard Mode" and "Switch to Benchmarking Mode." These change the `active_mode` session state variable and trigger a page rerender.

### No User Interaction Needed

This mode has zero dropdowns, zero toggles, zero upload panels. It just displays. The point is that a judge who walks up to the laptop sees a complete, professional-looking forecast dashboard within 3 seconds of the page loading.

---

## SECTION 29 — PHASE 18: DASHBOARD STANDARD MODE (Hours 14–20)

**Owner:** M4
**File:** `dashboard/modes/standard_mode.py`
**Depends on:** `forecasts.duckdb` with real data, all scenario functions

### What This Mode Does

The full interactive dashboard experience. Every feature except CSV uploads lives here.

### Sidebar Controls

Aggregation level dropdown (National, State, Store, Category, Department, SKU) — controls which level's forecast is shown. Conditional dropdowns that appear based on aggregation level (State dropdown appears when level is State or below, Store dropdown appears when level is Store or below, etc.). Date range slider for the forecast horizon.

Eight signal toggles (on/off switches): Weather, Holiday Calendar, Day of Week Effect, COVID Exclusion, Outlier Suppression, Recency Bias, Google Trends, Macroeconomic. **These toggles only affect the SHAP attribution chart** — they show or hide the corresponding feature bars. The forecast line does not change (model was pre-trained with all signals). This behaviour must be clearly communicated to the user with a small tooltip or caption: "Signal toggles show/hide feature contributions in the SHAP chart below."

Model selector: Ensemble (default), Prophet only, LightGBM only, N-BEATS only, All Models (comparison view). When "All Models" is selected, the forecast chart shows four lines (one per model) instead of the confidence band view.

### Main Area

Tab 1 — Forecast: Main Plotly forecast chart + SHAP attribution chart below it.
Tab 2 — Scenarios: Four scenario types with sliders. Run button triggers scenario calculation. Dual-line chart (baseline vs scenario) + impact summary cards (baseline total, scenario total, delta percentage, safety stock comparison, risk level indicator).

### SHAP Chart Behaviour

The SHAP chart shows the top 8 features by mean absolute SHAP value. Feature bars are colour-coded by signal type (lag features blue, price features yellow, weather features teal, macro features orange, trends features green, event features purple). When a toggle is turned off, the corresponding feature bars are removed from the chart and remaining bars rescale. The title updates to reflect which signals are active.

---

## SECTION 30 — PHASE 19: DASHBOARD BENCHMARKING MODE (Hours 17–20)

**Owner:** M4
**File:** `dashboard/modes/benchmarking_mode.py`
**Depends on:** `forecasts.duckdb`, `promo_adjuster.py`, `competitor_adjuster.py`

### What This Mode Does

The upload-based adjustment mode. Users upload real CSVs to see how promotional calendars or competitor pricing affects the forecast. This is the most unique dashboard feature beyond what the PS requires.

### Upload Panel 1 — Promotional Calendar

File uploader accepting CSV format. Expected columns shown to user: `store_id, item_id, promo_type, start_week, end_week`. After upload, auto-detects the product category and primary SKU from the CSV's item_id values. Loads the baseline forecast for those items from DuckDB. Applies `promo_adjuster.py` multipliers. Displays side-by-side chart: baseline P50 (blue line) and promo-adjusted P50 (green line) with promo period shaded in green. Shows impact summary: total baseline units vs total adjusted units vs delta percentage.

### Upload Panel 2 — Competitor Pricing

File uploader accepting CSV format. Expected columns: `date, competitor_name, product_category, price`. After upload, auto-detects which category is affected. Loads baseline forecast for that category. Applies `competitor_adjuster.py` cross-elasticity logic. Displays side-by-side chart: baseline P50 (blue) and competitor-adjusted P50 (red) with competitor discount periods shaded in red. Impact summary shows demand loss/gain percentage.

### Combined Impact View

If both CSVs are uploaded, a third chart shows all three lines simultaneously: baseline (blue), promo-adjusted (green), and combined promo + competitor impact (orange). This is the most impressive view for the demo.

### Auto-Detection Display

After any upload, a small info box appears showing what was auto-detected: "Detected category: FOODS | Primary SKU: FOODS_1_001 | Store: CA_1." Users can override the auto-detected values with dropdowns if needed.

---

## SECTION 31 — PHASE 20: AI CHATBOT (Hours 18–22)

**Owner:** M5
**File:** `dashboard/chatbot/chatbot_tab.py`
**Depends on:** `forecasts.duckdb`, `shap_cache.pkl`, Groq API key

### What This Feature Does

An embedded AI assistant that answers questions about the forecast in plain English. Non-technical users (supply chain planners, business analysts) can ask questions like "which product has the highest forecasted demand?" or "why is weather important for FOODS forecasting?" and get accurate, data-grounded answers.

This is the most differentiated feature from the PS — nothing in the evaluation criteria requires it, which means it is pure bonus points and a guaranteed conversation starter during judging.

### How It Works

The chatbot follows a three-step process for every question:

Step 1 — Route: scan the question for keywords that indicate data is needed (SKU, demand, forecast, highest, stockout, units, etc.). If data keywords are present, proceed to step 2. If it is a general question (what is WMAPE?), skip to step 3.

Step 2 — Fetch: query DuckDB for relevant data (top 5 SKUs by forecasted demand, overall metric summary, average uncertainty range). Load SHAP values from `shap_cache.pkl` for feature attribution questions.

Step 3 — Answer: combine the system prompt (describes the project, includes fetched data as context) with the conversation history and the user's question. Send to Groq API with `llama-3.3-70b-versatile` model. Stream the response back token by token into the chat interface.

### Getting the Groq API Key

1. Go to https://console.groq.com
2. Sign up for a free account (no credit card required for free tier)
3. Click "API Keys" in the left sidebar
4. Click "Create API Key"
5. Copy the key immediately — you cannot see it again
6. Create the file `.streamlit/secrets.toml` in your project root (this file is in `.gitignore`)
7. Add one line: `GROQ_API_KEY = "your_key_here"`
8. Access it in code via `st.secrets["GROQ_API_KEY"]`

Free tier limits: 30 requests per minute, 6,000 requests per day. This is more than enough for a hackathon demo.

### System Prompt Content

The system prompt tells the LLM what it is, what data it has access to, and how to behave. It includes: description of the project (ForecastIQ, M5 dataset, three-model ensemble), the top 10 SHAP features by importance with values, summary metrics from DuckDB (average weekly demand, number of SKUs, forecast date range, WMAPE and calibration scores), and instructions to keep responses under 150 words unless asked for detail, to cite actual numbers when available, and to be honest when data is not available rather than guessing.

### Chatbot Interface

Standard chat UI built with Streamlit's `st.chat_input` and `st.chat_message` components. Conversation history stored in session state (last 6 turns sent to API to maintain context). Streaming response displayed token by token using a placeholder that updates as text arrives. Clear conversation button at the top.

### Offline Fallback

If the Groq API is unavailable (internet outage during demo), have a screenshot of a chatbot conversation prepared. Show the screenshot and explain the feature — judges will accept this as a demonstrated capability.

---

## SECTION 32 — PHASE 21: SHAP ATTRIBUTION (Hours 10–12)

**Owner:** M1 (computed after LightGBM training)
**File:** SHAP values cached to `data/processed/shap_cache.pkl`
**Depends on:** Trained LightGBM P50 model

### What This Does

After LightGBM P50 training is complete, compute SHAP values on a sample of 5,000 training rows. Take the mean absolute SHAP value per feature — this represents average feature importance across all predictions. Save as a dictionary of {feature_name: mean_abs_shap_value} to a pickle file.

### Why Sample 5,000 Rows

Computing SHAP on the full training set of millions of rows takes 30–60 minutes. On a 5,000-row sample it takes under 2 minutes. The ranking of top features is nearly identical between the sample and full set — the relative importance order is stable.

### How the Dashboard Uses This

The dashboard loads the pickle file once at startup and stores it in session state. The SHAP chart reads the cached dictionary. When toggles change in the sidebar, the chart filters the dictionary (removes toggled-off features) and redraws. No recomputation at runtime.

---

## SECTION 33 — PHASE 22: INTEGRATION & FULL PIPELINE RUN (Hours 16–19)

**Owner:** M1 (pipeline), M4 (dashboard)

### Integration Steps in Order

1. M1 verifies all `src/` files pass their individual verification checks (Section 36)
2. M1 runs the pipeline smoke test on 10 items — must complete end-to-end with no errors
3. M2 runs DuckDB setup — creates all tables, verifies they exist with correct schema
4. M1 runs the full pipeline on all CA_1 items (approximately 3,049 SKUs)
5. M2 downloads `forecasts.duckdb` from Kaggle outputs, places in `data/warehouse/`
6. M4 opens dashboard locally — verifies Demo Mode loads instantly with real data
7. M4 tests every sidebar filter in Standard Mode — every change must update the chart
8. M4 tests all four scenario types — each must show two distinct lines
9. M4 tests both upload panels in Benchmarking Mode with sample CSVs
10. M1 takes a screenshot of the final pipeline output showing WMAPE, calibration, and coherence scores

### Sample CSVs for Testing Benchmarking Mode

M5 creates two sample CSV files for testing the upload panels before the demo. These are hardcoded with realistic data based on the trained forecast.

**Sample promo CSV content:** Two rows — one BOGO promotion for FOODS_1_001 in CA_1 for 2 weeks, one flash sale for FOODS_2_001 in CA_1 for 1 week.

**Sample competitor CSV content:** Three rows — a competitor offering 20% off in the FOODS category across three consecutive weeks.

---

## SECTION 34 — PHASE 23: TESTING & VERIFICATION (Hours 19–23)

Run Section 36 (full verification checklist) in this order: metrics first (pure math, fastest to verify), then feature engineering leakage tests (most critical), then quantile order checks for LightGBM, then hierarchical coherence sum test, then scenario direction checks, then DuckDB table verification, then dashboard filter tests.

Fix only failures that affect: demo stability, evaluation score, or data correctness. Do not fix cosmetic issues (chart title colour, spacing, font sizes) during this window — that is Hour 24 polish.

---

## SECTION 35 — PHASE 24: POLISH & DEMO REHEARSAL (Hours 23–26)

### Hour 23–24: Visual Polish

Dashboard colour scheme consistency, chart titles and axis labels readable, metric cards formatted correctly, mode switching buttons clearly labelled, loading spinners present during DuckDB queries, error messages handled gracefully (if DuckDB file not found, show a clear message instead of crashing).

### Hour 24–26: Demo Rehearsal

Run the full demo end-to-end twice. Every team member watches both runs. After each run, spend 5 minutes noting what was confusing or slow. Fix the top 2 issues. Do not attempt any new feature. On the third run, one person narrates while another drives — this simulates the judge walkthrough.

---

## SECTION 36 — CRITICAL FILES REFERENCE

### Files That Cannot Fail (Project Breaks Without These)

| Priority | File                                             | Why It Cannot Fail                                                                        |
| -------- | ------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| 🔴 1     | `src/data/feature_engineering.py`                | All model accuracy depends on correct features. A bug here silently destroys WMAPE.       |
| 🔴 2     | `src/models/lightgbm_model.py`                   | Your strongest model. Must produce three separate quantile forecasts.                     |
| 🔴 3     | `src/evaluation/metrics.py`                      | Must compute WMAPE correctly (weighted, not simple average) or evaluation score is wrong. |
| 🔴 4     | `flows/pipeline_flow.py`                         | Evaluation criterion 5 is end-to-end pipeline reliability. Must run with one command.     |
| 🔴 5     | `dashboard/app.py` + all mode files              | Without a working dashboard there is nothing to demo.                                     |
| 🟡 6     | `src/models/hierarchical.py`                     | Evaluation criterion 3 (coherence score) depends entirely on this.                        |
| 🟡 7     | `src/scenarios/simulator.py` + `scenario_tab.py` | Evaluation criterion 4 (scenario plausibility).                                           |
| 🟡 8     | `src/models/ensemble.py`                         | Needed to combine models and write to DuckDB.                                             |
| 🟢 9     | `src/data/ingest.py`                             | Simple file, 30 minutes to write, must work or nothing loads.                             |
| 🟢 10    | `src/data/preprocess.py`                         | Must produce correct weekly aggregation or all features are wrong.                        |

### Files Safe to Stub If Time Is Critical

- `nbeats_model.py` — drop N-BEATS from ensemble, hardcode weights to LightGBM 0.65 / Prophet 0.35
- `backtesting.py` — hardcode ensemble weights directly
- All `tests/` files — not evaluated
- `chatbot_tab.py` — impressive but not an evaluation criterion, show screenshot if needed
- `shap_chart.py` — not an evaluation criterion, remove from dashboard if broken

---

## SECTION 37 — FULL VERIFICATION CHECKLIST

Run each check immediately after the corresponding file is written. Do not move on until the check passes.

---

### `ingest.py`

Load all three files and print shapes. Assert: sales shape is (30490, 1919), calendar has a `date` column, prices has a `sell_price` column. If shapes are wrong, the Kaggle data mount path is incorrect.

---

### `preprocess.py`

After melt: assert row count is approximately 58 million. After weekly aggregation: assert row count is approximately 8.3 million. After cleaning: assert minimum sales value is 0 or greater (no negatives). After split: assert training max date is before test min date.

---

### `synthetic_signals.py`

After generation: assert weather has rows for all three states for every week in range. Assert trend_index values are all between 0 and 100. Assert unemployment_rate values are between 0 and 20. Assert news_sentiment_index values are between -1 and 1.

---

### `feature_engineering.py`

**Lag leakage test:** Take one item (FOODS_1_001). Print the date, sales, and sales_lag_1w columns for the first 10 rows. Verify manually that the lag_1w value on row N equals the sales value on row N-1. If lag values repeat across items, the groupby is missing.

**Rolling leakage test:** Take one item. Print date, sales, and sales_roll_mean_4w for the first 10 rows. The first 4 rows must have NaN for the rolling mean (not enough history). If row 1 already has a value, the `.shift(1)` before `.rolling()` is missing.

**Zero-sales test:** Print the percentage of rows where sales equals 0. For M5, this should be 30–40%. If it is 0%, rows were incorrectly dropped.

**Column count test:** Print the number of columns in the output parquet. Should be approximately 50.

---

### `metrics.py`

**WMAPE toy test:** Create a tiny test DataFrame with 4 rows of known actuals and forecasts. Manually compute expected WMAPE. Assert the function returns a value within 0.000001 of the expected answer. Expected: sum of absolute errors divided by sum of actuals.

**Calibration toy test:** Create a DataFrame where all actuals fall inside the P10–P90 interval. Assert coverage equals 1.0. Assert score equals 0.8 (since 1 - |1.0 - 0.8| = 0.8).

**Coherence toy test:** Create a perfectly coherent hierarchy where two item forecasts sum exactly to one department forecast. Assert coherence score is less than 0.001.

---

### `prophet_model.py`

Run on one item only before the full loop. Assert output has columns ds, yhat, yhat_lower, yhat_upper. Assert yhat_lower is always less than or equal to yhat. Assert yhat is always less than or equal to yhat_upper. Assert all yhat values are greater than or equal to 0.

---

### `lightgbm_model.py`

**Quantile crossing test:** In the forecast output, assert all rows satisfy P10 ≤ P50 ≤ P90. Print the count of any violations.

**Leakage test:** Assert the string "sales" (the target column name itself, not lag columns) is not in FEATURE_COLS. Assert "date" is not in FEATURE_COLS.

**Categorical dtype test:** Before training, print the dtype of item_id and store_id columns. Both must show "category" not "object".

**Model files test:** After saving, assert all three files exist: `lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt`.

**Forecast value test:** Print descriptive statistics of lgb_p50 forecasts. Minimum must be 0 or greater. Maximum should be under 10,000 for weekly retail units.

---

### `nbeats_model.py`

Assert checkpoint directory exists after training. Assert forecast output has columns: unique_id, ds, nbeats_p10, nbeats_p50, nbeats_p90. Assert row count matches the number of item-store combinations times the forecast horizon.

---

### `ensemble.py`

Assert weights sum to exactly 1.0 (within 0.000001 tolerance). Assert ensemble P50 for a sample of rows is between the minimum and maximum of the three individual model P50 values (within 10% tolerance). Assert all ensemble values are 0 or greater.

---

### `hierarchical.py`

**Sum test:** Group item-level reconciled forecasts by store, department, and date. Sum the P50 values. Compare to department-level reconciled forecasts for the same groups. Maximum absolute deviation should be less than 0.01 after MinT reconciliation.

**Levels test:** Assert all six levels are present in the reconciled output: item, dept, cat, store, state, national.

**Coherence improvement test:** Compute coherence score before reconciliation and after. Assert score after is lower than score before. Assert score after is below 0.001.

---

### `simulator.py`

**Direction tests:** For each scenario, assert the output P50 sum moves in the expected direction relative to baseline. Port shutdown: output sum < baseline sum. Price increase: output sum < baseline sum. Demand spike: output sum > baseline sum.

**Quantile order test:** For every scenario output, assert P10 ≤ P50 ≤ P90 for all rows.

---

### DuckDB (`forecasts.duckdb`)

Assert all five tables exist: forecasts, safety_stock, backtest_results, scenario_results, actuals. Assert forecasts table row count is greater than 0. Assert P50 column in forecasts has no null values. Assert all distinct model values in forecasts are from the expected set: prophet, lgb, nbeats, ensemble.

---

### Dashboard

**Load test:** Run `streamlit run dashboard/app.py`. Assert the page loads without a red error screen within 10 seconds.

**Demo Mode test:** Verify the main forecast chart renders with data. Verify three metric cards appear with non-zero values.

**Standard Mode filter test:** Change aggregation level from National to Store. Verify the chart updates. Change store from CA_1 to CA_2. Verify the chart updates with different numbers.

**Signal toggle test:** Turn off the Weather toggle. Verify the weather bar disappears from the SHAP chart. Verify the forecast chart line does not change.

**Scenario test:** In Standard Mode, run any scenario with visible parameters. Assert two lines appear on the chart. Assert the delta percentage metric card shows a non-zero value.

**Benchmarking Mode upload test:** Upload the sample promo CSV. Assert the adjusted forecast line appears on the chart. Assert the impact summary shows a positive delta (promo increases demand).

**Chatbot test:** Type "which SKU has the highest forecasted demand?" Assert a response appears within 10 seconds that contains a specific item name and a number.

---

## SECTION 38 — STREAMLIT DEPLOYMENT GUIDE

### Local Deployment (Primary — Used During Demo)

After running the full pipeline on Kaggle and downloading `forecasts.duckdb` and model files to your laptop:

1. Ensure all Python dependencies are installed locally (dashboard-only packages: streamlit, plotly, duckdb, pandas, groq, shap)
2. Ensure `.streamlit/secrets.toml` exists with the Groq API key
3. Navigate to the project root in terminal
4. Run: `streamlit run dashboard/app.py`
5. Dashboard opens at `http://localhost:8501`
6. Keep this terminal window open during the demo — closing it stops the server

For the demo, connect the laptop to an external display or projector. Open the browser in full-screen mode before judges arrive. Navigate to Demo Mode. Have the terminal output visible on a secondary screen if possible.

### Online Deployment (Optional — Streamlit Cloud)

If you want the dashboard accessible online for judges to try on their own devices:

1. Push all dashboard files and `requirements.txt` to GitHub (main branch)
2. Do NOT push `forecasts.duckdb` or model files (too large, in `.gitignore`)
3. Go to https://share.streamlit.io
4. Sign in with GitHub account
5. Click "New app"
6. Select your repository, branch (main), and main file path (`dashboard/app.py`)
7. Click "Advanced settings" → "Secrets" → add your Groq API key in the secrets editor
8. Click Deploy

**Important:** For Streamlit Cloud, you need a way to provide `forecasts.duckdb` to the deployed app. Options: commit a small demo version of the database (only CA_1 FOODS, 50 items) that is under GitHub's 100MB file limit. Name it `forecasts_demo.duckdb` and make the app use this path on cloud deployment.

Estimated deployment time: 5–10 minutes after clicking Deploy.

---

## APPENDIX A — UNIQUE FEATURES SUMMARY

Quick reference for what makes ForecastIQ unique versus the minimum PS requirements.

| Feature              | PS Requirement     | What You Built                                                                           |
| -------------------- | ------------------ | ---------------------------------------------------------------------------------------- |
| Dashboard            | Build a dashboard  | Three distinct modes: Demo, Standard, Benchmarking                                       |
| External signals     | 4 signals required | 9 signals (3 required + 3 novel real/synthetic + weather + trends + macro)               |
| Signal interactivity | None required      | Toggleable signal filters that update SHAP attribution chart                             |
| Explainability       | None required      | SHAP feature attribution chart colour-coded by signal type                               |
| CSV uploads          | None required      | Promo calendar and competitor pricing uploads with instant forecast adjustment           |
| Auto-detection       | None required      | Category and SKU auto-detected from uploaded CSV column values                           |
| AI Chatbot           | None required      | Groq-powered assistant with DuckDB context injection answering in plain English          |
| Safety stock         | Mentioned in PS    | Computed from P10/P90 interval directly, visualised as a separate line on forecast chart |

---

## APPENDIX B — EVALUATION CRITERIA COVERAGE MAP

| PS Evaluation Criterion          | How You Address It                                                                         | Where in Pipeline                                                                                                 |
| -------------------------------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| WMAPE across SKU-location        | Primary loss function for ensemble weighting, printed at end of pipeline run               | `metrics.py`, `backtesting.py`, pipeline output                                                                   |
| Probabilistic calibration        | All three models output P10/P50/P90 natively. Calibration score verifies ~80% coverage.    | `lightgbm_model.py` (quantile), `nbeats_model.py` (MQLoss), `prophet_model.py` (interval_width=0.8), `metrics.py` |
| Hierarchical coherence           | MinT reconciliation applied after ensemble. Coherence score verified near zero.            | `hierarchical.py`, `metrics.py`                                                                                   |
| Scenario simulation plausibility | Four scenario types with directionally correct multipliers, displayed with dual-line chart | `simulator.py`, `scenario_tab.py`                                                                                 |
| End-to-end pipeline reliability  | Single command runs entire pipeline via Prefect                                            | `flows/pipeline_flow.py`                                                                                          |

---

_ForecastIQ Pipeline Document — Team Neural — Prama Innovations Hackathon · DAIICT_
_Built for a 26-hour continuous hackathon. Every decision in this document was made with that constraint in mind._
