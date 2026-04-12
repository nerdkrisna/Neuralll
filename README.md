# ForecastIQ
**Predictive Demand Forecasting for Supply Chain Resilience**
Prama Innovations Hackathon · DAIICT · Team Neural · 26 hours

---

## What It Does
Takes 5 years of Walmart M5 sales data, trains 3 ML models, combines them into a weighted ensemble, and delivers **P10/P50/P90 probabilistic forecasts** for 12 weeks ahead — with scenario simulation, SHAP explainability, safety stock automation, and an AI chatbot.

---

## What We Built

At the heart of ForecastIQ is a **unified master dataset** — carefully engineered by fusing three distinct layers of data: traditional structured retail data (sales, pricing, store metadata), time series signals (lag features, rolling averages, seasonal patterns), and live external API data (macroeconomic indicators, commodity prices, consumer confidence, weather, and news sentiment). This single source of truth drives every model in the pipeline.

Built on top of that dataset is a **three-tier model architecture** — each tier chosen for what it does best:

- **LightGBM** learns cross-item patterns globally across all SKUs using the full feature set
- **Prophet** captures per-item trend and seasonality in an interpretable, explainable way
- **N-BEATS** goes purely deep learning — no hand-crafted features, just raw sales history and neural decomposition

The three models are never used in isolation. Their outputs are blended through a **weighted ensemble** and then reconciled hierarchically so every forecast — from individual SKU to national level — adds up coherently.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data | Pandas, NumPy, PyArrow |
| Models | Prophet · LightGBM · N-BEATS (neuralforecast) |
| Explainability | SHAP |
| Reconciliation | hierarchicalforecast (MinT) |
| Storage | DuckDB |
| Orchestration | Prefect |
| Dashboard | Streamlit + Plotly |


---

## Folder Structure

```
forecastiq/
├── data/
│   ├── raw/m5/                  # M5 CSVs (not committed — too large)
│   ├── raw/external/            # 6 external signal CSVs (committed)
│   ├── processed/
│   │   ├── master_features.parquet   ← THE critical file
│   │   ├── train.parquet
│   │   ├── test.parquet
│   │   └── hierarchy_map.parquet
│   └── warehouse/forecasts.duckdb   ← dashboard reads from here
├── src/
│   ├── data/           ingest · preprocess · feature_engineering · synthetic_signals
│   ├── models/         prophet · lightgbm · nbeats · ensemble · hierarchical
│   ├── evaluation/     metrics · backtesting
│   ├── scenarios/      simulator
│   └── features/       promo_adjuster · competitor_adjuster
├── flows/pipeline_flow.py       # one command runs everything
├── dashboard/                   # app · 3 modes · components · chatbot
├── models/                      # trained model files (download from Kaggle)
└── notebooks/kaggle_training.ipynb
```

---

## Pipeline Flow

```
ingest.py → preprocess.py → feature_engineering.py ← BOTTLENECK (must finish Hour 6)
                                      ↓
              ┌───────────────────────┼───────────────────────┐
         prophet_model          lightgbm_model           nbeats_model
              └───────────────────────┼───────────────────────┘
                                  ensemble.py
                                      ↓
                               hierarchical.py (MinT)
                                      ↓
                            forecasts.duckdb → dashboard
```

> **The one rule:** `master_features.parquet` must exist by Hour 6. All model training blocks on it.

---

## Key Metrics

| Metric | Target | Measures |
|---|---|---|
| WMAPE | 0.16 – 0.24 | Weighted forecast accuracy |
| Calibration | ≥ 0.75 | % actuals inside P10–P90 |
| Coherence | < 0.001 | Hierarchy sum consistency |
