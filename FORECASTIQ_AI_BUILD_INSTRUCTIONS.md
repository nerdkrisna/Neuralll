# ForecastIQ — AI Build Instructions (All Members, All Files)

## PROJECT CONTEXT
- Hackathon: Prama Innovations · DAIICT · 26hr continuous (April 11–12)
- Project: ForecastIQ — Predictive Demand Forecasting for Supply Chain Resilience
- Team: Neural (M1–M5)
- Dataset: M5 Walmart Sales — 3 CSVs on Kaggle at `/kaggle/input/m5-forecasting-accuracy/`
- Compute: Kaggle (30GB RAM, T4 GPU) for training; local for dashboard
- Stack: Python 3.10+, pandas 2.1, numpy 1.24, pyarrow 13, scikit-learn 1.3, statsmodels 0.14, prophet 1.1.4, lightgbm 4.1, torch 2.1, neuralforecast 1.6.4, hierarchicalforecast 0.3.4, duckdb 0.9.2, prefect 2.14, shap 0.43, plotly 5.17, streamlit 1.28, scipy 1.11, groq 0.4

## FOLDER STRUCTURE (end state)
```
forecastiq/
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/m5/                        # sales_train_validation.csv, calendar.csv, sell_prices.csv
│   ├── raw/external/                  # 6 signal CSVs (see M2)
│   ├── processed/                     # master_features.parquet, train.parquet, test.parquet, hierarchy_map.parquet, shap_cache.pkl
│   └── warehouse/forecasts.duckdb
├── src/
│   ├── data/ingest.py
│   ├── data/preprocess.py
│   ├── data/feature_engineering.py
│   ├── data/synthetic_signals.py
│   ├── models/prophet_model.py
│   ├── models/lightgbm_model.py
│   ├── models/nbeats_model.py
│   ├── models/ensemble.py
│   ├── models/hierarchical.py
│   ├── evaluation/metrics.py
│   ├── evaluation/backtesting.py
│   ├── scenarios/simulator.py
│   └── features/promo_adjuster.py + competitor_adjuster.py
├── flows/pipeline_flow.py
├── models/lgb_p10.txt, lgb_p50.txt, lgb_p90.txt, nbeats_checkpoint/
├── dashboard/
│   ├── app.py
│   ├── utils/state.py
│   ├── components/sidebar.py, forecast_chart.py, shap_chart.py, scenario_tab.py, model_comparison_chart.py
│   ├── modes/demo_mode.py, standard_mode.py, benchmarking_mode.py
│   └── chatbot/chatbot_tab.py
└── notebooks/kaggle_training.ipynb
```

## DEPENDENCY LAYERS (what blocks what)
```
LAYER 1 — No dependencies. Write immediately.
  ingest.py | synthetic_signals.py | metrics.py | simulator.py | promo_adjuster.py | competitor_adjuster.py | dashboard skeleton

LAYER 2 — Needs ingest.py output (~Hour 1)
  preprocess.py

LAYER 3 — Needs preprocess.py output (~Hour 3) ← BOTTLENECK
  feature_engineering.py  ← ALL training blocks on this. Must finish by Hour 6.

LAYER 4 — Needs master_features.parquet (~Hour 6)
  prophet_model.py | lightgbm_model.py | nbeats_model.py | backtesting.py
  Note: write functions anytime; only execute training after Layer 3 complete.

LAYER 5 — Needs trained model outputs (~Hour 11)
  ensemble.py | hierarchical.py | shap_chart.py

LAYER 6 — Needs ensemble + hierarchical + DuckDB (~Hour 13)
  pipeline_flow.py | forecasts.duckdb setup | safety stock

LAYER 7 — Needs forecasts.duckdb with real data (~Hour 14)
  demo_mode.py | standard_mode.py | benchmarking_mode.py | chatbot_tab.py
```

---

## M1 FILES

### `requirements.txt`
Plain text file, no Python. Exact pinned versions:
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

### `.gitignore`
Standard Python gitignore plus:
- `data/raw/m5/` (too large)
- `data/warehouse/forecasts.duckdb` (too large)
- `models/` (binary files)
- `.streamlit/secrets.toml` (contains API key — never commit)
- `__pycache__/`, `*.pyc`, `.env`, `*.pkl`

---

### `src/data/ingest.py`
**Purpose:** Load 3 raw M5 CSVs. Validate shape. Return DataFrames. No transformation.

**Functions:**
- `load_sales(path: str) -> pd.DataFrame` — reads `sales_train_validation.csv`. Assert `item_id` column exists. Assert `d_1` column exists. Expected shape: (30490, 1919).
- `load_calendar(path: str) -> pd.DataFrame` — reads `calendar.csv`, parse `date` column as datetime. Assert `date` column exists. Expected shape: (1969, 14).
- `load_prices(path: str) -> pd.DataFrame` — reads `sell_prices.csv`. Assert `sell_price` column exists. Expected shape: (~6800000, 4).
- `load_all(raw_m5_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` — calls all three, returns `(sales_df, calendar_df, prices_df)`.

**Critical rules:**
- Path must be a function argument, never hardcoded. Kaggle path: `/kaggle/input/m5-forecasting-accuracy/`
- No column renaming, no transformation. Raw only.
- Assert statements are mandatory.

**Verification:** Call `load_all()`, print shapes. Assert sales is (30490, 1919), calendar has `date` column, prices has `sell_price` column.

---

### `src/data/preprocess.py`
**Purpose:** Transform 3 raw DataFrames into clean weekly time series. Most RAM-intensive step (~12–14GB). Run on Kaggle only.

**Input:** `(sales_df, calendar_df, prices_df)` from `ingest.py`
**Output:** `train.parquet`, `test.parquet`, `hierarchy_map.parquet` saved to `data/processed/`

**Functions:**
- `melt_sales(sales_df: pd.DataFrame) -> pd.DataFrame` — converts wide format (30490 rows × 1913 day columns d_1…d_1913) to long format (~58.3M rows). Columns: `item_id, dept_id, cat_id, store_id, state_id, d, sales`. Cast `sales` to int16 to save RAM.
- `join_calendar(long_df, calendar_df) -> pd.DataFrame` — merge on column `d`. Adds `date` (datetime), `wm_yr_wk`, `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2`, `snap_CA`, `snap_TX`, `snap_WI` to every row.
- `aggregate_weekly(df) -> pd.DataFrame` — groupby `[item_id, dept_id, cat_id, store_id, state_id, wm_yr_wk]`. Aggregate: sales → sum, date → first, snap_CA/TX/WI → max. Output: ~8.3M rows.
- `join_prices(weekly_df, prices_df) -> pd.DataFrame` — merge on `[store_id, item_id, wm_yr_wk]`. Fill missing `sell_price` with that item's median across all weeks.
- `clean_nulls(df) -> pd.DataFrame` — fill null sales with 0. Clip negative sales to 0. Never drop zero-sales rows.
- `split_train_test(df) -> tuple` — cut date: `2016-03-28`. Train = all rows before cutoff. Test = last 12 weeks (2016-03-28 to 2016-06-19). Save both as parquet. Return `(train_df, test_df)`.
- `build_hierarchy_map(df) -> pd.DataFrame` — deduplicate on `[item_id, dept_id, cat_id, store_id, state_id]`. Save as `hierarchy_map.parquet`.

**Critical rules:**
- `aggregate_weekly` groupby MUST include `dept_id, cat_id, state_id` — without them hierarchy map loses these columns.
- Never drop zero-sales rows anywhere. M5 has 30–40% zero-sales weeks. Dropping them causes model to never see low-demand periods → overprediction.
- After melt, verify shape ~(58M, 8) before continuing.

**Verification:** After melt assert ~58M rows. After weekly aggregation assert ~8.3M rows. After cleaning assert min sales ≥ 0. After split assert train max date < test min date.

---

### `src/data/feature_engineering.py`
**Purpose:** Add ~50 feature columns to weekly sales table. Most critical file. Silent bugs here destroy WMAPE without any error.

**Input:** `train.parquet` + all 6 signal CSVs from `data/raw/external/`
**Output:** `data/processed/master_features.parquet` (~50 columns)

**Functions (generate all):**

`add_time_features(df) -> pd.DataFrame`
- From `date` column: `week_of_year` (1–52), `month` (1–12), `quarter` (1–4), `year`, `is_month_start` (binary), `is_month_end` (binary)

`add_lag_features(df) -> pd.DataFrame`
- Lag weeks: 1, 2, 4, 8, 13, 26, 52
- Formula per lag: `df.groupby(["item_id","store_id"])["sales"].shift(lag)`
- Output columns: `sales_lag_1w, sales_lag_2w, sales_lag_4w, sales_lag_8w, sales_lag_13w, sales_lag_26w, sales_lag_52w`
- ⚠️ groupby MANDATORY — without it, lag values bleed across different items

`add_rolling_features(df) -> pd.DataFrame`
- Windows: 4, 8, 13, 26 weeks
- Formula per window: `df.groupby(["item_id","store_id"])["sales"].shift(1).rolling(window).mean()` and `.std()`
- Output columns: `sales_roll_mean_4w, sales_roll_mean_8w, sales_roll_mean_13w, sales_roll_mean_26w, sales_roll_std_4w, sales_roll_std_8w, sales_roll_std_13w, sales_roll_std_26w`
- ⚠️ `.shift(1)` BEFORE `.rolling()` is mandatory — without it, current week's sales appears in its own rolling mean (data leakage)

`add_event_features(df) -> pd.DataFrame`
- `is_holiday`: 1 if any `event_name_1` or `event_name_2` not null
- `is_sporting_event`: 1 if `event_type_1 == "Sporting"` or `event_type_2 == "Sporting"`
- `is_national_event`: 1 if `event_type_1 == "National"` or `event_type_2 == "National"`
- `is_religious_event`: 1 if either event_type is "Religious"
- `snap_flag`: 1 if state-specific SNAP column (snap_CA, snap_TX, snap_WI) is 1 for that row's state_id

`add_day_of_week(df) -> pd.DataFrame`
- `day_of_week`: weekday integer (0=Monday) of the `date` column

`add_weather_features(df, weather_csv_path) -> pd.DataFrame`
- Load `weather_synthetic.csv`. Merge on `[date, state_id]`.
- Adds: `avg_temp_f`, `precipitation_inches`, `severe_weather_flag`

`add_trends_features(df, trends_csv_path) -> pd.DataFrame`
- Load `google_trends_synthetic.csv`. Merge on `[date, cat_id]` where CSV column is `category`.
- Adds: `trend_index`

`add_macro_features(df, macro_csv_path) -> pd.DataFrame`
- Load `macro_synthetic.csv`. Merge on `date`.
- Adds: `cpi`, `unemployment_rate`, `fuel_price_usd`

`add_novel_features(df, commodity_path, confidence_path, sentiment_path) -> pd.DataFrame`
- Load and merge `commodity_index.csv` on `date` → adds `commodity_index`
- Load and merge `consumer_confidence.csv` on `date` → adds `consumer_confidence`
- Load and merge `news_sentiment_synthetic.csv` on `date` → adds `news_sentiment_index`

`add_price_features(df) -> pd.DataFrame`
- `price_relative`: `sell_price` / item's own median sell_price across all weeks
- `price_change_pct`: week-over-week % change in `sell_price`, computed per `[item_id, store_id]`

`add_outlier_flag(df) -> pd.DataFrame`
- `outlier_flag`: 1 if sales > (rolling_mean_4w + 3 × rolling_std_4w) for that row. Never drop flagged rows.

`add_promo_flag(df) -> pd.DataFrame`
- `is_promo`: defaults to 0 for all rows. Set to 1 by `promo_adjuster.py` at dashboard runtime.

`add_covid_flag(df) -> pd.DataFrame`
- `covid_flag`: 1 if date is between 2020-03-01 and 2021-12-31. Has no effect on M5 data (ends 2016) but code path and dashboard toggle must exist.

`build_master_features(train_df, external_paths: dict) -> pd.DataFrame`
- Calls all above functions in order. Saves output to `data/processed/master_features.parquet`. Returns final DataFrame.

**Critical rules:**
- Lag groupby MUST be `[item_id, store_id]` — without it, items bleed into each other silently
- `.shift(1)` MUST precede `.rolling()` — without it, current-week sales leaks into its own feature
- Never drop zero-sales rows
- `sales` column must NOT appear in feature list passed to models
- `date` column must NOT appear in feature list (use derived time features)
- After all merges, fill remaining NaN with 0 for external signal columns only

**Verification:**
- Lag leakage test: for FOODS_1_001, verify `sales_lag_1w` on row N equals `sales` on row N-1
- Rolling leakage test: for one item, rows 1–4 must have NaN for `sales_roll_mean_4w`
- Zero-sales test: print % rows where sales == 0, expect 30–40%
- Column count: output parquet should have ~50 columns

---

### LightGBM training + SHAP (M1 executes Hours 6–13)

After `master_features.parquet` exists, M1 executes training in `lightgbm_model.py` (written by M5 — see M5 section). M1 also runs SHAP after P50 model trains:

**SHAP computation (saves `shap_cache.pkl`):**
- Load trained LightGBM P50 model
- Sample 5000 rows from training set
- `explainer = shap.TreeExplainer(lgb_p50_model)`
- `shap_values = explainer.shap_values(sample_features_df)`
- Compute `mean_abs_shap` per feature: `np.abs(shap_values).mean(axis=0)`
- Build dict: `{feature_name: mean_abs_value}` for all features
- Save with `pickle.dump` to `data/processed/shap_cache.pkl`
- 5000-row sample takes <2 min. Full set takes 30–60 min. Sample is sufficient — feature ranking is stable.

---

### `flows/pipeline_flow.py` (M1 completes Hours 13–16, from M3 scaffold)
**Purpose:** Single-command end-to-end pipeline. Satisfies evaluation criterion 5.

**Run command:** `python flows/pipeline_flow.py`

**Structure:**
```python
from prefect import flow, task

@task def ingest(): ...
@task def generate_signals(): ...
@task def preprocess(): ...
@task def engineer_features(): ...
@task def split_data(): ...
@task def train_prophet(): ...
@task def train_lightgbm(): ...
@task def train_nbeats(): ...    # load checkpoint if exists, else train
@task def compute_ensemble(): ...
@task def reconcile_hierarchy(): ...
@task def compute_metrics(): ...
@task def store_to_duckdb(): ...
@task def print_summary(): ...   # prints WMAPE, calibration, coherence

@flow def forecastiq_pipeline(): # calls tasks in above order
```

**Smoke test:** Add item filter keeping only 10 items before full run. Full pipeline on 10 items completes in 2–3 min. If it passes, remove filter and run for real.

**Critical rule:** Use absolute paths from project root everywhere, or set `PYTHONPATH`. Relative imports break when called from a different directory.

---

## M2 FILES

### `src/data/synthetic_signals.py`
**Purpose:** Generate 6 external signal CSVs covering M5 date range. Save to `data/raw/external/`.

**Date range for all signals:** `2011-01-31` to `2016-06-20`, weekly, `freq="W-MON"` in `pd.date_range`. Row count per signal: 277–280. Date column format: string `YYYY-MM-DD`.

**Functions:**

`generate_weather(output_path) -> None`
- Three state-specific series: CA, TX, WI
- `avg_temp_f`: sinusoidal seasonal pattern. Baselines: CA=65°F, TX=68°F, WI=45°F. Amplitude: 15°F. Add Gaussian noise (std=3). Formula: `baseline + amplitude * sin(2π * week/52 + phase_offset) + noise`
- `precipitation_inches`: gamma distribution. Shape=2, scale=0.5 for summer weeks; shape=3, scale=1.0 for winter weeks
- `severe_weather_flag`: binary, ~3% probability each week
- Schema: `date, state_id, avg_temp_f, precipitation_inches, severe_weather_flag`
- Save as `data/raw/external/weather_synthetic.csv`

`generate_trends(output_path) -> None`
- Three category series: FOODS, HOBBIES, HOUSEHOLD
- `trend_index`: sinusoidal + drift + noise. Category peak months: FOODS=November (month 11), HOBBIES=July (month 7), HOUSEHOLD=March (month 3). Upward drift of +0.02 per week. Clip to 0–100.
- Schema: `date, category, trend_index`
- Save as `data/raw/external/google_trends_synthetic.csv`

`generate_macro(output_path) -> None`
- National weekly series
- `cpi`: starts 220, grows ~2% per year via cumulative Gaussian increments
- `unemployment_rate`: linear decrease from 9.0% (Jan 2011) to 5.0% (Jun 2016) + small noise, clipped to (0, 20)
- `fuel_price_usd`: mean-reverting random walk around $3.50/gallon. Dip in late 2014 (oil crash). Clip to (1.0, 6.0).
- Schema: `date, cpi, unemployment_rate, fuel_price_usd`
- Save as `data/raw/external/macro_synthetic.csv`

`load_or_generate_commodity(real_csv_path, output_path) -> None`
- If real World Bank Pink Sheet CSV exists at `real_csv_path`: load it, extract energy commodity price index column, rename to `commodity_index`, forward-fill monthly values to weekly frequency
- If file unavailable: generate synthetic — random walk starting at 100, slight downward trend from 2014 with recovery by 2016
- Schema: `date, commodity_index`
- Save as `data/raw/external/commodity_index.csv`

`load_or_generate_consumer_confidence(real_csv_path, output_path) -> None`
- Real FRED file columns: `DATE`, `CSCICP03USM665S` — rename to `date`, `consumer_confidence`
- Forward-fill monthly values to weekly
- If unavailable: generate synthetic smooth upward curve from 95 (2011) to 105 (2016) + small noise
- Schema: `date, consumer_confidence`
- Save as `data/raw/external/consumer_confidence.csv`

`generate_news_sentiment(output_path) -> None`
- Always synthetic. Weekly series centred at 0, slow upward drift (+0.001/week), occasional negative spikes to (-0.5, -0.8), Gaussian noise std=0.05. Clip to (-1, 1).
- Schema: `date, news_sentiment_index`
- Save as `data/raw/external/news_sentiment_synthetic.csv`

`generate_all_signals(real_commodity_path=None, real_confidence_path=None) -> None`
- Calls all 6 functions. Entry point called by pipeline.

**Verification:** Assert weather has rows for all 3 states for every week. Assert `trend_index` ∈ [0,100]. Assert `unemployment_rate` ∈ [0,20]. Assert `news_sentiment_index` ∈ [-1,1]. Assert each CSV has 277–280 rows.

---

### `src/models/nbeats_model.py`
**Purpose:** Train N-BEATS deep learning model. Run on Kaggle T4 GPU. Start FIRST at Hour 6 — takes 1.5–3 hours unattended.

**Input:** `train.parquet`
**Output:** `models/nbeats_checkpoint/` directory

**Functions:**

`prepare_nbeats_data(train_df: pd.DataFrame) -> pd.DataFrame`
- Create `unique_id` column: `item_id + "_" + store_id` (e.g., "FOODS_1_001_CA_1")
- Select only 3 columns: `unique_id, ds (=date renamed), y (=sales renamed)`
- Return formatted DataFrame

`train_nbeats(nf_df: pd.DataFrame, horizon: int = 12) -> NeuralForecast`
- Create NBEATS model: `horizon=12, input_size=52, loss=MQLoss(quantiles=[0.1, 0.5, 0.9]), scaler_type="standard"`
- Create NeuralForecast wrapper: `NeuralForecast(models=[nbeats_model], freq="W")`
- Call `nf.fit(df=nf_df)`
- Return trained `nf` object

`forecast_nbeats(nf: NeuralForecast) -> pd.DataFrame`
- Call `nf.predict()`
- Rename output quantile columns to `nbeats_p10, nbeats_p50, nbeats_p90`
- Split `unique_id` back into `item_id` and `store_id`
- Return DataFrame with columns: `item_id, store_id, ds, nbeats_p10, nbeats_p50, nbeats_p90`

`save_nbeats(nf: NeuralForecast, checkpoint_dir: str) -> None`
- `nf.save(path=checkpoint_dir)`

`load_nbeats(checkpoint_dir: str) -> NeuralForecast`
- `NeuralForecast.load(path=checkpoint_dir)`

**Risk management:**
- If training still running at Hour 11: proceed to integration with LightGBM + Prophet only. `ensemble.py` handles any model count with renormalised weights.
- If Kaggle session dies mid-training: restart on top 1000 SKUs by total sales volume only. Cuts training to 45–60 min. WMAPE targets remain achievable.

**Verification:** Assert checkpoint directory exists after training. Assert forecast output has columns `unique_id, ds, nbeats_p10, nbeats_p50, nbeats_p90`. Assert row count = number of item-store combinations × 12.

---

### `src/models/hierarchical.py`
**Purpose:** MinT reconciliation so item-level forecasts sum coherently to department/category/store/state/national totals.

**Input:** Ensemble forecast DataFrame, `hierarchy_map.parquet`
**Output:** Reconciled forecasts at all 6 levels

**Six hierarchy levels (bottom to top):** Item → Department → Category → Store → State → National

**Functions:**

`build_summing_matrix(hierarchy_map: pd.DataFrame) -> list`
- Define hierarchy structure for `hierarchicalforecast` library
- Returns specification list describing which columns define each level

`reconcile(ensemble_df: pd.DataFrame, hierarchy_map: pd.DataFrame, train_actuals_df: pd.DataFrame) -> pd.DataFrame`
- Convert ensemble forecasts from long format to wide matrix format required by `hierarchicalforecast`
- Apply MinT with shrinkage estimator: `MinTrace(method="mint_shrink")`
- Return reconciled forecasts at all 6 levels as a long-format DataFrame

`compute_safety_stock(forecast_df: pd.DataFrame, service_level: float = 0.95, lead_time_weeks: int = 2) -> pd.DataFrame`
- Formula: `Safety_Stock = Z × sigma × sqrt(lead_time_weeks)`
- `Z = scipy.stats.norm.ppf(service_level)` → 1.645 at 95%
- `sigma = (P90 - P10) / (2 × 1.645)` — derived from probabilistic interval, no additional data needed
- Apply per item-store-week
- Return DataFrame with columns: `item_id, store_id, forecast_date, safety_stock, service_level`

**Critical rule:** Format conversion from long to wide matrix is where most bugs occur. After reconciliation, always run sum test: group item-level reconciled P50 by store-department-date, compare to department-level reconciled P50. Max absolute deviation must be < 0.01.

**Verification:** Sum test as above. Assert all 6 levels present in output. Assert coherence score after reconciliation < coherence score before. Assert final coherence score < 0.001.

---

## M3 FILES

### `src/evaluation/metrics.py`
**Purpose:** Three evaluation metrics matching PS criteria. Pure math, no data dependencies. Write in Layer 1 (Hours 1–3).

**Functions:**

`wmape(actuals_df: pd.DataFrame, forecast_df: pd.DataFrame) -> float`
- Weighted Mean Absolute Percentage Error
- Formula: `sum(|actual - forecast|) / sum(actual)` across all item-store-week combinations
- ⚠️ This is NOT simple average of per-item MAPEs. It is volume-weighted. High-selling items contribute more.
- Target for ensemble: 0.16–0.24
- Include toy example test at bottom of file with manually pre-computed expected answer

`calibration_score(actuals_df: pd.DataFrame, forecast_df: pd.DataFrame) -> float`
- Measures % of actual values falling within P10–P90 prediction interval
- Target coverage: 80% (since P10–P90 is 80% interval)
- Formula: `1 - abs(actual_coverage - 0.80)`
- Perfect score: 1.0 (exactly 80% of actuals inside interval)

`hierarchical_coherence_score(reconciled_df: pd.DataFrame) -> float`
- Mean absolute percentage deviation from coherence across all store-department-week combinations
- After MinT reconciliation: should be < 0.001
- Formula: `mean(|sum(item_p50) - dept_p50| / dept_p50)` for all dept-store-week groups

**Verification toy tests (include at bottom of file):**
- WMAPE: Create 4-row DataFrame with known values. Manually compute. Assert function output matches within 1e-6.
- Calibration: Create DataFrame where all actuals fall inside interval. Assert coverage=1.0, score=0.8.
- Coherence: Two items that sum exactly to one department. Assert coherence < 0.001.

---

### `src/evaluation/backtesting.py`
**Purpose:** Rolling window backtest to compute per-model WMAPE → ensemble weights.

**Input:** `train.parquet`, trained model objects or forecast outputs
**Output:** Ensemble weights dict `{model_name: weight}`

**Functions:**

`rolling_backtest(train_df, model_fn, n_splits=4, horizon=12) -> float`
- Uses last 4 × 12 = 48 weeks of training set
- Each split: train on all weeks before cutoff, test on next 12 weeks
- Average WMAPE across splits for given model
- `model_fn` is a callable that takes train slice and returns forecast DataFrame

`compute_ensemble_weights(wmape_scores: dict) -> dict`
- `wmape_scores` = `{model_name: wmape_float}` e.g. `{"lgb": 0.18, "nbeats": 0.22, "prophet": 0.31}`
- Inverse weighting: weight ∝ 1/wmape
- Normalise so weights sum to 1.0
- Return `{model_name: weight}`

**Fallback weights (hardcode if backtesting cannot be completed in time):**
```python
{"lgb": 0.55, "nbeats": 0.30, "prophet": 0.15}
```
These match typical M5 performance ratios.

---

### `src/models/prophet_model.py`
**Purpose:** Train one Prophet model per item-store combination. Write functions anytime; execute training at Hour 6 after `master_features.parquet` exists.

**Input:** `master_features.parquet`
**Output:** `data/processed/prophet_forecasts.parquet`

**Functions:**

`train_prophet(series_df: pd.DataFrame, regressors: list[str]) -> Prophet`
- Input: DataFrame with `ds` (datetime), `y` (sales), + regressor columns
- Configure: `yearly_seasonality=True, weekly_seasonality=False, seasonality_mode="multiplicative", interval_width=0.8, uncertainty_samples=200`
- Add US country holidays
- For each regressor in `regressors`, call `model.add_regressor(name)`
- Call `model.fit(series_df)`
- Return trained model

`forecast_prophet(model: Prophet, future_df: pd.DataFrame, regressors: list[str]) -> pd.DataFrame`
- `future_df` must have `ds` + all regressor columns for future weeks
- Call `model.predict(future_df)`
- Clip `yhat` to ≥ 0 (Prophet can produce negatives on zero-inflated series)
- Return DataFrame with: `ds, yhat (=P50), yhat_lower (=P10), yhat_upper (=P90)`

`run_prophet_for_store(train_df, store_id: str, horizon: int = 12, regressors: list = []) -> None`
- Filter `train_df` for given `store_id`
- Loop over all unique `item_id` values
- For each: create `ds/y` DataFrame, call `train_prophet`, call `forecast_prophet`, collect results
- Save combined results to `data/processed/prophet_forecasts.parquet`

**Critical rules:**
- `weekly_seasonality=False` — data already aggregated to weekly
- `seasonality_mode="multiplicative"` — retail demand is multiplicative
- `interval_width=0.8` — produces P10/P90 bounds
- Run single-series test from verification before full loop — do not wait 2 hours to find broken function
- If loop too slow: reduce to top 500 items by total sales volume

**Verification:** Run on one item. Assert output has columns `ds, yhat, yhat_lower, yhat_upper`. Assert `yhat_lower ≤ yhat ≤ yhat_upper` for all rows. Assert all `yhat ≥ 0`.

---

### `flows/pipeline_flow.py` scaffold (M3 writes Hours 6–13, M1 completes)
Write all `@task` decorated stubs and the `@flow` function calling them in correct order. M3 writes the scaffold; M1 completes actual task logic. See M1 section for full spec.

---

## M4 FILES

### `dashboard/app.py`
**Purpose:** Streamlit entry point. Three mode tabs. Session state management.

**Structure:**
- Import and call `init_session_state()` from `state.py` at top
- Sidebar: three large radio buttons or tabs — "Demo Mode", "Standard Mode", "Benchmarking Mode"
- Based on `st.session_state.active_mode`, import and call the corresponding mode file
- No chart or data logic in this file — only routing

### `dashboard/utils/state.py`
**Purpose:** Centralised session state initialisation. Prevents key-not-found errors.

**Function `init_session_state() -> None`** — sets default values for all session state keys if they don't exist:
```python
defaults = {
    "active_mode": "Demo",
    "selected_store": "CA_1",
    "selected_category": "FOODS",
    "selected_model": "ensemble",
    "agg_level": "Store",
    "active_signals": ["weather", "holiday", "day_of_week", "trends", "macro", "novelfeatures"],
    "recency_bias": True,
    "outlier_suppression": True,
    "covid_exclusion": False,
    "duckdb_path": "data/warehouse/forecasts.duckdb",
    "shap_cache": None,
    "chat_history": []
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v
```

### `dashboard/components/sidebar.py`
**Purpose:** Renders all sidebar controls. Returns current selections.

**Controls to render:**
- Aggregation level: `st.selectbox` with options [National, State, Store, Category, Department, SKU]
- Conditional dropdowns based on aggregation level (State dropdown if level ≤ State, Store dropdown if level ≤ Store, Dept/Category/SKU dropdowns as needed)
- Date range slider for forecast horizon (1–12 weeks)
- 8 signal toggles using `st.toggle`: Weather, Holiday Calendar, Day of Week, COVID Exclusion, Outlier Suppression, Recency Bias, Google Trends, Macroeconomic
- Model selector: Ensemble (default), Prophet, LightGBM, N-BEATS, All Models

Write initially with all controls hardcoded to dummy values (Layer 1). Wire to DuckDB at Layer 7.

---

### `dashboard/modes/demo_mode.py`
**Purpose:** Zero-interaction mode. Pre-loads CA_1 FOODS ensemble forecast. First thing judges see.

**What to display:**
- Hardcoded: store=CA_1, category=FOODS, model=ensemble, all 12 weeks
- Main forecast chart (from `forecast_chart.py`): P10/P90 confidence band, P50 line, historical actuals line, safety stock line
- Three metric cards below chart: WMAPE, calibration score, coherence score (loaded from `backtest_results` DuckDB table)
- Two clearly visible buttons: "Switch to Standard Mode", "Switch to Benchmarking Mode" — these set `st.session_state.active_mode` and call `st.rerun()`

**Layer 1 (Hours 1–3):** Use hardcoded dummy data. Chart must render.
**Layer 7 (Hours 14–17):** Swap dummy data for real DuckDB queries.

**DuckDB query for forecast data:**
```sql
SELECT * FROM forecasts
WHERE store_id = 'CA_1' AND cat_id = 'FOODS' AND model = 'ensemble'
ORDER BY forecast_date
```

---

### `dashboard/components/forecast_chart.py`
**Purpose:** Main Plotly forecast chart used across all modes.

**Function `render_forecast_chart(forecast_df, actuals_df, safety_stock_df, active_signals, promo_periods=None) -> go.Figure`**

Chart must include:
- Shaded confidence band between P10 and P90 (light blue fill, 40% opacity)
- P50 forecast line (solid blue)
- Historical actuals line (solid grey, for weeks before forecast start)
- Safety stock line (dashed orange)
- If `promo_periods` provided: shade those weeks in light green
- Hover tooltip showing date, P10, P50, P90, safety stock value
- Title dynamically reflects current aggregation level and store/category selections
- Use `plotly.graph_objects`, return `fig` object, caller renders with `st.plotly_chart(fig)`

Write initially with dummy `pd.DataFrame` data (Layer 1). No DuckDB calls in this file.

---

### `dashboard/components/shap_chart.py`
**Purpose:** Horizontal bar chart of top 8 features by mean absolute SHAP value.

**Function `render_shap_chart(shap_cache: dict, active_signals: list) -> go.Figure`**

- Load `shap_cache.pkl` if not in session state: `pickle.load(open("data/processed/shap_cache.pkl","rb"))`
- Filter dict by `active_signals`: if "weather" not in active_signals, remove `avg_temp_f, precipitation_inches, severe_weather_flag` entries
- Sort by value descending, take top 8
- Render horizontal bar chart
- Colour bars by signal type: lag features = blue, price = yellow, weather = teal, macro = orange, trends = green, event = purple, novel = red
- Chart title shows which signals are currently active
- Add caption: "Signal toggles show/hide feature contributions. Forecast line does not change."

---

### `dashboard/components/model_comparison_chart.py`
**Purpose:** Four-line chart when "All Models" selected in model selector.

**Function `render_model_comparison(forecasts_by_model: dict) -> go.Figure`**
- `forecasts_by_model` = `{"prophet": df, "lgb": df, "nbeats": df, "ensemble": df}`
- Each `df` has columns `forecast_date, p50`
- Render 4 lines, one per model, each distinct colour
- Legend shows model names
- Return `go.Figure`

---

### `dashboard/components/scenario_tab.py`
**Purpose:** Scenario simulator UI embedded in Standard Mode Tab 2.

**Four scenario types with controls:**

Scenario 1 — Port / Logistics Shutdown:
- Sliders: start_week (1–12), duration_weeks (1–8), severity_pct (0–100%)
- On "Run Scenario" button: call `simulator.port_shutdown(baseline_df, start_week, duration, severity)`

Scenario 2 — Competitor Promotion:
- Sliders: start_week, duration_weeks, competitor_discount_pct
- On run: call `simulator.competitor_promo(baseline_df, start_week, duration, discount_pct)`

Scenario 3 — Price Change:
- Sliders: start_week, magnitude_pct, toggles for direction (increase/decrease) and duration (permanent/4-week)
- On run: call `simulator.price_change(baseline_df, start_week, magnitude, direction, duration)`

Scenario 4 — Demand Shock:
- Sliders: start_week, magnitude, duration (1/2/8 weeks), direction (spike/drop)
- On run: call `simulator.demand_shock(baseline_df, start_week, magnitude, direction, duration)`

**Results display after any scenario runs:**
- Dual-line Plotly chart: baseline P50 (blue solid) vs scenario P50 (red dashed)
- Impact summary cards: baseline total units, scenario total units, delta %, safety stock change, risk level label (Low/Medium/High based on delta magnitude)

---

### `dashboard/modes/standard_mode.py`
**Purpose:** Full interactive dashboard. All controls wired to DuckDB.

**Layout:**
- Sidebar renders via `sidebar.py`
- Main area: Tab 1 (Forecast chart + SHAP chart), Tab 2 (Scenario tab from `scenario_tab.py`)

**DuckDB query template:**
```sql
SELECT * FROM forecasts
WHERE level = :level AND store_id = :store_id AND cat_id = :cat_id
  AND model = :model AND forecast_date BETWEEN :start AND :end
ORDER BY forecast_date
```
Parameters populated from sidebar selections in session state.

**Model comparison view:** When model selector = "All Models", load forecasts for all 4 model values and pass to `render_model_comparison()`.

---

### `dashboard/modes/benchmarking_mode.py`
**Purpose:** CSV upload mode. Promo and competitor adjustments applied to forecast.

**Upload Panel 1 — Promotional Calendar:**
- `st.file_uploader("Upload Promo Calendar CSV", type="csv")`
- Expected columns (show to user): `store_id, item_id, promo_type, start_week, end_week`
- On upload: read CSV, auto-detect category (check `cat_id` or infer from `item_id` prefix), auto-detect primary SKU (most frequent `item_id`)
- Show info box: "Detected category: X | Primary SKU: Y | Store: Z" with override dropdowns
- Load baseline forecast for detected items from DuckDB
- Call `promo_adjuster.apply_promo(baseline_df, promo_csv_df)`
- Show side-by-side chart: baseline P50 (blue) vs promo-adjusted P50 (green), promo weeks shaded green
- Impact summary: baseline total, adjusted total, delta %

**Upload Panel 2 — Competitor Pricing:**
- `st.file_uploader("Upload Competitor Pricing CSV", type="csv")`
- Expected columns: `date, competitor_name, product_category, price`
- Auto-detect affected category from `product_category` column
- Load baseline forecast for that category
- Call `competitor_adjuster.apply_competitor(baseline_df, competitor_csv_df)`
- Show chart: baseline P50 (blue) vs competitor-adjusted P50 (red), discount periods shaded red
- Impact summary: demand loss/gain %

**Combined view:** If both CSVs uploaded: third chart with all 3 lines — baseline (blue), promo-adjusted (green), combined (orange).

---

## M5 FILES

### `src/scenarios/simulator.py`
**Purpose:** Four what-if scenario functions. Pure logic. No retraining. Write in Layer 1 (Hours 1–3). Data not needed to write functions.

**Critical rule for all scenarios:** After applying any multiplier, assert `P10 ≤ P50 ≤ P90` for all rows. Add explicit clips if multipliers could cause crossings.

**Functions:**

`port_shutdown(baseline_df, start_week, duration_weeks, severity_fraction) -> pd.DataFrame`
- `severity_fraction` = 0.35 means 35% supply reduction
- For rows where `forecast_week` in [start_week, start_week + duration - 1]: multiply P10, P50, P90 by `(1 - severity_fraction)`
- Direction check: output P50 sum must be < baseline P50 sum

`competitor_promo(baseline_df, start_week, duration_weeks, competitor_discount_pct) -> pd.DataFrame`
- Cross-price elasticity = -0.3 (default, hardcoded)
- `demand_change = -0.3 × (competitor_discount_pct / 100)` — negative discount reduces your demand
- Apply multiplier `(1 + demand_change)` to P50 for promo weeks
- Add small post-promo bounce: week after promo ends, multiply P50 by 1.05 (deferred demand returns)

`price_change(baseline_df, start_week, magnitude_pct, direction, duration) -> pd.DataFrame`
- Own-price elasticity = -0.3
- `demand_change = -0.3 × (magnitude_pct / 100)` if direction="increase", else `+0.3 × (magnitude_pct / 100)`
- `duration` = "permanent" (apply to all weeks ≥ start_week) or "temporary" (apply 4 weeks only)

`demand_shock(baseline_df, start_week, magnitude, direction, duration_weeks) -> pd.DataFrame`
- Apply direct multiplier `(1 + magnitude)` if spike, `(1 - magnitude)` if drop
- During shock weeks: widen confidence interval — multiply P10 by 0.85, multiply P90 by 1.15
- `duration_weeks` options: 1, 2, or 8 (sustained)
- Direction check: spike → output sum > baseline sum; drop → output sum < baseline sum

---

### `src/features/promo_adjuster.py`
**Purpose:** Apply promotional lift multipliers to forecast. Called at dashboard runtime from Benchmarking Mode.

**Promo lift factors (hardcoded):**
```python
PROMO_LIFT = {
    "BOGO": 1.35,
    "20%_discount": 1.20,
    "10%_discount": 1.10,
    "flash_sale": 1.25,
    "clearance": 1.45,
    "default": 1.20
}
```

**Function `apply_promo(baseline_df: pd.DataFrame, promo_df: pd.DataFrame) -> pd.DataFrame`**
- `promo_df` columns: `store_id, item_id, promo_type, start_week, end_week`
- For each row in `promo_df`: find matching item-store rows in `baseline_df` where forecast week in [start_week, end_week]
- Get lift factor from `PROMO_LIFT[promo_type]`, fallback to `PROMO_LIFT["default"]`
- `P50 *= lift_factor`
- `P10 *= lift_factor × 0.9` (slightly lower — promo adds uncertainty to downside)
- `P90 *= lift_factor × 1.1` (slightly higher — promo adds uncertainty to upside)
- Return adjusted `baseline_df`

---

### `src/features/competitor_adjuster.py`
**Purpose:** Apply cross-elasticity demand adjustment from competitor pricing. Called at dashboard runtime.

**Function `apply_competitor(baseline_df: pd.DataFrame, competitor_df: pd.DataFrame, elasticity: float = -0.3) -> pd.DataFrame`**
- `competitor_df` columns: `date, competitor_name, product_category, price`
- For each `product_category` in competitor_df: compute competitor's median price across all dates
- For each date row: `discount_relative = (median_price - price) / median_price` (positive = competitor is cheaper than usual)
- `demand_adjustment = elasticity × discount_relative` (negative elasticity × positive discount = demand decrease for you)
- Multiply P50 by `(1 + demand_adjustment)` for matching weeks and categories
- Clip all values to ≥ 0

---

### `src/models/lightgbm_model.py`
**Purpose:** Train 3 LightGBM quantile models (P10, P50, P90). Single global model across all items. Strongest model in ensemble (~55% weight). Write functions at Hours 3–6. Execute at Hours 6–13.

**Input:** `train.parquet`
**Output:** `models/lgb_p10.txt`, `lgb_p50.txt`, `lgb_p90.txt`

**Feature columns (exact list to pass to model):**
```
Time: week_of_year, month, quarter, year, is_month_start, is_month_end, day_of_week
Lag: sales_lag_1w, sales_lag_2w, sales_lag_4w, sales_lag_8w, sales_lag_13w, sales_lag_26w, sales_lag_52w
Rolling mean: sales_roll_mean_4w, sales_roll_mean_8w, sales_roll_mean_13w, sales_roll_mean_26w
Rolling std: sales_roll_std_4w, sales_roll_std_8w, sales_roll_std_13w, sales_roll_std_26w
Price: sell_price, price_relative, price_change_pct
Events: is_holiday, is_sporting_event, is_national_event, is_religious_event, snap_flag
External: avg_temp_f, precipitation_inches, severe_weather_flag, trend_index, cpi, unemployment_rate, fuel_price_usd, commodity_index, consumer_confidence, news_sentiment_index
Flags: is_promo, outlier_flag, covid_flag
```

**Categorical features (pass separately to LightGBM):** `item_id, dept_id, cat_id, store_id, state_id`
- These MUST be cast to pandas `"category"` dtype before creating LightGBM Dataset
- If passed as string, LightGBM crashes or treats as useless text feature

**Functions:**

`train_lgb_quantile(train_df, feature_cols, cat_cols, alpha, recency_bias=True, outlier_suppression=True) -> lgb.Booster`
- `alpha` = 0.1, 0.5, or 0.9
- If `recency_bias=True`: rows in last 26 weeks get sample weight = 3.0, all others = 1.0
- If `outlier_suppression=True`: exclude rows where `outlier_flag == 1`
- LightGBM params: `objective="quantile", alpha=alpha, metric="quantile", num_leaves=128, learning_rate=0.05, n_estimators=1000, early_stopping_rounds=50`
- Create `lgb.Dataset(X_train, label=y_train, weight=sample_weights, categorical_feature=cat_cols)`
- Return trained `lgb.Booster`

`generate_lgb_forecasts(model_p10, model_p50, model_p90, test_df, feature_cols, cat_cols) -> pd.DataFrame`
- Run all 3 models on `test_df[feature_cols + cat_cols]`
- Return DataFrame with columns: `item_id, store_id, date, lgb_p10, lgb_p50, lgb_p90`

`save_models(model_p10, model_p50, model_p90, output_dir) -> None`
- `model_p10.save_model(f"{output_dir}/lgb_p10.txt")`
- Same for p50, p90

**Critical rules:**
- Train 3 SEPARATE models using `objective="quantile"` — do NOT train one model and fake P10/P90 by multiplying P50
- `sales` column must NEVER appear in `feature_cols`
- `date` column must NEVER appear in `feature_cols`
- Cast categoricals to `"category"` dtype before any LightGBM call

**Verification:**
- Quantile crossing test: assert all rows satisfy `lgb_p10 ≤ lgb_p50 ≤ lgb_p90`
- Leakage test: assert `"sales"` not in `feature_cols`, assert `"date"` not in `feature_cols`
- Categorical dtype test: print dtype of `item_id` and `store_id` — must show `"category"` not `"object"`
- Model files test: assert `lgb_p10.txt, lgb_p50.txt, lgb_p90.txt` all exist after saving
- Forecast value test: print descriptive stats of `lgb_p50`. Min must be ≥ 0. Max must be < 10000.

---

### `src/models/ensemble.py`
**Purpose:** Weighted combination of 3 model forecasts into final ensemble P10/P50/P90.

**Input:** `prophet_forecasts.parquet`, LightGBM forecast DataFrame, N-BEATS forecast DataFrame, weights dict from `backtesting.py`
**Output:** DataFrame with `ensemble_p10, ensemble_p50, ensemble_p90`

**Functions:**

`combine_forecasts(prophet_df, lgb_df, nbeats_df, weights: dict) -> pd.DataFrame`
- Merge all 3 DataFrames on `[item_id, store_id, date]`
- For each quantile (P10, P50, P90) separately: weighted average using weights
- Formula: `ensemble_p50 = weights["lgb"] × lgb_p50 + weights["nbeats"] × nbeats_p50 + weights["prophet"] × prophet_p50`
- Clip any negative ensemble values to 0
- Return DataFrame with: `item_id, store_id, date, ensemble_p10, ensemble_p50, ensemble_p90`

`normalise_weights(weights: dict) -> dict`
- Divide each weight by sum of all weights
- Always call this before `combine_forecasts`
- Assert sum of returned weights == 1.0 (within 1e-6 tolerance)

**Handles 2-model fallback:** If N-BEATS not available, pass `nbeats_df=None`. Function renormalises remaining two model weights automatically.

**Verification:**
- Assert weights sum to 1.0 within 1e-6
- Assert ensemble P50 for sample rows is between min and max of three model P50 values (within 10% tolerance)
- Assert all ensemble values ≥ 0

---

### `dashboard/modes/benchmarking_mode.py`
See M4 section — M5 generates this file. Full spec in M4 section above.

---

### `dashboard/chatbot/chatbot_tab.py`
**Purpose:** Groq-powered AI assistant answering forecast questions in plain English.

**Groq API key:** Stored in `.streamlit/secrets.toml` as `GROQ_API_KEY = "..."`. Access via `st.secrets["GROQ_API_KEY"]`. File is gitignored — never commit.

**Function `render_chatbot_tab(duckdb_conn, shap_cache: dict) -> None`**

Three-step logic per question:

Step 1 — Route: scan user question for data keywords (`SKU, demand, forecast, highest, lowest, stockout, units, WMAPE, calibration`). If present → fetch data (step 2). If general question → skip to step 3.

Step 2 — Fetch context from DuckDB:
```python
top_skus = duckdb_conn.execute("""
    SELECT item_id, store_id, SUM(p50) as total_forecast
    FROM forecasts WHERE model='ensemble'
    GROUP BY item_id, store_id ORDER BY total_forecast DESC LIMIT 5
""").df()

metrics = duckdb_conn.execute("""
    SELECT wmape, calibration, coherence FROM backtest_results
    ORDER BY run_date DESC LIMIT 1
""").df()
```
Load `shap_cache` for feature attribution questions.

Step 3 — Call Groq API:
```python
from groq import Groq
client = Groq(api_key=st.secrets["GROQ_API_KEY"])
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": system_prompt},
        *conversation_history,
        {"role": "user", "content": user_question}
    ],
    stream=True
)
```

**System prompt contents:**
- Description: ForecastIQ, M5 Walmart dataset, 3-model ensemble (LightGBM 55%, N-BEATS 30%, Prophet 15%)
- Top 5 SKUs by forecasted demand (from DuckDB)
- Current WMAPE, calibration, coherence scores
- Top 8 SHAP features with values (from shap_cache)
- Instructions: keep responses under 150 words unless asked for detail; cite actual numbers when available; say "I don't have that data" rather than guessing

**UI:**
- `st.chat_input("Ask about the forecast...")` at bottom
- `st.chat_message` bubbles for user and assistant
- Conversation history stored in `st.session_state.chat_history` (last 6 turns sent to API)
- Stream response token by token using `st.empty()` placeholder that updates as tokens arrive
- "Clear conversation" button at top resets `st.session_state.chat_history = []`

**Offline fallback:** If Groq API fails, catch exception and display: "Chatbot unavailable — show screenshot of sample conversation."

---

## DUCKDB WAREHOUSE

**File:** `data/warehouse/forecasts.duckdb`
**Written by:** M2 (schema + inserts), used by M4 dashboard and M5 chatbot

### Tables

**`forecasts`**
```sql
CREATE TABLE forecasts (
    item_id VARCHAR, dept_id VARCHAR, cat_id VARCHAR,
    store_id VARCHAR, state_id VARCHAR,
    level VARCHAR,        -- item/dept/cat/store/state/national
    forecast_date DATE,
    p10 FLOAT, p50 FLOAT, p90 FLOAT,
    model VARCHAR,        -- prophet/lgb/nbeats/ensemble
    created_at TIMESTAMP DEFAULT NOW()
)
```

**`safety_stock`**
```sql
CREATE TABLE safety_stock (
    item_id VARCHAR, store_id VARCHAR,
    forecast_date DATE,
    safety_stock FLOAT,
    service_level FLOAT
)
```

**`backtest_results`**
```sql
CREATE TABLE backtest_results (
    model VARCHAR, wmape FLOAT, calibration FLOAT,
    coherence FLOAT, run_date TIMESTAMP DEFAULT NOW()
)
```

**`scenario_results`**
```sql
CREATE TABLE scenario_results (
    scenario_type VARCHAR, item_id VARCHAR, store_id VARCHAR,
    forecast_date DATE, baseline_p50 FLOAT,
    scenario_p50 FLOAT, delta_pct FLOAT
)
```

**`actuals`**
```sql
CREATE TABLE actuals (
    item_id VARCHAR, dept_id VARCHAR, cat_id VARCHAR,
    store_id VARCHAR, state_id VARCHAR,
    date DATE, sales FLOAT
)
```

### How to write data (Python):
```python
import duckdb
conn = duckdb.connect("data/warehouse/forecasts.duckdb")
conn.execute("INSERT INTO forecasts SELECT * FROM forecast_df")
# DuckDB reads pandas DataFrames directly by variable name — no .to_sql() needed
conn.close()
```

### How dashboard reads data:
```python
conn = duckdb.connect("data/warehouse/forecasts.duckdb", read_only=True)
df = conn.execute("SELECT * FROM forecasts WHERE store_id=? AND model=?", ["CA_1","ensemble"]).df()
conn.close()
```

**Verification:** Assert all 5 tables exist. Assert `forecasts` row count > 0. Assert `forecasts.p50` has no nulls. Assert distinct `model` values = `{prophet, lgb, nbeats, ensemble}`.

---

## VERIFICATION CHECKLIST (run immediately after each file)

| File | Key checks |
|---|---|
| `ingest.py` | sales shape (30490, 1919); calendar has `date`; prices has `sell_price` |
| `preprocess.py` | after melt ~58M rows; after weekly agg ~8.3M rows; min sales ≥ 0; train max date < test min date |
| `synthetic_signals.py` | weather has all 3 states every week; trend_index ∈ [0,100]; unemployment ∈ [0,20]; sentiment ∈ [-1,1]; each CSV has 277–280 rows |
| `feature_engineering.py` | lag leakage: lag_1w on row N = sales on row N-1; rolling leakage: rows 1–4 have NaN roll_mean_4w; zero-sales 30–40%; ~50 output columns |
| `metrics.py` | WMAPE toy test matches manual calculation; calibration=0.8 when all actuals inside interval; coherence<0.001 on perfect hierarchy |
| `prophet_model.py` | single item test: yhat_lower ≤ yhat ≤ yhat_upper; all yhat ≥ 0 |
| `lightgbm_model.py` | P10≤P50≤P90 all rows; "sales" not in feature_cols; item_id dtype="category"; all 3 .txt files exist after save |
| `nbeats_model.py` | checkpoint dir exists; output has nbeats_p10/p50/p90; row count = series × 12 |
| `ensemble.py` | weights sum to 1.0 within 1e-6; ensemble P50 between model min/max; all values ≥ 0 |
| `hierarchical.py` | item-level P50 sums to dept-level within 0.01; all 6 levels present; coherence after < coherence before; coherence < 0.001 |
| `simulator.py` | port shutdown: output sum < baseline; price increase: output sum < baseline; demand spike: output sum > baseline; P10≤P50≤P90 after every scenario |
| `forecasts.duckdb` | all 5 tables exist; forecasts row count > 0; p50 no nulls; model values ∈ {prophet,lgb,nbeats,ensemble} |
| Dashboard | loads without red error; Demo Mode chart renders with 3 non-zero metric cards; Standard Mode: store change → chart updates; signal toggle → SHAP bar disappears; scenario → 2 lines on chart; upload CSV in Benchmarking → adjusted line appears; chatbot → response with specific item name and number |

---

## STUB FALLBACKS (if time critical)

| File | Stub approach |
|---|---|
| `nbeats_model.py` | Drop from ensemble. Hardcode weights: lgb=0.65, prophet=0.35 |
| `backtesting.py` | Hardcode weights: lgb=0.55, nbeats=0.30, prophet=0.15 |
| `chatbot_tab.py` | Show screenshot of pre-recorded chatbot response |
| `shap_chart.py` | Remove from dashboard. Not an evaluation criterion. |
| All `tests/` files | Not evaluated. Skip entirely. |

---

## EVALUATION CRITERIA COVERAGE

| Criterion | Where addressed |
|---|---|
| WMAPE across SKU-location | `metrics.py` wmape(), printed at pipeline end |
| Probabilistic calibration | All 3 models output P10/P50/P90 natively. `metrics.py` calibration_score() |
| Hierarchical coherence | `hierarchical.py` MinT reconciliation. `metrics.py` coherence_score() |
| Scenario simulation plausibility | `simulator.py` 4 scenarios. `scenario_tab.py` dual-line chart |
| End-to-end pipeline reliability | `flows/pipeline_flow.py` single command. Prefect orchestration. |

---

## DEMO SCRIPT (Hours 24–26)

1. Open dashboard → Demo Mode loads instantly — CA_1 FOODS forecast with P10/P90 band, safety stock line, metric cards
2. Explain chart — P10/P50/P90 bands, safety stock line, historical actuals
3. Switch to Standard Mode → show signal toggles → toggle Weather off → SHAP bar disappears → forecast unchanged
4. Run scenario — Port Shutdown, start_week=1, duration=3, severity=35% → two-line chart appears
5. Switch to Benchmarking Mode → upload sample promo CSV → adjusted green line appears → impact summary shows positive delta
6. Open Chatbot tab → ask "which SKU has the highest forecasted demand?" → response with specific item name and number
7. Show terminal with `python flows/pipeline_flow.py` output — WMAPE, calibration, coherence scores visible

---

*ForecastIQ — Team Neural — Prama Innovations Hackathon · DAIICT*
