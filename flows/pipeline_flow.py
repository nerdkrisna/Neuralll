"""
flows/pipeline_flow.py
ForecastIQ — Prefect orchestration scaffold
M3 deliverable: all @task stubs + @flow wiring in correct dependency order.
M1 fills in task bodies (Hours 13–16) after training outputs exist.

Run command (once M1 completes task bodies):
    python flows/pipeline_flow.py

Smoke-test with 10-item filter before full CA_1 run.
"""

import os
import sys

# ── Ensure project root is on PYTHONPATH so src.* imports resolve ───────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prefect import flow, task, get_run_logger

# ── Path constants (absolute, project-root-relative) ─────────────────────────
RAW_M5_PATH         = os.path.join(PROJECT_ROOT, "data", "raw", "m5")
RAW_EXTERNAL_PATH   = os.path.join(PROJECT_ROOT, "data", "raw", "external")
PROCESSED_PATH      = os.path.join(PROJECT_ROOT, "data", "processed")
WAREHOUSE_PATH      = os.path.join(PROJECT_ROOT, "data", "warehouse", "forecasts.duckdb")
MODELS_PATH         = os.path.join(PROJECT_ROOT, "models")
NBEATS_CKPT         = os.path.join(MODELS_PATH, "nbeats_checkpoint")

MASTER_FEATURES     = os.path.join(PROCESSED_PATH, "master_features.parquet")
TRAIN_PARQUET       = os.path.join(PROCESSED_PATH, "train.parquet")
TEST_PARQUET        = os.path.join(PROCESSED_PATH, "test.parquet")
HIERARCHY_MAP       = os.path.join(PROCESSED_PATH, "hierarchy_map.parquet")
PROPHET_FORECASTS   = os.path.join(PROCESSED_PATH, "prophet_forecasts.parquet")
SHAP_CACHE          = os.path.join(PROCESSED_PATH, "shap_cache.pkl")

# Fallback ensemble weights (used if backtesting cannot complete in time)
FALLBACK_WEIGHTS    = {"lgb": 0.55, "nbeats": 0.30, "prophet": 0.15}

# ── Smoke-test filter (set to None for full run) ──────────────────────────────
# Before full CA_1 run: set SMOKE_TEST_ITEMS = 10
# Pipeline on 10 items completes in 2–3 min. Remove filter once verified.
SMOKE_TEST_ITEMS    = None   # e.g. 10 during testing, None for production


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1 — No dependencies
# ─────────────────────────────────────────────────────────────────────────────

@task(name="ingest", retries=1, retry_delay_seconds=10)
def ingest() -> tuple:
    """
    Load 3 raw M5 CSVs from RAW_M5_PATH.
    Returns (sales_df, calendar_df, prices_df).

    M1 TODO: import and call src.data.ingest.load_all(RAW_M5_PATH)
    Verify: sales shape (30490, 1919); calendar has 'date'; prices has 'sell_price'
    """
    logger = get_run_logger()
    logger.info("STUB: ingest() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.data.ingest import load_all
    # sales_df, calendar_df, prices_df = load_all(RAW_M5_PATH)
    # assert sales_df.shape == (30490, 1919)
    # assert "date" in calendar_df.columns
    # assert "sell_price" in prices_df.columns
    # return sales_df, calendar_df, prices_df
    raise NotImplementedError("ingest() stub — M1 implements")


@task(name="generate_signals", retries=1)
def generate_signals() -> None:
    """
    Generate 6 external signal CSVs to data/raw/external/.
    No upstream dependency — can run in parallel with ingest().

    M1 TODO: import and call src.data.synthetic_signals.generate_all_signals()
    Verify: each CSV has 277–280 rows; value ranges in bounds.
    """
    logger = get_run_logger()
    logger.info("STUB: generate_signals() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.data.synthetic_signals import generate_all_signals
    # generate_all_signals()
    raise NotImplementedError("generate_signals() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2 — Needs ingest() output
# ─────────────────────────────────────────────────────────────────────────────

@task(name="preprocess", retries=1)
def preprocess(sales_df, calendar_df, prices_df) -> tuple:
    """
    Melt wide→long, join calendar + prices, aggregate weekly,
    clean nulls, split train/test, build hierarchy_map.
    Writes: train.parquet, test.parquet, hierarchy_map.parquet

    RAM note: ~12–14 GB peak. Run on Kaggle only.

    M1 TODO: call each function from src.data.preprocess in order.
    Verify: melt ~58M rows; weekly agg ~8.3M rows; min sales ≥ 0.
    """
    logger = get_run_logger()
    logger.info("STUB: preprocess() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.data.preprocess import (
    #     melt_sales, join_calendar, aggregate_weekly,
    #     join_prices, clean_nulls, split_train_test, build_hierarchy_map
    # )
    # long_df     = melt_sales(sales_df)
    # long_df     = join_calendar(long_df, calendar_df)
    # weekly_df   = aggregate_weekly(long_df)
    # weekly_df   = join_prices(weekly_df, prices_df)
    # weekly_df   = clean_nulls(weekly_df)
    # train_df, test_df = split_train_test(weekly_df)
    # hierarchy_df = build_hierarchy_map(weekly_df)
    # return train_df, test_df, hierarchy_df
    raise NotImplementedError("preprocess() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 3 — Needs preprocess() output  ← BOTTLENECK (~Hour 6)
# ─────────────────────────────────────────────────────────────────────────────

@task(name="engineer_features", retries=1)
def engineer_features(train_df) -> None:
    """
    Add ~50 feature columns. Writes master_features.parquet.
    ALL model training blocks on this. Must complete by Hour 6.

    M1 TODO: call src.data.feature_engineering.build_master_features()
    Verify: ~50 columns; lag_1w = previous row sales; rolling rows 1-4 = NaN.
    """
    logger = get_run_logger()
    logger.info("STUB: engineer_features() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.data.feature_engineering import build_master_features
    # external_paths = {
    #     "weather":    os.path.join(RAW_EXTERNAL_PATH, "weather_synthetic.csv"),
    #     "trends":     os.path.join(RAW_EXTERNAL_PATH, "google_trends_synthetic.csv"),
    #     "macro":      os.path.join(RAW_EXTERNAL_PATH, "macro_synthetic.csv"),
    #     "commodity":  os.path.join(RAW_EXTERNAL_PATH, "commodity_index.csv"),
    #     "confidence": os.path.join(RAW_EXTERNAL_PATH, "consumer_confidence.csv"),
    #     "sentiment":  os.path.join(RAW_EXTERNAL_PATH, "news_sentiment_synthetic.csv"),
    # }
    # build_master_features(train_df, external_paths)
    raise NotImplementedError("engineer_features() stub — M1 implements")


@task(name="split_data")
def split_data() -> tuple:
    """
    Load master_features.parquet. Apply optional SMOKE_TEST_ITEMS filter.
    Return (features_df, train_df, test_df) ready for model training.

    Smoke-test: if SMOKE_TEST_ITEMS is set, keep only top N items by
    total sales volume. Full pipeline on 10 items = 2–3 min.

    M1 TODO: load parquets, optionally filter, return DataFrames.
    """
    logger = get_run_logger()
    logger.info("STUB: split_data() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # import pandas as pd
    # features_df = pd.read_parquet(MASTER_FEATURES)
    # train_df    = pd.read_parquet(TRAIN_PARQUET)
    # test_df     = pd.read_parquet(TEST_PARQUET)
    # if SMOKE_TEST_ITEMS:
    #     top_items = (
    #         train_df.groupby("item_id")["sales"].sum()
    #         .nlargest(SMOKE_TEST_ITEMS).index
    #     )
    #     features_df = features_df[features_df["item_id"].isin(top_items)]
    #     train_df    = train_df[train_df["item_id"].isin(top_items)]
    #     test_df     = test_df[test_df["item_id"].isin(top_items)]
    #     logger.info(f"Smoke-test mode: {SMOKE_TEST_ITEMS} items only")
    # return features_df, train_df, test_df
    raise NotImplementedError("split_data() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 4 — Needs master_features.parquet (~Hour 6)
# ─────────────────────────────────────────────────────────────────────────────

@task(name="train_prophet", retries=0)
def train_prophet(features_df) -> str:
    """
    Train one Prophet model per item-store combination for store CA_1.
    Writes prophet_forecasts.parquet. Returns output path.

    Config: yearly_seasonality=True, weekly_seasonality=False,
            seasonality_mode='multiplicative', interval_width=0.8,
            uncertainty_samples=200. US holidays added.

    Fallback: if loop too slow, filter to top 500 items by total sales.

    M1 TODO: import and call src.models.prophet_model.run_prophet_for_store()
    Verify: yhat_lower ≤ yhat ≤ yhat_upper; all yhat ≥ 0.
    """
    logger = get_run_logger()
    logger.info("STUB: train_prophet() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.models.prophet_model import run_prophet_for_store
    # REGRESSORS = [
    #     "avg_temp_f", "precipitation_inches", "severe_weather_flag",
    #     "trend_index", "cpi", "unemployment_rate", "fuel_price_usd",
    #     "is_holiday", "is_promo", "snap_flag",
    # ]
    # run_prophet_for_store(features_df, store_id="CA_1",
    #                       horizon=12, regressors=REGRESSORS)
    # return PROPHET_FORECASTS
    raise NotImplementedError("train_prophet() stub — M1 implements")


@task(name="train_lightgbm", retries=0)
def train_lightgbm(features_df, train_df) -> dict:
    """
    Train 3 LightGBM quantile models (P10/P50/P90).
    Saves lgb_p10.txt, lgb_p50.txt, lgb_p90.txt to models/.
    Returns dict of trained model objects.

    M1 TODO: import and call src.models.lightgbm_model.train_lgb_quantile()
    Verify: P10≤P50≤P90 all rows; 'sales' not in feature_cols; all 3 .txt exist.
    """
    logger = get_run_logger()
    logger.info("STUB: train_lightgbm() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.models.lightgbm_model import train_lgb_quantile, forecast_lgb
    # lgb_models = {
    #     "p10": train_lgb_quantile(features_df, train_df, quantile=0.10),
    #     "p50": train_lgb_quantile(features_df, train_df, quantile=0.50),
    #     "p90": train_lgb_quantile(features_df, train_df, quantile=0.90),
    # }
    # return lgb_models
    raise NotImplementedError("train_lightgbm() stub — M1 implements")


@task(name="train_nbeats", retries=0)
def train_nbeats(features_df) -> str:
    """
    Train N-BEATS with MQLoss quantiles [0.1, 0.5, 0.9].
    Loads checkpoint if it already exists (resume on session crash).
    Saves checkpoint to models/nbeats_checkpoint/.

    Fallback: if training not complete by Hour 11, skip and set
    ensemble weights to lgb=0.65, prophet=0.35 (see FALLBACK_WEIGHTS).

    M1 TODO: import and call src.models.nbeats_model.train_nbeats()
    Verify: checkpoint dir exists; output has nbeats_p10/p50/p90.
    """
    logger = get_run_logger()
    logger.info("STUB: train_nbeats() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.models.nbeats_model import (
    #     format_for_nbeats, train_nbeats as _train, forecast_nbeats, save_nbeats, load_nbeats
    # )
    # nf_df = format_for_nbeats(features_df)
    # if os.path.exists(NBEATS_CKPT):
    #     logger.info("Loading existing N-BEATS checkpoint")
    #     nf = load_nbeats(NBEATS_CKPT)
    # else:
    #     nf = _train(nf_df, horizon=12)
    #     save_nbeats(nf, NBEATS_CKPT)
    # return NBEATS_CKPT
    raise NotImplementedError("train_nbeats() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 5 — Needs trained model outputs (~Hour 11)
# ─────────────────────────────────────────────────────────────────────────────

@task(name="compute_ensemble", retries=1)
def compute_ensemble(lgb_models, prophet_path: str, nbeats_ckpt: str) -> str:
    """
    Combine Prophet (15%), N-BEATS (30%), LightGBM (55%) forecasts.
    Weights from backtesting or FALLBACK_WEIGHTS if backtesting incomplete.
    Weights must sum to 1.0 within 1e-6. All ensemble P50 ≥ 0.

    M1 TODO: import and call src.models.ensemble.build_ensemble()
    Verify: weights sum to 1.0; ensemble P50 between model min/max.
    """
    logger = get_run_logger()
    logger.info("STUB: compute_ensemble() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # from src.models.ensemble import build_ensemble
    # from src.evaluation.backtesting import compute_ensemble_weights
    # try:
    #     weights = compute_ensemble_weights({"lgb": ..., "nbeats": ..., "prophet": ...})
    # except Exception:
    #     logger.warning("Backtesting failed — using fallback weights")
    #     weights = FALLBACK_WEIGHTS
    # ensemble_df = build_ensemble(lgb_models, prophet_path, nbeats_ckpt, weights)
    # out = os.path.join(PROCESSED_PATH, "ensemble_forecasts.parquet")
    # ensemble_df.to_parquet(out, index=False)
    # return out
    raise NotImplementedError("compute_ensemble() stub — M1 implements")


@task(name="reconcile_hierarchy", retries=1)
def reconcile_hierarchy(ensemble_path: str) -> str:
    """
    MinT reconciliation so item-level P50 sums coherently to
    dept/category/store/state/national totals.
    Target: coherence < 0.001 after reconciliation.

    M1 TODO: import and call src.models.hierarchical.reconcile()
    Verify: all 6 levels present; coherence after < coherence before.
    """
    logger = get_run_logger()
    logger.info("STUB: reconcile_hierarchy() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # import pandas as pd
    # from src.models.hierarchical import reconcile, compute_safety_stock
    # ensemble_df   = pd.read_parquet(ensemble_path)
    # hierarchy_df  = pd.read_parquet(HIERARCHY_MAP)
    # train_df      = pd.read_parquet(TRAIN_PARQUET)
    # reconciled_df = reconcile(ensemble_df, hierarchy_df, train_df)
    # safety_df     = compute_safety_stock(reconciled_df, service_level=0.95, lead_time_weeks=2)
    # out = os.path.join(PROCESSED_PATH, "reconciled_forecasts.parquet")
    # reconciled_df.to_parquet(out, index=False)
    # safety_df.to_parquet(os.path.join(PROCESSED_PATH, "safety_stock.parquet"), index=False)
    # return out
    raise NotImplementedError("reconcile_hierarchy() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 6 — Needs ensemble + hierarchical + DuckDB (~Hour 13)
# ─────────────────────────────────────────────────────────────────────────────

@task(name="compute_metrics", retries=1)
def compute_metrics(reconciled_path: str) -> dict:
    """
    Compute WMAPE, calibration_score, hierarchical_coherence_score.
    Targets: WMAPE 0.16–0.24 | calibration ~0.8 | coherence < 0.001

    M1 TODO: import and call src.evaluation.metrics functions.
    """
    logger = get_run_logger()
    logger.info("STUB: compute_metrics() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # import pandas as pd
    # from src.evaluation.metrics import wmape, calibration_score, hierarchical_coherence_score
    # reconciled_df = pd.read_parquet(reconciled_path)
    # test_df       = pd.read_parquet(TEST_PARQUET)
    # scores = {
    #     "wmape":       wmape(test_df, reconciled_df),
    #     "calibration": calibration_score(test_df, reconciled_df),
    #     "coherence":   hierarchical_coherence_score(reconciled_df),
    # }
    # return scores
    raise NotImplementedError("compute_metrics() stub — M1 implements")


@task(name="store_to_duckdb", retries=2, retry_delay_seconds=5)
def store_to_duckdb(reconciled_path: str, scores: dict) -> None:
    """
    Write forecasts, safety_stock, backtest_results, actuals to DuckDB.
    All 5 tables must exist. forecasts.p50 must have no nulls.
    Distinct model values = {prophet, lgb, nbeats, ensemble}.

    M1 TODO: use duckdb.connect(WAREHOUSE_PATH) and INSERT from DataFrames.
    DuckDB reads pandas DataFrames directly by variable name — no .to_sql() needed.
    """
    logger = get_run_logger()
    logger.info("STUB: store_to_duckdb() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # import duckdb, pandas as pd
    # reconciled_df = pd.read_parquet(reconciled_path)
    # safety_df     = pd.read_parquet(os.path.join(PROCESSED_PATH, "safety_stock.parquet"))
    # test_df       = pd.read_parquet(TEST_PARQUET)
    # conn = duckdb.connect(WAREHOUSE_PATH)
    # conn.execute("INSERT INTO forecasts SELECT * FROM reconciled_df")
    # conn.execute("INSERT INTO safety_stock SELECT * FROM safety_df")
    # conn.execute(
    #     "INSERT INTO backtest_results (model, wmape, calibration, coherence) VALUES (?,?,?,?)",
    #     ["ensemble", scores["wmape"], scores["calibration"], scores["coherence"]]
    # )
    # conn.execute("INSERT INTO actuals SELECT * FROM test_df")
    # conn.close()
    raise NotImplementedError("store_to_duckdb() stub — M1 implements")


@task(name="print_summary")
def print_summary(scores: dict) -> None:
    """
    Print final metrics to stdout.
    This is what the demo terminal shows (Demo Script step 7).
    """
    logger = get_run_logger()
    logger.info("STUB: print_summary() — M1 to implement")
    # ── M1 fills in: ────────────────────────────────────────────────────────
    # print("=" * 50)
    # print("ForecastIQ — Pipeline Complete")
    # print(f"  WMAPE:       {scores['wmape']:.4f}  (target 0.16–0.24)")
    # print(f"  Calibration: {scores['calibration']:.4f}  (target ~0.8)")
    # print(f"  Coherence:   {scores['coherence']:.6f}  (target <0.001)")
    # print("=" * 50)
    raise NotImplementedError("print_summary() stub — M1 implements")


# ─────────────────────────────────────────────────────────────────────────────
# FLOW — Wires all tasks in correct dependency order
# ─────────────────────────────────────────────────────────────────────────────

@flow(name="forecastiq_pipeline", log_prints=True)
def forecastiq_pipeline() -> None:
    """
    ForecastIQ end-to-end pipeline.
    Single command: python flows/pipeline_flow.py

    Smoke-test before full run:
        Set SMOKE_TEST_ITEMS = 10 at top of file.
        Full pipeline on 10 items = 2–3 min.
        If it passes, set SMOKE_TEST_ITEMS = None and run for real.

    Dependency layers:
        L1: ingest, generate_signals  (no deps)
        L2: preprocess                (needs ingest)
        L3: engineer_features         (needs preprocess) ← BOTTLENECK
        L4: split_data, train_prophet, train_lightgbm, train_nbeats
        L5: compute_ensemble, reconcile_hierarchy
        L6: compute_metrics, store_to_duckdb, print_summary
    """
    # Layer 1 — parallel, no deps
    raw_data = ingest()
    generate_signals()

    # Layer 2
    sales_df, calendar_df, prices_df = raw_data
    processed = preprocess(sales_df, calendar_df, prices_df)

    # Layer 3 ← BOTTLENECK
    train_df, test_df, hierarchy_df = processed
    engineer_features(train_df)

    # Layer 4
    features_df, train_df, test_df = split_data()
    prophet_path  = train_prophet(features_df)
    lgb_models    = train_lightgbm(features_df, train_df)
    nbeats_ckpt   = train_nbeats(features_df)

    # Layer 5
    ensemble_path    = compute_ensemble(lgb_models, prophet_path, nbeats_ckpt)
    reconciled_path  = reconcile_hierarchy(ensemble_path)

    # Layer 6
    scores = compute_metrics(reconciled_path)
    store_to_duckdb(reconciled_path, scores)
    print_summary(scores)


if __name__ == "__main__":
    forecastiq_pipeline()