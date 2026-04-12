"""
nbeats_model.py
ForecastIQ — Phase 8: N-BEATS Deep Learning Forecasting Model
Owner: M2
Depends on: master_features.parquet  ← UPDATED (previously train.parquet)
            train.parquet is also accepted as a fallback.

Pipeline document reference: Section 19 — Phase 8 (Hours 6–11)

WHAT CHANGED FROM THE PREVIOUS VERSION
---------------------------------------
The old file assumed a minimal DataFrame with only [item_id, store_id, date, sales].
Now that master_features.parquet exists (produced by feature_engineering.py at Hour 6),
this file reads that parquet directly. master_features.parquet contains ~50 columns
(lag features, rolling features, external signals, price, events, etc.).

N-BEATS is a univariate model — it does NOT use any of those extra columns.
prepare_nbeats_data() strips them all and keeps only [unique_id, ds, y].
However, reading from master_features.parquet is correct because:
  1. It is the single source of truth after Hour 6 (train.parquet may not exist separately).
  2. The train/test split has already been applied, so master_features.parquet only
     contains the training window rows when filtered correctly.
  3. It ensures all three models (LightGBM, Prophet, N-BEATS) consume the same
     base table, making results directly comparable.

neuralforecast input format (strict — unchanged):
  unique_id : str      — item_id + "_" + store_id  e.g. "FOODS_1_001_CA_1"
  ds        : datetime — week start date
  y         : float    — weekly unit sales (clipped to 0)

Output format (unchanged):
  item_id, store_id, ds, nbeats_p10, nbeats_p50, nbeats_p90
  One row per item-store per forecast week.

Run on Kaggle with T4 GPU enabled. Training takes 1.5–3 hours.
Start at the VERY BEGINNING of Hour 6 before doing anything else.
"""

import os
import pandas as pd
import numpy as np

# neuralforecast imports — available after: pip install neuralforecast
try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NBEATS
    from neuralforecast.losses.pytorch import MQLoss
except ImportError:
    NeuralForecast = None
    NBEATS = None
    MQLoss = None
    print(
        "[nbeats_model] WARNING: neuralforecast not installed. "
        "Run:  pip install neuralforecast  (add to Kaggle notebook first cell)."
    )


# ── Constants ──────────────────────────────────────────────────────────────────

HORIZON        = 12    # weeks to forecast (matches ensemble and Prophet)
INPUT_SIZE     = 52    # look-back window — one full year of weekly history
QUANTILES      = [0.1, 0.5, 0.9]
CHECKPOINT_DIR = os.path.join("models", "nbeats_checkpoint")

# Column name in master_features.parquet that holds the date.
# feature_engineering.py saves it as "date"; preprocess.py also uses "date".
DATE_COL  = "date"
SALES_COL = "sales"

# master_features.parquet path (Kaggle working directory after pipeline runs)
MASTER_FEATURES_PATH = os.path.join("data", "processed", "master_features.parquet")
TRAIN_PARQUET_PATH   = os.path.join("data", "processed", "train.parquet")

# Cut date used in preprocess.split_train_test() — keep rows BEFORE this date.
# Rows on or after this date belong to the test set and must never be seen during training.
TRAIN_CUTOFF = pd.Timestamp("2016-03-28")


# ── Function 0 — Load master_features.parquet ─────────────────────────────────

def load_master_features(
    master_path: str = MASTER_FEATURES_PATH,
    train_path: str = TRAIN_PARQUET_PATH,
    store_filter: str | None = None,
    top_n_skus: int | None = None,
) -> pd.DataFrame:
    """
    Load the training slice of master_features.parquet produced by
    feature_engineering.py (Phase 4, Hour 3–6).

    This is the NEW entry point that replaces passing train.parquet directly.
    It handles the path resolution, train/test filtering, and optional
    subsetting for faster iteration or reduced-dataset fallback training.

    Parameters
    ----------
    master_path : str
        Path to master_features.parquet.
        Default: "data/processed/master_features.parquet"
        On Kaggle add the /kaggle/working/ prefix if running from a notebook cell:
            load_master_features("/kaggle/working/data/processed/master_features.parquet")

    train_path : str
        Fallback path to train.parquet if master_features.parquet is not found.
        Default: "data/processed/train.parquet"

    store_filter : str or None
        If provided, keep only rows where store_id == store_filter.
        Example: store_filter="CA_1"  → trains on CA_1 only (smoke test or
        reduced-dataset mode as described in Section 19 of the pipeline doc).
        Set to None to train on all stores.

    top_n_skus : int or None
        If provided, keep only the top_n_skus items by total training sales.
        Useful when the Kaggle session dies mid-training — restarting with
        top_n_skus=1000 cuts training time from 3 hours to ~45 minutes.
        Set to None to train on all items (recommended for final submission run).

    Returns
    -------
    pd.DataFrame
        Training-only slice of master_features, with at minimum the columns:
        [item_id, store_id, date, sales].
        All other feature columns are present but will be discarded in
        prepare_nbeats_data() — N-BEATS does not use them.

    Notes
    -----
    - Rows on or after TRAIN_CUTOFF (2016-03-28) are filtered out.
      These belong to the test set and must never be seen during training.
    - If master_features.parquet does not exist but train.parquet does,
      this function falls back gracefully and prints a warning.
    - Zero-sales rows are preserved — M5 has 30–40% zero-sales weeks.
      Dropping them creates irregular time series that neuralforecast rejects.
    """
    # ── Resolve which file to load ──
    if os.path.exists(master_path):
        print(f"[load_master_features] Loading master_features.parquet from: {master_path}")
        df = pd.read_parquet(master_path)
        source = "master_features.parquet"
    elif os.path.exists(train_path):
        print(
            f"[load_master_features] WARNING: master_features.parquet not found at {master_path}. "
            f"Falling back to train.parquet at: {train_path}"
        )
        df = pd.read_parquet(train_path)
        source = "train.parquet (fallback)"
    else:
        raise FileNotFoundError(
            f"[load_master_features] Neither master_features.parquet ({master_path}) "
            f"nor train.parquet ({train_path}) found. "
            "Ensure feature_engineering.py has completed successfully (Hour 6 gate)."
        )

    print(f"[load_master_features] Loaded {source}: {len(df):,} rows, {df.shape[1]} columns.")

    # ── Validate required columns are present ──
    required = {"item_id", "store_id", SALES_COL, DATE_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"[load_master_features] Missing required columns in {source}: {missing}. "
            "Check that feature_engineering.py completed without errors."
        )

    # ── Parse date column ──
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    # ── Apply train/test split — keep TRAINING rows only ──
    # master_features.parquet may contain the full date range.
    # We filter here so that N-BEATS never sees test-set dates.
    before_filter = len(df)
    df = df[df[DATE_COL] < TRAIN_CUTOFF].copy()
    after_filter = len(df)
    print(
        f"[load_master_features] Train/test filter (< {TRAIN_CUTOFF.date()}): "
        f"{before_filter:,} → {after_filter:,} rows kept."
    )

    if after_filter == 0:
        raise ValueError(
            "[load_master_features] No rows remain after train/test filter. "
            f"Check that {DATE_COL} column contains dates before {TRAIN_CUTOFF.date()}."
        )

    # ── Optional: filter to a single store (smoke test / CA_1-only run) ──
    if store_filter is not None:
        before = len(df)
        df = df[df["store_id"] == store_filter].copy()
        print(
            f"[load_master_features] Store filter '{store_filter}': "
            f"{before:,} → {len(df):,} rows."
        )
        if len(df) == 0:
            raise ValueError(
                f"[load_master_features] No rows found for store_id='{store_filter}'. "
                "Check store_filter spelling (e.g. 'CA_1', 'TX_1')."
            )

    # ── Optional: keep only top N SKUs by total sales ──
    # Used for reduced-dataset fallback when full training is too slow.
    if top_n_skus is not None:
        top_items = (
            df.groupby("item_id")[SALES_COL]
            .sum()
            .nlargest(top_n_skus)
            .index
        )
        before = len(df)
        df = df[df["item_id"].isin(top_items)].copy()
        print(
            f"[load_master_features] top_n_skus={top_n_skus}: "
            f"{before:,} → {len(df):,} rows ({df['item_id'].nunique()} items kept)."
        )

    # ── Fill any null sales values with 0 (defensive) ──
    null_sales = df[SALES_COL].isnull().sum()
    if null_sales > 0:
        print(f"[load_master_features] Filling {null_sales} null sales values with 0.")
        df[SALES_COL] = df[SALES_COL].fillna(0.0)

    # ── Clip negative sales ──
    neg_sales = (df[SALES_COL] < 0).sum()
    if neg_sales > 0:
        print(f"[load_master_features] Clipping {neg_sales} negative sales values to 0.")
        df[SALES_COL] = df[SALES_COL].clip(lower=0.0)

    print(
        f"[load_master_features] Final training set: "
        f"{df['item_id'].nunique()} items × {df['store_id'].nunique()} stores, "
        f"date range {df[DATE_COL].min().date()} → {df[DATE_COL].max().date()}."
    )
    return df


# ── Function 1 — Data Preparation ─────────────────────────────────────────────

def prepare_nbeats_data(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the feature-engineered training DataFrame (from master_features.parquet)
    into the strict neuralforecast [unique_id, ds, y] format.

    N-BEATS is a purely univariate model. All ~50 feature columns produced by
    feature_engineering.py are dropped here — N-BEATS learns only from the
    raw sales history. This is by design and complementary to LightGBM, which
    uses all of those features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Output of load_master_features(). Must contain at minimum:
          item_id  (str)      — e.g. "FOODS_1_001"
          store_id (str)      — e.g. "CA_1"
          date     (datetime) — week start date
          sales    (float)    — weekly unit sales

        Extra columns (lag features, rolling means, external signals, price
        features, etc.) are silently dropped.

    Returns
    -------
    pd.DataFrame
        Three-column DataFrame required by neuralforecast:
          unique_id (str)      — item_id + "_" + store_id
          ds        (datetime) — week start date
          y         (float)    — weekly sales, clipped to 0

    Notes
    -----
    - unique_id format "FOODS_1_001_CA_1" is reversed in forecast_nbeats()
      by splitting on the last two underscore tokens.
    - Zero-sales rows are intentionally kept — dropping them creates irregular
      time series that neuralforecast cannot handle.
    - Rows with null y are raised as an error (not silently filled) because
      load_master_features() should have already filled them.
    """
    df = train_df.copy()

    # Ensure date column is datetime (load_master_features already does this,
    # but guard in case train_df is passed directly from another source)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    # Build unique_id: "FOODS_1_001" + "_" + "CA_1" → "FOODS_1_001_CA_1"
    df["unique_id"] = df["item_id"].astype(str) + "_" + df["store_id"].astype(str)

    # Rename to neuralforecast required names
    df = df.rename(columns={DATE_COL: "ds", SALES_COL: "y"})

    # Clip any residual negatives
    df["y"] = df["y"].clip(lower=0.0)

    # Drop ALL columns except the three neuralforecast needs.
    # This is where all master_features columns (lags, rolling, CPI, etc.) are discarded.
    nf_df = df[["unique_id", "ds", "y"]].reset_index(drop=True)

    # Sort — neuralforecast requires strict time order within each series
    nf_df = nf_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Guard: neuralforecast crashes on NaN in y
    null_count = nf_df["y"].isnull().sum()
    if null_count > 0:
        raise ValueError(
            f"[prepare_nbeats_data] {null_count} null values found in 'y'. "
            "Call load_master_features() first — it fills nulls automatically."
        )

    # Guard: neuralforecast needs at least INPUT_SIZE rows per series to train
    min_history = nf_df.groupby("unique_id")["ds"].count().min()
    if min_history < INPUT_SIZE:
        print(
            f"[prepare_nbeats_data] WARNING: shortest series has {min_history} weeks of history. "
            f"N-BEATS needs INPUT_SIZE={INPUT_SIZE} weeks minimum. "
            "Short series will be padded or dropped by neuralforecast automatically."
        )

    print(
        f"[prepare_nbeats_data] Ready: {nf_df['unique_id'].nunique()} series, "
        f"{len(nf_df):,} rows, "
        f"date range {nf_df['ds'].min().date()} → {nf_df['ds'].max().date()}"
    )
    return nf_df


# ── Function 2 — Model Training ───────────────────────────────────────────────

def train_nbeats(nf_df: pd.DataFrame, horizon: int = HORIZON) -> "NeuralForecast":
    """
    Train an N-BEATS model with probabilistic (quantile) output.

    ⚠️  RUN ON KAGGLE WITH GPU ENABLED.
    CPU training: 4–6 hours.  Kaggle T4 GPU: 1.5–3 hours.
    Start this at the VERY BEGINNING of Hour 6 before doing anything else.
    While it runs unattended, M2 works on hierarchical.py.

    Parameters
    ----------
    nf_df : pd.DataFrame
        Output of prepare_nbeats_data() — exactly [unique_id, ds, y].
    horizon : int
        Forecast horizon in weeks. Default 12. Must match HORIZON constant.

    Returns
    -------
    NeuralForecast
        Trained wrapper. Pass directly to forecast_nbeats() and save_nbeats().

    Model configuration rationale
    ------------------------------
    MQLoss(quantiles=[0.1, 0.5, 0.9])
        Trains the model to minimise the pinball loss at all three quantiles
        simultaneously. Produces P10/P50/P90 directly without approximation.
        Required to hit the calibration score evaluation criterion.

    input_size=52
        One full year of weekly history as look-back context.
        Enough for N-BEATS to learn yearly seasonality in M5 data (Christmas,
        Thanksgiving, summer demand cycles).

    scaler_type="standard"
        Z-score normalisation per series before training, reversed after
        prediction. Prevents high-volume items (FOODS) from dominating
        gradient updates relative to low-volume items (HOBBIES).

    max_steps=500
        Balanced between underfitting and Kaggle session timeout risk.
        Reduce to 300 if training appears slow past the 2-hour mark.

    early_stop_patience_steps=5
        Stops training if validation loss does not improve for 5 consecutive
        val_check intervals. Prevents wasted GPU time on a converged model.

    freq="W"
        Must match the weekly aggregation frequency from preprocess.py
        and the date_range frequency in synthetic_signals.py.
    """
    if NeuralForecast is None or NBEATS is None or MQLoss is None:
        raise ImportError(
            "neuralforecast is not installed. "
            "Add this to the Kaggle notebook first cell:\n"
            "  !pip install neuralforecast -q"
        )

    n_series = nf_df["unique_id"].nunique()
    print(f"[train_nbeats] Starting N-BEATS training.")
    print(f"[train_nbeats]   Series count : {n_series}")
    print(f"[train_nbeats]   Horizon      : {horizon} weeks")
    print(f"[train_nbeats]   Input size   : {INPUT_SIZE} weeks")
    print(f"[train_nbeats]   Quantiles    : {QUANTILES}")
    print(f"[train_nbeats]   Max steps    : 500")
    print("[train_nbeats] Expected duration: 1.5–3 hours on Kaggle T4 GPU.")
    print("[train_nbeats] Do NOT close the Kaggle session — let it run unattended.")

    model = NBEATS(
        h=horizon,                          # forecast horizon in weeks
        input_size=INPUT_SIZE,              # look-back: 52 weeks = 1 year
        loss=MQLoss(quantiles=QUANTILES),   # produces P10, P50, P90 natively
        scaler_type="standard",             # z-score normalisation per series
        max_steps=500,                      # training iterations
        val_check_steps=50,                 # validate every 50 steps
        early_stop_patience_steps=5,        # stop if val loss stagnates 5× in a row
    )

    nf = NeuralForecast(
        models=[model],
        freq="W",   # weekly frequency — must match preprocess.py aggregation
    )

    nf.fit(df=nf_df)

    print("[train_nbeats] Training complete.")
    return nf


# ── Function 3 — Forecast Generation ─────────────────────────────────────────

def forecast_nbeats(nf: "NeuralForecast") -> pd.DataFrame:
    """
    Generate P10/P50/P90 forecasts from a trained NeuralForecast object.

    Parameters
    ----------
    nf : NeuralForecast
        Trained object returned by train_nbeats().

    Returns
    -------
    pd.DataFrame
        Columns: item_id, store_id, ds, nbeats_p10, nbeats_p50, nbeats_p90
        One row per item-store combination per forecast week.
        Total rows = n_series × HORIZON.

    Notes
    -----
    - nf.predict() column names are version-dependent. This function detects
      them by keyword matching and falls back to positional naming.
    - unique_id is split back into item_id / store_id by reversing the
      concatenation from prepare_nbeats_data(). Split uses rsplit("_", 2)
      because item_id itself contains underscores (e.g. FOODS_1_001).
    """
    print("[forecast_nbeats] Generating forecasts...")
    raw = nf.predict()
    raw = raw.reset_index(drop=False) if "unique_id" not in raw.columns else raw.reset_index(drop=True)

    print(f"[forecast_nbeats] Raw predict() columns: {list(raw.columns)}")

    # ── Detect quantile column names (version-safe) ──
    col_map = {}
    for col in raw.columns:
        col_lower = col.lower()
        if col in ("unique_id", "ds"):
            continue
        if "lo" in col_lower or "p10" in col_lower or "0.1" in col_lower:
            col_map[col] = "nbeats_p10"
        elif "hi" in col_lower or "p90" in col_lower or "0.9" in col_lower:
            col_map[col] = "nbeats_p90"
        elif "median" in col_lower or "p50" in col_lower or "0.5" in col_lower or "mean" in col_lower:
            col_map[col] = "nbeats_p50"

    if len(col_map) < 3:
        # Fallback: rename by column position (after unique_id and ds)
        forecast_cols = [c for c in raw.columns if c not in ("unique_id", "ds")]
        if len(forecast_cols) >= 3:
            col_map = {
                forecast_cols[0]: "nbeats_p10",
                forecast_cols[1]: "nbeats_p50",
                forecast_cols[2]: "nbeats_p90",
            }
        else:
            raise ValueError(
                f"[forecast_nbeats] Cannot identify P10/P50/P90 columns. "
                f"Found forecast columns: {forecast_cols}. "
                "Inspect nf.predict() output manually."
            )

    raw = raw.rename(columns=col_map)

    # ── Split unique_id back into item_id and store_id ──
    # unique_id format: "FOODS_1_001_CA_1"
    # store_id is always the last two underscore tokens: "CA_1"
    # item_id is everything before: "FOODS_1_001"
    def split_unique_id(uid: str):
        parts = uid.rsplit("_", 2)   # split from right, max 2 splits
        if len(parts) == 3:
            item_id  = parts[0]
            store_id = parts[1] + "_" + parts[2]  # e.g. "CA" + "_" + "1" → "CA_1"
        else:
            item_id  = uid
            store_id = ""
        return item_id, store_id

    item_store       = raw["unique_id"].apply(split_unique_id)
    raw["item_id"]   = item_store.apply(lambda x: x[0])
    raw["store_id"]  = item_store.apply(lambda x: x[1])

    # ── Clip negatives — sales cannot be negative ──
    for col in ["nbeats_p10", "nbeats_p50", "nbeats_p90"]:
        raw[col] = raw[col].clip(lower=0.0)

    # ── Enforce quantile ordering: P10 ≤ P50 ≤ P90 ──
    # neuralforecast MQLoss usually prevents crossings, but clip defensively.
    raw["nbeats_p10"] = raw[["nbeats_p10", "nbeats_p50"]].min(axis=1)
    raw["nbeats_p90"] = raw[["nbeats_p50", "nbeats_p90"]].max(axis=1)

    result = raw[["item_id", "store_id", "ds", "nbeats_p10", "nbeats_p50", "nbeats_p90"]]
    result = result.sort_values(["item_id", "store_id", "ds"]).reset_index(drop=True)

    print(
        f"[forecast_nbeats] Done. {len(result):,} rows — "
        f"{result['item_id'].nunique()} items × {HORIZON} weeks."
    )
    return result


# ── Function 4 — Save Model ───────────────────────────────────────────────────

def save_nbeats(nf: "NeuralForecast", checkpoint_dir: str = CHECKPOINT_DIR) -> str:
    """
    Save the trained NeuralForecast model to disk.

    Parameters
    ----------
    nf : NeuralForecast
        Trained object from train_nbeats().
    checkpoint_dir : str
        Directory to write model files.
        Default: "models/nbeats_checkpoint/"

    Returns
    -------
    str
        The path the model was saved to.

    Notes
    -----
    - Directory is in .gitignore — do NOT commit it.
      Download from Kaggle outputs manually after training.
    - Load later with NeuralForecast.load(checkpoint_dir).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    nf.save(path=checkpoint_dir, overwrite=True)

    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"[save_nbeats] Checkpoint directory not found after save: {checkpoint_dir}"
        )

    print(f"[save_nbeats] Model saved to: {checkpoint_dir}")
    return checkpoint_dir


# ── Function 5 — Load Model ───────────────────────────────────────────────────

def load_nbeats(checkpoint_dir: str = CHECKPOINT_DIR) -> "NeuralForecast":
    """
    Load a previously saved NeuralForecast model from disk.

    Used in pipeline_flow.py during the integration phase (Hours 13–16):
    if the checkpoint exists, load it; if not, trigger training.

    Parameters
    ----------
    checkpoint_dir : str
        Directory saved by save_nbeats(). Default: "models/nbeats_checkpoint/"

    Returns
    -------
    NeuralForecast
        Loaded model ready for forecast_nbeats().
    """
    if NeuralForecast is None:
        raise ImportError("neuralforecast is not installed.")

    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"[load_nbeats] Checkpoint not found at: {checkpoint_dir}. "
            "Download from Kaggle outputs first, or re-run training."
        )

    nf = NeuralForecast.load(path=checkpoint_dir)
    print(f"[load_nbeats] Model loaded from: {checkpoint_dir}")
    return nf


# ── Function 6 — Full Pipeline Entry Point ────────────────────────────────────

def run_nbeats_pipeline(
    master_path: str = MASTER_FEATURES_PATH,
    train_path: str = TRAIN_PARQUET_PATH,
    store_filter: str | None = "CA_1",
    top_n_skus: int | None = None,
    checkpoint_dir: str = CHECKPOINT_DIR,
    output_path: str = os.path.join("data", "processed", "nbeats_forecasts.parquet"),
) -> pd.DataFrame:
    """
    Convenience function that runs the complete N-BEATS pipeline end-to-end.

    Called from flows/pipeline_flow.py as a single @task.
    Can also be called directly from kaggle_training.ipynb.

    Steps
    -----
    1. load_master_features()   — reads master_features.parquet, applies train filter
    2. prepare_nbeats_data()    — converts to neuralforecast format, drops feature cols
    3. train_nbeats()           — fits N-BEATS with MQLoss P10/P50/P90
    4. save_nbeats()            — saves checkpoint to models/nbeats_checkpoint/
    5. forecast_nbeats()        — generates forecasts for the next HORIZON weeks
    6. Save output parquet      — writes nbeats_forecasts.parquet for ensemble.py

    Parameters
    ----------
    master_path : str
        Path to master_features.parquet. See load_master_features() for details.
    train_path : str
        Fallback path to train.parquet if master not found.
    store_filter : str or None
        Filter to a single store for smoke test / reduced run.
        Default "CA_1" for first full run. Set None for all stores.
    top_n_skus : int or None
        Limit to top N SKUs by total sales. Set None for all.
        Use 1000 if session died and you need a fast restart.
    checkpoint_dir : str
        Where to save the model checkpoint.
    output_path : str
        Where to save nbeats_forecasts.parquet consumed by ensemble.py.

    Returns
    -------
    pd.DataFrame
        Forecast DataFrame with columns:
        [item_id, store_id, ds, nbeats_p10, nbeats_p50, nbeats_p90]
    """
    print("=" * 60)
    print("N-BEATS PIPELINE — START")
    print("=" * 60)

    # Step 1 — Load data from master_features.parquet
    train_df = load_master_features(
        master_path=master_path,
        train_path=train_path,
        store_filter=store_filter,
        top_n_skus=top_n_skus,
    )

    # Step 2 — Convert to neuralforecast format (drops all feature columns)
    nf_df = prepare_nbeats_data(train_df)

    # Step 3 — Train (this takes 1.5–3 hours on Kaggle T4 GPU)
    nf = train_nbeats(nf_df, horizon=HORIZON)

    # Step 4 — Save checkpoint immediately after training completes
    save_nbeats(nf, checkpoint_dir=checkpoint_dir)

    # Step 5 — Generate forecasts
    forecasts = forecast_nbeats(nf)

    # Step 6 — Save for ensemble.py consumption
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    forecasts.to_parquet(output_path, index=False)
    print(f"[run_nbeats_pipeline] Forecasts saved to: {output_path}")

    # Step 7 — Run verification checks (Section 36)
    n_series = nf_df["unique_id"].nunique()
    verify_nbeats_output(forecasts, n_series=n_series)

    print("=" * 60)
    print("N-BEATS PIPELINE — COMPLETE")
    print("=" * 60)
    return forecasts


# ── Verification ──────────────────────────────────────────────────────────────

def verify_nbeats_output(forecast_df: pd.DataFrame, n_series: int) -> None:
    """
    Run all post-training assertions from Section 36 of the pipeline document.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Output of forecast_nbeats().
    n_series : int
        Number of unique item-store series trained on.
        Expected row count = n_series × HORIZON.

    Raises
    ------
    AssertionError if any check fails.
    """
    print("\n── N-BEATS Output Verification (Section 36) ──")

    required_cols = ["item_id", "store_id", "ds", "nbeats_p10", "nbeats_p50", "nbeats_p90"]
    for col in required_cols:
        assert col in forecast_df.columns, f"  ✗ Missing column: {col}"
    print("  ✓ All required columns present")

    expected_rows = n_series * HORIZON
    actual_rows   = len(forecast_df)
    assert actual_rows == expected_rows, (
        f"  ✗ Row count mismatch: expected {expected_rows} "
        f"({n_series} series × {HORIZON} weeks), got {actual_rows}"
    )
    print(f"  ✓ Row count correct: {actual_rows:,}")

    neg_p10 = (forecast_df["nbeats_p10"] < 0).sum()
    assert neg_p10 == 0, f"  ✗ nbeats_p10 has {neg_p10} negative values — clip failed"
    print("  ✓ No negative P10 values")

    crossings = (
        (forecast_df["nbeats_p10"] > forecast_df["nbeats_p50"]) |
        (forecast_df["nbeats_p50"] > forecast_df["nbeats_p90"])
    ).sum()
    assert crossings == 0, f"  ✗ {crossings} quantile crossing rows (P10 > P50 or P50 > P90)"
    print("  ✓ No quantile crossings (P10 ≤ P50 ≤ P90 for all rows)")

    null_total = forecast_df[required_cols].isnull().sum().sum()
    assert null_total == 0, f"  ✗ {null_total} null values found in forecast output"
    print("  ✓ No null values")

    print("  ✓ All N-BEATS verification checks passed.\n")


# ── Toy test — runs without real data or neuralforecast ───────────────────────

def _toy_test_prepare():
    """
    Verify prepare_nbeats_data() correctly handles master_features.parquet format.

    Simulates a master_features DataFrame with ~50 columns (feature engineering output).
    Checks that all extra columns are stripped and only [unique_id, ds, y] survive.
    No neuralforecast install required.
    """
    print("── Toy test: prepare_nbeats_data with master_features columns ──")

    # Simulate a master_features.parquet row structure (subset of real columns)
    toy = pd.DataFrame({
        "item_id":              ["FOODS_1_001"] * 4 + ["FOODS_1_002"] * 4,
        "store_id":             ["CA_1"] * 8,
        "dept_id":              ["FOODS_1"] * 8,
        "cat_id":               ["FOODS"] * 8,
        "state_id":             ["CA"] * 8,
        DATE_COL:               pd.date_range("2015-01-05", periods=4, freq="W-MON").tolist() * 2,
        SALES_COL:              [10.0, 0.0, 5.0, 8.0, 3.0, 7.0, 0.0, 2.0],
        # Feature engineering columns — must all be dropped
        "sales_lag_1w":         [np.nan, 10.0, 0.0, 5.0, np.nan, 3.0, 7.0, 0.0],
        "sales_lag_4w":         [np.nan] * 4 + [np.nan] * 4,
        "sales_roll_mean_4w":   [np.nan] * 8,
        "cpi":                  [220.0] * 8,
        "avg_temp_f":           [65.0] * 8,
        "trend_index":          [55.0] * 8,
        "unemployment_rate":    [7.5] * 8,
        "sell_price":           [1.99] * 8,
        "is_holiday":           [0] * 8,
        "snap_flag":            [0] * 8,
        "week_of_year":         list(range(1, 5)) * 2,
        "month":                [1] * 8,
        "news_sentiment_index": [0.1] * 8,
    })

    # Fill nulls in sales before calling (load_master_features does this in real pipeline)
    toy[SALES_COL] = toy[SALES_COL].fillna(0.0)

    result = prepare_nbeats_data(toy)

    assert list(result.columns) == ["unique_id", "ds", "y"], \
        f"  ✗ Unexpected columns after prepare: {list(result.columns)}"
    assert result["unique_id"].iloc[0] == "FOODS_1_001_CA_1", \
        f"  ✗ unique_id format wrong: {result['unique_id'].iloc[0]}"
    assert result["y"].min() >= 0, "  ✗ Negative y values present after clip"
    assert len(result) == 8, f"  ✗ Expected 8 rows, got {len(result)}"
    assert result["y"].isnull().sum() == 0, "  ✗ Null values in y"
    print("  ✓ prepare_nbeats_data correctly strips all feature columns")
    print("  ✓ unique_id format correct: 'FOODS_1_001_CA_1'")
    print("  ✓ No negatives, no nulls, correct row count")
    print("  ✓ Toy test passed.\n")


def _toy_test_load_master_features():
    """
    Verify load_master_features() filtering logic on a tiny in-memory DataFrame.
    Writes a temp parquet to disk, calls the function, checks results.
    """
    import tempfile

    print("── Toy test: load_master_features train/test split filter ──")

    # Create a tiny master_features-style DataFrame spanning the split boundary
    dates = pd.date_range("2016-01-04", periods=16, freq="W-MON")  # 8 before + 8 after cutoff
    toy = pd.DataFrame({
        "item_id":  ["FOODS_1_001"] * 16,
        "store_id": ["CA_1"] * 16,
        DATE_COL:   dates,
        SALES_COL:  [5.0] * 16,
        "cpi":      [220.0] * 16,   # extra feature col
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "master_features.parquet")
        toy.to_parquet(tmp_path, index=False)

        result = load_master_features(master_path=tmp_path, train_path="__nonexistent__")

    # Rows on or after 2016-03-28 should be filtered out
    assert result[DATE_COL].max() < TRAIN_CUTOFF, \
        f"  ✗ Test-set rows leaked into training data. Max date: {result[DATE_COL].max().date()}"
    assert len(result) > 0, "  ✗ All rows were filtered — check TRAIN_CUTOFF"
    print(f"  ✓ Train/test split correct: {len(result)} rows kept (all before {TRAIN_CUTOFF.date()})")
    print("  ✓ Toy test passed.\n")


if __name__ == "__main__":
    _toy_test_prepare()
    _toy_test_load_master_features()
    print(
        "All function definitions verified.\n"
        "To run full training, call:\n"
        "    from nbeats_model import run_nbeats_pipeline\n"
        "    run_nbeats_pipeline(store_filter='CA_1')\n"
        "from kaggle_training.ipynb with T4 GPU enabled (Hour 6)."
    )