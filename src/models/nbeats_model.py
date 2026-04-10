"""
nbeats_model.py
ForecastIQ — Phase 8: N-BEATS Deep Learning Forecasting Model
Owner: M2
Depends on: train.parquet (formatted for neuralforecast) — available ~Hour 6
DO NOT execute training cells until master_features.parquet exists (Hour 6).

Functions only — no training execution in this file.
Training is triggered from flows/pipeline_flow.py or kaggle_training.ipynb.

neuralforecast input format (strict):
  unique_id : str   — item_id + "_" + store_id  e.g. "FOODS_1_001_CA_1"
  ds        : datetime
  y         : float  — weekly sales

Output:
  nbeats_p10, nbeats_p50, nbeats_p90  per unique_id per forecast week
"""

import os
import pandas as pd
import numpy as np

# neuralforecast imports — only available on Kaggle / after pip install
# pip install neuralforecast
try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NBEATS
    from neuralforecast.losses.pytorch import MQLoss
except ImportError:
    # Allow the file to be imported locally without neuralforecast installed.
    # Training will fail without it, but function signatures remain usable.
    NeuralForecast = None
    NBEATS = None
    MQLoss = None
    print(
        "[nbeats_model] WARNING: neuralforecast not installed. "
        "Install on Kaggle before running training."
    )


# ── Constants ─────────────────────────────────────────────────────────────────

HORIZON    = 12          # weeks to forecast
INPUT_SIZE = 52          # look-back window — one full year of weekly history
QUANTILES  = [0.1, 0.5, 0.9]
CHECKPOINT_DIR = os.path.join("models", "nbeats_checkpoint")


# ── Function 1 — Data Preparation ─────────────────────────────────────────────

def prepare_nbeats_data(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the feature-engineered training DataFrame into the strict
    neuralforecast input format.

    Parameters
    ----------
    train_df : pd.DataFrame
        Weekly sales table with at minimum the columns:
          item_id  (str)  — e.g. "FOODS_1_001"
          store_id (str)  — e.g. "CA_1"
          date     (datetime or str parseable as datetime)
          sales    (float) — weekly unit sales

    Returns
    -------
    pd.DataFrame
        Three-column DataFrame:
          unique_id (str)      — item_id + "_" + store_id
          ds        (datetime) — week start date
          y         (float)    — weekly sales, clipped to 0

    Notes
    -----
    - N-BEATS is a univariate model — all feature columns are dropped here.
      The model learns purely from the sales history.
    - unique_id must be consistent throughout: same format used in
      forecast_nbeats() when splitting back into item_id / store_id.
    - Zero-sales rows are kept intentionally — dropping them would create
      irregular time series that neuralforecast cannot handle.
    """
    df = train_df.copy()

    # Parse date column if it is a string
    df["date"] = pd.to_datetime(df["date"])

    # Build unique_id by concatenating item_id and store_id
    # Format: "FOODS_1_001_CA_1"
    df["unique_id"] = df["item_id"].astype(str) + "_" + df["store_id"].astype(str)

    # Rename date → ds,  sales → y  (neuralforecast required column names)
    df = df.rename(columns={"date": "ds", "sales": "y"})

    # Clip negative sales to 0 (should not exist after preprocess.py but safe)
    df["y"] = df["y"].clip(lower=0.0)

    # Keep only the three required columns — drop ALL feature engineering columns
    nf_df = df[["unique_id", "ds", "y"]].reset_index(drop=True)

    # Sort for neuralforecast — it requires time order within each series
    nf_df = nf_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Verify no nulls — neuralforecast crashes on NaN in y
    null_count = nf_df["y"].isnull().sum()
    if null_count > 0:
        raise ValueError(
            f"prepare_nbeats_data: {null_count} null values found in 'y'. "
            "Fill nulls with 0 before calling this function."
        )

    print(
        f"[prepare_nbeats_data] Ready: {nf_df['unique_id'].nunique()} series, "
        f"{len(nf_df)} rows, date range {nf_df['ds'].min().date()} → {nf_df['ds'].max().date()}"
    )
    return nf_df


# ── Function 2 — Model Training ───────────────────────────────────────────────

def train_nbeats(nf_df: pd.DataFrame, horizon: int = HORIZON) -> "NeuralForecast":
    """
    Train an N-BEATS model with probabilistic (quantile) output.

    ⚠️  RUN THIS ON KAGGLE WITH GPU ENABLED.
    Training on CPU takes 4–6 hours. On Kaggle T4 GPU: 1.5–3 hours.
    Start this at the VERY BEGINNING of Hour 6 before anything else.

    Parameters
    ----------
    nf_df : pd.DataFrame
        Output of prepare_nbeats_data() — columns [unique_id, ds, y].
    horizon : int
        Number of weeks to forecast. Default 12.

    Returns
    -------
    NeuralForecast
        Trained NeuralForecast wrapper object. Pass directly to forecast_nbeats().

    Model configuration rationale
    ------------------------------
    - MQLoss with quantiles [0.1, 0.5, 0.9]: produces P10/P50/P90 directly
      without any post-hoc approximation. Required for calibration score.
    - input_size=52: one year of weekly look-back. N-BEATS needs enough
      history to learn yearly seasonality patterns in M5 data.
    - Standard scaler: retail sales have high variance across SKUs. Scaling
      prevents dominant high-volume items from dominating gradient updates.
    - max_steps=500: balanced between underfitting (too few) and Kaggle
      session timeout risk (too many). Reduce to 300 if training is slow.
    - val_check_steps=50: validate every 50 steps to detect early divergence.
    - freq="W": weekly frequency — must match the date_range frequency used
      in synthetic_signals.py and preprocess.py.
    """
    if NeuralForecast is None or NBEATS is None or MQLoss is None:
        raise ImportError(
            "neuralforecast is not installed. "
            "Run: pip install neuralforecast  (on Kaggle: add to first cell)"
        )

    print(f"[train_nbeats] Starting N-BEATS training — horizon={horizon} weeks")
    print(f"[train_nbeats] Series count: {nf_df['unique_id'].nunique()}")
    print("[train_nbeats] This will take 1.5–3 hours on Kaggle T4 GPU.")
    print("[train_nbeats] Do NOT interrupt — let it run unattended.")

    # N-BEATS model with MQLoss for probabilistic output
    model = NBEATS(
        h=horizon,                   # forecast horizon in weeks
        input_size=INPUT_SIZE,       # look-back: 52 weeks = 1 year
        loss=MQLoss(quantiles=QUANTILES),  # produces P10, P50, P90
        scaler_type="standard",      # z-score normalisation per series
        max_steps=500,               # training iterations
        val_check_steps=50,          # evaluate on validation set every 50 steps
        early_stop_patience_steps=5, # stop if val loss does not improve 5× in a row
    )

    # NeuralForecast wrapper handles GPU detection, batching, and prediction
    nf = NeuralForecast(
        models=[model],
        freq="W",   # weekly — must match actual data frequency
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
        One row per item-store per forecast week (total rows = series × horizon).

    Notes
    -----
    - nf.predict() returns a DataFrame with unique_id, ds, and one column
      per quantile. The quantile column names are model-specific.
      We rename them to the project-standard names.
    - unique_id is split back into item_id and store_id by reversing
      the concatenation done in prepare_nbeats_data().
      Split on the LAST underscore-group that matches a known store format
      (e.g. "CA_1", "TX_2") — the item_id itself contains underscores.
    - All negative forecast values are clipped to 0.
    """
    print("[forecast_nbeats] Generating forecasts ...")

    raw = nf.predict()
    raw = raw.reset_index()   # unique_id and ds may be in the index

    # ── Rename quantile columns to project-standard names ──
    # neuralforecast NBEATS + MQLoss produces columns named:
    #   "NBEATS-median", "NBEATS-lo-80", "NBEATS-hi-80"  (or similar)
    # The exact names depend on the neuralforecast version.
    # We detect them by looking for lo/median/hi patterns.

    col_map = {}
    for col in raw.columns:
        col_lower = col.lower()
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
                f"Found: {list(raw.columns)}"
            )

    raw = raw.rename(columns=col_map)

    # ── Split unique_id back into item_id and store_id ──
    # unique_id format: "FOODS_1_001_CA_1"
    # store_id is always the last two underscore-separated tokens: e.g. "CA_1"
    # Everything before those two tokens is item_id: e.g. "FOODS_1_001"
    def split_unique_id(uid: str):
        parts = uid.rsplit("_", 2)   # split from right, max 2 splits
        if len(parts) == 3:
            item_id = parts[0]
            store_id = parts[1] + "_" + parts[2]   # e.g. "CA_1"
        else:
            # Unexpected format — return uid as item_id, empty store
            item_id = uid
            store_id = ""
        return item_id, store_id

    item_store = raw["unique_id"].apply(split_unique_id)
    raw["item_id"]  = item_store.apply(lambda x: x[0])
    raw["store_id"] = item_store.apply(lambda x: x[1])

    # ── Clip negatives ──
    for col in ["nbeats_p10", "nbeats_p50", "nbeats_p90"]:
        raw[col] = raw[col].clip(lower=0.0)

    # ── Enforce quantile order — P10 ≤ P50 ≤ P90 ──
    raw["nbeats_p10"] = raw[["nbeats_p10", "nbeats_p50"]].min(axis=1)
    raw["nbeats_p90"] = raw[["nbeats_p50", "nbeats_p90"]].max(axis=1)

    result = raw[["item_id", "store_id", "ds", "nbeats_p10", "nbeats_p50", "nbeats_p90"]]
    result = result.sort_values(["item_id", "store_id", "ds"]).reset_index(drop=True)

    print(
        f"[forecast_nbeats] Done. {len(result)} rows, "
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
        Trained object returned by train_nbeats().
    checkpoint_dir : str
        Directory path to save model files.
        Default: "models/nbeats_checkpoint/"

    Returns
    -------
    str
        The path the model was saved to.

    Notes
    -----
    - nf.save() writes all model weights and configuration.
    - Load later with: nf = NeuralForecast.load(checkpoint_dir)
    - This directory is in .gitignore — do NOT commit it.
      Download it from Kaggle outputs manually after training.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    nf.save(path=checkpoint_dir, overwrite=True)

    # Verify the save succeeded
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"[save_nbeats] Checkpoint directory not found after save: {checkpoint_dir}"
        )

    print(f"[save_nbeats] Model saved to: {checkpoint_dir}")
    return checkpoint_dir


# ── Function 5 — Load Model (used in integration phase) ──────────────────────

def load_nbeats(checkpoint_dir: str = CHECKPOINT_DIR) -> "NeuralForecast":
    """
    Load a previously saved NeuralForecast model from disk.

    Parameters
    ----------
    checkpoint_dir : str
        Directory where model was saved by save_nbeats().

    Returns
    -------
    NeuralForecast
        Loaded model ready to call forecast_nbeats() on.
    """
    if NeuralForecast is None:
        raise ImportError("neuralforecast is not installed.")

    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"[load_nbeats] Checkpoint not found at: {checkpoint_dir}. "
            "Download from Kaggle outputs first."
        )

    nf = NeuralForecast.load(path=checkpoint_dir)
    print(f"[load_nbeats] Model loaded from: {checkpoint_dir}")
    return nf


# ── Verification ──────────────────────────────────────────────────────────────

def verify_nbeats_output(forecast_df: pd.DataFrame, n_series: int) -> None:
    """
    Run post-training assertions from Section 36 of the pipeline document.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Output of forecast_nbeats().
    n_series : int
        Number of unique item-store combinations that were trained on.
        Expected row count = n_series × HORIZON.

    Raises
    ------
    AssertionError if any check fails.
    """
    print("\n── N-BEATS Output Verification ──")

    required_cols = ["item_id", "store_id", "ds", "nbeats_p10", "nbeats_p50", "nbeats_p90"]
    for col in required_cols:
        assert col in forecast_df.columns, f"Missing column: {col}"
    print("  ✓ All required columns present")

    expected_rows = n_series * HORIZON
    actual_rows   = len(forecast_df)
    assert actual_rows == expected_rows, (
        f"Row count mismatch: expected {expected_rows} ({n_series} series × {HORIZON} weeks), "
        f"got {actual_rows}"
    )
    print(f"  ✓ Row count correct: {actual_rows}")

    neg_p10 = (forecast_df["nbeats_p10"] < 0).sum()
    assert neg_p10 == 0, f"nbeats_p10 has {neg_p10} negative values — clip failed"
    print("  ✓ No negative P10 values")

    crossings = (
        (forecast_df["nbeats_p10"] > forecast_df["nbeats_p50"]) |
        (forecast_df["nbeats_p50"] > forecast_df["nbeats_p90"])
    ).sum()
    assert crossings == 0, f"{crossings} quantile crossing rows (P10 > P50 or P50 > P90)"
    print("  ✓ No quantile crossings")

    assert forecast_df[required_cols].isnull().sum().sum() == 0, \
        "Null values found in forecast output"
    print("  ✓ No null values")

    print("  All N-BEATS checks passed.\n")


# ── Toy test (runs without real data or neuralforecast) ───────────────────────

def _toy_test_prepare():
    """
    Verify prepare_nbeats_data() on a tiny synthetic DataFrame.
    No neuralforecast needed — tests data transformation only.
    """
    print("── Toy test: prepare_nbeats_data ──")

    toy = pd.DataFrame({
        "item_id":  ["FOODS_1_001"] * 4 + ["FOODS_1_002"] * 4,
        "store_id": ["CA_1"] * 8,
        "date":     pd.date_range("2015-01-05", periods=4, freq="W-MON").tolist() * 2,
        "sales":    [10.0, 0.0, 5.0, 8.0, 3.0, 7.0, 0.0, 2.0],
        "cpi":      [220.0] * 8,   # extra feature col — should be dropped
    })

    result = prepare_nbeats_data(toy)

    assert list(result.columns) == ["unique_id", "ds", "y"], \
        f"Unexpected columns: {list(result.columns)}"
    assert result["unique_id"].iloc[0] == "FOODS_1_001_CA_1"
    assert result["y"].min() >= 0
    assert len(result) == 8
    print("  ✓ prepare_nbeats_data toy test passed\n")


if __name__ == "__main__":
    _toy_test_prepare()
    print(
        "Function definitions verified.\n"
        "To run training, call train_nbeats() from kaggle_training.ipynb "
        "with GPU enabled (Hour 6)."
    )