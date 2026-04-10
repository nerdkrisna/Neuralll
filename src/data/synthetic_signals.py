"""
synthetic_signals.py
ForecastIQ — Phase 3: Synthetic External Signals
Owner: M2
Output: data/raw/external/*.csv  (6 files)

Date range: 2011-01-31 to 2016-06-20, weekly Monday frequency
Run: python src/data/synthetic_signals.py
"""

import os
import numpy as np
import pandas as pd

# ── Constants ────────────────────────────────────────────────────────────────
START_DATE = "2011-01-31"
END_DATE   = "2016-06-20"
FREQ       = "W-MON"
OUTPUT_DIR = os.path.join("data", "raw", "external")

RANDOM_SEED = 42

# ── Helpers ──────────────────────────────────────────────────────────────────

def _weekly_dates() -> pd.DatetimeIndex:
    """Return the canonical weekly date index for all signals."""
    return pd.date_range(start=START_DATE, end=END_DATE, freq=FREQ)


def _ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(df: pd.DataFrame, filename: str) -> str:
    """Save DataFrame to OUTPUT_DIR and return the full path."""
    _ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"  ✓  Saved {filename}  ({len(df)} rows)")
    return path


# ── Signal 1 — Weather ───────────────────────────────────────────────────────

def generate_weather() -> pd.DataFrame:
    """
    Generate weekly weather signal for CA, TX, WI.

    Schema: date, state_id, avg_temp_f, precipitation_inches, severe_weather_flag

    Temperature: sinusoidal seasonal pattern with state-specific baselines.
      CA baseline 65°F, TX 68°F, WI 45°F — amplitude 15°F + Gaussian noise.
    Precipitation: gamma-distributed, higher in winter months.
    Severe weather: binary, ~3% probability per row.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    dates = _weekly_dates()
    n = len(dates)

    # Week-of-year (0-indexed) drives the sinusoid
    week_of_year = np.array([d.timetuple().tm_yday / 365.0 for d in dates])

    state_params = {
        "CA": {"base_temp": 65.0, "precip_shape": 1.5, "precip_scale": 0.4},
        "TX": {"base_temp": 68.0, "precip_shape": 1.2, "precip_scale": 0.5},
        "WI": {"base_temp": 45.0, "precip_shape": 2.0, "precip_scale": 0.6},
    }

    rows = []
    for state_id, p in state_params.items():
        # Temperature: cold in winter (Jan), hot in summer (Jul)
        seasonal_temp = p["base_temp"] + 15.0 * np.sin(
            2 * np.pi * (week_of_year - 0.25)   # phase: peak in July
        )
        noise_temp = rng.normal(0, 2.5, n)
        avg_temp_f = np.round(seasonal_temp + noise_temp, 1)

        # Precipitation: slightly higher in winter
        precip_seasonal_scale = p["precip_scale"] * (
            1.0 + 0.5 * np.cos(2 * np.pi * week_of_year)
        )
        precip_inches = np.round(
            rng.gamma(shape=p["precip_shape"], scale=precip_seasonal_scale, size=n), 2
        )

        # Severe weather flag: ~3% probability
        severe_weather_flag = (rng.uniform(0, 1, n) < 0.03).astype(int)

        state_df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "state_id": state_id,
            "avg_temp_f": avg_temp_f,
            "precipitation_inches": precip_inches,
            "severe_weather_flag": severe_weather_flag,
        })
        rows.append(state_df)

    df = pd.concat(rows, ignore_index=True)
    df = df.sort_values(["state_id", "date"]).reset_index(drop=True)
    return df


# ── Signal 2 — Google Trends ─────────────────────────────────────────────────

def generate_google_trends() -> pd.DataFrame:
    """
    Generate weekly Google Trends index for FOODS, HOBBIES, HOUSEHOLD.

    Schema: date, category, trend_index

    Each category uses a sinusoidal seasonal curve with category-specific
    peak months:
      FOODS   — peaks November (month 11)
      HOBBIES — peaks July     (month  7)
      HOUSEHOLD — peaks March  (month  3)
    Plus an upward drift of 0.02 per week and Gaussian noise.
    Values clipped to [0, 100].
    """
    rng = np.random.default_rng(RANDOM_SEED + 1)
    dates = _weekly_dates()
    n = len(dates)
    week_of_year = np.array([d.timetuple().tm_yday / 365.0 for d in dates])

    # Peak month as fraction of year (0-indexed)
    category_params = {
        "FOODS":     {"base": 55.0, "amplitude": 15.0, "peak_frac": 11 / 12},
        "HOBBIES":   {"base": 45.0, "amplitude": 12.0, "peak_frac":  7 / 12},
        "HOUSEHOLD": {"base": 50.0, "amplitude": 10.0, "peak_frac":  3 / 12},
    }

    drift = np.arange(n) * 0.02   # 0.02 per week upward drift

    rows = []
    for category, p in category_params.items():
        seasonal = p["base"] + p["amplitude"] * np.sin(
            2 * np.pi * (week_of_year - p["peak_frac"] + 0.25)
        )
        noise = rng.normal(0, 3.0, n)
        trend_index = np.clip(seasonal + drift + noise, 0, 100).round(1)

        cat_df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "category": category,
            "trend_index": trend_index,
        })
        rows.append(cat_df)

    df = pd.concat(rows, ignore_index=True)
    df = df.sort_values(["category", "date"]).reset_index(drop=True)
    return df


# ── Signal 3 — Macroeconomic ─────────────────────────────────────────────────

def generate_macro() -> pd.DataFrame:
    """
    Generate weekly macroeconomic indicators (national level).

    Schema: date, cpi, unemployment_rate, fuel_price_usd

    CPI: starts at 220, grows ~2% per year via cumulative Gaussian increments.
    Unemployment: linear decline from 9% (2011) to 5% (2016) with small noise.
    Fuel price: clipped random walk around $3.50/gallon with 2014 oil crash dip.
    """
    rng = np.random.default_rng(RANDOM_SEED + 2)
    dates = _weekly_dates()
    n = len(dates)

    # CPI — cumulative random walk with ~2% annual drift
    weekly_drift = 0.02 / 52          # ~2% per year
    cpi_increments = rng.normal(weekly_drift, 0.05, n)
    cpi_increments[0] = 0
    cpi = 220.0 + np.cumsum(cpi_increments) * 220.0
    cpi = np.round(cpi, 2)

    # Unemployment — linear decline from 9 to 5, with noise
    unemp_linear = np.linspace(9.0, 5.0, n)
    unemp_noise  = rng.normal(0, 0.1, n)
    unemployment_rate = np.round(np.clip(unemp_linear + unemp_noise, 4.0, 10.0), 2)

    # Fuel price — random walk with oil crash dip mid-2014 to early-2015
    fuel = np.empty(n)
    fuel[0] = 3.50
    for i in range(1, n):
        shock = rng.normal(0, 0.03)
        mean_revert = 0.02 * (3.50 - fuel[i - 1])
        fuel[i] = fuel[i - 1] + mean_revert + shock

    # Simulate 2014 oil crash: weeks ~180–220 (roughly Jul-2014 to Apr-2015)
    crash_start, crash_end = 180, 220
    crash_depth = np.linspace(0, -1.20, crash_end - crash_start)
    recover      = np.linspace(-1.20, 0, crash_end - crash_start)
    mid = (crash_start + crash_end) // 2
    for i in range(crash_start, mid):
        fuel[i] += crash_depth[i - crash_start]
    for i in range(mid, crash_end):
        fuel[i] += recover[i - mid]

    fuel = np.round(np.clip(fuel, 1.80, 5.50), 3)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "cpi": cpi,
        "unemployment_rate": unemployment_rate,
        "fuel_price_usd": fuel,
    })
    return df


# ── Signal 4 — Commodity Price Index ─────────────────────────────────────────

def generate_commodity_index(real_csv_path: str = None) -> pd.DataFrame:
    """
    Load real World Bank Pink Sheet CSV if available, else generate synthetic.

    Real file expected columns: 'date' (or 'DATE'), 'commodity_index'
    (or the energy index column — rename to 'commodity_index').

    Synthetic: random walk starting at 100, slight downward trend from 2014
    (oil crash) and partial recovery by 2016.

    Schema: date, commodity_index
    """
    dates = _weekly_dates()
    n = len(dates)

    if real_csv_path and os.path.exists(real_csv_path):
        print(f"  → Loading real commodity data from {real_csv_path}")
        raw = pd.read_csv(real_csv_path, parse_dates=["date"])
        raw = raw.rename(columns=str.lower)
        if "commodity_index" not in raw.columns:
            # Try to detect the energy column
            energy_cols = [c for c in raw.columns if "energy" in c.lower() or "crude" in c.lower()]
            if energy_cols:
                raw = raw.rename(columns={energy_cols[0]: "commodity_index"})
            else:
                raise ValueError("Cannot find commodity_index column in real CSV.")
        raw = raw[["date", "commodity_index"]].dropna()
        raw["date"] = pd.to_datetime(raw["date"])
        weekly = pd.DataFrame({"date": dates})
        weekly = weekly.merge(raw, on="date", how="left")
        weekly["commodity_index"] = weekly["commodity_index"].ffill().bfill()
        weekly["date"] = weekly["date"].dt.strftime("%Y-%m-%d")
        weekly["commodity_index"] = weekly["commodity_index"].round(2)
        return weekly

    # ── Synthetic fallback ──
    print("  → Real commodity CSV not found — generating synthetic.")
    rng = np.random.default_rng(RANDOM_SEED + 3)

    idx = np.empty(n)
    idx[0] = 100.0
    for i in range(1, n):
        shock = rng.normal(0, 0.8)
        idx[i] = idx[i - 1] + shock

    # 2014 oil crash: gradual decline weeks ~175–215 then partial recovery
    for i in range(175, 215):
        if i < n:
            idx[i] -= (i - 175) * 0.25
    for i in range(215, 240):
        if i < n:
            idx[i] += (i - 215) * 0.15

    idx = np.clip(idx, 50, 160).round(2)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "commodity_index": idx,
    })
    return df


# ── Signal 5 — Consumer Confidence ───────────────────────────────────────────

def generate_consumer_confidence(real_csv_path: str = None) -> pd.DataFrame:
    """
    Load real FRED CSCICP03USM665S CSV if available, else generate synthetic.

    Real FRED file columns: 'DATE', 'CSCICP03USM665S'
    Renamed to: 'date', 'consumer_confidence'

    Synthetic: smooth upward recovery curve from ~95 (2011) to ~105 (2016).

    Schema: date, consumer_confidence
    """
    dates = _weekly_dates()
    n = len(dates)

    if real_csv_path and os.path.exists(real_csv_path):
        print(f"  → Loading real consumer confidence data from {real_csv_path}")
        raw = pd.read_csv(real_csv_path, parse_dates=["DATE"])
        raw = raw.rename(columns={"DATE": "date", "CSCICP03USM665S": "consumer_confidence"})
        raw["date"] = pd.to_datetime(raw["date"])
        weekly = pd.DataFrame({"date": dates})
        weekly = weekly.merge(raw, on="date", how="left")
        weekly["consumer_confidence"] = weekly["consumer_confidence"].ffill().bfill()
        weekly["date"] = weekly["date"].dt.strftime("%Y-%m-%d")
        weekly["consumer_confidence"] = weekly["consumer_confidence"].round(2)
        return weekly

    # ── Synthetic fallback ──
    print("  → Real FRED CSV not found — generating synthetic.")
    rng = np.random.default_rng(RANDOM_SEED + 4)

    # Smooth upward recovery curve + small noise
    smooth = np.linspace(95.0, 105.0, n)
    # Add a slight dip around 2011-2012 (Euro debt crisis effect)
    dip = np.zeros(n)
    for i in range(0, 60):
        dip[i] = -2.0 * np.sin(np.pi * i / 60)

    noise = rng.normal(0, 0.5, n)
    consumer_confidence = np.round(smooth + dip + noise, 2)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "consumer_confidence": consumer_confidence,
    })
    return df


# ── Signal 6 — News Sentiment ─────────────────────────────────────────────────

def generate_news_sentiment() -> pd.DataFrame:
    """
    Generate weekly news sentiment index (fully synthetic).

    Schema: date, news_sentiment_index

    Baseline near 0 (neutral), slow upward drift (economic recovery narrative
    from 2011 to 2016), occasional negative spikes (-0.5 to -0.8) simulating
    geopolitical shocks, and Gaussian noise. Clipped to [-1, +1].
    """
    rng = np.random.default_rng(RANDOM_SEED + 5)
    dates = _weekly_dates()
    n = len(dates)

    # Slow upward drift: from -0.05 to +0.10 over the full range
    drift = np.linspace(-0.05, 0.10, n)
    noise = rng.normal(0, 0.08, n)

    # Occasional negative spikes (~5% of weeks)
    spikes = np.zeros(n)
    spike_indices = rng.choice(n, size=max(1, n // 20), replace=False)
    for idx in spike_indices:
        spikes[idx] = rng.uniform(-0.8, -0.5)

    sentiment = np.clip(drift + noise + spikes, -1.0, 1.0).round(4)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "news_sentiment_index": sentiment,
    })
    return df


# ── Master runner ─────────────────────────────────────────────────────────────

def generate_all_signals(
    commodity_csv: str = None,
    confidence_csv: str = None,
) -> dict:
    """
    Generate all 6 external signal CSVs and save to data/raw/external/.

    Parameters
    ----------
    commodity_csv : str, optional
        Path to downloaded World Bank Pink Sheet CSV.
        If None or file not found, synthetic version is used.
    confidence_csv : str, optional
        Path to downloaded FRED CSCICP03USM665S CSV.
        If None or file not found, synthetic version is used.

    Returns
    -------
    dict mapping signal name → saved file path
    """
    print("\n── Generating ForecastIQ External Signals ──")

    signals = {}

    print("\n[1/6] Weather")
    df = generate_weather()
    signals["weather"] = _save(df, "weather_synthetic.csv")

    print("\n[2/6] Google Trends")
    df = generate_google_trends()
    signals["google_trends"] = _save(df, "google_trends_synthetic.csv")

    print("\n[3/6] Macroeconomic")
    df = generate_macro()
    signals["macro"] = _save(df, "macro_synthetic.csv")

    print("\n[4/6] Commodity Price Index")
    df = generate_commodity_index(commodity_csv)
    signals["commodity"] = _save(df, "commodity_index.csv")

    print("\n[5/6] Consumer Confidence")
    df = generate_consumer_confidence(confidence_csv)
    signals["consumer_confidence"] = _save(df, "consumer_confidence.csv")

    print("\n[6/6] News Sentiment")
    df = generate_news_sentiment()
    signals["news_sentiment"] = _save(df, "news_sentiment_synthetic.csv")

    print("\n── All 6 signals saved to data/raw/external/ ──\n")
    return signals


# ── Verification ──────────────────────────────────────────────────────────────

def verify_signals() -> None:
    """
    Quick sanity-check: reload all CSVs and assert row counts and schemas.
    Run this immediately after generate_all_signals().
    """
    expected = {
        "weather_synthetic.csv":        ["date", "state_id", "avg_temp_f", "precipitation_inches", "severe_weather_flag"],
        "google_trends_synthetic.csv":  ["date", "category", "trend_index"],
        "macro_synthetic.csv":          ["date", "cpi", "unemployment_rate", "fuel_price_usd"],
        "commodity_index.csv":          ["date", "commodity_index"],
        "consumer_confidence.csv":      ["date", "consumer_confidence"],
        "news_sentiment_synthetic.csv": ["date", "news_sentiment_index"],
    }

    print("\n── Verification ──")
    all_ok = True
    for filename, cols in expected.items():
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            print(f"  ✗  MISSING: {filename}")
            all_ok = False
            continue

        df = pd.read_csv(path)

        # Column check
        missing_cols = [c for c in cols if c not in df.columns]
        if missing_cols:
            print(f"  ✗  {filename} — missing columns: {missing_cols}")
            all_ok = False
            continue

        # Row count: expect 277–285 rows per series
        unique_groups = 1
        if "state_id" in df.columns:
            unique_groups = df["state_id"].nunique()
        elif "category" in df.columns:
            unique_groups = df["category"].nunique()
        rows_per_group = len(df) // unique_groups

        if not (270 <= rows_per_group <= 290):
            print(f"  ✗  {filename} — unexpected rows per group: {rows_per_group}")
            all_ok = False
            continue

        # Null check
        if df[cols].isnull().any().any():
            print(f"  ✗  {filename} — contains nulls")
            all_ok = False
            continue

        print(f"  ✓  {filename}  rows={len(df)}  cols={list(df.columns)}")

    if all_ok:
        print("\n  All 6 signal files passed verification.\n")
    else:
        print("\n  One or more signals FAILED verification. Fix before proceeding.\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate ForecastIQ external signals.")
    parser.add_argument(
        "--commodity-csv",
        default=None,
        help="Path to World Bank Pink Sheet CSV (optional — synthetic used if absent)",
    )
    parser.add_argument(
        "--confidence-csv",
        default=None,
        help="Path to FRED consumer confidence CSV (optional — synthetic used if absent)",
    )
    args = parser.parse_args()

    generate_all_signals(
        commodity_csv=args.commodity_csv,
        confidence_csv=args.confidence_csv,
    )
    verify_signals()