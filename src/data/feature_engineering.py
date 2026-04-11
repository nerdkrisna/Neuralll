"""
preprocess.py
Melt M5 sales data, join calendar, aggregate to weekly, merge prices,
clean, split train/test, and build hierarchy map.
"""

import pandas as pd
import numpy as np
import os

#  1. MELT SALES 
def melt_sales(sales_df):
    """
    Convert wide sales table (30490 rows × 1913 day columns) to long format.
    Output columns: item_id, dept_id, cat_id, store_id, state_id, d, sales
    Expected shape: ~58.3 million rows
    """
    id_vars = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    long_df = pd.melt(
        sales_df,
        id_vars=id_vars,
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )
    # Convert 'd_1' -> 1
    long_df['d'] = long_df['d'].str.replace('d_', '').astype(int)
    print(f"[melt_sales] Shape after melt: {long_df.shape}")
    return long_df


#  2. JOIN CALENDAR 
def join_calendar(long_df, calendar_df):
    """
    Merge with calendar on 'd' column.
    Adds: date, wm_yr_wk, event_name_1, event_name_2, snap_CA, snap_TX, snap_WI
    Also creates a binary flag 'has_event' if any event exists that week.
    """
    cal = calendar_df.copy()
    # Convert 'd_1' -> 1 as integer
    cal['d'] = cal['d'].str.replace('d_', '').astype(int)
    
    # Create a binary event flag: 1 if any event_name exists on that day
    cal['has_event'] = (
        cal['event_name_1'].notna() | cal['event_name_2'].notna()
    ).astype(int)
    
    merged = long_df.merge(cal, on='d', how='left')
    print(f"[join_calendar] Shape after calendar merge: {merged.shape}")
    return merged


#  3. AGGREGATE WEEKLY 
def aggregate_weekly(df):
    """
    Aggregate daily sales to weekly level (Walmart week 'wm_yr_wk').
    Group by item, dept, cat, store, state, and wm_yr_wk.
    Sum sales, take first date of week, max of SNAP flags.
    Expected output: ~8.3 million rows
    """
    weekly = df.groupby(
        ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'wm_yr_wk']
    ).agg({
        'sales': 'sum',
        'date': 'first',
        'snap_CA': 'max',
        'snap_TX': 'max',
        'snap_WI': 'max',
        'has_event': 'max'
    }).reset_index()
    print(f"[aggregate_weekly] Shape after weekly aggregation: {weekly.shape}")
    return weekly


#  4. JOIN PRICES 
def join_prices(weekly_df, prices_df):
    """
    Merge sell prices on store_id, item_id, wm_yr_wk.
    Fill missing prices with the item's median price across all weeks.
    """
    merged = weekly_df.merge(
        prices_df,
        on=['store_id', 'item_id', 'wm_yr_wk'],
        how='left'
    )
    merged['sell_price'] = merged.groupby('item_id')['sell_price'].transform(
        lambda x: x.fillna(x.median())
    )
    merged['sell_price'] = merged['sell_price'].fillna(0)
    print(f"[join_prices] Shape after price merge: {merged.shape}")
    return merged


#  5. CLEAN NULLS 
def clean_nulls(df):
    """
    Fill null sales with 0. Clip negative sales to 0.
    Never drop zero-sales rows.
    """
    df['sales'] = df['sales'].fillna(0).clip(lower=0)
    zero_pct = (df['sales'] == 0).mean() * 100
    print(f"[clean_nulls] Percentage of zero-sales rows: {zero_pct:.2f}%")
    return df


#  6. SPLIT TRAIN/TEST 
def split_train_test(df, cutoff_date='2016-03-28', output_dir='data/processed'):
    """
    Split data into train (before cutoff) and test (last 12 weeks).
    Save both as parquet files.
    """
    os.makedirs(output_dir, exist_ok=True)
    cutoff = pd.to_datetime(cutoff_date)
    train = df[df['date'] < cutoff].copy()
    test = df[df['date'] >= cutoff].copy()
    
    train_path = os.path.join(output_dir, 'train.parquet')
    test_path = os.path.join(output_dir, 'test.parquet')
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    
    print(f"[split_train_test] Train shape: {train.shape}, saved to {train_path}")
    print(f"[split_train_test] Test shape: {test.shape}, saved to {test_path}")
    return train, test


#  7. BUILD HIERARCHY MAP 
def build_hierarchy_map(df, output_dir='data/processed'):
    """
    Extract unique combinations of item, dept, cat, store, state.
    Save as hierarchy_map.parquet.
    """
    hierarchy_cols = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    hierarchy_map = df[hierarchy_cols].drop_duplicates().reset_index(drop=True)
    
    os.makedirs(output_dir, exist_ok=True)
    map_path = os.path.join(output_dir, 'hierarchy_map.parquet')
    hierarchy_map.to_parquet(map_path, index=False)
    print(f"[build_hierarchy_map] Saved hierarchy map with {len(hierarchy_map)} unique item-store combos")
    return hierarchy_map


#  MAIN PIPELINE 
def run_preprocessing(sales_df, calendar_df, prices_df, output_dir='data/processed'):
    """
    Run full preprocessing pipeline from raw DataFrames to train/test parquet files.
    """
    print("=== STARTING PREPROCESSING PIPELINE ===")
    long_df = melt_sales(sales_df)
    with_cal = join_calendar(long_df, calendar_df)
    weekly_df = aggregate_weekly(with_cal)
    with_prices = join_prices(weekly_df, prices_df)
    cleaned_df = clean_nulls(with_prices)
    train_df, test_df = split_train_test(cleaned_df, output_dir=output_dir)
    build_hierarchy_map(cleaned_df, output_dir=output_dir)
    print("=== PREPROCESSING COMPLETE ===")
    return train_df, test_df


#  RUN ON KAGGLE 
if __name__ == "__main__":
    # load_all is already defined in the notebook (from previous cell)
    RAW_PATH = "/kaggle/input/competitions/m5-forecasting-accuracy"
    sales, calendar, prices = load_all(RAW_PATH)
    train, test = run_preprocessing(sales, calendar, prices)
    
    print("\n--- VERIFICATION ---")
    print(f"Train max date: {train['date'].max()}")
    print(f"Test min date: {test['date'].min()}")
    print(f"Zero-sales % in train: {(train['sales']==0).mean()*100:.2f}%")
    assert train['sales'].min() >= 0, "Negative sales found"
    print("All checks passed.")
