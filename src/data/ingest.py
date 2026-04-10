import pandas as pd
import os

def load_sales(base_path):
    """Load sales_train_validation.csv and validate columns."""
    file_path = os.path.join(base_path, 'sales_train_validation.csv')
    df = pd.read_csv(file_path)
    # Validate essential columns exist
    assert 'item_id' in df.columns, "Column 'item_id' missing from sales data"
    assert 'd_1' in df.columns, "Day columns (d_1) missing from sales data"
    return df

def load_calendar(base_path):
    """Load calendar.csv with date parsing."""
    file_path = os.path.join(base_path, 'calendar.csv')
    df = pd.read_csv(file_path, parse_dates=['date'])
    assert 'date' in df.columns, "Column 'date' missing from calendar"
    return df

def load_prices(base_path):
    """Load sell_prices.csv and validate sell_price column."""
    file_path = os.path.join(base_path, 'sell_prices.csv')
    df = pd.read_csv(file_path)
    assert 'sell_price' in df.columns, "Column 'sell_price' missing from prices"
    return df

def load_all(base_path):
    """Load all three M5 CSV files and return them as a tuple."""
    sales_df = load_sales(base_path)
    calendar_df = load_calendar(base_path)
    prices_df = load_prices(base_path)
    return sales_df, calendar_df, prices_df

# Simple test (run only when file executed directly)
if __name__ == "__main__":
    # Example path for local testing; replace with actual path if needed
    test_path = '/kaggle/input/competitions/m5-forecasting-accuracy'
    try:
        s, c, p = load_all(test_path)
        print(f"Sales shape: {s.shape}")
        print(f"Calendar shape: {c.shape}")
        print(f"Prices shape: {p.shape}")
    except FileNotFoundError:
        print("Test path not found - this is normal outside Kaggle environment.")