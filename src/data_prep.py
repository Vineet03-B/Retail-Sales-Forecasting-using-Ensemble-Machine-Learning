# src/data_prep.py
"""
Load single Amazon CSV from data/raw/, do light cleaning and save to data/processed/combined_weekly.csv
Assumes input contains: Store, Dept, Date, Weekly_Sales, IsHoliday, etc.
"""
import os
import pandas as pd
from src.config import RAW_DIR, PROC_DIR

os.makedirs(PROC_DIR, exist_ok=True)

# Use the correct input file
INPUT_FILE = os.path.join(RAW_DIR, "amazon_sales_dataset.csv")
# Save to a more accurately named file
OUT_FILE = os.path.join(PROC_DIR, "combined_weekly.csv")

def load_single_csv(path=INPUT_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    # parse dates when reading
    df = pd.read_csv(path, parse_dates=["Date"], infer_datetime_format=True)
    return df

def basic_cleaning(df):
    # Ensure expected columns exist
    if "Date" not in df.columns:
        raise ValueError("Input CSV must contain a 'Date' column")
    if "Weekly_Sales" not in df.columns:
        print("Warning: 'Weekly_Sales' column not found. This is fine for prediction but required for training.")

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]

    # Fill typical NA-markdown columns and add NA indicators
    md_cols = [c for c in ["MarkDown1","MarkDown2","MarkDown3","MarkDown4","MarkDown5"] if c in df.columns]
    for c in md_cols:
        df[c + "_na"] = df[c].isna().astype(int)
        df[c] = df[c].fillna(0)

    # If IsHoliday missing, create from any existing boolean-like column or default False
    if "IsHoliday" not in df.columns:
        df["IsHoliday"] = False
    else:
        # ensure boolean
        df["IsHoliday"] = df["IsHoliday"].astype(bool)

    # Add holiday weight (Amazon dataset uses 5x weight)
    df["holiday_wt"] = df["IsHoliday"].apply(lambda x: 5 if x else 1)

    # Sort for consistent ordering
    if "Store" in df.columns and "Dept" in df.columns:
        df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    else:
        df = df.sort_values("Date").reset_index(drop=True)

    return df

def main():
    df = load_single_csv()
    print(f"Loaded {len(df):,} rows from {INPUT_FILE}")
    df = basic_cleaning(df)
    # Save processed CSV used by train.py
    df.to_csv(OUT_FILE, index=False)
    print("Saved processed file to:", OUT_FILE)
    # print a quick preview
    print(df.head(3).to_dict(orient="records"))

if __name__ == "__main__":
    main()



