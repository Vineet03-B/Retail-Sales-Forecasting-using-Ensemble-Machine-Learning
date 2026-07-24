# src/features.py
"""
Feature helpers used by train.py and predict.py.
Produces the same feature names used by train.py.
"""
import pandas as pd
import numpy as np
# Removed 'holidays' import, as we use the 'IsHoliday' col from the source data

def add_date_features(df, date_col="Date"):
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    df["Year"] = df[date_col].dt.year.fillna(0).astype(int)
    df["Month"] = df[date_col].dt.month.fillna(0).astype(int)
    # safe week extraction
    try:
        df["Week"] = df[date_col].dt.isocalendar().week.astype(int)
    except Exception:
        # Fallback for older pandas versions
        df["Week"] = df[date_col].dt.week.astype(int)
    df["DayOfWeek"] = df[date_col].dt.dayofweek.astype(int)
    return df

def add_lag_features(df, group_cols=["Store", "Dept"], target_col="Weekly_Sales", lags=[1, 52]):
    # Note: Lags updated to [1, 52] for weekly data (last week, last year)
    # expects df sorted by group_cols + Date
    df = df.sort_values(group_cols + ["Date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_cols)[target_col].shift(lag)
    return df

def add_rolling_features(df, group_cols=["Store", "Dept"], target_col="Weekly_Sales", windows=[4, 12]):
    # Note: Windows updated to [4, 12] for weekly data (1-month and 3-month avg)
    df = df.sort_values(group_cols + ["Date"])
    for w in windows:
        df[f"roll_mean_{w}"] = (
            df.groupby(group_cols)[target_col]
            .transform(lambda x: x.shift(1).rolling(window=w, min_periods=1).mean())
        )
        # Removed roll_std to match the simplicity of the original train.py
        # You can add it back here and in train.py if you want it
    return df

def fill_na_features(df):
    # numeric NaN -> 0 (e.g., for cold-start lags/rolls)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    return df

def prepare_features(df, history_df=None, group_cols=["Store","Dept"], target_col="Weekly_Sales"):
    """
    Create a model-ready dataframe with the same features used in train.py.
    - df: rows to produce features for
    - history_df: optional full historical dataframe (required to compute correct lags/rolling)
    """
    # defensive copy
    df = df.copy()
    
    # These columns are expected to already be in df from data_prep.py:
    # MarkDown1-5, MarkDown1_na-5_na, IsHoliday, holiday_wt
    
    if history_df is not None:
        hist = history_df.copy()
        hist["Date"] = pd.to_datetime(hist["Date"])
        df["Date"] = pd.to_datetime(df["Date"])
        # Ensure target col is numeric, handling potential NAs if predicting future
        if target_col in hist.columns:
             hist[target_col] = pd.to_numeric(hist[target_col], errors='coerce')
        if target_col in df.columns:
             df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        
        full = pd.concat([hist, df], ignore_index=True, sort=False)
        
        # compute features on full then return tail portion
        full = add_date_features(full, "Date")
        # Removed add_holiday_flag: 'holiday_wt' should already exist
        full = add_lag_features(full, group_cols, target_col, lags=[1, 52])
        full = add_rolling_features(full, group_cols, target_col, windows=[4, 12])
        full = fill_na_features(full)
        return full.tail(len(df)).reset_index(drop=True)
    else:
        # compute features directly (lags will be NaN if no past)
        df = add_date_features(df, "Date")
        df = add_lag_features(df, group_cols, target_col, lags=[1, 52])
        df = add_rolling_features(df, group_cols, target_col, windows=[4, 12])
        df = fill_na_features(df)
        return df






