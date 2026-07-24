# src/predict.py
"""
Load ensemble_model.joblib and predict.
"""
import os
import joblib
import pandas as pd
from src.config import MODELS_DIR
from src.features import prepare_features # This now contains the correct weekly logic

MODEL_PATH = os.path.join(MODELS_DIR, "ensemble_model.joblib")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Did you run train.py?")
    meta = joblib.load(MODEL_PATH)
    return meta["model"], meta["features"]

def ensure_features(df_feat, feature_list):
    """
    Ensure dataframe has all columns in feature_list in the same order.
    Missing columns are added with zeros. Extra cols are ignored.
    """
    df = df_feat.copy()
    for c in feature_list:
        if c not in df.columns:
            df[c] = 0
            
    # OHE columns might be missing if a category wasn't in the new data
    # (e.g., predict for Store 99 but model only trained on 1-45)
    # This ensures all columns the model expects are present.
    
    # Re-order and subset to match the model's training
    return df[feature_list]

def predict_df(df, history_df=None):
    """
    df: DataFrame with rows to predict. Must contain Date, Store, Dept (and other raw features).
    history_df: optional historical DataFrame (same schema) used to compute correct lag/rolling features.
    Returns df with 'predicted_sales' appended.
    """
    model, feature_list = load_model()
    
    # compute features (using history if provided)
    # This now correctly generates weekly features (lag 1/52, roll 4/12)
    feat_df = prepare_features(df, history_df=history_df, group_cols=["Store","Dept"], target_col="Weekly_Sales")
    
    # One-hot encode any categorical columns *before* ensuring features
    cat_cols = feat_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        feat_df = pd.get_dummies(feat_df, columns=cat_cols, drop_first=True)

    X_ready = ensure_features(feat_df, feature_list)
    
    preds = model.predict(X_ready)
    out = df.copy().reset_index(drop=True)
    out["predicted_sales"] = preds
    return out

if __name__ == "__main__":
    # Example: predict last 20 rows using local processed CSV as history
    
    # Updated to load the correct weekly file
    full = pd.read_csv("data/processed/combined_weekly.csv", parse_dates=["Date"])
    
    if len(full) < 20:
        print("Not enough data for example prediction.")
    else:
        sample = full.tail(20).copy()
        
        # use preceding rows as history for correct lag computation
        # Updated slice logic: > 52 for a year of weekly data
        history = full.iloc[:-20].copy() if len(full) > 52 else full.copy() 
        
        print(f"Predicting on {len(sample)} rows using {len(history)} rows of history...")
        out = predict_df(sample, history_df=history)
        
        print("--- Prediction Sample ---")
        print(out[["Date","Store","Dept", "Weekly_Sales", "predicted_sales"]].head())





