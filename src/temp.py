import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from joblib import Parallel, delayed
from sklearn.base import clone

# --- Imports from your project structure ---
from src.features import prepare_features
from src.config import PROC_DIR, MODELS_DIR

# --- Paths ---
DATA_PATH = os.path.join(PROC_DIR, "combined_weekly.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "ensemble_model.joblib")
EVAL_DIR = "evaluation_cv"
os.makedirs(EVAL_DIR, exist_ok=True)

def weighted_rmse(y_true, y_pred, w):
    """Matches the exact competition metric from your train.py."""
    return np.sqrt(np.sum(w * (y_true - y_pred) ** 2) / np.sum(w))

def evaluate_fold(fold_idx, train_idx, val_idx, X, y, w, model_template):
    """Trains and evaluates a single fold independently."""
    local_model = clone(model_template)
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    w_val = w[val_idx]

    local_model.fit(X_train, y_train)
    y_pred = local_model.predict(X_val)
    
    return {
        "Fold": fold_idx, 
        "W-RMSE": weighted_rmse(y_val.values, y_pred, w_val)
    }

def main():
    print("🚀 Initializing High-Accuracy Parallel CV...")

    # 1. Load Data
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"], dayfirst=True)
    
    # 2. Re-create Features (Necessary to avoid KeyError)
    print("🔹 Re-engineering 165+ features...")
    df_feat = prepare_features(df, target_col="Weekly_Sales")
    df_feat = df_feat.dropna(subset=["lag_1"]).reset_index(drop=True)

    # 3. Categorical Encoding (Matches your train.py logic)
    target = "Weekly_Sales"
    feature_df = df_feat.drop(columns=[target, "Date", "IsHoliday"], errors='ignore')
    
    cat_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        feature_df = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)
    
    # Standardize column names for XGB/LGBM
    feature_df.columns = feature_df.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True).str.strip('_')

    # 4. Load Pre-trained Payload for Feature Alignment
    payload = joblib.load(MODEL_PATH)
    stack_model = payload["model"]
    feature_list = payload["features"]
    
    # Ensure X exactly matches the model's expected feature set
    X = feature_df.reindex(columns=feature_list, fill_value=0).astype("float32")
    y = df_feat[target]
    w = df_feat["holiday_wt"].values

    # 5. Execute 3-Fold Parallel CV
    # n_jobs=2 protects your 8GB RAM while speeding up the .fit() calls
    tscv = TimeSeriesSplit(n_splits=3)
    print(f"🔹 Running parallel training on {len(X):,} rows...")
    
    results = Parallel(n_jobs=2)(
        delayed(evaluate_fold)(i+1, t, v, X, y, w, stack_model) 
        for i, (t, v) in enumerate(tscv.split(X))
    )

    # 6. Reporting
    df_results = pd.DataFrame(results)
    mean_score = df_results["W-RMSE"].mean()
    std_score = df_results["W-RMSE"].std()

    print("\n--- Final CV Summary ---")
    print(df_results.to_string(index=False))
    print(f"\nMean W-RMSE: {mean_score:.4f}")
    print(f"Std Dev:     {std_score:.4f} (Stability Measure)")

    # 7. Visualization
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_results, x='Fold', y='W-RMSE', palette='coolwarm', hue='Fold', legend=False)
    plt.axhline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.2f}')
    plt.title("Model Performance Stability (Time-Aware CV)")
    plt.savefig(os.path.join(EVAL_DIR, "cv_stability_report.png"))
    
    df_results.to_csv(os.path.join(EVAL_DIR, "cv_metrics.csv"), index=False)
    print(f"\n✅ All results saved to {EVAL_DIR}")

if __name__ == "__main__":
    main()