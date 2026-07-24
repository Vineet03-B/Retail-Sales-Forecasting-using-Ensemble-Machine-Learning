# src/train.py
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from src.features import prepare_features  # <-- Uses centralized feature logic

# Paths
DATA_PATH = os.path.join("data", "processed", "combined_weekly.csv")
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def weighted_rmse(y_true, y_pred, w):
    """Custom metric for the Amazon dataset's holiday weighting."""
    return np.sqrt(np.sum(w * (y_true - y_pred) ** 2) / np.sum(w))


def train(max_rows: int = 400_000, time_holdout_frac: float = 0.2):
    """
    Loads processed data, generates features, trains, and saves a stacking ensemble.
    """
    print("🔹 Loading processed data...")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"], dayfirst=True)

    target = "Weekly_Sales"
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {DATA_PATH}")

    # --- Feature Generation ---
    print("🔹 Generating features (date parts, lags, rolling)...")
    df_feat = prepare_features(
        df,
        history_df=None,  # None = calculate features on the whole df
        group_cols=["Store", "Dept"],
        target_col=target
    )

    # Drop rows without lag_1 (cold start)
    df_feat = df_feat.dropna(subset=["lag_1"]).reset_index(drop=True)

    # --- Downsampling (preserve time order) ---
    if len(df_feat) > max_rows:
        print(f"⚠️ Downsampling to {max_rows:,} *most recent* rows for training...")
        df_feat = df_feat.sort_values("Date").tail(max_rows).reset_index(drop=True)
    else:
        print(f"🔹 Using all {len(df_feat):,} available rows for training.")

    # --- Prepare X, y, w ---
    drop_cols = [target, "Date"]
    if "IsHoliday" in df_feat.columns:
        drop_cols.append("IsHoliday")  # Use 'holiday_wt' instead

    feature_df = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns])
    y = df_feat[target].copy()
    w = df_feat["holiday_wt"].values  # Weights for evaluation

    # One-hot encode categorical columns
    cat_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        print("🔹 One-hot encoding categorical columns:", cat_cols)
        feature_df = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)

    # --- Finalize feature matrix ---
    X = feature_df.fillna(0).apply(pd.to_numeric, errors="coerce").fillna(0).astype("float32")

    # ✅ Clean column names for LightGBM & XGBoost
    X.columns = (
        X.columns
        .str.replace('[^A-Za-z0-9_]+', '_', regex=True)
        .str.strip('_')
    )

    feature_list = X.columns.tolist()
    print(f"✅ Final feature matrix: {X.shape} (features: {len(feature_list)})")
    print("🔹 Example cleaned feature names:", feature_list[:10])

    # --- Time-Based Holdout Split ---
    ordered_idx = df_feat.index
    n = len(ordered_idx)
    cut = int(n * (1 - time_holdout_frac))
    train_idx = ordered_idx[:cut]
    test_idx = ordered_idx[cut:]

    X_train = X.loc[train_idx].reset_index(drop=True)
    X_test = X.loc[test_idx].reset_index(drop=True)
    y_train = y.loc[train_idx].reset_index(drop=True)
    y_test = y.loc[test_idx].reset_index(drop=True)
    w_test = w[test_idx]

    print(f"🔹 Time split -> {len(X_train):,} train rows, {len(X_test):,} test rows")

    # --- Define Base Estimators ---
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=1
    )
    xgb = XGBRegressor(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=0
    )
    lgb = LGBMRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=-1,force_row_wise=True,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1
    )

    # --- Define Stacking Ensemble ---
    meta = Ridge(alpha=1.0)
    stack = StackingRegressor(
        estimators=[("rf", rf), ("xgb", xgb), ("lgb", lgb)],
        final_estimator=meta,
        passthrough=True,
        n_jobs=1
    )

    print("🚀 Training stacking ensemble (this will fit base learners internally)...")
    stack.fit(X_train, y_train)

    # --- Evaluate on Holdout Set ---
    preds = stack.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    wrmse = weighted_rmse(y_test.values, preds, w_test)

    print("-" * 30)
    print("🏁 Evaluation Metrics 🏁")
    print(f"🔹 MAE (Mean Absolute Error): {mae:.2f}")
    print(f"🔹 R² Score: {r2:.4f}")
    print(f"🔹 Weighted RMSE (Competition): {wrmse:.2f}")
    print("-" * 30)

    # --- Save Model ---
    model_payload = {"model": stack, "features": feature_list}
    save_path = os.path.join(MODELS_DIR, "ensemble_model.joblib")
    joblib.dump(model_payload, save_path)
    print(f"💾 Ensemble model + features saved to: {save_path}")

    # --- Save Report ---
    rep = {
        "mae": mae,
        "r2": r2,
        "wrmse": wrmse,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": len(feature_list)
    }
    pd.DataFrame([rep]).to_csv(os.path.join(MODELS_DIR, "train_report.csv"), index=False)
    print("🔹 Example feature names (first 40):", feature_list[:40])


if __name__ == "__main__":
    train(max_rows=400_000)
