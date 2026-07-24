# src/evaluate.py
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


# --- Import from your project ---
from src.features import prepare_features 
from src.config import PROC_DIR, MODELS_DIR

# --- Paths ---
DATA_PATH = os.path.join(PROC_DIR, "combined_weekly.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "ensemble_model.joblib")
EVAL_DIR = "evaluation"  # Directory to save plots and reports
os.makedirs(EVAL_DIR, exist_ok=True)


# ---------------- Metrics ---------------- #
def weighted_rmse(y_true, y_pred, w):
    """Custom metric for the Amazon dataset's holiday weighting."""
    return np.sqrt(np.sum(w * (y_true - y_pred) ** 2) / np.sum(w))

def time_series_cross_validation(
    model,
    X,
    y,
    w,
    n_splits=5
):
    """
    Performs time-aware cross-validation and returns a metrics DataFrame.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_results = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        w_val = w[val_idx]

        # Fit on past
        model.fit(X_train, y_train)

        # Predict future
        y_pred = model.predict(X_val)

        fold_metrics = {
            "Fold": fold,
            "MAE": mean_absolute_error(y_val, y_pred),
            "R2_Score": r2_score(y_val, y_pred),
            "Weighted_RMSE": weighted_rmse(
                y_val.values, y_pred, w_val
            )
        }

        cv_results.append(fold_metrics)

    df_cv = pd.DataFrame(cv_results)

    # Add summary rows
    summary = df_cv.drop(columns=["Fold"]).agg(["mean", "std"])
    summary["Fold"] = ["Mean", "Std"]

    df_cv = pd.concat([df_cv, summary], ignore_index=True)
    return df_cv



# --- NEW FUNCTION: Cross-Validation Diagram ---
def plot_time_aware_cross_validation(save_path):
    """Plots time-aware cross-validation (train-test split) diagram."""
    print(f"🔹 Plotting Time-Aware Cross-Validation Diagram to {save_path}...")

    train_start = 0
    train_end = 80   # Represents ~80% historical data
    test_start = 80
    test_end = 100   # Represents ~20% future data

    plt.figure(figsize=(12, 3))

    # Training period
    plt.barh(
        y=0,
        width=train_end - train_start,
        left=train_start,
        height=0.4,
        label="Training Period"
    )

    # Testing period
    plt.barh(
        y=0,
        width=test_end - test_start,
        left=test_start,
        height=0.4,
        label="Test Period"
    )

    # Text labels
    plt.text(train_end / 2, 0, "Historical Training Data",
             ha="center", va="center", color="white", fontsize=11)
    plt.text((test_start + test_end) / 2, 0, "Future Test Data",
             ha="center", va="center", color="white", fontsize=11)

    plt.yticks([])
    plt.xticks([0, 80, 100], ["2019", "2020", "2021"])
    plt.xlabel("Time", fontsize=12)
    plt.title("Time-Aware Cross-Validation Strategy", fontsize=14)
    plt.legend(loc="upper center", ncol=2, frameon=False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
# --- END OF NEW FUNCTION ---



def calculate_metrics(y_true, y_pred, w_test, model_name):
    """Calculates metrics for a given model."""
    return {
        "Model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2_Score": r2_score(y_true, y_pred),
        "Weighted_RMSE": weighted_rmse(y_true.values, y_pred, w_test)
    }


# ---------------- Plotting Functions ---------------- #
def plot_actual_vs_predicted(df_plot_agg, save_path):
    """Plots aggregated actual vs. predicted sales over time."""
    print(f"🔹 Plotting Actual vs. Predicted to {save_path}...")
    df_melted = df_plot_agg.melt('Date', var_name='Metric', value_name='Sales')

    plt.figure(figsize=(15, 7))
    sns.lineplot(data=df_melted, x='Date', y='Sales', hue='Metric', alpha=0.8)
    plt.title('Total Weekly Sales: Actual vs. Predicted (Test Set)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Weekly Sales', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(save_path)
    plt.close()


def plot_residuals_over_time(df_plot_agg, save_path):
    """Plots aggregated residuals over time."""
    print(f"🔹 Plotting Residuals to {save_path}...")
    df_plot_agg['Residual'] = df_plot_agg['Actual'] - df_plot_agg['Predicted']

    plt.figure(figsize=(15, 7))
    sns.lineplot(data=df_plot_agg, x='Date', y='Residual', color='red')
    plt.axhline(0, ls='--', color='black', alpha=0.7)
    plt.title('Total Residuals (Actual - Predicted) Over Time (Test Set)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Residual (Error)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(save_path)
    plt.close()


def plot_feature_importance(model, feature_list, model_name, save_path, top_n=20):
    """Plots top N feature importances for a given model."""
    print(f"🔹 Plotting {model_name} Feature Importance to {save_path}...")
    if not hasattr(model, 'feature_importances_'):
        print(f"⚠️ Warning: Model {model_name} does not have 'feature_importances_'. Skipping.")
        return

    importances = model.feature_importances_
    df_imp = pd.DataFrame({'feature': feature_list, 'importance': importances})
    df_imp = df_imp.sort_values('importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=df_imp, x='importance', y='feature',hue='feature',palette='viridis',legend=False)
    plt.title(f'{model_name} - Top {top_n} Feature Importances', fontsize=16)
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_stacker_importance(stack_model, save_path):
    """Plots the weights of the base models in the final stacker."""
    print(f"🔹 Plotting Stacker Model Weights to {save_path}...")

    base_model_names = [name for name, _ in stack_model.estimators]
    final_estimator_coefs = stack_model.final_estimator_.coef_
    base_model_coefs = final_estimator_coefs[:len(base_model_names)]

    df_stack_imp = pd.DataFrame({
        'Base Model': base_model_names,
        'Weight (Coefficient)': base_model_coefs
    })

    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_stack_imp, x='Base Model', y='Weight (Coefficient)', palette='cool')
    plt.title('Final Stacker (Ridge) Model Weights', fontsize=16)
    plt.xlabel('Base Model', fontsize=12)
    plt.ylabel('Coefficient Value (Trust)', fontsize=12)
    plt.axhline(0, ls='--', color='black', alpha=0.7)
    plt.savefig(save_path)
    plt.close()

# --- NEW FUNCTION ADDED ---
def plot_final_model_feature_importance(stack_model, feature_list, save_path, top_n=20):
    """Plots top N feature importances from the final linear model (Ridge)."""
    print(f"🔹 Plotting Final Model (Ridge) Feature Importance to {save_path}...")
    
    final_estimator = stack_model.final_estimator_
    
    if not hasattr(final_estimator, 'coef_'):
        print(f"⚠️ Warning: Final estimator {type(final_estimator)} does not have 'coef_'. Skipping.")
        return

    all_coefs = final_estimator.coef_
    n_base_models = len(stack_model.estimators)
    
    # Check if passthrough=True was used (it was in train.py)
    if len(all_coefs) > n_base_models:
        # Get coefficients for the *original* features, which come *after* the base model preds
        original_feature_coefs = all_coefs[n_base_models:]
        
        # Ensure lengths match
        if len(original_feature_coefs) != len(feature_list):
            print(f"⚠️ Warning: Coefficient count ({len(original_feature_coefs)}) does not match feature list ({len(feature_list)}). Passthrough might be off. Skipping.")
            return

        df_imp = pd.DataFrame({
            'feature': feature_list, 
            'importance': original_feature_coefs
        })
        
        # Use absolute value for magnitude
        df_imp['abs_importance'] = df_imp['importance'].abs()
        # Get top N by magnitude
        df_imp = df_imp.sort_values('abs_importance', ascending=False).head(top_n)
        
        # Sort by the actual coefficient value for plotting
        df_imp = df_imp.sort_values('importance', ascending=False)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=df_imp, x='importance', y='feature', hue='feature', palette='vlag', legend=False)
        plt.title(f'Final Model (Ridge) - Top {top_n} Feature Importances (by Magnitude)', fontsize=16)
        plt.xlabel('Coefficient (Importance)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.axvline(0, ls='--', color='black', alpha=0.7) # Add line at zero
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
    else:
        print(f"⚠️ Info: Final model only has coefficients for base models. Use 'plot_stacker_importance' instead.")
# --- END OF NEW FUNCTION ---


# ---------------- Main Evaluation ---------------- #
def main():
    print("🚀 Starting model evaluation...")

    # --- 1. Load and Prepare Data ---
    print("🔹 Loading processed data...")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"], dayfirst=True)
    target = "Weekly_Sales"

    print("🔹 Generating features (date parts, lags, rolling)...")
    df_feat = prepare_features(
        df,
        history_df=None,
        group_cols=["Store", "Dept"],
        target_col=target
    )
    df_feat = df_feat.dropna(subset=["lag_1"]).reset_index(drop=True)

    max_rows = 400_000
    if len(df_feat) > max_rows:
        df_feat = df_feat.sort_values("Date").tail(max_rows).reset_index(drop=True)

    drop_cols = [target, "Date", "IsHoliday"]
    feature_df = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns])
    y = df_feat[target].copy()
    w = df_feat["holiday_wt"].values

    cat_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        feature_df = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)

    X = feature_df.fillna(0).apply(pd.to_numeric, errors="coerce").fillna(0).astype("float32")
    X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True).str.strip('_')

    time_holdout_frac = 0.2
    ordered_idx = df_feat.index
    n = len(ordered_idx)
    cut = int(n * (1 - time_holdout_frac))
    train_idx = ordered_idx[:cut]
    test_idx = ordered_idx[cut:]

    X_test = X.loc[test_idx].reset_index(drop=True)
    y_test = y.loc[test_idx].reset_index(drop=True)
    w_test = w[test_idx]
    test_dates = df_feat.loc[test_idx, 'Date'].reset_index(drop=True)

    print(f"🔹 Loaded {len(X_test):,} test rows for evaluation.")

    # --- 2. Load Model ---
    print(f"🔹 Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")

    payload = joblib.load(MODEL_PATH)
    stack_model = payload["model"]
    feature_list = payload["features"]

    # Reorder X_test columns to match feature_list
    X_test = X_test[feature_list]
    X_test = X_test.copy()
    X_test.columns = feature_list


    # --- 3. Generate Predictions ---
    print("🔹 Generating predictions for all models...")
    rf_model = stack_model.named_estimators_['rf']
    xgb_model = stack_model.named_estimators_['xgb']
    lgb_model = stack_model.named_estimators_['lgb']

    preds = {
        "Final_Stack": stack_model.predict(X_test),
        "RandomForest": rf_model.predict(X_test),
        "XGBoost": xgb_model.predict(X_test),
        "LightGBM": lgb_model.predict(X_test)
    }

    # --- 4. Metrics ---
    print("🔹 Calculating metrics...")
    all_metrics = [calculate_metrics(y_test, preds[name], w_test, name) for name in preds]
    df_metrics = pd.DataFrame(all_metrics).set_index("Model")

    # Print cleanly even without tabulate
    print("\n--- Evaluation Report ---")
    print(df_metrics.round(4))
    report_path = os.path.join(EVAL_DIR, "evaluation_report.csv")
    df_metrics.to_csv(report_path)
    print(f"\n✅ Metrics report saved to: {report_path}")

    # --- 5. Align data for plots ---
    print("\n🔹 Generating evaluation plots...")
    print("Shapes -> Dates:", len(test_dates), "Actual:", len(y_test), "Preds:", len(preds["Final_Stack"]))

    min_len = min(len(y_test), len(preds["Final_Stack"]), len(test_dates))
    test_dates = test_dates.iloc[:min_len].reset_index(drop=True)
    y_test = y_test.iloc[:min_len].reset_index(drop=True)
    preds_final = preds["Final_Stack"][:min_len]

    

    df_plot = pd.DataFrame({
        "Date": test_dates,
        "Actual": y_test,
        "Predicted": preds_final
    })
    df_plot_agg = df_plot.groupby("Date").sum().reset_index()

    # --- 6. Plots ---
    plot_actual_vs_predicted(df_plot_agg, os.path.join(EVAL_DIR, "plot_actual_vs_predicted.png"))
    plot_residuals_over_time(df_plot_agg, os.path.join(EVAL_DIR, "plot_residuals_over_time.png"))
    plot_feature_importance(rf_model, feature_list, "RandomForest", os.path.join(EVAL_DIR, "plot_importance_rf.png"))
    plot_feature_importance(xgb_model, feature_list, "XGBoost", os.path.join(EVAL_DIR, "plot_importance_xgb.png"))
    plot_feature_importance(lgb_model, feature_list, "LightGBM", os.path.join(EVAL_DIR, "plot_importance_lgb.png"))
    plot_stacker_importance(stack_model, os.path.join(EVAL_DIR, "plot_stacker_weights.png"))
    
    # --- NEW PLOT ADDED ---
    plot_final_model_feature_importance(
        stack_model, 
        feature_list, 
        os.path.join(EVAL_DIR, "plot_importance_final_model.png")
    )

    

        # --- NEW CV DIAGRAM ---
    
    # --- END OF NEW CV DIAGRAM ---

    # --- END OF NEW PLOT ---

    print("\n🔹 Running Time-Series Cross-Validation...")

    cv_report = time_series_cross_validation(
        model=stack_model,
        X=X,
        y=y,
        w=w,
        n_splits=5
    )

    cv_path = os.path.join(EVAL_DIR, "cross_validation_report.csv")
    cv_report.to_csv(cv_path, index=False)

    print("\n--- Cross-Validation Report ---")
    print(cv_report.round(4))
    print(f"\n✅ CV report saved to: {cv_path}")


    print(f"\n✅ All plots saved to: {EVAL_DIR}")
    print("🏁 Evaluation complete.")


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    main()








