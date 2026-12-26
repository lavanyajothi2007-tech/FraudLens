import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"
RESULT_PATH = BASE_DIR / "results" / "shap"

RESULT_PATH.mkdir(parents=True, exist_ok=True)

# Load model
print("Loading XGBoost model...")
model = joblib.load(MODEL_PATH)

# Load test data
print("Loading test dataset...")
X_test = pd.read_csv(DATA_PATH)

# Select small sample
X_sample = X_test.sample(
    n=min(500, len(X_test)),
    random_state=42
)

print("Sample shape:", X_sample.shape)

# Create SHAP explainer
print("Creating SHAP explainer...")
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
print("Calculating SHAP values...")
shap_values = explainer(X_sample)

# Summary plot
print("Generating summary plot...")

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.savefig(
    RESULT_PATH / "shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Feature importance plot
print("Generating feature importance plot...")

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.savefig(
    RESULT_PATH / "shap_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Save numerical importance
importance_df = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean_Absolute_SHAP": abs(shap_values.values).mean(axis=0)
})

importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False,
    inplace=True
)

importance_df.to_csv(
    RESULT_PATH / "shap_feature_importance.csv",
    index=False
)

print("\n========== SHAP RESULTS ==========")
print(importance_df.head(10).to_string(index=False))
print("\nSHAP analysis completed successfully!")
print("Results saved in:", RESULT_PATH)
