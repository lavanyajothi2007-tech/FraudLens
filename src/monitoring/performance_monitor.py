# ==========================================
# FRAUDLENS - MODEL PERFORMANCE MONITORING
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    BASE_DIR / "data" / "processed" / "xgboost_predictions.csv"
)

RESULT_PATH = BASE_DIR / "results" / "monitoring"

RESULT_PATH.mkdir(parents=True, exist_ok=True)

# Load predictions
print("\nLoading XGBoost predictions...")

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(PREDICTION_PATH)

data = pd.read_csv(PREDICTION_PATH)

required_columns = [
    "Actual",
    "Predicted",
    "Fraud_Probability"
]

if not all(column in data.columns for column in required_columns):
    raise ValueError("Required prediction columns are missing!")

print("Dataset shape:", data.shape)

# Extract values
y_true = data["Actual"]
y_pred = data["Predicted"]
y_probability = data["Fraud_Probability"]

# Validate values
if data[required_columns].isnull().any().any():
    raise ValueError("Missing values found in prediction data!")

if not set(y_true.unique()).issubset({0, 1}):
    raise ValueError("Actual labels must be 0 or 1!")

if not set(y_pred.unique()).issubset({0, 1}):
    raise ValueError("Predicted labels must be 0 or 1!")

if not y_probability.between(0, 1).all():
    raise ValueError("Fraud probabilities must be between 0 and 1!")

# Calculate performance metrics
print("\nCalculating performance metrics...")

metrics = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Precision": precision_score(y_true, y_pred, zero_division=0),
    "Recall": recall_score(y_true, y_pred, zero_division=0),
    "F1_Score": f1_score(y_true, y_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(y_true, y_probability),
    "PR_AUC": average_precision_score(y_true, y_probability)
}

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

# Display results
print("\n========== FRAUDLENS PERFORMANCE REPORT ==========")

print("Total transactions:", len(data))
print("Actual fraud:", int(y_true.sum()))
print("Predicted fraud:", int(y_pred.sum()))

print("\nPerformance Metrics:")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Save metrics
metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

metrics_path = RESULT_PATH / "performance_report.csv"

metrics_df.to_csv(metrics_path, index=False)

# Save confusion matrix
confusion_df = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual Genuine", "Actual Fraud"],
    columns=["Predicted Genuine", "Predicted Fraud"]
)

confusion_path = RESULT_PATH / "confusion_matrix.csv"

confusion_df.to_csv(confusion_path)

# Final output
print("\n========== MONITORING COMPLETED ==========")

print("Performance report:", metrics_path)
print("Confusion matrix:", confusion_path)

print("\nModel performance monitoring completed successfully!")