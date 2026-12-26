# ============================================================
# FRAUDLENS
# MODEL PERFORMANCE COMPARISON
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

DATA_PATH = "data/processed"
RESULT_PATH = "results"

os.makedirs(RESULT_PATH, exist_ok=True)

print("\n" + "=" * 65)
print("                    FRAUDLENS")
print("              MODEL COMPARISON SYSTEM")
print("=" * 65)


# ============================================================
# STEP 2: LOAD MODEL PREDICTIONS
# ============================================================

print("\n[1] Loading model predictions...")

model_files = {
    "Logistic Regression": "logistic_regression_predictions.csv",
    "Random Forest": "random_forest_predictions.csv",
    "XGBoost": "xgboost_predictions.csv"
}

predictions = {}

for model_name, file_name in model_files.items():

    file_path = os.path.join(DATA_PATH, file_name)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Prediction file missing: {file_path}"
        )

    df = pd.read_csv(file_path)

    predictions[model_name] = df

    print(f"{model_name}: Loaded successfully")


# ============================================================
# STEP 3: VERIFY TEST DATA CONSISTENCY
# ============================================================

print("\n[2] Verifying test datasets...")

reference_actual = predictions["Logistic Regression"]["Actual"]

for model_name, df in predictions.items():

    if len(df) != len(reference_actual):
        raise ValueError(
            f"Different test sample count for {model_name}"
        )

    if not df["Actual"].reset_index(drop=True).equals(
        reference_actual.reset_index(drop=True)
    ):
        raise ValueError(
            f"Test labels differ for {model_name}"
        )

print("All models use the same test labels.")


# ============================================================
# STEP 4: CALCULATE METRICS
# ============================================================

print("\n[3] Calculating comparison metrics...")

results = []

for model_name, df in predictions.items():

    y_true = df["Actual"]
    y_pred = df["Predicted"]
    y_prob = df["Fraud_Probability"]

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_true, y_prob)

    pr_auc = average_precision_score(y_true, y_prob)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred
    ).ravel()

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1,

        "ROC_AUC": roc_auc,

        "PR_AUC": pr_auc,

        "True_Negatives": tn,

        "False_Positives": fp,

        "False_Negatives": fn,

        "True_Positives": tp

    })


# ============================================================
# STEP 5: CREATE COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="PR_AUC",
    ascending=False
)

print("\n" + "=" * 90)
print("                    MODEL COMPARISON RESULTS")
print("=" * 90)

print(
    comparison.round(4).to_string(index=False)
)


# ============================================================
# STEP 6: SAVE RESULTS
# ============================================================

comparison_file = os.path.join(
    RESULT_PATH,
    "model_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)

print("\nComparison saved:", comparison_file)


# ============================================================
# STEP 7: GENERATE PERFORMANCE CHART
# ============================================================

print("\n[4] Generating performance chart...")

metrics = [
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "PR_AUC"
]

chart_data = comparison.set_index("Model")[metrics]

ax = chart_data.plot(
    kind="bar",
    figsize=(12, 7)
)

ax.set_title("FraudLens - Model Performance Comparison")

ax.set_ylabel("Score")

ax.set_xlabel("Machine Learning Models")

ax.set_ylim(0, 1.05)

ax.legend(
    title="Evaluation Metrics",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=0)

plt.tight_layout()

chart_file = os.path.join(
    RESULT_PATH,
    "model_performance_comparison.png"
)

plt.savefig(chart_file, dpi=300)

plt.show()

print("Chart saved:", chart_file)


# ============================================================
# STEP 8: IDENTIFY TOP MODEL
# ============================================================

best_model = comparison.iloc[0]["Model"]

print("\n" + "=" * 65)

print("MODEL WITH HIGHEST PR-AUC:", best_model)

print("=" * 65)

print("\nFRAUDLENS MODEL COMPARISON COMPLETED!")