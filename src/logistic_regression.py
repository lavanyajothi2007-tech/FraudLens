import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# FRAUDLENS - LOGISTIC REGRESSION
# ==========================================

print("\n========== FRAUDLENS ==========")
print("MODEL 1: LOGISTIC REGRESSION\n")


# STEP 1: LOAD TRAINING AND TESTING DATA

DATA_PATH = "data/processed"

X_train = pd.read_csv(f"{DATA_PATH}/X_train.csv")
X_test = pd.read_csv(f"{DATA_PATH}/X_test.csv")

y_train = pd.read_csv(f"{DATA_PATH}/y_train.csv").squeeze()
y_test = pd.read_csv(f"{DATA_PATH}/y_test.csv").squeeze()

print("STEP 1: DATA LOADED")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)


# STEP 2: INITIALIZE MODEL

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
    solver="lbfgs"
)

print("\nSTEP 2: MODEL INITIALIZED")


# STEP 3: TRAIN MODEL

print("\nSTEP 3: TRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")


# STEP 4: MAKE PREDICTIONS

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("\nSTEP 4: PREDICTIONS COMPLETED")


# STEP 5: MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

pr_auc = average_precision_score(y_test, y_prob)


# STEP 6: DISPLAY RESULTS

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")


# STEP 7: CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

print("\nTN:", cm[0][0])
print("FP:", cm[0][1])
print("FN:", cm[1][0])
print("TP:", cm[1][1])


# STEP 8: CLASSIFICATION REPORT

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)


# STEP 9: SAVE TRAINED MODEL

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/logistic_regression.pkl"
)

print("\nTrained model saved successfully!")


# STEP 10: SAVE PREDICTIONS

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Fraud_Probability": y_prob
})

results.to_csv(
    "data/processed/logistic_regression_predictions.csv",
    index=False
)

print("Predictions saved successfully!")

print("\n========== FRAUDLENS MODEL 1 COMPLETED ==========")