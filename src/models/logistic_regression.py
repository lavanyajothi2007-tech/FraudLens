# ============================================================
# FRAUDLENS
# Intelligent Financial Fraud Detection System
# MODEL 1: LOGISTIC REGRESSION
# ============================================================

import os
import pandas as pd
import joblib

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


# ------------------------------------------------------------
# STEP 1: PROJECT CONFIGURATION
# ------------------------------------------------------------

DATA_PATH = "data/processed"
MODEL_PATH = "models"

os.makedirs(MODEL_PATH, exist_ok=True)

print("\n" + "=" * 55)
print("             FRAUDLENS")
print("       FINANCIAL FRAUD DETECTION")
print("=" * 55)

print("\nMODEL 1: LOGISTIC REGRESSION")


# ------------------------------------------------------------
# STEP 2: LOAD PREPROCESSED DATA
# ------------------------------------------------------------

print("\n[1] Loading preprocessed dataset...")

required_files = [
    "X_train.csv",
    "X_test.csv",
    "y_train.csv",
    "y_test.csv"
]

for file in required_files:
    file_path = os.path.join(DATA_PATH, file)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found. "
            "Run the preprocessing script first."
        )

X_train = pd.read_csv(
    os.path.join(DATA_PATH, "X_train.csv")
)

X_test = pd.read_csv(
    os.path.join(DATA_PATH, "X_test.csv")
)

y_train = pd.read_csv(
    os.path.join(DATA_PATH, "y_train.csv")
).squeeze()

y_test = pd.read_csv(
    os.path.join(DATA_PATH, "y_test.csv")
).squeeze()

print("Dataset loaded successfully!")

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ------------------------------------------------------------
# STEP 3: INITIALIZE LOGISTIC REGRESSION
# ------------------------------------------------------------

print("\n[2] Initializing Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
    solver="lbfgs"
)

print("Model initialized successfully!")


# ------------------------------------------------------------
# STEP 4: TRAIN THE MODEL
# ------------------------------------------------------------

print("\n[3] Training Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ------------------------------------------------------------
# STEP 5: MAKE PREDICTIONS
# ------------------------------------------------------------

print("\n[4] Making predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!")


# ------------------------------------------------------------
# STEP 6: EVALUATE MODEL PERFORMANCE
# ------------------------------------------------------------

print("\n[5] Evaluating model performance...")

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


# ------------------------------------------------------------
# STEP 7: DISPLAY PERFORMANCE METRICS
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("          MODEL PERFORMANCE")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")


# ------------------------------------------------------------
# STEP 8: CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 55)
print("          CONFUSION MATRIX")
print("=" * 55)

print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives  (TN):", tn)
print("False Positives (FP):", fp)
print("False Negatives (FN):", fn)
print("True Positives  (TP):", tp)


# ------------------------------------------------------------
# STEP 9: CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("          CLASSIFICATION REPORT")
print("=" * 55)

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)


# ------------------------------------------------------------
# STEP 10: SAVE TRAINED MODEL
# ------------------------------------------------------------

print("\n[6] Saving trained model...")

model_file = os.path.join(
    MODEL_PATH,
    "logistic_regression.pkl"
)

joblib.dump(model, model_file)

print("Model saved:", model_file)


# ------------------------------------------------------------
# STEP 11: SAVE PREDICTIONS
# ------------------------------------------------------------

print("\n[7] Saving predictions...")

results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred,
    "Fraud_Probability": y_prob
})

prediction_file = os.path.join(
    DATA_PATH,
    "logistic_regression_predictions.csv"
)

results.to_csv(
    prediction_file,
    index=False
)

print("Predictions saved:", prediction_file)


# ------------------------------------------------------------
# STEP 12: FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("       LOGISTIC REGRESSION SUMMARY")
print("=" * 55)

print("Total test transactions:", len(y_test))
print("Actual fraud transactions:", int((y_test == 1).sum()))
print("Predicted fraud transactions:", int((y_pred == 1).sum()))
print("Correctly detected frauds:", int(tp))
print("Missed fraud transactions:", int(fn))

print("\nModel file:", model_file)
print("Prediction file:", prediction_file)

print("\n" + "=" * 55)
print("       FRAUDLENS MODEL 1 COMPLETED")
print("=" * 55)