# ============================================================
# FRAUDLENS
# Intelligent Financial Fraud Detection & Model Monitoring
# MODEL 3: XGBOOST CLASSIFIER
# ============================================================

import os
import pandas as pd
import joblib

from xgboost import XGBClassifier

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


# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

DATA_PATH = "data/processed"
MODEL_PATH = "models"

os.makedirs(MODEL_PATH, exist_ok=True)

print("\n" + "=" * 60)
print("                    FRAUDLENS")
print("              FINANCIAL FRAUD DETECTION")
print("=" * 60)

print("\nMODEL 3: XGBOOST CLASSIFIER")


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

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
            "Run preprocessing first."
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

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())


# ============================================================
# STEP 3: HANDLE CLASS IMBALANCE
# ============================================================

print("\n[2] Calculating class imbalance...")

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("Genuine transactions:", negative_count)
print("Fraud transactions:", positive_count)

print("Scale positive weight:", round(scale_pos_weight, 2))


# ============================================================
# STEP 4: INITIALIZE XGBOOST
# ============================================================

print("\n[3] Initializing XGBoost...")

model = XGBClassifier(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    scale_pos_weight=scale_pos_weight,

    objective="binary:logistic",

    eval_metric="aucpr",

    random_state=42,

    n_jobs=2,

    tree_method="hist",

    reg_lambda=1.0
)

print("XGBoost initialized successfully!")


# ============================================================
# STEP 5: TRAIN MODEL
# ============================================================

print("\n[4] Training XGBoost model...")

print("Please wait. Training may take some time...")

model.fit(X_train, y_train, verbose=False)

print("\nXGBoost training completed!")


# ============================================================
# STEP 6: GENERATE PREDICTIONS
# ============================================================

print("\n[5] Generating predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions generated successfully!")


# ============================================================
# STEP 7: CALCULATE PERFORMANCE METRICS
# ============================================================

print("\n[6] Calculating performance metrics...")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

pr_auc = average_precision_score(y_test, y_prob)


# ============================================================
# STEP 8: DISPLAY PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("                 XGBOOST PERFORMANCE")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")


# ============================================================
# STEP 9: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 60)
print("                  CONFUSION MATRIX")
print("=" * 60)

print(cm)

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# ============================================================
# STEP 10: CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("               CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)


# ============================================================
# STEP 11: SAVE TRAINED MODEL
# ============================================================

print("\n[7] Saving XGBoost model...")

model_file = os.path.join(
    MODEL_PATH,
    "xgboost_model.pkl"
)

joblib.dump(model, model_file)

print("Model saved:", model_file)


# ============================================================
# STEP 12: SAVE PREDICTIONS
# ============================================================

print("\n[8] Saving predictions...")

results = pd.DataFrame({

    "Actual": y_test.to_numpy(),

    "Predicted": y_pred,

    "Fraud_Probability": y_prob

})

prediction_file = os.path.join(
    DATA_PATH,
    "xgboost_predictions.csv"
)

results.to_csv(
    prediction_file,
    index=False
)

print("Predictions saved:", prediction_file)


# ============================================================
# STEP 13: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("                 XGBOOST SUMMARY")
print("=" * 60)

print("Total test transactions:", len(y_test))

print(
    "Actual fraud transactions:",
    int((y_test == 1).sum())
)

print(
    "Predicted fraud transactions:",
    int((y_pred == 1).sum())
)

print("Correctly detected frauds:", int(tp))

print("Missed fraud transactions:", int(fn))

print("False alarms:", int(fp))

print("\nModel:", model_file)

print("Predictions:", prediction_file)

print("\n" + "=" * 60)
print("          FRAUDLENS MODEL 3 COMPLETED")
print("=" * 60)