# ============================================================
# FRAUDLENS
# Intelligent Financial Fraud Detection & Model Monitoring
# MODEL 2: RANDOM FOREST
# ============================================================

import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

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

print("\nMODEL 2: RANDOM FOREST")


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

print("\n[1] Loading preprocessed dataset...")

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
# STEP 3: INITIALIZE RANDOM FOREST
# ============================================================

print("\n[2] Initializing Random Forest...")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=2
)

print("Random Forest initialized successfully!")


# ============================================================
# STEP 4: TRAIN MODEL
# ============================================================

print("\n[3] Training Random Forest model...")
print("Please wait. Training may take some time...")

model.fit(X_train, y_train)

print("\nRandom Forest training completed!")


# ============================================================
# STEP 5: PREDICTIONS
# ============================================================

print("\n[4] Generating predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions generated successfully!")


# ============================================================
# STEP 6: PERFORMANCE METRICS
# ============================================================

print("\n[5] Calculating performance metrics...")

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


# ============================================================
# STEP 7: DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("               RANDOM FOREST PERFORMANCE")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")


# ============================================================
# STEP 8: CONFUSION MATRIX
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
# STEP 9: CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("                CLASSIFICATION REPORT")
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
# STEP 10: SAVE TRAINED MODEL
# ============================================================

print("\n[6] Saving Random Forest model...")

model_file = os.path.join(
    MODEL_PATH,
    "random_forest.pkl"
)

joblib.dump(model, model_file)

print("Model saved:", model_file)


# ============================================================
# STEP 11: SAVE PREDICTIONS
# ============================================================

print("\n[7] Saving predictions...")

results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred,
    "Fraud_Probability": y_prob
})

prediction_file = os.path.join(
    DATA_PATH,
    "random_forest_predictions.csv"
)

results.to_csv(
    prediction_file,
    index=False
)

print("Predictions saved:", prediction_file)


# ============================================================
# STEP 12: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("              RANDOM FOREST SUMMARY")
print("=" * 60)

print("Total test transactions:", len(y_test))
print("Actual fraud transactions:", int((y_test == 1).sum()))
print("Predicted fraud transactions:", int((y_pred == 1).sum()))
print("Correctly detected frauds:", int(tp))
print("Missed fraud transactions:", int(fn))
print("False alarms:", int(fp))

print("\nModel:", model_file)
print("Predictions:", prediction_file)

print("\n" + "=" * 60)
print("          FRAUDLENS MODEL 2 COMPLETED")
print("=" * 60)