import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# FRAUDLENS - INDIVIDUAL SHAP EXPLAINABILITY
# =====================================================

print("\n========================================")
print(" FRAUDLENS - INDIVIDUAL SHAP EXPLAINER")
print("========================================\n")

# Project paths
MODEL_PATH = "models/xgboost_model.pkl"
X_TEST_PATH = "data/processed/X_test.csv"
Y_TEST_PATH = "data/processed/y_test.csv"

OUTPUT_DIR = "results/shap/individual"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# 1. LOAD TRAINED MODEL
# =====================================================

print("[1/5] Loading trained XGBoost model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# =====================================================
# 2. LOAD TEST DATA
# =====================================================

print("\n[2/5] Loading test dataset...")

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH).squeeze()

print("Test data loaded!")
print("Test shape:", X_test.shape)

# =====================================================
# 3. SELECT ONE FRAUD TRANSACTION
# =====================================================

print("\n[3/5] Selecting a transaction...")

fraud_indices = y_test[y_test == 1].index

if len(fraud_indices) > 0:

    selected_index = fraud_indices[0]

else:

    selected_index = 0

sample = X_test.loc[[selected_index]]

actual_class = int(y_test.loc[selected_index])

print("Selected transaction:", selected_index)
print("Actual class:", actual_class)

# =====================================================
# 4. GENERATE SHAP EXPLANATION
# =====================================================

print("\n[4/5] Calculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_explanation = explainer(sample)

# Extract individual explanation
individual_explanation = shap_explanation[0]

shap_values = individual_explanation.values

base_value = individual_explanation.base_values

if hasattr(base_value, "item"):
    base_value = base_value.item()

prediction_probability = model.predict_proba(sample)[0][1]

prediction = int(model.predict(sample)[0])

print("SHAP values generated successfully!")

print("\nActual class:", actual_class)

print(
    "Predicted class:",
    prediction
)

print(
    "Fraud probability:",
    f"{prediction_probability * 100:.4f}%"
)

# =====================================================
# 5. SAVE INDIVIDUAL SHAP RESULTS
# =====================================================

print("\n[5/5] Saving explanation results...")

explanation_df = pd.DataFrame(
    {
        "Feature": sample.columns,
        "Feature_Value": sample.iloc[0].values,
        "SHAP_Value": shap_values
    }
)

explanation_df["Contribution"] = explanation_df[
    "SHAP_Value"
].apply(
    lambda value:
    "Increases fraud score"
    if value > 0
    else "Decreases fraud score"
    if value < 0
    else "No contribution"
)

explanation_df["Absolute_SHAP"] = (
    explanation_df["SHAP_Value"].abs()
)

explanation_df = explanation_df.sort_values(
    "Absolute_SHAP",
    ascending=False
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "individual_shap_explanation.csv"
)

explanation_df.to_csv(
    csv_path,
    index=False
)

# =====================================================
# GENERATE WATERFALL VISUALIZATION
# =====================================================

plt.figure(figsize=(12, 8))

shap.plots.waterfall(
    individual_explanation,
    max_display=15,
    show=False
)

plt.title(
    "FraudLens - Individual Transaction SHAP Explanation",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "individual_shap_waterfall.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# FINAL REPORT
# =====================================================

print("\n========================================")
print(" INDIVIDUAL SHAP ANALYSIS COMPLETED")
print("========================================")

print("\nActual class:", actual_class)

print(
    "Predicted class:",
    "FRAUD" if prediction == 1 else "GENUINE"
)

print(
    "Fraud probability:",
    f"{prediction_probability * 100:.4f}%"
)

print("\nTop contributing features:")

print(
    explanation_df[
        [
            "Feature",
            "SHAP_Value",
            "Contribution"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved files:")

print(csv_path)
print(plot_path)

print("\nSUCCESS: Individual SHAP explanation generated!")