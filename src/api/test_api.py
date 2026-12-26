import pandas as pd
import json
import urllib.request
import urllib.error

from sklearn.model_selection import train_test_split


# ==========================================
# 1. CONFIGURATION
# ==========================================

RAW_DATA_PATH = "data/raw/creditcard.csv"
PREDICTIONS_PATH = "data/processed/xgboost_predictions.csv"

API_URL = "http://127.0.0.1:8000/predict"

FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


# ==========================================
# 2. LOAD ORIGINAL DATASET
# ==========================================

print("\nLoading original dataset...")

df = pd.read_csv(RAW_DATA_PATH)

print("Original dataset shape:", df.shape)


# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates()

print("Dataset after duplicate removal:", df.shape)


# ==========================================
# 4. RECREATE ORIGINAL TRAIN-TEST SPLIT
# ==========================================

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Test dataset shape:", X_test.shape)


# ==========================================
# 5. RETRIEVE FIRST ORIGINAL TEST TRANSACTION
# ==========================================

transaction = X_test.iloc[0]

actual_class = int(y_test.iloc[0])

request_data = {
    "features": {
        feature: float(transaction[feature])
        for feature in FEATURE_COLUMNS
    }
}


# ==========================================
# 6. LOAD SAVED MODEL PREDICTION
# ==========================================

predictions = pd.read_csv(PREDICTIONS_PATH)

expected_prediction = int(
    predictions.iloc[0]["Predicted"]
)

expected_probability = float(
    predictions.iloc[0]["Fraud_Probability"]
)


# ==========================================
# 7. DISPLAY TEST TRANSACTION
# ==========================================

print("\n========== TEST TRANSACTION ==========")

print("Actual class:", actual_class)

print("Expected prediction:", expected_prediction)

print("Expected fraud probability:", expected_probability)


# ==========================================
# 8. SEND REQUEST TO FASTAPI
# ==========================================

print("\nSending transaction to FraudLens API...")

payload = json.dumps(request_data).encode("utf-8")

request = urllib.request.Request(
    API_URL,
    data=payload,
    headers={
        "Content-Type": "application/json",
        "Accept": "application/json"
    },
    method="POST"
)

try:

    with urllib.request.urlopen(request) as response:

        api_result = json.loads(
            response.read().decode("utf-8")
        )

        print("\n========== API RESPONSE ==========")

        print(json.dumps(api_result, indent=4))


# ==========================================
# 9. COMPARE API AND MODEL RESULTS
# ==========================================

    print("\n========== VERIFICATION ==========")

    api_prediction = int(api_result["prediction"])

    api_probability = float(
        api_result["fraud_probability"]
    )

    print("Expected prediction:", expected_prediction)

    print("API prediction:", api_prediction)

    print("Expected probability:", expected_probability)

    print("API probability:", api_probability)

    prediction_match = (
        api_prediction == expected_prediction
    )

    probability_match = abs(
        api_probability - expected_probability
    ) < 0.00001

    print("\nPrediction match:", prediction_match)

    print("Probability match:", probability_match)

    if prediction_match and probability_match:

        print("\nSUCCESS: API matches the trained XGBoost model!")

    else:

        print("\nWARNING: API and saved prediction do not match.")

except urllib.error.HTTPError as error:

    print("HTTP Error:", error.code)
    print(error.read().decode("utf-8"))

except urllib.error.URLError as error:

    print("API connection failed:", error.reason)