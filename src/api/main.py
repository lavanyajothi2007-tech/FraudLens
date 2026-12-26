from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict
import pandas as pd
import joblib
import os


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="FraudLens API",
    description="Intelligent Financial Fraud Detection & Model Monitoring System",
    version="1.0.0"
)


# ==========================================
# 2. DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "xgboost_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "data", "processed", "scaler.pkl"
)

SCALE_COLUMNS_PATH = os.path.join(
    BASE_DIR, "data", "processed", "scale_columns.pkl"
)


# ==========================================
# 3. LOAD TRAINED MODEL AND PREPROCESSOR
# ==========================================

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
scale_columns = joblib.load(SCALE_COLUMNS_PATH)


# ==========================================
# 4. DEFINE INPUT FEATURES
# ==========================================

FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


# ==========================================
# 5. DEFINE REQUEST SCHEMA
# ==========================================

class TransactionRequest(BaseModel):

    features: Dict[str, float]


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "project": "FraudLens",
        "status": "Online",
        "message": "Financial Fraud Detection API is running"
    }


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "XGBoost",
        "model_loaded": model is not None
    }


# ==========================================
# 8. FRAUD PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict_transaction(request: TransactionRequest):

    try:

        transaction = request.features

        missing_features = [
            feature
            for feature in FEATURE_COLUMNS
            if feature not in transaction
        ]

        extra_features = [
            feature
            for feature in transaction
            if feature not in FEATURE_COLUMNS
        ]

        if missing_features or extra_features:

            raise HTTPException(
                status_code=400,
                detail={
                    "missing_features": missing_features,
                    "extra_features": extra_features
                }
            )

        # Arrange features in training order
        input_data = pd.DataFrame(
            [transaction],
            columns=FEATURE_COLUMNS
        )

        # Apply the same scaling used during training
        input_data[scale_columns] = scaler.transform(
            input_data[scale_columns]
        )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        # Calculate fraud probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": prediction,
            "prediction_label": (
                "Fraudulent" if prediction == 1 else "Genuine"
            ),
            "fraud_probability": round(probability, 6),
            "risk_percentage": round(probability * 100, 2)
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )