from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# --------------------------
# 1. Load trained model
# --------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "fraud_model.pkl"))

print("Loading model from:", MODEL_PATH)  # Debugging
model = joblib.load(MODEL_PATH)

# --------------------------
# 2. Feature List (must match training order)
# --------------------------
feature_list = [
    "amount",
    "country_mismatch",
    "velocity_txn_1h",
    "ip_risk_score",
    "device_reuse_count",
    "time_of_day_night",
    "avg_amount_diff",
    "linked_fraud_count"
]

# --------------------------
# 3. FastAPI app
# --------------------------
app = FastAPI()

# Request schema
class Transaction(BaseModel):
    transaction_id: str
    amount: float
    country_mismatch: int
    velocity_txn_1h: int
    ip_risk_score: float
    device_reuse_count: int
    time_of_day_night: int
    avg_amount_diff: float
    linked_fraud_count: int

# Response schema
class FraudResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    decision: str

# --------------------------
# 4. Endpoint
# --------------------------
@app.post("/fraud/score", response_model=FraudResponse)
def score_transaction(txn: Transaction):
    try:
        # Convert input to DataFrame
        X_new = pd.DataFrame(
            [[getattr(txn, f) for f in feature_list]],
            columns=feature_list
        )

        # Predict fraud probability
        fraud_prob = float(model.predict(X_new)[0])

        # Apply thresholds
        THRESHOLD_BLOCK = 0.8
        THRESHOLD_REVIEW = 0.5

        if fraud_prob >= THRESHOLD_BLOCK:
            decision = "BLOCK"
        elif fraud_prob >= THRESHOLD_REVIEW:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        return FraudResponse(
            transaction_id=txn.transaction_id,
            fraud_score=round(fraud_prob, 4),
            decision=decision
        )

    except Exception as e:
        # Debug log
        print("Error during prediction:", str(e))
        raise e