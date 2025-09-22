import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import lightgbm as lgb
import joblib

# Seed for reproducibility
np.random.seed(42)

# Generate synthetic dataset
n_samples = 5000
data = pd.DataFrame({
    "amount": np.random.randint(50, 10000, n_samples),
    "country_mismatch": np.random.randint(0, 2, n_samples),
    "velocity_txn_1h": np.random.poisson(2, n_samples),
    "ip_risk_score": np.random.uniform(0, 1, n_samples),
    "device_reuse_count": np.random.randint(1, 20, n_samples),
    "time_of_day_night": np.random.randint(0, 2, n_samples),
    "avg_amount_diff": np.random.randint(-5000, 10000, n_samples),
    "linked_fraud_count": np.random.randint(0, 5, n_samples),
})

#print(data.head(10)
#first_3_values = data.iloc[:3, data.columns.get_loc('ip_risk_score')]
#print(first_3_values)
# Fraud label rule
data["fraud"] = (
    (data["amount"] > 4000) &
    (data["country_mismatch"] == 1) |
    (data["ip_risk_score"] > 0.8) |
    (data["device_reuse_count"] > 10) |
    (data["linked_fraud_count"] > 2)
).astype(int)

X = data.drop("fraud", axis=1)
y = data["fraud"]

# --------------------------
# 2. Train-test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --------------------------
# 3. Train LightGBM model
# --------------------------
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1,
    "scale_pos_weight": (len(y) - sum(y)) / sum(y)  # handle imbalance
}

model = lgb.train(
    params, 
    train_data, 
    valid_sets=[test_data], 
    num_boost_round=200, 
    callbacks=[lgb.early_stopping(stopping_rounds=30)])

# --------------------------
# 4. Evaluate
# --------------------------
y_pred = (model.predict(X_test) > 0.5).astype(int)
print(classification_report(y_test, y_pred))

# --------------------------
# 5. Save model
# --------------------------
#model.save_model("fraud_model.txt")
joblib.dump(model, "fraud_model.pkl")
print("Model saved to fraud_model.pkl")


# --------------------------
# 6. Test with a new transaction
# --------------------------
X_new = np.array([[
    5000,   # amount
    0,      # country_mismatch
    3,      # velocity_txn_1h
    0.7,    # ip_risk_score
    5,      # device_reuse_count
    1,      # time_of_day_night
    4200,   # avg_amount_diff
    2       # linked_fraud_count
]])

fraud_prob = model.predict(X_new)[0]

THRESHOLD_BLOCK = 0.8
THRESHOLD_REVIEW = 0.5

if fraud_prob >= THRESHOLD_BLOCK:
    decision = "BLOCK"
elif fraud_prob >= THRESHOLD_REVIEW:
    decision = "REVIEW"
else:
    decision = "APPROVE"

#print(f"Fraud probability: {fraud_prob:.3f} → Decision: {decision}")