import numpy as np
import xgboost as xgb
import os
import joblib
from sklearn.model_selection import train_test_split

DATA_PATH = "preprocessing/processed_data"
MODEL_PATH = "models/saved_models"

os.makedirs(MODEL_PATH, exist_ok=True)

X_train = np.load(f"{DATA_PATH}/X_train.npy")
y_train = np.load(f"{DATA_PATH}/y_train.npy")
X_test = np.load(f"{DATA_PATH}/X_test.npy")

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

# Compute class weights
neg, pos = np.bincount(y_train)
scale_pos_weight = neg / pos

# XGBoost model
model = xgb.XGBClassifier(
    objective='binary:logistic',
    scale_pos_weight=scale_pos_weight,
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1
)

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)

# Save model
joblib.dump(model, f"{MODEL_PATH}/xgboost_model.pkl")

# Predict probabilities
P_xgb = model.predict_proba(X_test)[:, 1]
np.save(f"{MODEL_PATH}/xgb_probs.npy", P_xgb)

print("XGBoost training completed.")
