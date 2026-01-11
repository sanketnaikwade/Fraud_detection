import numpy as np
import os

MODEL_PATH = "models/saved_models"
ENSEMBLE_PATH = "ensemble/output"

os.makedirs(ENSEMBLE_PATH, exist_ok=True)

# Load probabilities
P_nn = np.load(f"{MODEL_PATH}/nn_probs.npy")
P_xgb = np.load(f"{MODEL_PATH}/xgb_probs.npy")

# Sequential check: if XGBoost > 0.5 and NN > 0.5, then fraud
final_risk = np.where((P_xgb > 0.5) & (P_nn > 0.5), 1, 0)

# Print fraud transactions
fraud_indices = np.where(final_risk == 1)[0]
print(f"Number of fraud transactions detected: {len(fraud_indices)}")
if len(fraud_indices) > 0:
    print(f"Fraud transaction indices: {fraud_indices}")
else:
    print("No fraud transactions detected.")

# Save
np.save(f"{ENSEMBLE_PATH}/final_risk.npy", final_risk)

print("Ensemble risk aggregation completed.")
