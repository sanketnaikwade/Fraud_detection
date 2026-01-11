import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

DATA_PATH = "preprocessing/processed_data"
ENSEMBLE_PATH = "ensemble/output"

y_test = np.load(f"{DATA_PATH}/y_test.npy")
final_risk = np.load(f"{ENSEMBLE_PATH}/final_risk.npy")

# Compute metrics
auc = roc_auc_score(y_test, final_risk)
precision = precision_score(y_test, (final_risk > 0.5).astype(int))
recall = recall_score(y_test, (final_risk > 0.5).astype(int))
f1 = f1_score(y_test, (final_risk > 0.5).astype(int))

print(f"AUC: {auc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("Evaluation completed.")
