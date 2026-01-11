import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

DATA_PATH = "data/bank_transactions_data_2.csv"
OUTPUT_PATH = "preprocessing/processed_data"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Keep existing fraud labels from CSV (realistic 7% fraud based on risk factors)
# The CSV already contains intelligent fraud patterns, no need to generate random labels
if 'is_fraud' not in df.columns:
    raise ValueError("Error: 'is_fraud' column not found in CSV! Please ensure the dataset has fraud labels.")

print(f"Loaded {len(df):,} transactions with {df['is_fraud'].sum():,} fraud cases ({df['is_fraud'].mean()*100:.2f}% fraud rate)")

# Drop identifiers and timestamp
df = df.drop(columns=["TransactionID", "AccountID", "TransactionDate", "DeviceID", "IP Address", "MerchantID", "PreviousTransactionDate"])

# Encode categorical columns
categorical_cols = ["TransactionType", "Location", "Channel", "CustomerOccupation"]
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Save encoders
joblib.dump(label_encoders, f"{OUTPUT_PATH}/label_encoders.pkl")

# Separate features & target
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, f"{OUTPUT_PATH}/scaler.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# Save arrays
np.save(f"{OUTPUT_PATH}/X_train.npy", X_train)
np.save(f"{OUTPUT_PATH}/X_test.npy", X_test)
np.save(f"{OUTPUT_PATH}/y_train.npy", y_train)
np.save(f"{OUTPUT_PATH}/y_test.npy", y_test)

print("Preprocessing completed successfully.")
