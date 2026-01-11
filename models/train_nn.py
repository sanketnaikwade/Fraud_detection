import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import os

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
total = neg + pos
pos_weight = torch.tensor(total / (2 * pos))

# Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# Model
model = nn.Sequential(
    nn.Linear(X_train.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters())

# DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Training
for epoch in range(10):
    model.train()
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X).squeeze()
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
    
    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_tensor).squeeze()
        val_loss = criterion(val_outputs, y_val_tensor)
    print(f"Epoch {epoch+1}/10, Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

# Save model
torch.save(model.state_dict(), f"{MODEL_PATH}/neural_network.pth")

# Predict probabilities
model.eval()
with torch.no_grad():
    P_nn = torch.sigmoid(model(X_test_tensor)).squeeze().numpy()
np.save(f"{MODEL_PATH}/nn_probs.npy", P_nn)

print("Neural Network training completed.")