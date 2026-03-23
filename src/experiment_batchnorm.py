import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

RANDOM_SEED = 42
BATCH_SIZE  = 64
EPOCHS      = 50
torch.manual_seed(RANDOM_SEED)

# ── Load Data ─────────────────────────────────────────────────────────────────
X_train = torch.tensor(np.load("data/processed/X_train.npy"), dtype=torch.float32)
X_val   = torch.tensor(np.load("data/processed/X_val.npy"),   dtype=torch.float32)
X_test  = torch.tensor(np.load("data/processed/X_test.npy"),  dtype=torch.float32)
y_train = torch.tensor(np.load("data/processed/y_train.npy"), dtype=torch.long)
y_val   = torch.tensor(np.load("data/processed/y_val.npy"),   dtype=torch.long)
y_test  = torch.tensor(np.load("data/processed/y_test.npy"),  dtype=torch.long)

# ── Model WITHOUT Batch Normalization (reference) ─────────────────────────────
class MLPNoBN(nn.Module):
    def __init__(self, input_dim):
        super(MLPNoBN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ── Model WITH Batch Normalization ────────────────────────────────────────────
class MLPBatchNorm(nn.Module):
    def __init__(self, input_dim):
        super(MLPBatchNorm, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)   # normalizes after fc1
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)   # normalizes after fc2
        self.fc3 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        return self.fc3(x)

# ── Train ─────────────────────────────────────────────────────────────────────
def train_model(model, label):
    torch.manual_seed(RANDOM_SEED)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    epoch_10_acc = 0.0   # track early convergence speed

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(X_train.size(0))

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_train[indices], y_train[indices]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            if epoch == 10:
                epoch_10_acc = val_acc

    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  {label:<25} | "
          f"Val Acc @ Epoch 10: {epoch_10_acc:.4f} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc

# ── Run both models ───────────────────────────────────────────────────────────
print("Batch Normalization Experiment")
print("=" * 75)

input_dim = X_train.shape[1]

test_no_bn = train_model(MLPNoBN(input_dim),      "Without BatchNorm")
test_bn    = train_model(MLPBatchNorm(input_dim),  "With BatchNorm")

print(f"\nImprovement from BatchNorm: {(test_bn - test_no_bn):+.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"batch_normalization: test_acc={test_bn:.4f}\n")
print("Saved to results/summary.txt")