import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

RANDOM_SEED = 42
BATCH_SIZE  = 64
EPOCHS      = 200    # early stopping will cut this short
torch.manual_seed(RANDOM_SEED)

# ── Load Data ─────────────────────────────────────────────────────────────────
X_train = torch.tensor(np.load("data/processed/X_train.npy"), dtype=torch.float32)
X_val   = torch.tensor(np.load("data/processed/X_val.npy"),   dtype=torch.float32)
X_test  = torch.tensor(np.load("data/processed/X_test.npy"),  dtype=torch.float32)
y_train = torch.tensor(np.load("data/processed/y_train.npy"), dtype=torch.long)
y_val   = torch.tensor(np.load("data/processed/y_val.npy"),   dtype=torch.long)
y_test  = torch.tensor(np.load("data/processed/y_test.npy"),  dtype=torch.long)

# ── Combined Model ────────────────────────────────────────────────────────────
# Uses: BatchNorm + Dropout simultaneously
class MLPCombined(nn.Module):
    def __init__(self, input_dim):
        super(MLPCombined, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p=0.2)   # best from Step 7

    def forward(self, x):
        x = self.dropout(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        return self.fc3(x)

# ── Train Combined ────────────────────────────────────────────────────────────
def train_combined():
    torch.manual_seed(RANDOM_SEED)
    model     = MLPCombined(X_train.shape[1])

    # L2 weight decay (best alpha=0.001 from Step 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01,
                                weight_decay=0.001)

    # Label smoothing epsilon=0.0 was best so we use standard loss
    criterion = nn.CrossEntropyLoss()

    best_val_loss     = float("inf")
    best_weights      = None
    epochs_no_improve = 0
    patience          = 5       # best from Step 8
    stopped_at        = EPOCHS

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
            val_loss = criterion(model(X_val), y_val).item()
            val_acc  = (model(X_val).argmax(1) == y_val).float().mean().item()

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_weights   = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            stopped_at = epoch
            break

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()
        val_acc  = (model(X_val).argmax(1) == y_val).float().mean().item()

    return test_acc, val_acc, stopped_at

# ── Run ───────────────────────────────────────────────────────────────────────
print("Combined Best Configuration Experiment")
print("=" * 60)
print("Techniques running simultaneously:")
print("  L2 weight decay   : alpha=0.001")
print("  Dropout           : p=0.2")
print("  Batch Normalization: enabled")
print("  Early Stopping    : patience=5")
print("-" * 60)

test_acc, val_acc, stopped_at = train_combined()

print(f"\nStopped at epoch  : {stopped_at}")
print(f"Final Val Acc     : {val_acc:.4f}")
print(f"Final Test Acc    : {test_acc:.4f}")
print(f"\nBaseline was      : 0.8507")
print(f"Combined is       : {test_acc:.4f}")
print(f"Difference        : {(test_acc - 0.8507):+.4f}")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"combined_best: test_acc={test_acc:.4f}\n")
print("\nSaved to results/summary.txt")