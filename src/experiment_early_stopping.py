import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

RANDOM_SEED = 42
BATCH_SIZE  = 64
EPOCHS      = 200    # high epoch limit — early stopping will cut it short
torch.manual_seed(RANDOM_SEED)

# ── Load Data ─────────────────────────────────────────────────────────────────
X_train = torch.tensor(np.load("data/processed/X_train.npy"), dtype=torch.float32)
X_val   = torch.tensor(np.load("data/processed/X_val.npy"),   dtype=torch.float32)
X_test  = torch.tensor(np.load("data/processed/X_test.npy"),  dtype=torch.float32)
y_train = torch.tensor(np.load("data/processed/y_train.npy"), dtype=torch.long)
y_val   = torch.tensor(np.load("data/processed/y_val.npy"),   dtype=torch.long)
y_test  = torch.tensor(np.load("data/processed/y_test.npy"),  dtype=torch.long)

# ── Model ─────────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ── Train with Early Stopping ─────────────────────────────────────────────────
def train_early_stopping(patience):
    torch.manual_seed(RANDOM_SEED)
    model     = MLP(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_loss   = float("inf")
    best_weights    = None
    epochs_no_improve = 0
    stopped_at_epoch  = EPOCHS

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

        # Validation loss check
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        # Early stopping logic — Algorithm 7.1 from lecture
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_weights   = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            stopped_at_epoch = epoch
            break

    # Restore best weights
    model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        val_acc  = (model(X_val).argmax(1) == y_val).float().mean().item()
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  patience={patience:3d} | "
          f"Stopped at epoch: {stopped_at_epoch:4d} | "
          f"Val Acc: {val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc, stopped_at_epoch

# ── Run all patience values ───────────────────────────────────────────────────
patience_values = [5, 10, 20]

print("Early Stopping Experiment")
print("=" * 65)

results = {}
for p in patience_values:
    test_acc, stopped = train_early_stopping(p)
    results[p] = test_acc

# ── Find best and save ────────────────────────────────────────────────────────
best_patience = max(results, key=results.get)
best_test_acc = results[best_patience]

print(f"\nBest patience  : {best_patience}")
print(f"Best Test Acc  : {best_test_acc:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"early_stopping_best (patience={best_patience}): test_acc={best_test_acc:.4f}\n")
print("Saved to results/summary.txt")