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

# ── Model with Dropout ────────────────────────────────────────────────────────
class MLPDropout(nn.Module):
    def __init__(self, input_dim, drop_prob):
        super(MLPDropout, self).__init__()
        self.fc1     = nn.Linear(input_dim, 256)
        self.fc2     = nn.Linear(256, 128)
        self.fc3     = nn.Linear(128, 2)
        # Dropout layer — randomly zeros units during training
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)

# ── Train ─────────────────────────────────────────────────────────────────────
def train_dropout(drop_prob):
    torch.manual_seed(RANDOM_SEED)
    model     = MLPDropout(X_train.shape[1], drop_prob)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # IMPORTANT: model.train() enables dropout
        model.train()
        permutation = torch.randperm(X_train.size(0))

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_train[indices], y_train[indices]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # IMPORTANT: model.eval() disables dropout for validation
        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc

    # Final test accuracy — dropout automatically disabled in eval mode
    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  drop_prob={drop_prob:.1f} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc, best_val_acc

# ── Run all dropout rates ─────────────────────────────────────────────────────
drop_probs = [0.2, 0.5, 0.8]

print("Dropout Experiment")
print("=" * 55)
print("(drop_prob = probability of zeroing a unit)")

results = {}
for dp in drop_probs:
    test_acc, val_acc = train_dropout(dp)
    results[dp] = test_acc

# ── Find best and save ────────────────────────────────────────────────────────
best_dp       = max(results, key=results.get)
best_test_acc = results[best_dp]

print(f"\nBest drop_prob    : {best_dp}")
print(f"Best Test Acc     : {best_test_acc:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"dropout_best (p={best_dp}): test_acc={best_test_acc:.4f}\n")
print("Saved to results/summary.txt")