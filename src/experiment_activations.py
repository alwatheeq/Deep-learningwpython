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

INPUT_DIM = X_train.shape[1]

# ── Flexible MLP with configurable activation ─────────────────────────────────
class MLPActivation(nn.Module):
    def __init__(self, input_dim, activation_fn):
        super(MLPActivation, self).__init__()
        self.fc1        = nn.Linear(input_dim, 256)
        self.fc2        = nn.Linear(256, 128)
        self.fc3        = nn.Linear(128, 2)
        self.activation = activation_fn

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return self.fc3(x)

# ── Train ─────────────────────────────────────────────────────────────────────
def train_activation(activation_fn, label):
    torch.manual_seed(RANDOM_SEED)
    model     = MLPActivation(INPUT_DIM, activation_fn)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    epoch_5_acc  = 0.0    # early convergence check

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(X_train.size(0))

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_train[indices], y_train[indices]
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            if epoch == 5:
                epoch_5_acc = val_acc

    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  {label:<12} | "
          f"Val Acc @ Epoch 5: {epoch_5_acc:.4f} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc

# ── Activation functions to compare ──────────────────────────────────────────
activations = [
    (nn.ReLU(),       "ReLU"),        # default — piecewise linear, no vanishing
    (nn.Tanh(),       "Tanh"),        # zero-centered, saturates at extremes
    (nn.Sigmoid(),    "Sigmoid"),     # not zero-centered, saturates, vanishing gradient
    (nn.LeakyReLU(),  "Leaky ReLU"),  # fixes dying ReLU problem
    (nn.ELU(),        "ELU"),         # smooth version of ReLU
]

print("Activation Function Comparison")
print("=" * 72)

results = {}
for fn, label in activations:
    test_acc      = train_activation(fn, label)
    results[label] = test_acc

# ── Summary ───────────────────────────────────────────────────────────────────
best_label    = max(results, key=results.get)
best_test_acc = results[best_label]

print(f"\nBest activation : {best_label}")
print(f"Best Test Acc   : {best_test_acc:.4f}")
print(f"\nKey observation : Check Val Acc @ Epoch 5 column")
print(f"                  ReLU variants converge faster than Sigmoid/Tanh")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"best_activation ({best_label}): test_acc={best_test_acc:.4f}\n")
print("Saved to results/summary.txt")