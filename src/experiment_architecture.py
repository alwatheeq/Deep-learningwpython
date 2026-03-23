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

# ── Flexible MLP ──────────────────────────────────────────────────────────────
class FlexMLP(nn.Module):
    def __init__(self, input_dim, hidden_layers):
        # hidden_layers = list of layer sizes e.g. [256, 128]
        super(FlexMLP, self).__init__()
        layers   = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ── Train ─────────────────────────────────────────────────────────────────────
def train_model(hidden_layers, label):
    torch.manual_seed(RANDOM_SEED)
    model     = FlexMLP(INPUT_DIM, hidden_layers)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    best_val_acc = 0.0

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

    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  {label:<35} | "
          f"Params: {total_params:7,} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc, total_params

# ── Architectures to compare ──────────────────────────────────────────────────
architectures = [
    # (hidden_layers,          label)
    ([1024],                   "Shallow wide   (1x1024)"),
    ([256, 128],               "Baseline       (2x256-128)"),
    ([256, 128, 64],           "Deep           (3x256-128-64)"),
    ([256, 128, 64, 32],       "Deeper         (4x256-128-64-32)"),
    ([512, 512],               "Wide 2 layers  (2x512)"),
    ([64, 64, 64, 64],         "Narrow deep    (4x64)"),
]

print("Architecture Experiment: Depth vs Width")
print("=" * 85)

results = {}
for hidden, label in architectures:
    test_acc, params = train_model(hidden, label)
    results[label]   = test_acc

# ── Save ──────────────────────────────────────────────────────────────────────
best_label    = max(results, key=results.get)
best_test_acc = results[best_label]

print(f"\nBest architecture : {best_label.strip()}")
print(f"Best Test Acc     : {best_test_acc:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"best_architecture ({best_label.strip()}): test_acc={best_test_acc:.4f}\n")
print("Saved to results/summary.txt")