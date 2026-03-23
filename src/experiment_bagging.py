import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

RANDOM_SEED = 42
BATCH_SIZE  = 64
EPOCHS      = 50
N_MODELS    = 5      # number of models in the ensemble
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

# ── Train single model ────────────────────────────────────────────────────────
def train_single(X_boot, y_boot, seed):
    torch.manual_seed(seed)
    model     = MLP(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(X_boot.size(0))
        for i in range(0, X_boot.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_boot[indices], y_boot[indices]
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

    return model

# ── Bootstrap sample ──────────────────────────────────────────────────────────
def bootstrap_sample(X, y, seed):
    rng     = np.random.RandomState(seed)
    n       = X.shape[0]
    indices = rng.choice(n, size=n, replace=True)   # sample WITH replacement
    return X[indices], y[indices]

# ── Run Bagging ───────────────────────────────────────────────────────────────
print("Bagging Ensemble Experiment")
print("=" * 55)
print(f"Training {N_MODELS} models on bootstrap samples...")
print("-" * 55)

models = []
for i in range(N_MODELS):
    X_boot, y_boot = bootstrap_sample(X_train, y_train, seed=RANDOM_SEED + i)
    model = train_single(X_boot, y_boot, seed=RANDOM_SEED + i)
    model.eval()

    # Individual model accuracy
    with torch.no_grad():
        acc = (model(X_test).argmax(1) == y_test).float().mean().item()
    print(f"  Model {i+1} (bootstrap seed={RANDOM_SEED + i}) | Test Acc: {acc:.4f}")
    models.append(model)

# ── Ensemble prediction — average probabilities across all models ─────────────
print("\nEnsemble prediction (averaging probabilities)...")
with torch.no_grad():
    # Stack softmax outputs from all models
    all_probs = torch.stack([
        F.softmax(m(X_test), dim=1) for m in models
    ])                                      # shape: (N_MODELS, N_test, 2)
    avg_probs    = all_probs.mean(dim=0)    # shape: (N_test, 2)
    ensemble_pred = avg_probs.argmax(dim=1) # shape: (N_test,)
    ensemble_acc  = (ensemble_pred == y_test).float().mean().item()

    # Validation accuracy
    all_val_probs  = torch.stack([F.softmax(m(X_val), dim=1) for m in models])
    avg_val_probs  = all_val_probs.mean(dim=0)
    ensemble_val_acc = (avg_val_probs.argmax(1) == y_val).float().mean().item()

print(f"\nEnsemble Val Acc  : {ensemble_val_acc:.4f}")
print(f"Ensemble Test Acc : {ensemble_acc:.4f}")
print(f"Baseline was      : 0.8507")
print(f"Difference        : {(ensemble_acc - 0.8507):+.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"bagging_ensemble ({N_MODELS} models): test_acc={ensemble_acc:.4f}\n")
print("\nSaved to results/summary.txt")