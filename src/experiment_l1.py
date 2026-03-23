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

# ── L1 Penalty (manual — PyTorch has no built-in L1 weight decay) ─────────────
def l1_penalty(model, alpha):
    l1_loss = 0.0
    for param in model.parameters():
        l1_loss += torch.sum(torch.abs(param))
    return alpha * l1_loss

# ── Train with L1 ─────────────────────────────────────────────────────────────
def train_l1(alpha):
    torch.manual_seed(RANDOM_SEED)
    model     = MLP(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(X_train.size(0))

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_train[indices], y_train[indices]
            optimizer.zero_grad()
            # L1: add penalty manually to the loss
            loss = criterion(model(xb), yb) + l1_penalty(model, alpha)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
            if val_acc > best_val_acc:
                best_val_acc = val_acc

    # Final test accuracy
    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    # Count near-zero weights (sparsity) — key difference from L2
    total_weights = 0
    zero_weights  = 0
    for param in model.parameters():
        total_weights += param.numel()
        zero_weights  += (torch.abs(param) < 1e-3).sum().item()
    sparsity = zero_weights / total_weights

    print(f"  alpha={alpha:.4f} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f} | "
          f"Sparsity: {sparsity:.2%}")
    return test_acc, best_val_acc

# ── Run all alpha values ───────────────────────────────────────────────────────
alphas = [0.0001, 0.001, 0.01, 0.1]

print("L1 Regularization Experiment")
print("=" * 65)

results = {}
for alpha in alphas:
    test_acc, val_acc = train_l1(alpha)
    results[alpha] = test_acc

# ── Find best and save ────────────────────────────────────────────────────────
best_alpha    = max(results, key=results.get)
best_test_acc = results[best_alpha]

print(f"\nBest alpha     : {best_alpha}")
print(f"Best Test Acc  : {best_test_acc:.4f}")
print(f"\nKey insight: L1 produces sparse weights (see Sparsity column)")
print(f"            L2 shrinks weights but rarely reaches zero")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"l1_best (alpha={best_alpha}): test_acc={best_test_acc:.4f}\n")
print("\nSaved to results/summary.txt")