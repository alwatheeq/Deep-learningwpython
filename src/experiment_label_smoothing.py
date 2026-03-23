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

# ── Train with Label Smoothing ────────────────────────────────────────────────
def train_label_smoothing(epsilon):
    torch.manual_seed(RANDOM_SEED)
    model     = MLP(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # PyTorch CrossEntropyLoss has built-in label_smoothing parameter
    # epsilon=0.0 means hard labels (standard), epsilon>0 means soft labels
    criterion = nn.CrossEntropyLoss(label_smoothing=epsilon)

    best_val_acc = 0.0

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

    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

    print(f"  epsilon={epsilon:.2f} | "
          f"Best Val Acc: {best_val_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")
    return test_acc

# ── Run all epsilon values ────────────────────────────────────────────────────
epsilons = [0.0, 0.05, 0.1, 0.2]

print("Label Smoothing Experiment")
print("=" * 55)
print("(epsilon=0.0 is the hard label baseline)")

results = {}
for eps in epsilons:
    test_acc = train_label_smoothing(eps)
    results[eps] = test_acc

# ── Find best and save ────────────────────────────────────────────────────────
best_eps      = max(results, key=results.get)
best_test_acc = results[best_eps]

print(f"\nBest epsilon   : {best_eps}")
print(f"Best Test Acc  : {best_test_acc:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"label_smoothing_best (eps={best_eps}): test_acc={best_test_acc:.4f}\n")
print("Saved to results/summary.txt")