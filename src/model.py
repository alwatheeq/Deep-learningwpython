import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
BATCH_SIZE  = 64
EPOCHS      = 50
LR          = 0.01

torch.manual_seed(RANDOM_SEED)

# ── Load Data ────────────────────────────────────────────────────────────────
def load_data():
    X_train = torch.tensor(np.load("data/processed/X_train.npy"), dtype=torch.float32)
    X_val   = torch.tensor(np.load("data/processed/X_val.npy"),   dtype=torch.float32)
    X_test  = torch.tensor(np.load("data/processed/X_test.npy"),  dtype=torch.float32)
    y_train = torch.tensor(np.load("data/processed/y_train.npy"), dtype=torch.long)
    y_val   = torch.tensor(np.load("data/processed/y_val.npy"),   dtype=torch.long)
    y_test  = torch.tensor(np.load("data/processed/y_test.npy"),  dtype=torch.long)
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Model ────────────────────────────────────────────────────────────────────
class BaseMLP(nn.Module):
    def __init__(self, input_dim):
        super(BaseMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)   # 2 output classes: <=50K and >50K

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ── Training Loop ────────────────────────────────────────────────────────────
def train(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses   = [], []
    train_accs,   val_accs     = [], []

    for epoch in range(1, epochs + 1):
        model.train()

        # Mini-batch training
        permutation = torch.randperm(X_train.size(0))
        epoch_loss  = 0.0
        correct     = 0

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i + BATCH_SIZE]
            xb, yb  = X_train[indices], y_train[indices]

            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)
            correct    += (out.argmax(1) == yb).sum().item()

        train_loss = epoch_loss / X_train.size(0)
        train_acc  = correct   / X_train.size(0)

        # Validation
        model.eval()
        with torch.no_grad():
            val_out  = model(X_val)
            val_loss = criterion(val_out, y_val).item()
            val_acc  = (val_out.argmax(1) == y_val).float().mean().item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    return train_losses, val_losses, train_accs, val_accs


# ── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        out      = model(X_test)
        preds    = out.argmax(1)
        accuracy = (preds == y_test).float().mean().item()
    print(f"\nTest Accuracy: {accuracy:.4f}")
    return accuracy


# ── Save Results ─────────────────────────────────────────────────────────────
def save_results(name, train_losses, val_losses, train_accs, val_accs, test_acc):
    # If results exists as a file (not directory), remove it
    if os.path.isfile("results"):
        os.remove("results")

    os.makedirs("results", exist_ok=True)
    np.save(f"results/{name}_train_losses.npy", train_losses)
    np.save(f"results/{name}_val_losses.npy",   val_losses)
    np.save(f"results/{name}_train_accs.npy",   train_accs)
    np.save(f"results/{name}_val_accs.npy",     val_accs)
    with open("results/summary.txt", "a") as f:
        f.write(f"{name}: test_acc={test_acc:.4f}\n")
    print(f"Results saved for: {name}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    input_dim = X_train.shape[1]
    print(f"Input features: {input_dim}")
    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    print("\nTraining baseline MLP (no regularization)...")
    print("-" * 70)

    model = BaseMLP(input_dim)
    train_losses, val_losses, train_accs, val_accs = train(
        model, X_train, y_train, X_val, y_val
    )
    test_acc = evaluate(model, X_test, y_test)
    save_results("baseline", train_losses, val_losses, train_accs, val_accs, test_acc)