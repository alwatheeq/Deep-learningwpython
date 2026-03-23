import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import os

# ── Load Data ────────────────────────────────────────────────────────────────
X_train = np.load("data/processed/X_train.npy")
X_val   = np.load("data/processed/X_val.npy")
X_test  = np.load("data/processed/X_test.npy")
y_train = np.load("data/processed/y_train.npy")
y_val   = np.load("data/processed/y_val.npy")
y_test  = np.load("data/processed/y_test.npy")

# Combine train + val for fitting (sklearn does not use val separately)
X_trainval = np.concatenate([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])

print(f"Train+Val samples : {X_trainval.shape[0]}")
print(f"Test samples      : {X_test.shape[0]}")
print(f"Features          : {X_train.shape[1]}")

# ── Train Logistic Regression ─────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(
    max_iter   = 1000,
    random_state = 42,
    solver     = "lbfgs"
)
lr_model.fit(X_trainval, y_trainval)

# ── Evaluate ──────────────────────────────────────────────────────────────────
train_acc = accuracy_score(y_trainval, lr_model.predict(X_trainval))
test_acc  = accuracy_score(y_test,     lr_model.predict(X_test))

print(f"\nTrain Accuracy : {train_acc:.4f}")
print(f"Test Accuracy  : {test_acc:.4f}")
print(f"\nClassification Report (Test):")
print(classification_report(y_test, lr_model.predict(X_test),
                             target_names=["<=50K", ">50K"]))

# ── Save Results ──────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
with open("results/summary.txt", "a") as f:
    f.write(f"logistic_regression: test_acc={test_acc:.4f}\n")
print("Results saved to results/summary.txt")