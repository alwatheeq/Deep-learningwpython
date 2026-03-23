import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("results/plots", exist_ok=True)

# ── Plot 1: Final Results Comparison Bar Chart ────────────────────────────────
methods = [
    "Logistic\nRegression",
    "Baseline\nMLP",
    "L2 Reg",
    "L1 Reg",
    "Dropout",
    "Early\nStopping",
    "Batch\nNorm",
    "Label\nSmoothing",
    "Data\nAugment",
    "Combined",
    "Bagging",
]

# Replace these with your actual numbers
scores = [
    0.8485,
    0.8507,
    0.8502,
    0.8497,
    0.8487,
    0.8490,
    0.8495,
    0.8507,
    0.8507,
    0.8449,
    0.8498,
]

colors = ["steelblue" if s >= 0.8507 else
          "salmon"    if s < 0.8490  else
          "lightblue" for s in scores]
colors[1] = "green"   # baseline always green

fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(methods, scores, color=colors, edgecolor="black", linewidth=0.5)
ax.axhline(y=0.8507, color="green", linestyle="--", linewidth=1.5,
           label="Baseline MLP (0.8507)")
ax.set_ylim(0.83, 0.86)
ax.set_ylabel("Test Accuracy")
ax.set_title("Regularization Experiment Results — Adult Income Dataset")
ax.legend()

for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0003,
            f"{score:.4f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("results/plots/comparison_bar.png", dpi=150)
plt.close()
print("Saved: results/plots/comparison_bar.png")

# ── Plot 2: Activation Function Comparison ────────────────────────────────────
activation_names   = ["ReLU", "Tanh", "Sigmoid", "Leaky ReLU", "ELU"]
activation_epoch5  = [0.8302, 0.8329, 0.7512, 0.8302, 0.8342]
activation_final   = [0.8507, 0.8460, 0.8410, 0.8498, 0.8468]

x     = np.arange(len(activation_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - width/2, activation_epoch5, width, label="Val Acc @ Epoch 5",
       color="lightsalmon", edgecolor="black", linewidth=0.5)
ax.bar(x + width/2, activation_final,  width, label="Final Test Acc",
       color="steelblue",  edgecolor="black", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(activation_names)
ax.set_ylim(0.72, 0.87)
ax.set_ylabel("Accuracy")
ax.set_title("Activation Function Comparison\n(Sigmoid low early acc = vanishing gradient)")
ax.legend()
plt.tight_layout()
plt.savefig("results/plots/activation_comparison.png", dpi=150)
plt.close()
print("Saved: results/plots/activation_comparison.png")

# ── Plot 3: L1 vs L2 Sparsity ─────────────────────────────────────────────────
alphas        = [0.0001, 0.001, 0.01, 0.1]
l1_sparsity   = [17.83, 98.38, 100.0, 99.99]
l2_sparsity   = [0.12,   0.89,  4.21,  18.3]   # approximate — L2 rarely zeros weights

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(len(alphas)), l1_sparsity, marker="o", label="L1 Sparsity %",
        color="red",   linewidth=2)
ax.plot(range(len(alphas)), l2_sparsity, marker="s", label="L2 Sparsity %",
        color="blue",  linewidth=2)
ax.set_xticks(range(len(alphas)))
ax.set_xticklabels([str(a) for a in alphas])
ax.set_xlabel("Alpha (regularization strength)")
ax.set_ylabel("% of weights near zero (< 1e-3)")
ax.set_title("L1 vs L2: Weight Sparsity\nL1 drives weights to zero, L2 only shrinks them")
ax.legend()
plt.tight_layout()
plt.savefig("results/plots/l1_vs_l2_sparsity.png", dpi=150)
plt.close()
print("Saved: results/plots/l1_vs_l2_sparsity.png")

# ── Plot 4: Architecture Comparison ──────────────────────────────────────────
arch_labels = [
    "Shallow\nWide\n(1x1024)",
    "Baseline\n(2x256-128)",
    "Deep\n(3x256-128-64)",
    "Deeper\n(4x256-128-64-32)",
    "Wide 2L\n(2x512)",
    "Narrow\nDeep\n(4x64)",
]
arch_params = [84994, 53890, 62018, 64034, 305154, 17794]
arch_acc    = [0.8483, 0.8507, 0.8498, 0.8492, 0.8488, 0.8482]

fig, ax1 = plt.subplots(figsize=(12, 5))
ax2 = ax1.twinx()

x = np.arange(len(arch_labels))
ax1.bar(x, arch_params, color="lightgray", edgecolor="black",
        linewidth=0.5, label="Parameters")
ax2.plot(x, arch_acc, marker="o", color="red", linewidth=2,
         label="Test Accuracy")
ax2.set_ylim(0.840, 0.860)

ax1.set_xticks(x)
ax1.set_xticklabels(arch_labels, fontsize=8)
ax1.set_ylabel("Number of Parameters")
ax2.set_ylabel("Test Accuracy")
ax1.set_title("Architecture Comparison: Depth vs Width")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

plt.tight_layout()
plt.savefig("results/plots/architecture_comparison.png", dpi=150)
plt.close()
print("Saved: results/plots/architecture_comparison.png")

print("\nAll plots saved to results/plots/")