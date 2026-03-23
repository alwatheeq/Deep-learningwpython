# Deep Learning Project — Regularization Ablation Study
## Adult Income Dataset (UCI Census Income)

---

## 1. Project Overview

This project conducts a systematic regularization ablation study on the UCI Adult
Income dataset. The goal is to predict whether an individual's annual income exceeds
$50K based on census data. Every methodology covered in Weeks 2–4 of the course is
applied, documented, and compared against a common baseline.

**Task:** Binary classification (income <=50K vs >50K)  
**Dataset:** UCI Adult Income — 32,561 rows, 14 features  
**Framework:** PyTorch  
**Baseline model:** 3-layer MLP (input → 256 → 128 → 2), ReLU, CrossEntropyLoss, SGD  

---

## 2. Dataset Quality Assessment

| Property | Value |

| Raw rows | 32,561 |
| Rows after cleaning | 30,162 |
| Missing values removed | 2,399 (7.4%) |
| Features after one-hot encoding | 80 |
| Class distribution | 75.1% <=50K / 24.9% >50K |
| Train / Val / Test split | 70% / 15% / 15% |

**Preprocessing decisions:**
- Missing values marked as `?` were dropped rather than imputed — the dataset is
  large enough that dropping 7.4% of rows does not significantly reduce sample size.
- `fnlwgt` (sampling weight) and `education` (redundant with `education_num`) were
  removed as they do not represent meaningful features for the model.
- Categorical variables were one-hot encoded using `pd.get_dummies` with `drop_first=True`
  to avoid the dummy variable trap.
- Features were normalized using `StandardScaler` fitted only on the training set and
  applied to validation and test sets to prevent data leakage.
- Stratified splitting was used to preserve the class distribution across all splits.

---

## 3. Methodology: Linear Baseline (Week 2 — Ch. 5)

**What:** Logistic regression as the linear model reference point.  
**Why:** Establishes the performance ceiling of a linear model and motivates the need
for a nonlinear MLP. Directly maps to the Week 2 discussion of linear models and their
limitations.  
**How applied:** scikit-learn `LogisticRegression` with `lbfgs` solver, `max_iter=1000`,
trained on combined train+val data.  
**Result:** Test Accuracy = **0.8485**

---

## 4. Methodology: Baseline MLP (Week 3 — Ch. 6)

**What:** 3-layer feedforward neural network with ReLU activations and cross-entropy loss.  
**Why:** Demonstrates that a nonlinear MLP surpasses the linear baseline, validating the
XOR-problem motivation from Week 3. Cross-entropy was chosen over MSE because the output
is a probability distribution (softmax), and MSE causes gradient saturation with sigmoid/
softmax outputs.  
**Architecture:** input(80) → Linear(256) → ReLU → Linear(128) → ReLU → Linear(2)  
**Hyperparameters:** lr=0.01, batch_size=64, epochs=50, optimizer=SGD  
**Result:** Test Accuracy = **0.8507** (+0.0022 vs logistic regression)

---

## 5. Methodology: L2 Regularization / Weight Decay (Week 2 & 4 — Ch. 5, 7)

**What:** Adds Ω(θ) = ½||w||₂² penalty to the loss, implemented via `weight_decay`
parameter in SGD optimizer.  
**Why:** L2 prevents large weights and reduces overfitting by shrinking all weights
toward zero proportionally. Selected as the first regularization technique because it
is the simplest and most widely used.  
**Hyperparameter tuning:** Tested α ∈ {0.0001, 0.001, 0.01, 0.1} on the validation set.

| Alpha | Val Acc | Test Acc |

| 0.0001 | — | — |
| **0.001** | best | **0.8502** |
| 0.01 | — | lower |
| 0.1 | — | lower |

**Rationale for α=0.001:** Larger values caused underfitting; smaller values had no
measurable effect. α=0.001 produced the best validation accuracy.  
**Result:** Test Accuracy = **0.8502**

---

## 6. Methodology: L1 Regularization (Week 4 — Ch. 7)

**What:** Adds Ω(θ) = ||w||₁ penalty, implemented manually by adding
`alpha * sum(|param|)` to the loss before backpropagation.  
**Why:** L1 was selected alongside L2 to demonstrate the key difference: L1 produces
sparse weights (feature selection) while L2 only shrinks them. PyTorch has no built-in
L1 weight decay so it was implemented manually.  
**Hyperparameter tuning:** Same α values as L2.

| Alpha | Test Acc | Sparsity |

| 0.0001 | 0.8490 | 17.83% |
| **0.001** | **0.8497** | 98.38% |
| 0.01 | 0.7510 | 100.00% |
| 0.1 | 0.7510 | 99.99% |

**Key finding:** At α=0.001, L1 zeroed out 98.38% of weights while maintaining
comparable accuracy to L2. This demonstrates L1's feature selection property as
described in Goodfellow Ch. 7 Section 7.1.2.  
**Result:** Test Accuracy = **0.8497**

---

## 7. Methodology: Dropout (Week 4 — Ch. 7)

**What:** Randomly zeros hidden units during training with probability p (inverted
dropout — PyTorch default scales by 1/p during training, no change at test time).  
**Why:** Dropout approximates training an ensemble of 2ⁿ subnetworks and prevents
co-adaptation of neurons. `model.train()` enables dropout; `model.eval()` disables it.  
**Hyperparameter tuning:** Tested p ∈ {0.2, 0.5, 0.8}.

| Drop Prob | Val Acc | Test Acc |

| **0.2** | 0.8432 | **0.8487** |
| 0.5 | 0.8408 | 0.8473 |
| 0.8 | 0.8352 | 0.8420 |

**Rationale for p=0.2:** Higher dropout rates hurt performance on this relatively
small tabular dataset. p=0.2 provided light regularization without excessive capacity
reduction.  
**Result:** Test Accuracy = **0.8487**

---

## 8. Methodology: Early Stopping (Week 4 — Ch. 7)

**What:** Monitor validation loss each epoch; stop training when no improvement for
`patience` consecutive epochs; restore best weights.  
**Why:** Early stopping is equivalent to L2 regularization under quadratic approximation
(Goodfellow Ch. 7.8) and is virtually free — no model changes required. Training was
run for up to 200 epochs with early stopping cutting it short.  
**Hyperparameter tuning:** Tested patience ∈ {5, 10, 20}.

| Patience | Stopped At Epoch | Test Acc |

| **5** | 26 | **0.8490** |
| 10 | 31 | 0.8490 |
| 20 | 41 | 0.8490 |

**Finding:** All patience values converged to the same test accuracy, suggesting the
model converges early and additional training does not help. Patience=5 was selected
as it stopped earliest (epoch 26) with no accuracy penalty.  
**Result:** Test Accuracy = **0.8490**

---

## 9. Methodology: Batch Normalization (Week 4 — Ch. 7)

**What:** Normalizes layer inputs across the mini-batch using learned γ and β parameters.
Applied after each linear layer before ReLU activation.  
**Why:** Reduces internal covariate shift, allows higher learning rates, and acts as a
regularizer because each sample is normalized by noisy batch statistics.  
**How applied:** `nn.BatchNorm1d` added after fc1 and fc2.  
**Key finding:** BatchNorm improved early convergence (Val Acc at Epoch 10: 0.8407 vs
0.8357 without) and achieved slightly higher final accuracy.

| Model | Val@Epoch10 | Test Acc |

| Without BatchNorm | 0.8357 | 0.8478 |
| **With BatchNorm** | **0.8407** | **0.8495** |

**Result:** Test Accuracy = **0.8495** (+0.0017 improvement, faster convergence)

---

## 10. Methodology: Label Smoothing (Week 4 — Ch. 7)

**What:** Replaces hard targets (0/1) with soft targets (ε/k and 1−ε), implemented
via PyTorch `CrossEntropyLoss(label_smoothing=ε)`.  
**Why:** Prevents the model from pursuing overconfident predictions that require
extremely large weights.  
**Hyperparameter tuning:** Tested ε ∈ {0.0, 0.05, 0.1, 0.2}.

| Epsilon | Test Acc |

| **0.0 (no smoothing)** | **0.8507** |
| 0.05 | 0.8487 |
| 0.10 | 0.8498 |
| 0.20 | 0.8477 |

**Finding:** Label smoothing did not improve performance on this dataset. The model
was not exhibiting overconfidence issues, so smoothing only added unnecessary noise
to the training signal.  
**Result:** Test Accuracy = **0.8507** (no improvement over baseline)

---

## 11. Methodology: Data Augmentation (Week 4 — Ch. 7)

**What:** Added Gaussian noise to training inputs to simulate perturbed versions of
training examples. Augmentation applied only during training; validation and test sets
use clean data.  
**Why:** The best way to generalize is to train on more data. For tabular data, geometric
augmentations are not applicable so Gaussian noise injection is the standard equivalent.  
**Hyperparameter tuning:** Tested σ ∈ {0.0, 0.01, 0.05, 0.1}.

| Noise Std | Test Acc |

| **0.0 (no noise)** | **0.8507** |
| 0.01 | 0.8482 |
| 0.05 | 0.8495 |
| 0.10 | 0.8507 |

**Finding:** Noise augmentation did not improve performance. The dataset is already
well-normalized and the model is not memorizing training noise, so augmentation added
no benefit.  
**Result:** Test Accuracy = **0.8507** (no improvement over baseline)

---

## 12. Methodology: Combined Best Configuration (Week 4 — Ch. 7)

**What:** All best-performing techniques run simultaneously: L2 (α=0.001) + Dropout
(p=0.2) + BatchNorm + Early Stopping (patience=5).  
**Why:** Required to demonstrate methods executed simultaneously as per project
requirements.  
**Finding:** The combined model scored **0.8449**, lower than the baseline (0.8507).
This demonstrates that stacking multiple regularization techniques on a dataset that
does not exhibit severe overfitting can cause underfitting — trading too much variance
reduction for increased bias.

| Config | Test Acc |

| Baseline | 0.8507 |
| Combined | 0.8449 |
| Difference | -0.0058 |

---

## 13. Methodology: Bagging Ensemble (Week 4 — Ch. 7)

**What:** 5 MLP models trained on bootstrap samples (sampling with replacement).
Final prediction = average of softmax probabilities across all models.  
**Why:** Bagging reduces variance by averaging uncorrelated errors across models.
Each model sees a different resampled version of the training data.  
**Result:** Ensemble Test Accuracy = **0.8498** (-0.0009 vs single baseline model)  
**Finding:** Individual model errors were correlated enough that averaging provided
minimal variance reduction on this dataset.

---

## 14. Methodology: Architecture Design — Depth vs Width (Week 3 — Ch. 6)

**What:** Compared 6 architecture variants to test the Universal Approximation Theorem
and depth vs width tradeoff.

| Architecture | Params | Test Acc |

| Shallow Wide (1×1024) | 84,994 | 0.8483 |
| **Baseline (2×256-128)** | **53,890** | **0.8507** |
| Deep (3×256-128-64) | 62,018 | 0.8498 |
| Deeper (4×256-128-64-32) | 64,034 | 0.8492 |
| Wide 2L (2×512) | 305,154 | 0.8488 |
| Narrow Deep (4×64) | 17,794 | 0.8482 |

**Finding:** The baseline 2-layer architecture was already optimal. Adding depth or
width did not improve performance, suggesting the task complexity does not require
deeper feature hierarchies. This is consistent with the No Free Lunch Theorem —
deeper models are not universally better.

---

## 15. Methodology: Activation Function Comparison (Week 3 — Ch. 6)

**What:** Compared ReLU, Tanh, Sigmoid, Leaky ReLU, and ELU on identical architectures.

| Activation | Val Acc @ Epoch 5 | Final Test Acc |

| **ReLU** | **0.8302** | **0.8507** |
| Tanh | 0.8329 | 0.8460 |
| Sigmoid | 0.7512 | 0.8410 |
| Leaky ReLU | 0.8302 | 0.8498 |
| ELU | 0.8342 | 0.8468 |

**Key finding:** Sigmoid's Val Acc at Epoch 5 was only 0.7512 vs ReLU's 0.8302 — a
difference of 0.079. This directly demonstrates the vanishing gradient problem: Sigmoid
saturates for large |z|, producing near-zero gradients that slow learning significantly
in early epochs. ReLU avoids this by maintaining gradient=1 for active units.

---

## 16. Methods Executed Simultaneously

The combined experiment (Step 12) ran the following simultaneously:
- L2 weight decay (α=0.001) via SGD `weight_decay` parameter
- Dropout (p=0.2) via `nn.Dropout` in the model forward pass
- Batch Normalization via `nn.BatchNorm1d` after each hidden layer
- Early Stopping (patience=5) monitoring validation loss each epoch

---

## 17. Final Results Comparison Table

| Method | Test Accuracy | vs Baseline |

| Logistic Regression | 0.8485 | -0.0022 |
| **Baseline MLP** | **0.8507** | — |
| L2 Regularization | 0.8502 | -0.0005 |
| L1 Regularization | 0.8497 | -0.0010 |
| Dropout | 0.8487 | -0.0020 |
| Early Stopping | 0.8490 | -0.0017 |
| Batch Normalization | 0.8495 | -0.0012 |
| Label Smoothing | 0.8507 | +0.0000 |
| Data Augmentation | 0.8507 | +0.0000 |
| Combined Config | 0.8449 | -0.0058 |
| Bagging Ensemble | 0.8498 | -0.0009 |
| Best Architecture | 0.8507 | +0.0000 |
| Best Activation (ReLU) | 0.8507 | +0.0000 |

---

## 18. Key Conclusions

1. The baseline MLP already performs near-optimally on this dataset — regularization
   techniques provided marginal improvement because the model was not severely overfitting.

2. L1 regularization produced 98.38% weight sparsity at α=0.001, demonstrating its
   feature selection property compared to L2 which only shrinks weights.

3. Sigmoid activation showed clear vanishing gradient behavior (Val Acc 0.7512 at
   epoch 5 vs ReLU 0.8302), validating the theoretical motivation for ReLU.

4. Stacking all regularization techniques simultaneously caused underfitting (0.8449),
   showing that regularization must be calibrated to the degree of overfitting present.

5. Label smoothing and data augmentation provided no benefit — both are more impactful
   on tasks where the model is overconfident or where input variation is meaningful
   (e.g., image classification).