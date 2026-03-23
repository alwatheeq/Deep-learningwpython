"""
data_prep.py
------------
Basic data preparation utilities for the Deep Learning with Python project.
Run this script directly to see a demonstration of the preprocessing steps.
"""

import os
import random


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_data(filepath: str):
    """Load raw data from a file (stub – replace with real loading logic)."""
    if not os.path.exists(filepath):
        print(f"[WARNING] File not found: {filepath}. Using dummy data instead.")
        # Generate dummy data: list of (feature_vector, label) tuples
        random.seed(42)
        data = [([random.random() for _ in range(4)], random.randint(0, 1))
                for _ in range(20)]
        return data
    # Real loading logic would go here (e.g., pandas read_csv, numpy load, etc.)
    raise NotImplementedError("Real file loading not yet implemented.")


def normalize(samples):
    """Min-max normalize each feature across the dataset."""
    if not samples:
        return samples
    num_features = len(samples[0][0])
    mins = [min(s[0][i] for s in samples) for i in range(num_features)]
    maxs = [max(s[0][i] for s in samples) for i in range(num_features)]

    normalized = []
    for features, label in samples:
        norm_features = [
            (features[i] - mins[i]) / (maxs[i] - mins[i])
            if maxs[i] != mins[i] else 0.0
            for i in range(num_features)
        ]
        normalized.append((norm_features, label))
    return normalized


def train_test_split(samples, test_ratio: float = 0.2, seed: int = 42):
    """Split samples into training and test sets."""
    random.seed(seed)
    shuffled = samples[:]
    random.shuffle(shuffled)
    split = int(len(shuffled) * (1 - test_ratio))
    return shuffled[:split], shuffled[split:]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 50)
    print("  Data Preparation Pipeline")
    print("=" * 50)

    # 1. Load data
    print("\n[1] Loading data ...")
    data = load_data("data/raw_data.csv")
    print(f"    Loaded {len(data)} samples with {len(data[0][0])} features each.")

    # 2. Normalise
    print("\n[2] Normalising features ...")
    data = normalize(data)
    print("    Normalisation complete.")

    # 3. Train / test split
    print("\n[3] Splitting into train / test sets (80 / 20) ...")
    train, test = train_test_split(data, test_ratio=0.2)
    print(f"    Train samples : {len(train)}")
    print(f"    Test  samples : {len(test)}")

    # 4. Preview
    print("\n[4] Sample preview (first 3 training rows):")
    for i, (features, label) in enumerate(train[:3]):
        formatted = [f"{v:.4f}" for v in features]
        print(f"    [{i}] features={formatted}  label={label}")

    print("\n[Done] Data preparation finished successfully.")
    print("=" * 50)


if __name__ == "__main__":
    main()
