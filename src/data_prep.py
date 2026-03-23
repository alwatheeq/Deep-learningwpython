import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# ── Config ───────────────────────────────────────────────────────────────────
DATA_PATH   = "data/adult.csv"
RANDOM_SEED = 42

# Column names for the Adult dataset (no header in the raw file)
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

def load_and_prepare_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find dataset at '{DATA_PATH}'. Run the script from project root."
        )

    # 1. Load
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS,
                     sep=",", skipinitialspace=True)
    print(f"Dataset shape (raw): {df.shape}")

    # 2. Replace missing values marked as '?' with NaN and drop them
    df.replace("?", np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    after = len(df)
    print(f"Dropped {before - after} rows with missing values")
    print(f"Dataset shape (clean): {df.shape}")

    # 3. Binary label — income >50K = 1, <=50K = 0
    df["label"] = (df["income"].str.strip() == ">50K").astype(int)
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")

    # 4. Drop columns not useful for training
    df.drop(columns=["income", "fnlwgt", "education"], inplace=True)
    # fnlwgt is a sampling weight, not a real feature
    # education is redundant with education_num

    # 5. Encode categorical columns with one-hot encoding
    categorical_cols = [
        "workclass", "marital_status", "occupation",
        "relationship", "race", "sex", "native_country"
    ]
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print(f"\nShape after encoding: {df.shape}")

    # 6. Separate features and labels
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    # 7. Train/test split (60% train, 20% val, 20% test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )
    print(f"\nTrain: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 8. Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    print("Feature scaling complete")

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


def main():
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_and_prepare_data()

    # Save processed arrays
    out_dir = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(out_dir, "X_val.npy"),   X_val)
    np.save(os.path.join(out_dir, "X_test.npy"),  X_test)
    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_val.npy"),   y_val)
    np.save(os.path.join(out_dir, "y_test.npy"),  y_test)
    print(f"\nSaved arrays to '{out_dir}/'")

    print("\nData preparation finished successfully")
    print(
        f"  X_train={X_train.shape}, y_train={y_train.shape}\n"
        f"  X_val  ={X_val.shape},   y_val  ={y_val.shape}\n"
        f"  X_test ={X_test.shape},  y_test ={y_test.shape}"
    )


if __name__ == "__main__":
    main()