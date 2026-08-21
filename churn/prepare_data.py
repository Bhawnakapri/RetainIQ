"""
Cleans and encodes the IBM Telco Customer Churn dataset into a modeling-ready
train/test split.

Known real quirk in this dataset (worth mentioning in an interview): 11
customers have a blank TotalCharges value. All 11 have tenure=0 — they are
brand-new customers who haven't been billed yet, not a data-quality error.
We fill these with 0, which is the correct value for "hasn't paid anything
yet," rather than dropping the rows or imputing a mean (which would invent a
charge that never happened).

Usage:
    python churn/prepare_data.py --csv data/telco_churn.csv --out data/processed
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BINARY_YES_NO_COLS = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn",
]
MULTI_CATEGORY_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/telco_churn.csv")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {args.csv}")

    # TotalCharges quirk: blank strings for 11 tenure=0 customers -> 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_filled = df["TotalCharges"].isna().sum()
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    print(f"Filled {n_filled} blank TotalCharges values with 0.0 (all tenure=0 customers)")

    df = df.drop(columns=["customerID"])

    # gender is binary but not Yes/No — handle separately
    df["gender"] = (df["gender"] == "Male").astype(int)

    for col in BINARY_YES_NO_COLS:
        df[col] = (df[col] == "Yes").astype(int)

    df = pd.get_dummies(df, columns=MULTI_CATEGORY_COLS, drop_first=True)

    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    os.makedirs(args.out, exist_ok=True)
    X_train.to_csv(os.path.join(args.out, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(args.out, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(args.out, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(args.out, "y_test.csv"), index=False)

    print(f"\nFeature count after encoding: {X.shape[1]}")
    print(f"Train: {len(X_train)} rows ({y_train.mean():.1%} churn)")
    print(f"Test:  {len(X_test)} rows ({y_test.mean():.1%} churn)")
    print(f"Wrote train/test splits to {args.out}")


if __name__ == "__main__":
    main()