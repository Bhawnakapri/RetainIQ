"""
Trains a logistic regression baseline and an XGBoost model on the churn
prediction task, evaluates both properly (not just accuracy — this dataset
is imbalanced at ~26.5% churn, so accuracy alone is misleading; a model that
always predicts "No churn" would already score ~73.5% accuracy while being
useless), and reports ROC-AUC, precision, recall, F1, plus a feature
importance chart from XGBoost.

Usage:
    python churn/train_models.py --processed data/processed --out models
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
import xgboost as xgb


def evaluate(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n=== {name} ===")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Confusion matrix (rows=actual, cols=predicted) [No, Yes]:")
    print(f"    {cm[0]}")
    print(f"    {cm[1]}")
    return {"model": name, "auc": auc, "precision": prec, "recall": rec, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="models")
    parser.add_argument("--log", default="eval/results_log.csv")
    args = parser.parse_args()

    X_train = pd.read_csv(os.path.join(args.processed, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(args.processed, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(args.processed, "y_train.csv")).iloc[:, 0]
    y_test = pd.read_csv(os.path.join(args.processed, "y_test.csv")).iloc[:, 0]

    print(f"Train: {len(X_train)} rows, {X_train.shape[1]} features")
    print(f"Test:  {len(X_test)} rows")

    results = []

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_train_scaled, y_train)
    logreg_prob = logreg.predict_proba(X_test_scaled)[:, 1]
    results.append(evaluate("Logistic Regression (baseline)", y_test, logreg_prob))

    xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    results.append(evaluate("XGBoost", y_test, xgb_prob))

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(logreg, os.path.join(args.out, "logreg_model.joblib"))
    joblib.dump(scaler, os.path.join(args.out, "scaler.joblib"))
    joblib.dump(xgb_model, os.path.join(args.out, "xgb_model.joblib"))
    joblib.dump(list(X_train.columns), os.path.join(args.out, "feature_columns.joblib"))
    print(f"\nSaved trained models to {args.out}/ (logreg_model.joblib, scaler.joblib, xgb_model.joblib)")

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.log, index=False)
    print(f"\nLogged results to {args.log}")

    importances = pd.Series(xgb_model.feature_importances_, index=X_train.columns)
    importances = importances.sort_values(ascending=True).tail(15)

    plt.figure(figsize=(8, 6))
    importances.plot(kind="barh")
    plt.title("Top 15 Feature Importances (XGBoost)")
    plt.xlabel("Importance")
    plt.tight_layout()
    chart_path = os.path.join(args.out, "feature_importance.png")
    plt.savefig(chart_path, dpi=120)
    print(f"Saved feature importance chart to {chart_path}")

    plt.figure(figsize=(7, 6))
    for name, prob in [("Logistic Regression", logreg_prob), ("XGBoost", xgb_prob)]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Churn Prediction")
    plt.legend()
    plt.tight_layout()
    roc_path = os.path.join(args.out, "roc_curve.png")
    plt.savefig(roc_path, dpi=120)
    print(f"Saved ROC curve chart to {roc_path}")


if __name__ == "__main__":
    main()
