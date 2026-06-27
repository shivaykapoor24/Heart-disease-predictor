"""
Model Evaluation Script
=======================
Run this script to reproduce evaluation metrics for KNN_heart.pkl.

Usage:
    python model_evaluation.py

Outputs:
    - Classification report (accuracy, precision, recall, F1)
    - Confusion matrix (console + saved as confusion_matrix.png)
    - ROC curve (saved as roc_curve.png)

Note: Metrics are computed on a held-out test split of the Heart Failure
dataset (same random_state as training). If you retrain, re-run this script.
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless rendering

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)

# ── Load artifacts ──────────────────────────────────────────────────────────────
print("Loading model artifacts …")
model            = joblib.load("KNN_heart.pkl")
scaler           = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# ── Recreate dataset ────────────────────────────────────────────────────────────
# Dataset: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
# Download heart.csv and place it in the project root before running.
import os
if not os.path.exists("heart.csv"):
    print(
        "\n⚠️  heart.csv not found.\n"
        "   Download it from https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction\n"
        "   and place it in the project root, then re-run this script.\n"
    )
    raise SystemExit(1)

df = pd.read_csv("heart.csv")

# One-hot encode (same as training)
df = pd.get_dummies(df, columns=["Sex", "ChestPainType", "RestingECG",
                                  "ExerciseAngina", "ST_Slope"])

# Align columns
for col in expected_columns:
    if col not in df.columns:
        df[col] = 0

X = df[expected_columns]
y = df["HeartDisease"]

# ── Train/test split (match training split) ─────────────────────────────────────
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_test_scaled = scaler.transform(X_test)

# ── Metrics ─────────────────────────────────────────────────────────────────────
y_pred      = model.predict(X_test_scaled)
y_prob      = model.predict_proba(X_test_scaled)[:, 1]

print("\n── Classification Report ──────────────────────────────────")
report = classification_report(
    y_test, y_pred,
    target_names=["No Heart Disease", "Heart Disease"],
    digits=4,
)
print(report)

# Save report to file
with open("evaluation_report.txt", "w") as f:
    f.write("Heart Disease KNN Model — Evaluation Report\n")
    f.write("=" * 50 + "\n\n")
    f.write(report)
print("📄 Saved evaluation_report.txt")

# ── Confusion Matrix ─────────────────────────────────────────────────────────────
cm   = confusion_matrix(y_test, y_pred)
fig1, ax1 = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["No Disease", "Disease"])
disp.plot(ax=ax1, colorbar=False, cmap="Blues")
ax1.set_title("Confusion Matrix — KNN Heart Disease Classifier", pad=12)
fig1.tight_layout()
fig1.savefig("assets/confusion_matrix.png", dpi=150)
print("📊 Saved assets/confusion_matrix.png")

# ── ROC Curve ────────────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc     = auc(fpr, tpr)

fig2, ax2 = plt.subplots(figsize=(6, 5))
ax2.plot(fpr, tpr, color="#E63946", lw=2,
         label=f"ROC curve (AUC = {roc_auc:.3f})")
ax2.plot([0, 1], [0, 1], color="#aaa", lw=1, linestyle="--")
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve — KNN Heart Disease Classifier")
ax2.legend(loc="lower right")
fig2.tight_layout()
fig2.savefig("assets/roc_curve.png", dpi=150)
print("📈 Saved assets/roc_curve.png")

print("\n✅ Evaluation complete.")
