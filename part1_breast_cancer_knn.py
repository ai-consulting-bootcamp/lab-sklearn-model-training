"""
Part 1 - Breast Cancer Prediction with KNN
Author: Mariana
Description: Predict whether a breast tumor is malignant or benign using KNN.

Run:  python part1_breast_cancer_knn.py
Outputs: figures/feature_distributions.png, figures/knn_k_comparison.png,
         results/part1_k_results.csv (printed log goes to the terminal)
"""

import os

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def section(title):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)


# ---------------------------------------------------------------------------
# Step 1 - Load data
# ---------------------------------------------------------------------------
section("STEP 1 - LOAD DATA")
cancer_data = load_breast_cancer()
print(f"Number of samples: {len(cancer_data.data)}")
print(f"Number of features: {len(cancer_data.feature_names)}")
print(f"Target classes (sklearn order): {cancer_data.target_names}")

df = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)

# IMPORTANT FIX: in sklearn, 0 = malignant and 1 = benign.
# The lab template assumes malignant = 1. We remap so that malignant = 1
# (the positive class), which makes precision/recall measure what we care
# about: catching malignant tumors.
df["target"] = 1 - cancer_data.target
target_names = ["benign", "malignant"]  # index 0 -> benign, 1 -> malignant

print("\nTarget distribution (after remap, 1 = malignant):")
print(f"  Benign (0):    {(df['target'] == 0).sum()}")
print(f"  Malignant (1): {(df['target'] == 1).sum()}")

# ---------------------------------------------------------------------------
# Step 2 - Explore
# ---------------------------------------------------------------------------
section("STEP 2 - EXPLORATION")
print(df[["mean radius", "mean texture", "mean perimeter", "mean area"]].describe().round(2))
print(f"\nMissing values in the whole dataset: {df.isnull().sum().sum()}")

key_features = ["mean radius", "mean texture", "mean perimeter", "mean area"]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, feature in zip(axes.ravel(), key_features):
    ax.hist(df[df["target"] == 0][feature], alpha=0.5, label="Benign", bins=30)
    ax.hist(df[df["target"] == 1][feature], alpha=0.5, label="Malignant", bins=30)
    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")
    ax.set_title(f"Distribution of {feature}")
    ax.legend()
plt.tight_layout()
plt.savefig("figures/feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/feature_distributions.png")

# ---------------------------------------------------------------------------
# Step 3 - Split
# ---------------------------------------------------------------------------
section("STEP 3 - TRAIN/TEST SPLIT")
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
print(f"Malignant share  train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# ---------------------------------------------------------------------------
# Steps 4-6 - Train baseline KNN (k=5), predict, evaluate
# ---------------------------------------------------------------------------
section("STEPS 4-6 - BASELINE KNN (k=5, no scaling)")


def evaluate(model, label):
    """Fit on train, report metrics on train and test."""
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"\n--- {label} ---")
    print(f"Training accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"Test accuracy:     {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Test precision:    {precision_score(y_test, y_test_pred):.4f}")
    print(f"Test recall:       {recall_score(y_test, y_test_pred):.4f}")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print("                 Benign  Malignant")
    print(f"Actual Benign     {cm[0,0]:4d}     {cm[0,1]:4d}")
    print(f"Actual Malignant  {cm[1,0]:4d}     {cm[1,1]:4d}")
    print(classification_report(y_test, y_test_pred, target_names=target_names))


knn = KNeighborsClassifier(n_neighbors=5)
evaluate(knn, "KNN k=5, raw features")

# KNN uses distances, so features on big scales (mean area ~ 600) dominate
# features on small scales (smoothness ~ 0.1). Scaling fixes that.
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
evaluate(knn_scaled, "KNN k=5, StandardScaler")

# ---------------------------------------------------------------------------
# Step 7 - Compare k values
# Tip 1 of the lab: do NOT choose k with the test set.
# We choose k with 5-fold cross-validation on the TRAINING set only,
# and we still show test scores for reference.
# ---------------------------------------------------------------------------
section("STEP 7 - COMPARING K VALUES (scaled)")
k_values = [1, 3, 5, 7, 9, 11]
rows = []
for k in k_values:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    cv_recall = cross_val_score(model, X_train, y_train, cv=5, scoring="recall").mean()
    cv_acc = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rows.append({
        "K": k,
        "CV_Accuracy": cv_acc,
        "CV_Recall": cv_recall,
        "Test_Accuracy": accuracy_score(y_test, y_pred),
        "Test_Precision": precision_score(y_test, y_pred),
        "Test_Recall": recall_score(y_test, y_pred),
    })

results_df = pd.DataFrame(rows)
print(results_df.round(4).to_string(index=False))
results_df.to_csv("results/part1_k_results.csv", index=False)

best_k = int(results_df.loc[results_df["CV_Accuracy"].idxmax(), "K"])
print(f"\nBest k by cross-validated accuracy (train only): {best_k}")

plt.figure(figsize=(10, 6))
for col, marker in [("Test_Accuracy", "o"), ("Test_Precision", "s"),
                    ("Test_Recall", "^"), ("CV_Accuracy", "x")]:
    plt.plot(results_df["K"], results_df[col], marker=marker, label=col)
plt.xlabel("K (number of neighbors)")
plt.ylabel("Score")
plt.title("KNN performance vs K (breast cancer, scaled features)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("figures/knn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/knn_k_comparison.png")
