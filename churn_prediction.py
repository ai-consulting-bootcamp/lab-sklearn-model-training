"""
Customer Churn Prediction with KNN (Part 2)
Author: Simon Deichsel
Description: Predict whether a telecom customer will churn (leave) using KNN.

Dataset: Telco Customer Churn (7,043 customers, 21 columns)
         data/Telco-Customer-Churn.csv
         (same file as Kaggle "blastchar/telco-customer-churn", downloaded from IBM's public GitHub mirror)

How to run:
  - whole script:  python churn_prediction.py
  - step by step:  open in VS Code and click "Run Cell" above each "# %%" block
"""

# %% Step 1: Load and explore the data
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report)

import os
from pathlib import Path

# Work from the script's own folder, so the data path and saved PNGs work no matter where
# this is started from (terminal, VS Code "Run Cell", Interactive Window).
try:
    LAB_DIR = Path(__file__).resolve().parent
except NameError:  # interactive sessions may not define __file__
    LAB_DIR = next(p.parent.parent for p in Path.cwd().rglob("data/Telco-Customer-Churn.csv"))
os.chdir(LAB_DIR)
print("Working directory:", Path.cwd())

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Shape:", df.shape)
print("\nColumns and data types:")
print(df.dtypes)
print("\nMissing values (NaN) per column:", df.isnull().sum().sum())

# Trap: TotalCharges is stored as TEXT because some rows contain a blank " " instead of a number
print("TotalCharges dtype:", df["TotalCharges"].dtype)
print("Blank TotalCharges values:", (df["TotalCharges"].str.strip() == "").sum())

print("\nTarget distribution:")
print(df["Churn"].value_counts())
print(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")
# -> imbalanced: ~73% stay, ~27% churn. A model that always says "No" would already have ~73% accuracy.

# %% Step 1b: Visualize key features
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# Churn rate by contract type
(df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
   .plot(kind="bar", ax=axes[0, 0], color="tab:red"))
axes[0, 0].set_title("Churn rate by contract type (%)")
axes[0, 0].set_ylabel("% churned")
axes[0, 0].tick_params(axis="x", rotation=0)

# Churn rate by payment method
(df.groupby("PaymentMethod")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
   .sort_values().plot(kind="barh", ax=axes[0, 1], color="tab:orange"))
axes[0, 1].set_title("Churn rate by payment method (%)")
axes[0, 1].set_xlabel("% churned")

# Tenure distribution
for label, color in [("No", "tab:blue"), ("Yes", "tab:red")]:
    axes[1, 0].hist(df[df["Churn"] == label]["tenure"], bins=30, alpha=0.5, label=f"Churn={label}", color=color)
axes[1, 0].set_title("Tenure (months as customer)")
axes[1, 0].set_xlabel("tenure"); axes[1, 0].legend()

# Monthly charges distribution
for label, color in [("No", "tab:blue"), ("Yes", "tab:red")]:
    axes[1, 1].hist(df[df["Churn"] == label]["MonthlyCharges"], bins=30, alpha=0.5, label=f"Churn={label}", color=color)
axes[1, 1].set_title("Monthly charges ($)")
axes[1, 1].set_xlabel("MonthlyCharges"); axes[1, 1].legend()

plt.tight_layout()
plt.savefig("churn_eda.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Step 2: Data preprocessing
data = df.copy()

# 2a. Fix TotalCharges: text -> number. Blanks become NaN.
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
print("Rows with missing TotalCharges:", data["TotalCharges"].isna().sum())
print(data.loc[data["TotalCharges"].isna(), ["tenure", "MonthlyCharges", "TotalCharges"]].head())
# All of them have tenure = 0 -> brand-new customers who have not been billed yet.
# So the logical value is 0, not the median.
data["TotalCharges"] = data["TotalCharges"].fillna(0)

# 2b. Drop the ID column (unique per customer -> no predictive signal)
data = data.drop(columns=["customerID"])

# 2c. Target to 0/1
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# 2d. Encode categorical columns
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    data[col] = data[col].map({"Yes": 1, "No": 0})
data["gender"] = data["gender"].map({"Male": 1, "Female": 0})

# Columns with 3+ categories -> one-hot encoding (one 0/1 column per category)
multi_cols = data.select_dtypes(exclude="number").columns.tolist()
print("\nOne-hot encoding:", multi_cols)
data = pd.get_dummies(data, columns=multi_cols, drop_first=True, dtype=int)

print("Shape after encoding:", data.shape)
print("Any non-numeric columns left?", data.select_dtypes(exclude="number").columns.tolist())
print("Any NaN left?", data.isnull().sum().sum())

# 2e. Separate features and target
X = data.drop(columns=["Churn"])
y = data["Churn"]
print(f"\nX: {X.shape}, y: {y.shape}")

# %% Step 3: Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
print(f"Churn rate train: {y_train.mean() * 100:.1f}% | test: {y_test.mean() * 100:.1f}%")


# %% Step 4: Train a KNN model (k=5) -- first WITHOUT scaling, like Part 1
def evaluate(model, name):
    """Print and return the main test metrics for a fitted model (positive class = churn = 1)."""
    pred = model.predict(X_test)
    metrics = {
        "Model": name,
        "Train acc": accuracy_score(y_train, model.predict(X_train)),
        "Test acc": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
    }
    cm = confusion_matrix(y_test, pred)
    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        if k != "Model":
            print(f"{k:10s}: {v:.4f}")
    print("Confusion matrix:")
    print("                 Pred Stay  Pred Churn")
    print(f"Actual Stay        {cm[0, 0]:5d}      {cm[0, 1]:5d}")
    print(f"Actual Churn       {cm[1, 0]:5d}      {cm[1, 1]:5d}")
    print(classification_report(y_test, pred, target_names=["Stay", "Churn"]))
    return metrics


knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

# %% Step 5: Make predictions and evaluate
m_raw = evaluate(knn_raw, "KNN k=5, unscaled")

# Baseline for comparison: always predict "no churn"
print(f"Baseline 'always No' accuracy: {(y_test == 0).mean():.4f}")

# %% Step 5b: Same model WITH feature scaling (Bonus Challenge 1)
# KNN measures distance. Without scaling, TotalCharges (0-8,700) dominates every 0/1 column.
# StandardScaler gives every feature mean 0 / std 1. The pipeline fits the scaler on train data only
# (no information from the test set leaks into training).
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_train, y_train)
m_scaled = evaluate(knn_scaled, "KNN k=5, scaled")

# %% Step 6: Experiment with different K values
# K is chosen with 5-fold cross-validation on the TRAINING set (lab Tip 1: never tune on the test set).
# Test metrics are printed only for documentation.
k_values = [1, 3, 5, 7, 9, 11, 15]
rows = []
for k in k_values:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    cv_acc = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
    cv_rec = cross_val_score(model, X_train, y_train, cv=5, scoring="recall").mean()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({"K": k, "CV acc": cv_acc, "CV recall": cv_rec,
                 "Test acc": accuracy_score(y_test, pred),
                 "Test precision": precision_score(y_test, pred),
                 "Test recall": recall_score(y_test, pred)})

k_df = pd.DataFrame(rows)
print(k_df.round(4).to_string(index=False))

best_k = int(k_df.loc[k_df["CV acc"].idxmax(), "K"])
print(f"\nBest K by cross-validated accuracy: {best_k}")

plt.figure(figsize=(10, 6))
plt.plot(k_df["K"], k_df["CV acc"], marker="o", label="CV accuracy (used to choose K)")
plt.plot(k_df["K"], k_df["Test acc"], marker="s", linestyle="--", label="Test accuracy")
plt.plot(k_df["K"], k_df["Test precision"], marker="^", label="Test precision (churn)")
plt.plot(k_df["K"], k_df["Test recall"], marker="v", label="Test recall (churn)")
plt.axvline(best_k, color="green", linestyle=":", label=f"Chosen K = {best_k}")
plt.xlabel("K (number of neighbors)"); plt.ylabel("Score")
plt.title("Churn KNN (scaled): performance vs K")
plt.xticks(k_values); plt.legend(); plt.grid(alpha=0.3)
plt.savefig("churn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Step 6b: Final model with the chosen K
final_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(X_train, y_train)
m_final = evaluate(final_model, f"FINAL: KNN k={best_k}, scaled")

summary = pd.DataFrame([m_raw, m_scaled, m_final]).set_index("Model")
print("\n=== Model comparison ===")
print(summary.round(4))

# %% Step 7: Which features matter? (correlation of each feature with churn)
corr = data.corr()["Churn"].drop("Churn").sort_values()
print("Strongest positive (more churn):\n", corr.tail(6).round(3))
print("\nStrongest negative (less churn):\n", corr.head(6).round(3))

plt.figure(figsize=(9, 8))
top = pd.concat([corr.head(8), corr.tail(8)])
top.plot(kind="barh", color=["tab:blue" if v < 0 else "tab:red" for v in top])
plt.title("Correlation with churn (red = more churn, blue = less churn)")
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("churn_feature_correlation.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Step 7b: Analysis and recommendations
# (Written after running the script -- see lab_proof.md for the full write-up.)
#
# Accuracy: final model (scaled, K=15) = 77.0% test accuracy, precision 0.57, recall 0.54.
#           The 'always No' baseline is 73.5%, so KNN adds only ~3.5 points: accuracy alone is
#           misleading on this imbalanced dataset (26.5% churn). It catches 201 of 374 churners.
# Scaling:  surprise -- at K=5 scaling LOWERED accuracy (76.6% -> 74.7%) but RAISED churn recall
#           (0.43 -> 0.50). Unscaled, the model is driven almost only by TotalCharges/MonthlyCharges/
#           tenure and plays it safe ("No"); scaled, all 30 features count, it flags more churners.
#           For churn, recall is the business goal, so scaling is still the right choice.
# K:        cross-validated accuracy rises steadily from K=1 (71.4%) to K=15 (78.4%) -- larger K
#           smooths out noise. The curve has not peaked yet, so K>15 could be tested next.
# Features: tenure (-0.35), two-year contract (-0.30) -> customers stay;
#           fiber optic internet (+0.31), electronic check payment (+0.30), monthly charges (+0.19),
#           paperless billing (+0.19), senior citizen (+0.15) -> customers churn.
# Recommendations:
#   1. Offer incentives to move month-to-month customers to 1- or 2-year contracts.
#   2. Focus retention on the first months of a customer's tenure (onboarding).
#   3. Investigate fiber optic customers (price/quality complaints?).
#   4. Push automatic payment methods instead of electronic check.
# Limitations:
#   - KNN still misses 46% of churners (173 of 374) -> many lost customers go unflagged.
#   - Only ~3.5 points better than the naive baseline; try LogisticRegression/RandomForest next.
#   - KNN gives no feature importances; correlation is not causation.
#   - One-hot columns and scaled numbers are treated as equally important in the distance.
#   - Single test split of 1,409 customers; numbers would move by 1-2 points with another split.
