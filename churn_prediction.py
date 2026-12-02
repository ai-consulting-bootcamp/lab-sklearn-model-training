"""
Part 2 - Customer Churn Prediction with KNN (Telco Customer Churn)
Author: Roots
Description: Predict whether a telecom customer will churn using KNN.

Data:  data/WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 customers, Kaggle / IBM)
Run:   python churn_prediction.py
Outputs: figures/churn_*.png, results/churn_k_results.csv,
         results/churn_feature_correlation.csv
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------------------------------------------------------------------------
# Step 1 - Load and explore
# ---------------------------------------------------------------------------
section("STEP 1 - LOAD AND EXPLORE")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print("\nData types:")
print(df.dtypes.value_counts())

# TotalCharges is stored as text. Some cells contain a blank " " -> it hides
# missing values that isnull() does NOT detect.
print(f"\nTotalCharges dtype before cleaning: {df['TotalCharges'].dtype}")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Missing values after converting TotalCharges to numeric:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTarget distribution:")
print(df["Churn"].value_counts())
print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")

# Visualize a few key features vs churn
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, col in zip(axes[0], ["tenure", "MonthlyCharges"]):
    ax.hist(df[df["Churn"] == "No"][col], bins=30, alpha=0.5, label="Stayed")
    ax.hist(df[df["Churn"] == "Yes"][col], bins=30, alpha=0.5, label="Churned")
    ax.set_title(f"{col} by churn")
    ax.set_xlabel(col)
    ax.legend()
for ax, col in zip(axes[1], ["Contract", "InternetService"]):
    rate = df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean())
    rate.plot(kind="bar", ax=ax, color="#c0504d")
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Churn rate")
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig("figures/churn_feature_exploration.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/churn_feature_exploration.png")

# ---------------------------------------------------------------------------
# Step 2 - Preprocessing
# ---------------------------------------------------------------------------
section("STEP 2 - PREPROCESSING")
# 11 rows have blank TotalCharges. They all have tenure = 0 (brand-new
# customers who have not been billed yet), so 0 is the correct value.
print(f"Tenure of rows with missing TotalCharges: "
      f"{df.loc[df['TotalCharges'].isnull(), 'tenure'].unique()}")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Drop the ID - it identifies a customer, it does not describe behavior
df = df.drop(columns=["customerID"])

# Target to 0/1
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Binary Yes/No columns -> simple mapping
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})
df["gender"] = df["gender"].map({"Female": 1, "Male": 0})

# Multi-category columns -> one-hot encoding
multi_cols = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaymentMethod"]
df = pd.get_dummies(df, columns=multi_cols, drop_first=True, dtype=int)

X = df.drop(columns=["Churn"])
y = df["Churn"]
print(f"Feature matrix: {X.shape[0]} rows x {X.shape[1]} columns (all numeric: "
      f"{all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)})")

# Correlation of each feature with churn (used for the feature analysis)
corr = X.corrwith(y).sort_values()
corr.to_csv("results/churn_feature_correlation.csv", header=["corr_with_churn"])
print("\nTop 5 features linked to MORE churn:")
print(corr.tail(5).round(3).to_string())
print("\nTop 5 features linked to LESS churn:")
print(corr.head(5).round(3).to_string())

plt.figure(figsize=(9, 10))
corr.plot(kind="barh", color=["#4f81bd" if v < 0 else "#c0504d" for v in corr])
plt.title("Correlation of each feature with churn")
plt.xlabel("Pearson correlation")
plt.tight_layout()
plt.savefig("figures/churn_feature_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/churn_feature_correlation.png")

# ---------------------------------------------------------------------------
# Step 3 - Split
# ---------------------------------------------------------------------------
section("STEP 3 - TRAIN/TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Churn rate  train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# ---------------------------------------------------------------------------
# Steps 4-5 - Train KNN (k=5) and evaluate
# ---------------------------------------------------------------------------
section("STEPS 4-5 - BASELINE KNN (k=5)")


def report(model, label):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    print(f"\n--- {label} ---")
    print(f"Accuracy:  {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred):.4f}")
    print(f"Recall:    {recall_score(y_test, pred):.4f}")
    print(f"F1:        {f1_score(y_test, pred):.4f}")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print("                 Stay  Churn")
    print(f"Actual Stay     {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"Actual Churn    {cm[1,0]:5d}  {cm[1,1]:5d}")
    print(classification_report(y_test, pred, target_names=["Stay", "Churn"]))
    return pred


report(KNeighborsClassifier(n_neighbors=5), "KNN k=5, raw features")
report(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
       "KNN k=5, StandardScaler")

baseline_acc = 1 - y_test.mean()
print(f"Reference: always predicting 'Stay' gives {baseline_acc:.4f} accuracy "
      f"and 0 recall -> accuracy alone is misleading here.")

# ---------------------------------------------------------------------------
# Step 6 - Compare k values (choose k on TRAIN with cross-validation)
# ---------------------------------------------------------------------------
section("STEP 6 - COMPARING K VALUES (scaled, k chosen by 5-fold CV on train)")
k_values = [1, 3, 5, 7, 9, 11, 15]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for k in k_values:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring=["accuracy", "precision", "recall", "f1"])
    rows.append({
        "K": k,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Precision": scores["test_precision"].mean(),
        "CV_Recall": scores["test_recall"].mean(),
        "CV_F1": scores["test_f1"].mean(),
    })
results_df = pd.DataFrame(rows)
print(results_df.round(4).to_string(index=False))
results_df.to_csv("results/churn_k_results.csv", index=False)

# Churn is a "catch the churners" problem, so we pick k by F1
# (balance of recall and precision) instead of plain accuracy.
best_k = int(results_df.loc[results_df["CV_F1"].idxmax(), "K"])
print(f"\nBest k by cross-validated F1: {best_k}")

plt.figure(figsize=(10, 6))
for col, marker in [("CV_Accuracy", "o"), ("CV_Precision", "s"),
                    ("CV_Recall", "^"), ("CV_F1", "d")]:
    plt.plot(results_df["K"], results_df[col], marker=marker, label=col)
plt.xlabel("K (number of neighbors)")
plt.ylabel("Cross-validated score (train set)")
plt.title("KNN churn model: performance vs K")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("figures/churn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/churn_k_comparison.png")

# Final model: evaluated ONCE on the untouched test set
section(f"FINAL MODEL - KNN k={best_k}, scaled, evaluated once on test set")
report(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)),
       f"Final KNN k={best_k}")
