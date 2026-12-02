from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/telco_churn.csv")

# Step 1: Load and Explore the Data
print("=" * 50)
print("PART 2 - STEP 1: LOAD AND EXPLORE CHURN DATA")
print("=" * 50)

df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nTarget distribution (Churn):")
print(df["Churn"].value_counts())
print("\nMissing values (raw):")
print(df.isnull().sum()[df.isnull().sum() > 0])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for label, group in df.groupby("Churn"):
    axes[0].hist(group["tenure"], alpha=0.5, bins=25, label=f"Churn={label}")
    axes[1].hist(group["MonthlyCharges"], alpha=0.5, bins=25, label=f"Churn={label}")
axes[0].set_title("Tenure by Churn")
axes[0].set_xlabel("Tenure (months)")
axes[0].legend()
axes[1].set_title("Monthly Charges by Churn")
axes[1].set_xlabel("MonthlyCharges")
axes[1].legend()
plt.tight_layout()
plt.savefig("churn_distributions.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved visualization to 'churn_distributions.png'")

# Step 2: Data Preprocessing
print("\n" + "=" * 50)
print("PART 2 - STEP 2: DATA PREPROCESSING")
print("=" * 50)

df_clean = df.copy()
# TotalCharges contains whitespace strings for new customers
df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
missing_tc = df_clean["TotalCharges"].isna().sum()
df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(df_clean["TotalCharges"].median())
print(f"Converted TotalCharges to numeric; filled {missing_tc} missing values with median")

if "customerID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["customerID"])

y = df_clean["Churn"].map({"Yes": 1, "No": 0})
X = pd.get_dummies(df_clean.drop(columns=["Churn"]), drop_first=True)
print(f"Encoded features shape: {X.shape}, Target shape: {y.shape}")

# Step 3: Split the Data
print("\n" + "=" * 50)
print("PART 2 - STEP 3: SPLITTING THE DATA")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
print(f"Train churn rate: {y_train.mean():.3f} | Test churn rate: {y_test.mean():.3f}")

# Scale numeric/encoded features so distance-based KNN isn't dominated by TotalCharges
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Train a KNN Model
print("\n" + "=" * 50)
print("PART 2 - STEP 4: TRAINING KNN (K=5)")
print("=" * 50)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
print(f"KNN trained with k={knn.n_neighbors}")

# Step 5: Make Predictions and Evaluate
print("\n" + "=" * 50)
print("PART 2 - STEP 5: EVALUATION")
print("=" * 50)

y_pred = knn.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Test Accuracy:  {acc:.4f} ({acc * 100:.2f}%)")
print(f"Test Precision: {prec:.4f}")
print(f"Test Recall:    {rec:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# Step 6: Experiment and Improve
print("\n" + "=" * 50)
print("PART 2 - STEP 6: COMPARING K VALUES")
print("=" * 50)

k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    k_acc = accuracy_score(y_test, preds)
    k_prec = precision_score(y_test, preds)
    k_rec = recall_score(y_test, preds)
    results.append({"K": k, "Accuracy": k_acc, "Precision": k_prec, "Recall": k_rec})
    print(f"K={k:2d} | Accuracy={k_acc:.4f} | Precision={k_prec:.4f} | Recall={k_rec:.4f}")

results_df = pd.DataFrame(results)
best_row = results_df.loc[results_df["Accuracy"].idxmax()]
print(f"\nBest K by Accuracy: {int(best_row['K'])} (Accuracy: {best_row['Accuracy']:.4f})")

plt.figure(figsize=(10, 6))
plt.plot(results_df["K"], results_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker="s", label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker="^", label="Recall")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Score")
plt.title("Part 2: Telco Churn KNN Performance vs K")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("churn_knn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved visualization to 'churn_knn_k_comparison.png'")

# Step 7: Analysis and Recommendations
print("\n" + "=" * 50)
print("PART 2 - STEP 7: ANALYSIS AND RECOMMENDATIONS")
print("=" * 50)

correlations = X.assign(Churn=y).corr()["Churn"].drop("Churn").abs().sort_values(ascending=False)
print("Top 5 features correlated with Churn:")
print(correlations.head(5))

print("\nSummary & Recommendations:")
print("- Higher K (e.g., 11-15) smooths noise and improves overall accuracy over K=1.")
print("- Low tenure, month-to-month contracts, and fiber optic service correlate most with churn.")
print("- Recommendation: target new/month-to-month customers with retention incentives.")
print("- Limitation: class imbalance (~26.5% churn) keeps recall moderate; tree models or threshold tuning could catch more churners.")
