import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Step 1: Setting Up and Loading Data
print("=" * 50)
print("PART 1 - STEP 1: LOADING DATA")
print("=" * 50)

cancer_data = load_breast_cancer()
print(f"Samples: {len(cancer_data.data)}, Features: {len(cancer_data.feature_names)}")
print(f"Target classes: {list(cancer_data.target_names)}")

df = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
df["target"] = cancer_data.target

print("\nFirst 5 rows:")
print(df.head())
print("\nTarget distribution:")
print(df["target"].value_counts())
print(f"Benign (0): {(df['target'] == 0).sum()}, Malignant (1): {(df['target'] == 1).sum()}")

# Step 2: Data Exploration
print("\n" + "=" * 50)
print("PART 1 - STEP 2: DATA EXPLORATION")
print("=" * 50)

print(df.describe().iloc[:, :5])
missing = df.isnull().sum()
print(f"Total missing values: {missing.sum()}")

key_features = ["mean radius", "mean texture", "mean perimeter", "mean area"]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

for idx, feature in enumerate(key_features):
    axes[idx].hist(df[df["target"] == 0][feature], alpha=0.5, label="Benign", bins=30)
    axes[idx].hist(df[df["target"] == 1][feature], alpha=0.5, label="Malignant", bins=30)
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel("Frequency")
    axes[idx].set_title(f"Distribution of {feature}")
    axes[idx].legend()

plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved visualization to 'feature_distributions.png'")

# Step 3: Splitting the Data
print("\n" + "=" * 50)
print("PART 1 - STEP 3: SPLITTING THE DATA")
print("=" * 50)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]} samples, Test size: {X_test.shape[0]} samples")
print(f"Train class ratio (1): {y_train.mean():.3f} | Test class ratio (1): {y_test.mean():.3f}")

# Step 4: Training the KNN Model
print("\n" + "=" * 50)
print("PART 1 - STEP 4: TRAINING KNN (K=5)")
print("=" * 50)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print(f"KNN trained with k={knn.n_neighbors}")

# Step 5: Making Predictions
print("\n" + "=" * 50)
print("PART 1 - STEP 5: MAKING PREDICTIONS")
print("=" * 50)

y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)
print(f"Train predictions: {len(y_train_pred)}, Test predictions: {len(y_test_pred)}")
print(f"Sample actual vs predicted (first 10): {list(zip(y_test.iloc[:10], y_test_pred[:10]))}")

# Step 6: Evaluating Model Performance
print("\n" + "=" * 50)
print("PART 1 - STEP 6: MODEL EVALUATION")
print("=" * 50)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
cm = confusion_matrix(y_test, y_test_pred)

print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
print(f"Test Accuracy:     {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"Test Precision:    {test_prec:.4f}")
print(f"Test Recall:       {test_rec:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=cancer_data.target_names))

# Step 7: Experimenting with Different K Values
print("\n" + "=" * 50)
print("PART 1 - STEP 7: COMPARING K VALUES")
print("=" * 50)

k_values = [1, 3, 5, 7, 9, 11]
results = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    results.append({"K": k, "Accuracy": acc, "Precision": prec, "Recall": rec})
    print(f"K={k:2d} | Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f}")

results_df = pd.DataFrame(results)
best_row = results_df.loc[results_df["Accuracy"].idxmax()]
print(f"\nBest K: {int(best_row['K'])} (Accuracy: {best_row['Accuracy']:.4f})")

plt.figure(figsize=(10, 6))
plt.plot(results_df["K"], results_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker="s", label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker="^", label="Recall")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Score")
plt.title("Part 1: Breast Cancer KNN Performance vs K")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("knn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved visualization to 'knn_k_comparison.png'")
