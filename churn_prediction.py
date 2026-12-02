
"""
CUSTOMER CHURN PREDICTION USING K-NEAREST NEIGHBORS (KNN)

Lab: sklearn Model Training + Evaluation

Description:
Load and explore the Telco Customer Churn dataset,
preprocess the data, train a KNN classifier, compare
different K values, evaluate the final model, and
provide business recommendations.
"""

# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 2. LOAD AND EXPLORE THE DATASET
# ==========================================

print("\nCUSTOMER CHURN PREDICTION")
print("=" * 50)

# Locate the CSV file in the same folder as this script

folder_path = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    folder_path,
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("Working folder:", folder_path)
print("CSV file found:", os.path.exists(file_path))

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "The Telco Customer Churn CSV file was not found. "
        "Please place it in the same folder as this Python script."
    )

# Load the dataset

churn_df = pd.read_csv(file_path)

print("\nDATASET OVERVIEW")
print("=" * 50)

print("Dataset shape:", churn_df.shape)

print("\nColumn names:")
print(churn_df.columns.tolist())

print("\nData types:")
print(churn_df.dtypes)

print("\nMissing values:")
print(churn_df.isnull().sum())

print("\nChurn distribution:")
print(churn_df["Churn"].value_counts())

print("\nChurn percentages:")
print(churn_df["Churn"].value_counts(normalize=True) * 100)

print("\nSummary statistics:")
print(churn_df[["SeniorCitizen", "tenure", "MonthlyCharges"]].describe())


# ==========================================
# 3. VISUALIZE THE DATA
# ==========================================

# Churn distribution

plt.figure(figsize=(7, 5))
churn_df["Churn"].value_counts().plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(folder_path, "churn_distribution.png"),
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# Tenure by churn

plt.figure(figsize=(8, 5))

churn_df[churn_df["Churn"] == "No"]["tenure"].hist(
    alpha=0.5,
    label="No Churn",
    bins=30
)

churn_df[churn_df["Churn"] == "Yes"]["tenure"].hist(
    alpha=0.5,
    label="Churn",
    bins=30
)

plt.title("Customer Tenure by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(folder_path, "tenure_by_churn.png"),
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# Monthly charges by churn

plt.figure(figsize=(8, 5))

churn_df[churn_df["Churn"] == "No"]["MonthlyCharges"].hist(
    alpha=0.5,
    label="No Churn",
    bins=30
)

churn_df[churn_df["Churn"] == "Yes"]["MonthlyCharges"].hist(
    alpha=0.5,
    label="Churn",
    bins=30
)

plt.title("Monthly Charges by Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(folder_path, "monthly_charges_by_churn.png"),
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 4. DATA PREPROCESSING
# ==========================================

print("\nDATA PREPROCESSING")
print("=" * 50)

# Convert TotalCharges into numeric values.
# Blank values will become NaN.

churn_df["TotalCharges"] = pd.to_numeric(
    churn_df["TotalCharges"],
    errors="coerce"
)

# Fill missing values using the median

median_total_charges = churn_df["TotalCharges"].median()

churn_df["TotalCharges"] = churn_df["TotalCharges"].fillna(
    median_total_charges
)

print("Missing TotalCharges filled with median:", median_total_charges)
print("Missing values remaining:", churn_df.isnull().sum().sum())

# Convert target variable:
# 0 = No Churn
# 1 = Churn

y = churn_df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Remove target and customerID from the features

X = churn_df.drop(
    columns=["Churn", "customerID"]
)

print("\nOriginal number of features:", X.shape[1])

# Convert categorical variables into numeric columns

X_encoded = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

print("Number of features after encoding:", X_encoded.shape[1])

print("\nFeatures shape:", X_encoded.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


# ==========================================
# 5. SPLIT THE DATA
# ==========================================

print("\nTRAIN / TEST SPLIT")
print("=" * 50)

# 80% training and 20% testing.
# Stratification maintains the churn proportions.

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

# Create a separate validation set from the training data.
# The test set remains untouched during K selection.

X_train_small, X_validation, y_train_small, y_validation = (
    train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )
)

print("Training subset:", X_train_small.shape)
print("Validation set:", X_validation.shape)


# ==========================================
# 6. COMPARE DIFFERENT K VALUES
# ==========================================

print("\nKNN VALIDATION RESULTS")
print("=" * 50)

# Scale the validation training and validation data.
# Fit the scaler only on the training subset.

validation_scaler = StandardScaler()

X_train_small_scaled = validation_scaler.fit_transform(
    X_train_small
)

X_validation_scaled = validation_scaler.transform(
    X_validation
)

k_values = [1, 3, 5, 7, 9, 11, 15]

results = []

for k in k_values:

    knn_temp = KNeighborsClassifier(
        n_neighbors=k
    )

    knn_temp.fit(
        X_train_small_scaled,
        y_train_small
    )

    y_validation_pred = knn_temp.predict(
        X_validation_scaled
    )

    accuracy = accuracy_score(
        y_validation,
        y_validation_pred
    )

    precision = precision_score(
        y_validation,
        y_validation_pred,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        y_validation_pred,
        zero_division=0
    )

    results.append({
        "K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall
    })

results_df = pd.DataFrame(results)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format
        }
    )
)

# Select the best K based on validation accuracy

best_k = int(
    results_df.loc[
        results_df["Accuracy"].idxmax(),
        "K"
    ]
)

print("\nSelected K value:", best_k)


# ==========================================
# 7. VISUALIZE K COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["K"],
    results_df["Accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    results_df["K"],
    results_df["Precision"],
    marker="s",
    label="Precision"
)

plt.plot(
    results_df["K"],
    results_df["Recall"],
    marker="^",
    label="Recall"
)

plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Score")
plt.title("KNN Performance vs K Value")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(folder_path, "churn_knn_k_comparison.png"),
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 8. SCALE THE FULL TRAINING AND TEST SETS
# ==========================================

# Fit the final scaler only on the full training set.
# Apply the same transformation to the test set.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 9. INITIAL MODEL: K = 5
# ==========================================

print("\nINITIAL MODEL PERFORMANCE (K=5)")
print("=" * 50)

initial_knn = KNeighborsClassifier(
    n_neighbors=5
)

initial_knn.fit(
    X_train_scaled,
    y_train
)

y_test_pred_initial = initial_knn.predict(
    X_test_scaled
)

initial_accuracy = accuracy_score(
    y_test,
    y_test_pred_initial
)

initial_precision = precision_score(
    y_test,
    y_test_pred_initial,
    zero_division=0
)

initial_recall = recall_score(
    y_test,
    y_test_pred_initial,
    zero_division=0
)

print(f"Accuracy:  {initial_accuracy:.4f}")
print(f"Precision: {initial_precision:.4f}")
print(f"Recall:    {initial_recall:.4f}")


# ==========================================
# 10. FINAL MODEL USING SELECTED K
# ==========================================

print("\nFINAL MODEL PERFORMANCE")
print("=" * 50)

best_knn = KNeighborsClassifier(
    n_neighbors=best_k
)

best_knn.fit(
    X_train_scaled,
    y_train
)

y_test_pred = best_knn.predict(
    X_test_scaled
)

final_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

final_precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

final_recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

print("Selected K value:", best_k)
print(f"Test Accuracy:  {final_accuracy:.4f} ({final_accuracy * 100:.2f}%)")
print(f"Test Precision: {final_precision:.4f}")
print(f"Test Recall:    {final_recall:.4f}")


# ==========================================
# 11. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ==========================================

print("\nFINAL CONFUSION MATRIX")
print("=" * 50)

final_confusion = confusion_matrix(
    y_test,
    y_test_pred
)

print(final_confusion)

print("\nFINAL CLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)


# ==========================================
# 12. COMPARE INITIAL AND FINAL MODELS
# ==========================================

print("\nMODEL COMPARISON")
print("=" * 50)

comparison_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall"],
    "Initial K=5": [
        initial_accuracy,
        initial_precision,
        initial_recall
    ],
    f"Final K={best_k}": [
        final_accuracy,
        final_precision,
        final_recall
    ]
})

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "Initial K=5": "{:.4f}".format,
            f"Final K={best_k}": "{:.4f}".format
        }
    )
)


# ==========================================
# 13. BUSINESS ANALYSIS AND RECOMMENDATIONS
# ==========================================

print("\nBUSINESS ANALYSIS AND RECOMMENDATIONS")
print("=" * 50)

print("\n1. MODEL ACCURACY")

print(
    f"The final KNN model achieved "
    f"{final_accuracy * 100:.2f}% test accuracy."
)

print(
    f"Churn precision: {final_precision * 100:.2f}%"
)

print(
    f"Churn recall: {final_recall * 100:.2f}%"
)

# Calculate correctly identified and missed churners

true_negatives, false_positives, false_negatives, true_positives = (
    final_confusion.ravel()
)

print(
    f"\nCustomers correctly identified as churners: "
    f"{true_positives}"
)

print(
    f"Customers who churned but were missed: "
    f"{false_negatives}"
)

print("\n2. IMPORTANT FEATURES AND OBSERVATIONS")

print(
    "- Customers with shorter tenure appear more likely to churn."
)

print(
    "- Customers with higher monthly charges appear more likely to churn."
)

print(
    "- These observations indicate associations, not causation."
)

print(
    "- KNN does not provide built-in feature importance scores."
)

print("\n3. BUSINESS RECOMMENDATIONS")

print(
    "- Monitor customers more closely during their first months of service."
)

print(
    "- Review pricing and perceived value for customers with higher charges."
)

print(
    "- Consider targeted retention offers for customers showing signs of churn."
)

print(
    "- Monitor retention campaign results and use new data to improve predictions."
)

print("\n4. MODEL LIMITATIONS")

print(
    f"- The model missed {false_negatives} customers who actually churned."
)

print(
    "- Churn recall is relatively low, so some customers at risk may not be identified."
)

print(
    "- The dataset is imbalanced, with more customers staying than leaving."
)

print(
    "- KNN performance is sensitive to feature scaling and feature selection."
)

print(
    "- Results from this dataset may not generalize to other companies or future customers."
)


# ==========================================
# 14. FINAL CONCLUSION
# ==========================================

print("\nCONCLUSION")
print("=" * 50)

print(
    f"The selected KNN model used K={best_k}, "
    f"chosen using the validation dataset."
)

print(
    f"The final model achieved {final_accuracy * 100:.2f}% "
    f"test accuracy."
)

print(
    f"Churn precision was {final_precision * 100:.2f}% "
    f"and churn recall was {final_recall * 100:.2f}%."
)

print(
    "The final model was evaluated on a separate test dataset "
    "that was not used to select K."
)

print(
    "Further improvements are needed before using this model "
    "as a reliable operational churn prediction system."
)

print("\nSCRIPT EXECUTION COMPLETED SUCCESSFULLY.")
