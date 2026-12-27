# Customer Churn Prediction with KNN
# Author: Isata Dionne Koroma
# Lab M1.03 - Part 2

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import cross_validate, StratifiedKFold

# Step 1: Load and explore the data

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset shape:", df.shape)
print(df.head())

# Explore dataset structure
print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nSummary statistics:")
print(df.describe())

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Visualise customer churn distribution
df["Churn"].value_counts().plot(
    kind="bar",
    color=["green", "red"]
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("churn_distribution.png", dpi=150)
plt.close()

# Visualise key features by churn status
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

df.boxplot(column="tenure", by="Churn", ax=axes[0])
axes[0].set_title("Customer Tenure by Churn")
axes[0].set_ylabel("Months")

df.boxplot(column="MonthlyCharges", by="Churn", ax=axes[1])
axes[1].set_title("Monthly Charges by Churn")
axes[1].set_ylabel("Monthly Charges")

plt.suptitle("")
plt.tight_layout()
plt.savefig("churn_feature_distributions.png", dpi=150)
plt.close()

# Step 1 - Observations and Conclusion
#
# The dataset contains 7043 customers and 21 columns.
# 5174 customers stayed (73.46%).
# 1869 customers churned (26.54%).
#
# The target variable shows class imbalance.
# Customers who churned generally had shorter
# subscription durations and higher monthly charges.
#
# TotalCharges was identified as an object column
# and requires further investigation.
#
# The visualisations were saved as:
# churn_distribution.png
# churn_feature_distributions.png

# Step 2: Data Preprocessing

# Convert TotalCharges to a numerical data type
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check for hidden missing values
print("\nMissing values after conversion:")
print(df["TotalCharges"].isnull().sum())

# Investigate affected customers
print(df.loc[
    df["TotalCharges"].isnull(),
    ["tenure", "MonthlyCharges", "TotalCharges"]
])

# Handle missing TotalCharges for zero-tenure customers
# Assumption: no accumulated charges after zero months.

mask = df["TotalCharges"].isnull() & (df["tenure"] == 0)

df.loc[mask, "TotalCharges"] = 0

# Verify data quality after preprocessing
print("\nRemaining missing values:")
print(df.isnull().sum().sum())

print("Dataset shape after cleaning:", df.shape)
print("TotalCharges data type:", df["TotalCharges"].dtype)

# Remove customer identifier from the model features
df = df.drop(columns=["customerID"])

# Encode the target variable
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Verify features and target
print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

print("\nEncoded target distribution:")
print(y.value_counts())

# Identify numerical and categorical features

numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# Define preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ],
    remainder="passthrough"
)

print("\nPreprocessor created successfully.")

# Step 3: Split the dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting class distribution:")
print(y_test.value_counts(normalize=True) * 100)

# Step 4: Train the KNN model

# Combine preprocessing and classification
knn = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])

# Train the model on the training dataset
knn.fit(X_train, y_train)

print("\nKNN model trained successfully.")
print("Number of neighbours: 5")
print("Training samples:", len(X_train))

# Step 5: Make predictions

# Generate predictions
y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)

# Display number of predictions
print("\nTraining predictions:", len(y_train_pred))
print("Testing predictions:", len(y_test_pred))

# Compare actual and predicted labels
comparison = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_test_pred
})

print("\nFirst 10 test predictions:")
print(comparison.head(10))

# Step 6: Evaluate model performance

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

# Majority-class baseline
baseline_accuracy = (y_test == 0).mean()

# Display performance metrics
print("\nModel Performance")
print(f"Training accuracy: {train_accuracy:.2%}")
print(f"Testing accuracy: {test_accuracy:.2%}")
print(f"Precision: {test_precision:.2%}")
print(f"Recall: {test_recall:.2%}")
print(f"F1-score: {test_f1:.2%}")
print(f"Baseline accuracy: {baseline_accuracy:.2%}")

# Create confusion matrix

test_confusion = confusion_matrix(
    y_test, y_test_pred, labels=[0, 1]
)

confusion_df = pd.DataFrame(
    test_confusion,
    index=["Actual No Churn", "Actual Churn"],
    columns=["Predicted No Churn", "Predicted Churn"]
)

print("\nConfusion Matrix:")
print(confusion_df)

# Generate classification report

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_test_pred,
    labels=[0, 1],
    target_names=["No Churn", "Churn"],
    digits=4
))

# Step 6 - Observations and Conclusion
#
# The baseline KNN model (K = 5) achieved:
# Training accuracy: 83.62%
# Testing accuracy: 75.87%
# Churn precision: 54.43%
# Churn recall: 55.88%
# Churn F1-score: 55.15%
# Weighted F1-score: 75.97%
#
# The confusion matrix identified:
# 860 true negatives
# 209 true positives
# 175 false positives
# 165 false negatives
#
# Overall, 1069 of 1409 test customers were correctly
# classified.
#
# The model outperformed the majority-class baseline
# of 73.46% by 2.41 percentage points.
#
# The training and testing accuracy gap of 7.75
# percentage points suggests possible overfitting.
#
# The model performs better at identifying customers
# who stay than customers who leave.
#
# Missing 165 actual churners represents potential
# missed opportunities for customer retention.
#
# Class imbalance remains a limitation.
# Further optimisation is required before considering
# real-world business deployment.

# Step 7: Experiment with different K values

# Define K values
k_values = [1, 3, 5, 7, 9, 11, 15]

# Set up stratified five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

print("\nCross-validation setup complete.")

# Evaluate different K values

results = []

for k in k_values:
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=k))
    ])

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    results.append({
        "K": k,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1-score": scores["test_f1"].mean()
    })

# Convert results into a DataFrame
results_df = pd.DataFrame(results)

print("\nCross-validation results:")
print(results_df.round(4).to_string(index=False))

# Select the best K based on validation F1-score
best_k = int(
    results_df.loc[results_df["F1-score"].idxmax(), "K"]
)

print("\nBest K value:", best_k)

# Visualise cross-validation performance

plt.figure(figsize=(10, 6))

for metric in ["Accuracy", "Precision", "Recall", "F1-score"]:
    plt.plot(
        results_df["K"],
        results_df[metric],
        marker="o",
        label=metric
    )

plt.axvline(
    x=best_k,
    color="black",
    linestyle="--",
    label=f"Best K = {best_k}"
)

plt.title("Customer Churn - KNN Performance vs K Value")
plt.xlabel("K (Number of Neighbours)")
plt.ylabel("Cross-validation Score")
plt.xticks(k_values)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "churn_knn_k_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nK-value comparison graph saved successfully.")

# Train the optimised KNN model

best_knn = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=best_k))
])

best_knn.fit(X_train, y_train)

# Generate predictions on the test dataset
best_test_pred = best_knn.predict(X_test)

# Evaluate the optimised model
best_accuracy = accuracy_score(y_test, best_test_pred)
best_precision = precision_score(y_test, best_test_pred)
best_recall = recall_score(y_test, best_test_pred)
best_f1 = f1_score(y_test, best_test_pred)

# Compare initial and optimised models
model_comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "K=5": [test_accuracy, test_precision, test_recall, test_f1],
    f"K={best_k}": [
        best_accuracy,
        best_precision,
        best_recall,
        best_f1
    ]
})

print("\nFinal Model Comparison:")
print(model_comparison.round(4).to_string(index=False))

# Display optimised confusion matrix
print("\nOptimised Confusion Matrix:")

print(confusion_matrix(
    y_test,
    best_test_pred,
    labels=[0, 1]
))

# Display optimised classification report
print("\nOptimised Classification Report:")

print(classification_report(
    y_test,
    best_test_pred,
    labels=[0, 1],
    target_names=["No Churn", "Churn"],
    digits=4
))

# Step 7 - Observations and Conclusion
#
# Seven K values (1, 3, 5, 7, 9, 11, 15) were
# evaluated using five-fold stratified cross-validation.
#
# K = 15 achieved the highest mean validation
# F1-score of 58.47% and accuracy of 78.72%.
#
# K = 15 was selected based on validation F1-score
# because the dataset contains class imbalance.
#
# The optimised model achieved the following
# independent test results:
#
# Accuracy: 77.93%
# Precision: 58.77%
# Recall: 56.42%
# F1-score: 57.57%
# Weighted F1-score: 77.78%
#
# The optimised confusion matrix identified:
# 887 true negatives
# 211 true positives
# 148 false positives
# 163 false negatives
#
# All four test performance metrics improved
# compared with the initial K = 5 model.
#
# The optimised model correctly classified
# 1098 of 1409 customers.
#
# The test set was not used for K-value selection.
#
# Business recommendations:
# Investigate targeted retention campaigns for
# customers with shorter tenure and higher charges.
# Assess the costs of false churn alerts and missed
# retention opportunities.
#
# Limitations:
# Class imbalance remains a challenge.
# K = 15 was the best among the tested values,
# but larger K values could also be investigated.
# Further validation and comparison with other
# algorithms are recommended before deployment.