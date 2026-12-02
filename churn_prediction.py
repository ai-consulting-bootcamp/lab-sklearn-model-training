# Author: Ha Son Phuong
# Part 2: Customer Churn Prediction

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Step 1: Load and Explore the Data

df = pd.read_csv("customer_churn.csv")

print(df.head())
print(df.shape)
print(df.columns)
df.info()
print(df.describe())
print(df.isnull().sum())

print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

df["Churn"].value_counts().plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()

plt.figure()
plt.hist(df[df["Churn"] == "No"]["tenure"], alpha=0.5, label="Stayed")
plt.hist(df[df["Churn"] == "Yes"]["tenure"], alpha=0.5, label="Left")
plt.title("Customer Tenure by Churn")
plt.xlabel("Months")
plt.ylabel("Number of Customers")
plt.legend()
plt.show()

plt.figure()
plt.hist(df[df["Churn"] == "No"]["MonthlyCharges"], alpha=0.5, label="Stayed")
plt.hist(df[df["Churn"] == "Yes"]["MonthlyCharges"], alpha=0.5, label="Left")
plt.title("Monthly Charges by Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")
plt.legend()
plt.show()

pd.crosstab(df["Contract"], df["Churn"]).plot(kind="bar")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.show()

# Observation:
# The original dataset contains 7,043 customers and 21 columns.
# 5,174 customers stayed and 1,869 left.
# The dataset is imbalanced. Tenure, monthly charges and contract
# type are useful features to investigate for customer churn.

# Step 2: Data Preprocessing

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(df.isnull().sum())
df = df.dropna()

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df = pd.get_dummies(df, columns=df.drop(["customerID", "Churn"], axis=1).select_dtypes(include=["object", "string"]).columns, dtype=int)
print(df.head())

df = df.drop("customerID", axis=1)
print(df.columns)

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Missing values in X:", X.isnull().sum().sum())
print("Missing values in y:", y.isnull().sum())
print("Target distribution:")
print(y.value_counts())
print("Feature data types:")
print(X.dtypes)
print(X.dtypes.value_counts())

# Observation:
# I removed 11 rows with missing values and excluded customerID.
# After encoding, there are 7,032 customers and 45 numerical features.
# No missing values remain. 0 means stayed and 1 means churned.
# 73.42% of customers stayed and 26.58% left.

# Step 3: Split the Data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)
print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)
print("\nTest target distribution:")
print(y_test.value_counts(normalize=True) * 100)

# Observation:
# The training set contains 5,625 customers and the test set 1,407.
# Both sets have almost the same churn distribution.

# Step 4: Train a KNN Model

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")

# Step 5: Make Predictions and Evaluate

y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)

print("Training predictions:", len(y_train_pred))
print("Test predictions:", len(y_test_pred))
print("Predicted values:", y_test_pred[:30])
print("Actual values:   ", y_test.values[:30])

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)

print("=== Model Performance ===")
print(f"Training Accuracy: {train_accuracy:.2%}")
print(f"Test Accuracy: {test_accuracy:.2%}")
print(f"Test Precision: {test_precision:.2%}")
print(f"Test Recall: {test_recall:.2%}")

test_confusion = confusion_matrix(y_test, y_test_pred)
print("=== Confusion Matrix ===")
print("                 Predicted")
print("               Stayed  Churned")
print(f"Actual Stayed  {test_confusion[0,0]:6d}  {test_confusion[0,1]:7d}")
print(f"       Churned {test_confusion[1,0]:6d}  {test_confusion[1,1]:7d}")

print("=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=["Stayed", "Churned"]))

# Observation from my notebook run:
# K=5 achieved 83.25% training accuracy and 74.98% test accuracy.
# Precision was 53.57% and recall was 44.12%.
# The model identified 165 out of 374 churners and missed 209.
# Accuracy is only slightly higher than the 73.42% baseline.

# Step 6: Experiment and Improve

X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_sub, y_train_sub)
    y_pred_temp = knn_temp.predict(X_val)

    acc = accuracy_score(y_val, y_pred_temp)
    prec = precision_score(y_val, y_pred_temp)
    rec = recall_score(y_val, y_pred_temp)

    results.append({"K": k, "Accuracy": acc, "Precision": prec, "Recall": rec})

results_df = pd.DataFrame(results)
print(results_df)

best_k = results_df.loc[results_df["Accuracy"].idxmax(), "K"]
best_k_recall = results_df.loc[results_df["Recall"].idxmax(), "K"]

print("Best K value:", best_k)
print(f"Highest validation accuracy: {results_df['Accuracy'].max():.2%}")
print("Best K value for recall:", best_k_recall)
print(f"Highest validation recall: {results_df['Recall'].max():.2%}")

plt.figure(figsize=(10, 6))
plt.plot(results_df["K"], results_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker="s", label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker="^", label="Recall")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Score")
plt.title("Customer Churn - KNN Performance vs K Value")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("churn_k_comparison.png")
plt.show()

# Observation:
# I compared seven K values using validation data rather than test data.
# In my notebook run, K=15 had the highest validation accuracy.
# The validation scores and best K for recall are printed above.
# Higher K does not necessarily mean better performance.

# Step 7: Analysis and Recommendations

knn_final = KNeighborsClassifier(n_neighbors=int(best_k))
knn_final.fit(X_train, y_train)
y_final_pred = knn_final.predict(X_test)

print("Best K:", best_k)
print(f"Accuracy: {accuracy_score(y_test, y_final_pred):.2%}")
print(f"Precision: {precision_score(y_test, y_final_pred):.2%}")
print(f"Recall: {recall_score(y_test, y_final_pred):.2%}")
print(confusion_matrix(y_test, y_final_pred))

print(df.groupby("Churn")[["tenure", "MonthlyCharges"]].mean())

print("Month-to-month churn rate:")
print(df[df["Contract_Month-to-month"] == 1]["Churn"].mean() * 100)
print("One-year contract churn rate:")
print(df[df["Contract_One year"] == 1]["Churn"].mean() * 100)
print("Two-year contract churn rate:")
print(df[df["Contract_Two year"] == 1]["Churn"].mean() * 100)

# Final model performance from my notebook run:
# K=15 achieved 76.69% accuracy, 59.91% precision and 37.17% recall.
# Accuracy and precision improved compared to K=5, but recall decreased.
# The model missed 235 out of 374 actual churners.

# Relevant features:
# Customers who left had an average tenure of 17.98 months,
# compared with 37.65 months for customers who stayed.
# Average monthly charges were 74.44 for customers who left
# and 61.31 for customers who stayed.
# Churn rates were 42.71% for monthly contracts, 11.28% for
# one-year contracts and 2.85% for two-year contracts.

# Business recommendations:
# I would improve onboarding, review pricing and test incentives
# for longer-term contracts. I would prioritize improving recall
# before using the model for customer retention campaigns.

# Limitations:
# The dataset is imbalanced and feature scaling was not applied.
# Only KNN was tested and the model misses many churners.
# K=5 was already evaluated on the test data before tuning.
# The feature comparisons show associations, not causation
# or measured model feature importance.

# Conclusion:
# Higher accuracy does not necessarily mean a better business result.
# Evaluation metrics should reflect the business objective.
