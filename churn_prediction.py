"""
Customer Churn Prediction with KNN
Author: Edgar
Description: Predict customer churn for a telecommunications company using KNN.

The script follows the seven steps from instructions.md (Part 2) in order.
Run with:
    python churn_prediction.py
"""

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"
DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 25, 31, 41, 51, 61, 71]

BINARY_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

MULTICATEGORICAL_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


def report_metrics(label, y_true, y_pred):
    """Print the metrics and return them as a dictionary."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
    print(f"\n--- {label} ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    return metrics


def print_confusion_matrix(y_true, y_pred):
    """Print the confusion matrix with clear row and column labels."""
    matrix = confusion_matrix(y_true, y_pred)
    print(f"\n{'Predicted':^30}")
    print(f"{'':17}{'Churn':>7}{'No churn':>10}")
    print(f"{'Actual Churn':17}{matrix[1, 1]:>7}{matrix[1, 0]:>10}")
    print(f"{'Actual No churn':17}{matrix[0, 1]:>7}{matrix[0, 0]:>10}")
    return matrix


# ============================================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 1: LOAD AND EXPLORE THE DATA")
print("#" * 76)

# 1.1 Download the dataset if it is not already next to this script.
if not DATA_PATH.exists():
    print(f"Downloading dataset from {DOWNLOAD_URL}")
    urllib.request.urlretrieve(DOWNLOAD_URL, DATA_PATH)

# 1.2 Load it into a pandas DataFrame.
df = pd.read_csv(DATA_PATH)
print(f"Loaded '{DATA_PATH.name}'")

# 1.3 Explore shape, columns, data types, and missing values.
print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nColumns and data types:")
print(df.dtypes.to_string())

# isna() does not detect the blanks in TotalCharges yet because the column
# is stored as text; those blanks are counted explicitly and fixed in Step 2.
true_missing = int(df.isna().sum().sum())
blank_total_charges = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
print(f"\nMissing values already stored as NaN: {true_missing}")
print(f"Blank strings in TotalCharges (not NaN yet): {blank_total_charges}")

# 1.4 Check the target distribution. Churn is the positive class.
churn_counts = df["Churn"].value_counts()
churn_rate = (df["Churn"] == "Yes").mean()
print(f"\nChurn distribution:\n{churn_counts.to_string()}")
print(f"Churn rate: {churn_rate:.1%}")
print(
    "The classes are imbalanced: predicting 'No churn' for everyone would "
    f"already score {1 - churn_rate:.1%} accuracy."
)

# 1.5 Visualize a few key features: the three numeric columns and the
# churn rate by contract type. TotalCharges is converted only for this plot;
# the permanent conversion and cleaning happen in Step 2.
total_charges_for_plot = pd.to_numeric(df["TotalCharges"], errors="coerce")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

plot_features = {
    "tenure": df["tenure"],
    "MonthlyCharges": df["MonthlyCharges"],
    "TotalCharges": total_charges_for_plot,
}
for idx, (name, values) in enumerate(plot_features.items()):
    axes[idx].hist(values[df["Churn"] == "No"], alpha=0.5, label="No churn", bins=30)
    axes[idx].hist(values[df["Churn"] == "Yes"], alpha=0.5, label="Churn", bins=30)
    axes[idx].set_xlabel(name)
    axes[idx].set_ylabel("Frequency")
    axes[idx].set_title(f"Distribution of {name} by churn")
    axes[idx].legend()

churn_by_contract = (
    df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values()
)
axes[3].bar(churn_by_contract.index, churn_by_contract.values, color="#4c72b0")
axes[3].set_xlabel("Contract")
axes[3].set_ylabel("Churn rate")
axes[3].set_title("Churn rate by contract type")
axes[3].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(BASE_DIR / "churn_distributions.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved visualization to 'churn_distributions.png'")


# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 2: DATA PREPROCESSING")
print("#" * 76)

# 2.1 Handle missing values. TotalCharges is text with 11 blank values.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_total = df["TotalCharges"].isna()
print(f"TotalCharges: {missing_total.sum()} values became NaN after conversion")
print(
    "Tenure of those rows:",
    sorted(df.loc[missing_total, "tenure"].unique().tolist()),
)

# All 11 rows have tenure 0, meaning the customer was never charged.
# Filling with 0 keeps the fact and avoids dropping new customers, who
# churn more often than average.
df.loc[missing_total, "TotalCharges"] = 0.0
print(f"Filled them with 0 -> remaining missing: {df['TotalCharges'].isna().sum()}")

# 2.2 Drop the customer ID: it is unique per row and carries no signal.
df = df.drop(columns=["customerID"])

# 2.3 Convert the target to binary (1 = churned, 0 = stayed).
y = df["Churn"].map({"No": 0, "Yes": 1})
print(f"Target converted to binary. Churn rate: {y.mean():.1%}")

# 2.4 Separate the features from the target.
X = df.drop(columns=["Churn"])

# 2.5 Convert categorical variables to numeric.
# Two-level columns become 0/1 through explicit mapping.
X["gender"] = X["gender"].map({"Female": 0, "Male": 1})
for column in BINARY_COLUMNS:
    X[column] = X[column].map({"No": 0, "Yes": 1})

# Three-level columns are expanded with one-hot encoding. drop_first avoids
# keeping a redundant column for each original variable.
X = pd.get_dummies(
    X,
    columns=MULTICATEGORICAL_COLUMNS,
    drop_first=True,
    dtype=int,
)

# 2.6 Feature selection and validation. customerID was removed; every other
# column describes the customer or the contract, so all are kept. The check
# below guarantees that no text column survived the encoding.
non_numeric = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
if non_numeric:
    raise ValueError(f"Columns still not numeric after encoding: {non_numeric}")
X = X.astype(float)
print(f"Features after encoding: {X.shape[1]}")
print(f"Any missing value left in X: {int(X.isna().sum().sum())}")


# ============================================================================
# STEP 3: SPLIT THE DATA
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 3: SPLIT THE DATA")
print("#" * 76)

# 3.1 Split into 80% training and 20% testing.
# stratify=y keeps the churn proportion in both sets; random_state makes the
# split reproducible.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)
print(f"Training set: {X_train.shape[0]} rows")
print(f"Test set:     {X_test.shape[0]} rows")
print(f"Churn rate in training: {y_train.mean():.1%}")
print(f"Churn rate in test:     {y_test.mean():.1%}")

# 3.2 Scale the features. The scaler is fitted on the training set only,
# otherwise information from the test set would leak into training. KNN is
# distance based, so unscaled columns such as TotalCharges would dominate.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features standardized with StandardScaler (fit on train only)")


# ============================================================================
# STEP 4: TRAIN A KNN MODEL
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 4: TRAIN A KNN MODEL")
print("#" * 76)

# 4.1 Start with the value suggested by the instructions.
knn = KNeighborsClassifier(n_neighbors=5)

# 4.2 "Training" a KNN only stores the training points and their labels;
# the actual decision is made when predict() is called.
knn.fit(X_train_scaled, y_train)
print(f"KNN trained with n_neighbors={knn.n_neighbors}")
print(f"Training samples stored: {X_train_scaled.shape[0]}")


# ============================================================================
# STEP 5: MAKE PREDICTIONS AND EVALUATE
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 5: MAKE PREDICTIONS AND EVALUATE")
print("#" * 76)

# 5.1 Predict on both sets. The training predictions show whether the model
# memorized the data instead of generalizing.
y_train_pred = knn.predict(X_train_scaled)
y_test_pred = knn.predict(X_test_scaled)
print(f"Predictions made: {len(y_train_pred)} on train, {len(y_test_pred)} on test")

# 5.2 Accuracy, precision, recall, and F1. pos_label=1 makes churn the class
# of interest: recall answers "of all churners, how many did we catch?".
train_metrics = report_metrics("K=5 on the training set", y_train, y_train_pred)
test_metrics = report_metrics("K=5 on the test set", y_test, y_test_pred)

# 5.3 Confusion matrix and classification report for the test set.
matrix = print_confusion_matrix(y_test, y_test_pred)
print("\nClassification report (K=5)")
print(classification_report(y_test, y_test_pred, target_names=["No churn", "Churn"]))


# ============================================================================
# STEP 6: EXPERIMENT AND IMPROVE
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 6: EXPERIMENT AND IMPROVE")
print("#" * 76)

# 6.1 Try different K values. The comparison runs on the training set with
# 5-fold cross-validation. The test set is not used here, otherwise the
# chosen K would be tuned to the data used to report the final score.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = []
print("K values evaluated with 5-fold cross-validation (F1 on churn):")
for k in K_VALUES:
    candidate = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(candidate, X_train_scaled, y_train, cv=cv, scoring="f1")
    cv_scores.append(scores.mean())
    print(f"K={k:2d}: F1 = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 6.2 Choose the best K. The first search went up to 15 and stopped at the
# boundary, so the list was extended until the score dropped.
best_index = int(np.argmax(cv_scores))
best_k = K_VALUES[best_index]
print(f"\nBest K by cross-validation: {best_k} (F1 = {cv_scores[best_index]:.4f})")

# 6.3 Train the final model with the chosen K.
best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(X_train_scaled, y_train)
best_train_metrics = report_metrics(
    f"K={best_k} on the training set", y_train, best_knn.predict(X_train_scaled)
)
best_test_metrics = report_metrics(
    f"K={best_k} on the test set", y_test, best_knn.predict(X_test_scaled)
)
best_matrix = print_confusion_matrix(y_test, best_knn.predict(X_test_scaled))
print(f"\nClassification report (K={best_k})")
print(
    classification_report(
        y_test, best_knn.predict(X_test_scaled), target_names=["No churn", "Churn"]
    )
)

# 6.4 Compare both models and document the gain.
print("Comparison on the test set")
print(f"{'Model':<12}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
print(
    f"{'K=5':<12}{test_metrics['accuracy']:>10.4f}{test_metrics['precision']:>11.4f}"
    f"{test_metrics['recall']:>9.4f}{test_metrics['f1']:>8.4f}"
)
print(
    f"{'K=' + str(best_k):<12}{best_test_metrics['accuracy']:>10.4f}"
    f"{best_test_metrics['precision']:>11.4f}{best_test_metrics['recall']:>9.4f}"
    f"{best_test_metrics['f1']:>8.4f}"
)

# 6.5 Plot the cross-validation curve.
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(K_VALUES, cv_scores, marker="o", label="CV F1 (training set)")
ax.scatter(
    [best_k],
    [cv_scores[best_index]],
    color="crimson",
    zorder=3,
    label=f"Best K = {best_k}",
)
ax.set_xlabel("K (number of neighbors)")
ax.set_ylabel("F1 score")
ax.set_title("KNN churn model: F1 vs K (5-fold cross-validation)")
ax.set_xticks(K_VALUES)
ax.grid(True, alpha=0.3)
ax.legend()
plt.savefig(BASE_DIR / "churn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved visualization to 'churn_k_comparison.png'")


# ============================================================================
# STEP 7: ANALYSIS AND RECOMMENDATIONS
# ============================================================================
print("\n" + "#" * 76)
print("# STEP 7: ANALYSIS AND RECOMMENDATIONS")
print("#" * 76)

# 7.1 How good is the model? Compare with the majority-class baseline and
# count the business errors.
baseline = max(y_test.mean(), 1 - y_test.mean())
false_negatives = best_matrix[1, 0]
false_positives = best_matrix[0, 1]
print(f"Test accuracy: {best_test_metrics['accuracy']:.1%}")
print(f"Majority-class baseline: {baseline:.1%}")
print(f"Churners missed (false negatives): {false_negatives}")
print(f"Customers flagged unnecessarily (false positives): {false_positives}")

# 7.2 Which features seem most important? Compare churn rates across groups.
print("\nChurn rate by contract:")
print(
    df.groupby("Contract")["Churn"]
    .apply(lambda s: (s == "Yes").mean())
    .sort_values(ascending=False)
    .to_string()
)
print("\nChurn rate by internet service:")
print(
    df.groupby("InternetService")["Churn"]
    .apply(lambda s: (s == "Yes").mean())
    .sort_values(ascending=False)
    .to_string()
)
print("\nMean tenure by churn:")
print(df.groupby("Churn")["tenure"].mean().to_string())

# 7.3 Recommendations and limitations.
print(
    "\nRecommendations:\n"
    "- Focus retention on month-to-month contracts, fiber optic customers, "
    "and customers with short tenure.\n"
    "- Use recall, not accuracy, to judge the model: each missed churner "
    "leaves without a retention attempt.\n"
    "- Treat the model as screening, not as an automatic decision."
)
print(
    f"\nLimitations:\n"
    f"- Accuracy is only {best_test_metrics['accuracy'] - baseline:+.1%} above "
    "the majority-class baseline.\n"
    f"- Recall of {best_test_metrics['recall']:.1%} means {false_negatives} of "
    f"{int(y_test.sum())} churners in the test set are missed.\n"
    "- KNN does not provide feature importance and suffers from the curse of "
    "dimensionality with 30 encoded columns."
)
