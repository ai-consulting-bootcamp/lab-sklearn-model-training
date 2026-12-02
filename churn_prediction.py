# Ironhack - M1.03 Model Training and Evaluation
# Part 2: Customer Churn Prediction
# Includes the core customer churn exercise.
# Bonus challenges and reflections are in the notebook.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from pathlib import Path
Path("outputs").mkdir(exist_ok=True)



# # Part 2 — Independent Exercise: Customer Churn Prediction
# 
# ## Business Context
# 
# Customer churn occurs when customers discontinue
# a company's services. Predicting churn enables companies
# to identify at-risk customers and develop proactive
# retention strategies.
# 
# ## Step 1: Load and Explore the Data
# 
# **Objective:** Load the Telco Customer Churn dataset,
# inspect its structure, assess data quality and explore
# potential relationships between customer characteristics
# and churn.

# Load the Telco Customer Churn dataset

print("Loading customer churn dataset...")

churn_df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("Dataset loaded successfully.")

print("\nDataset shape:", churn_df.shape)

print("\nFirst five rows:")

display(churn_df.head())

# Explore the dataset structure

print("=== DATASET COLUMNS ===")
print(churn_df.columns.tolist())

print("\n=== DATASET INFORMATION ===")
churn_df.info()

print("\n=== SUMMARY STATISTICS ===")
display(churn_df.describe())

print("\n=== MISSING VALUES ===")
print(churn_df.isnull().sum())

print("\nTotal missing values:",
      churn_df.isnull().sum().sum())

print("\nDuplicate rows:",
      churn_df.duplicated().sum())

# Analyze the target distribution

print("=== CUSTOMER CHURN DISTRIBUTION ===")

print(churn_df["Churn"].value_counts())

print("\nPercentage distribution:")

print(
    churn_df["Churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Visualize customer churn and key features

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Chart 1: Customer churn distribution

churn_df["Churn"].value_counts().plot(
    kind="bar",
    ax=axes[0, 0],
    color=["steelblue", "orange"]
)

axes[0, 0].set_title("Customer Churn Distribution")
axes[0, 0].set_ylabel("Number of Customers")

# Chart 2: Customer tenure by churn

for status in ["No", "Yes"]:

    axes[0, 1].hist(
        churn_df[churn_df["Churn"] == status]["tenure"],
        bins=30,
        alpha=0.5,
        label=status
    )

axes[0, 1].set_title("Customer Tenure by Churn")
axes[0, 1].set_xlabel("Tenure in Months")
axes[0, 1].legend(title="Churn")

# Chart 3: Monthly charges by churn

for status in ["No", "Yes"]:

    axes[1, 0].hist(
        churn_df[churn_df["Churn"] == status]["MonthlyCharges"],
        bins=30,
        alpha=0.5,
        label=status
    )

axes[1, 0].set_title("Monthly Charges by Churn")
axes[1, 0].set_xlabel("Monthly Charges")
axes[1, 0].legend(title="Churn")

# Chart 4: Churn rate by contract type

contract_churn = pd.crosstab(
    churn_df["Contract"],
    churn_df["Churn"],
    normalize="index"
) * 100

contract_churn["Yes"].plot(
    kind="bar",
    ax=axes[1, 1],
    color="orange"
)

axes[1, 1].set_title("Churn Rate by Contract Type")
axes[1, 1].set_ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    "outputs/churn_feature_distributions.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# ### Step 1 — Observations and Conclusion
# 
# The Telco Customer Churn dataset contains 7,043
# customers and 21 columns.
# 
# The target distribution indicates class imbalance:
# 
# - Non-churning customers: 73.46%.
# - Churning customers: 26.54%.
# 
# Exploratory analysis examined customer tenure,
# monthly charges and contract type in relation
# to customer churn.
# 
# The dataset contains both numerical and categorical
# features, requiring preprocessing before model training.
# 
# ### Learning Outcome
# 
# Exploratory data analysis helps identify data quality
# issues, class imbalance and potential predictive patterns.
# 
# Accuracy alone may be misleading when evaluating
# classification models on imbalanced datasets.
# 
# Observed associations do not necessarily establish
# causal relationships.

# ## Step 2: Data Preprocessing
# 
# **Objective:** Prepare the customer churn dataset for
# machine learning by identifying missing values,
# correcting data types, encoding categorical variables,
# selecting relevant features and separating the input
# features from the target variable.
# 
# Target encoding:
# 
# - 1 = Customer churned
# - 0 = Customer did not churn

# Preserve the original dataset

churn_clean = churn_df.copy()

print("Original dataset shape:", churn_df.shape)
print("Working dataset shape:", churn_clean.shape)

# Investigate TotalCharges

print("=== DATA QUALITY INVESTIGATION ===")

print("TotalCharges data type:",
      churn_clean["TotalCharges"].dtype)

print("MonthlyCharges data type:",
      churn_clean["MonthlyCharges"].dtype)

print("\nMissing values before conversion:",
      churn_clean["TotalCharges"].isnull().sum())

# Identify empty or whitespace-only values

blank_total_charges = (
    churn_clean["TotalCharges"]
    .astype(str)
    .str.strip() == ""
)

print("Blank TotalCharges values:",
      blank_total_charges.sum())

display(
    churn_clean.loc[
        blank_total_charges,
        ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)

# Convert TotalCharges to a numerical column

churn_clean["TotalCharges"] = pd.to_numeric(
    churn_clean["TotalCharges"],
    errors="coerce"
)

print("Corrected TotalCharges data type:",
      churn_clean["TotalCharges"].dtype)

print("\nMissing values after conversion:",
      churn_clean["TotalCharges"].isnull().sum())

print("\nRecords with missing TotalCharges:")

display(
    churn_clean.loc[
        churn_clean["TotalCharges"].isnull(),
        ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)

# Investigate the affected customers

missing_charge_rows = churn_clean[
    churn_clean["TotalCharges"].isnull()
]

print("Tenure of customers with missing TotalCharges:")

print(missing_charge_rows["tenure"].value_counts())

print("\nNumber of affected customers:",
      len(missing_charge_rows))

# Handle missing TotalCharges for zero-tenure customers

zero_tenure_missing = (
    churn_clean["TotalCharges"].isnull()
    & (churn_clean["tenure"] == 0)
)

churn_clean.loc[
    zero_tenure_missing, "TotalCharges"
] = 0

print("Missing TotalCharges replaced with zero:",
      zero_tenure_missing.sum())

print("\n=== REMAINING MISSING VALUES ===")

print(churn_clean.isnull().sum())

print("\nTotal remaining missing values:",
      churn_clean.isnull().sum().sum())

print("Dataset shape after cleaning:",
      churn_clean.shape)

# Remove the customer identifier

churn_clean = churn_clean.drop(
    columns=["customerID"]
)

print("Customer identifier removed.")

print("\nRemaining columns:")
print(churn_clean.columns.tolist())

print("\nDataset shape:", churn_clean.shape)

# Convert target variable to binary

churn_clean["Churn"] = churn_clean["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("=== TARGET ENCODING ===")

print(churn_clean["Churn"].value_counts())

print("\nChurn (1):",
      (churn_clean["Churn"] == 1).sum())

print("No Churn (0):",
      (churn_clean["Churn"] == 0).sum())

assert set(churn_clean["Churn"].unique()) == {0, 1}

print("\nPASS: Target encoding verified.")

# Separate input features and target

X_churn = churn_clean.drop("Churn", axis=1)

y_churn = churn_clean["Churn"]

print("Features shape:", X_churn.shape)
print("Target shape:", y_churn.shape)

# Identify numerical and categorical columns

numerical_columns = X_churn.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X_churn.select_dtypes(
    exclude="number"
).columns.tolist()

print("=== NUMERICAL FEATURES ===")
print(numerical_columns)

print("\n=== CATEGORICAL FEATURES ===")
print(categorical_columns)

print("\nNumber of numerical features:",
      len(numerical_columns))

print("Number of categorical features:",
      len(categorical_columns))

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Prepare categorical encoding

churn_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        ),
        (
            "numerical",
            "passthrough",
            numerical_columns
        )
    ]
)

print("Categorical encoding configured successfully.")

print("Categorical columns:",
      len(categorical_columns))

print("Numerical columns:",
      len(numerical_columns))

# Verify preprocessing results

assert X_churn.isnull().sum().sum() == 0

assert y_churn.isnull().sum() == 0

assert "customerID" not in X_churn.columns

assert "Churn" not in X_churn.columns

assert set(y_churn.unique()) == {0, 1}

assert len(X_churn) == len(y_churn)

print("PASS: Missing values handled.")
print("PASS: Customer identifier removed.")
print("PASS: Target excluded from input features.")
print("PASS: Binary target encoding verified.")
print("PASS: Features and target dimensions match.")

print("\nData preprocessing completed successfully.")
print("Encoding is configured for fitting after splitting.")

# ### Step 2 — Observations and Conclusion
# 
# The customer churn dataset required preprocessing
# before it could be used for machine learning.
# 
# The initial missing-value check did not identify
# blank entries in the TotalCharges column.
# 
# Converting TotalCharges to a numerical data type
# revealed hidden missing values.
# 
# The affected records were investigated and missing
# charges for zero-tenure customers were replaced
# with zero based on a domain-informed assumption.
# 
# The customerID column was removed because it is
# an identifier rather than a meaningful predictor.
# 
# The target variable was encoded as:
# 
# - 1 = Churn
# - 0 = No Churn
# 
# Categorical and numerical features were identified.
# 
# One-hot encoding was configured and will be fitted
# using training data only after the train/test split.
# 
# ### Learning Outcome
# 
# Data preprocessing is essential because apparently
# clean datasets can contain hidden data quality issues.
# 
# Categorical encoding converts non-numerical features
# into a machine-readable representation.
# 
# Preprocessing transformations should be fitted on
# training data to prevent data leakage.
# 
# ### Reusable Rule
# 
# Always inspect data types and blank strings in addition
# to conventional missing-value checks.

# ## Step 3: Split the Data
# 
# **Objective:** Split the customer churn dataset into
# 80% training and 20% testing sets.
# 
# Use stratification to preserve the target distribution
# and random_state=42 to ensure reproducibility.
# 
# Fit the categorical encoding on the training data
# only to prevent data leakage.

# Split the customer churn dataset

X_churn_train, X_churn_test, y_churn_train, y_churn_test = train_test_split(
    X_churn,
    y_churn,
    test_size=0.2,
    random_state=42,
    stratify=y_churn
)

print("=== CUSTOMER CHURN DATA SPLIT ===")

print("Training samples:", X_churn_train.shape[0])
print("Testing samples:", X_churn_test.shape[0])

print("Training features:", X_churn_train.shape[1])
print("Testing features:", X_churn_test.shape[1])

# Compare class distribution across datasets

print("=== ORIGINAL TARGET DISTRIBUTION ===")
print(y_churn.value_counts())
print(y_churn.value_counts(normalize=True).mul(100).round(2))

print("\n=== TRAINING TARGET DISTRIBUTION ===")
print(y_churn_train.value_counts())
print(y_churn_train.value_counts(normalize=True).mul(100).round(2))

print("\n=== TESTING TARGET DISTRIBUTION ===")
print(y_churn_test.value_counts())
print(y_churn_test.value_counts(normalize=True).mul(100).round(2))

# Fit preprocessing on the training data only

X_churn_train_encoded = churn_preprocessor.fit_transform(
    X_churn_train
)

# Apply the same transformation to the test data

X_churn_test_encoded = churn_preprocessor.transform(
    X_churn_test
)

print("=== ENCODED DATASET DIMENSIONS ===")

print("Encoded training shape:",
      X_churn_train_encoded.shape)

print("Encoded testing shape:",
      X_churn_test_encoded.shape)

print("\nEncoding completed successfully.")

# Retrieve the encoded feature names

churn_feature_names = (
    churn_preprocessor.get_feature_names_out()
)

print("=== ENCODED FEATURES ===")

print(churn_feature_names)

print("\nNumber of original features:",
      X_churn_train.shape[1])

print("Number of encoded features:",
      len(churn_feature_names))

# Display encoded training data

display(pd.DataFrame(
    X_churn_train_encoded,
    columns=churn_feature_names
).head())

# ### Step 3 — Observations and Conclusion
# 
# The customer churn dataset was split into:
# 
# - Training dataset: 5,634 customers.
# - Testing dataset: 1,409 customers.
# - Training/test ratio: 80/20.
# - Random state: 42.
# 
# Stratification preserved similar churn proportions
# across both datasets.
# 
# Categorical encoding was fitted exclusively on
# the training data and subsequently applied to
# the testing data.
# 
# The number of features increased after one-hot
# encoding.
# 
# ### Learning Outcome
# 
# Stratification is particularly important when
# working with imbalanced classification datasets.
# 
# Preprocessing transformations must be fitted on
# training data to avoid data leakage.
# 
# The test dataset must not be used to select
# model parameters.

# ## Step 4: Train a KNN Model
# 
# **Objective:** Train a K-Nearest Neighbors classifier
# using the preprocessed customer churn training data.
# 
# The initial model uses K=5 and serves as a baseline
# for subsequent model comparison and optimization.

# Create the customer churn KNN classifier

churn_knn = KNeighborsClassifier(n_neighbors=5)

# Train the model using encoded training data

churn_knn.fit(
    X_churn_train_encoded,
    y_churn_train
)

print("Customer churn KNN model trained successfully!")

print("Number of neighbors (K):", churn_knn.n_neighbors)

print("Training samples:", X_churn_train_encoded.shape[0])

print("Input features:", X_churn_train_encoded.shape[1])

print("Model classes:", churn_knn.classes_)

# ### Step 4 — Observations and Conclusion
# 
# The KNN classifier was successfully trained using
# 5,634 customer observations and K=5.
# 
# The model uses numerical and one-hot encoded
# categorical features to identify similar customers.
# 
# The initial model serves as an unscaled baseline
# for subsequent experiments.
# 
# ### Learning Outcome
# 
# The same machine learning algorithm can be applied
# to different classification problems after suitable
# data preprocessing.
# 
# KNN is sensitive to differences in feature scales.
# The impact of feature scaling will be investigated
# during the bonus challenges.

# ## Step 5: Make Predictions and Evaluate
# 
# **Objective:** Evaluate the customer churn KNN model
# using accuracy, precision, recall, confusion matrix
# and classification report.
# 
# Compare model performance against the majority-class
# baseline and interpret the business implications
# of incorrect predictions.

# Generate predictions on training and testing data

y_churn_train_pred = churn_knn.predict(
    X_churn_train_encoded
)

y_churn_test_pred = churn_knn.predict(
    X_churn_test_encoded
)

print("Training predictions:", len(y_churn_train_pred))
print("Testing predictions:", len(y_churn_test_pred))

# Compare actual and predicted values

churn_comparison = pd.DataFrame({
    "Actual": y_churn_test.to_numpy(),
    "Predicted": y_churn_test_pred
})

churn_comparison["Correct"] = (
    churn_comparison["Actual"] ==
    churn_comparison["Predicted"]
)

display(churn_comparison.head(10))

from sklearn.metrics import f1_score

# Calculate customer churn model performance

churn_train_accuracy = accuracy_score(
    y_churn_train, y_churn_train_pred
)

churn_test_accuracy = accuracy_score(
    y_churn_test, y_churn_test_pred
)

churn_precision = precision_score(
    y_churn_test, y_churn_test_pred,
    zero_division=0
)

churn_recall = recall_score(
    y_churn_test, y_churn_test_pred,
    zero_division=0
)

churn_f1 = f1_score(
    y_churn_test, y_churn_test_pred,
    zero_division=0
)

print("=== CUSTOMER CHURN MODEL PERFORMANCE ===")

print(f"Training Accuracy: {churn_train_accuracy:.4f}")
print(f"Test Accuracy: {churn_test_accuracy:.4f}")
print(f"Test Precision: {churn_precision:.4f}")
print(f"Test Recall: {churn_recall:.4f}")
print(f"Test F1 Score: {churn_f1:.4f}")

# Calculate confusion matrix

churn_confusion = confusion_matrix(
    y_churn_test,
    y_churn_test_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = churn_confusion.ravel()

print("=== CHURN CONFUSION MATRIX ===")

print(churn_confusion)

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)



from sklearn.metrics import ConfusionMatrixDisplay

# Visualize customer churn classification results

churn_display = ConfusionMatrixDisplay(
    confusion_matrix=churn_confusion,
    display_labels=["No Churn", "Churn"]
)

churn_display.plot(cmap="Blues")

plt.title("Customer Churn - Confusion Matrix (K=5)")

plt.savefig(
    "outputs/churn_confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Generate classification report

print("=== CUSTOMER CHURN CLASSIFICATION REPORT ===")

print(classification_report(
    y_churn_test,
    y_churn_test_pred,
    labels=[0, 1],
    target_names=["No Churn", "Churn"],
    zero_division=0
))

# Create a baseline that always predicts no churn

baseline_predictions = np.zeros(len(y_churn_test))

baseline_accuracy = accuracy_score(
    y_churn_test, baseline_predictions
)

baseline_recall = recall_score(
    y_churn_test, baseline_predictions,
    zero_division=0
)

# Compare baseline with the KNN model

churn_baseline_comparison = pd.DataFrame({
    "Model": ["Majority Class Baseline", "KNN (K=5)"],
    "Accuracy": [
        baseline_accuracy,
        churn_test_accuracy
    ],
    "Recall": [
        baseline_recall,
        churn_recall
    ]
})

display(churn_baseline_comparison.round(4))

print(f"Accuracy improvement: "
      f"{(churn_test_accuracy - baseline_accuracy)*100:.2f} "
      "percentage points")

# ### Step 5 — Observations and Conclusion
# 
# The initial unscaled KNN model with K=5 achieved:
# 
# === CUSTOMER CHURN CLASSIFICATION REPORT ===
# 
# 
#               precision    recall  f1-score   support
# 
#     No Churn       0.81      0.88      0.85      1035
#        Churn       0.57      0.44      0.50       374
#     accuracy                           0.76      1409
#    macro avg       0.69      0.66      0.67      1409
# weighted avg       0.75      0.76      0.75      1409
# 
# 	Model	                  Accuracy	Recall
# 0	Majority Class Baseline	  0.7346	0.0000
# 1	KNN (K=5)	              0.7644	0.4358
# 
# 
# The confusion matrix identifies the classification
# errors made by the model.
# 
# False negatives represent customers who leave without
# being identified by the model.
# 
# False positives may result in unnecessary expenditure
# on customer retention activities.
# 
# ### Learning Outcome
# 
# Accuracy alone is insufficient when evaluating
# classification models on imbalanced datasets.
# 
# Recall measures the ability to identify customers
# at risk of leaving, while precision measures the
# reliability of churn predictions.
# 
# Model evaluation must consider both statistical
# performance and business consequences.

# ## Step 6: Experiment and Improve
# 
# **Objective:** Evaluate different KNN configurations
# to identify the best-performing number of neighbors
# for customer churn prediction.
# 
# K values: 1, 3, 5, 7, 9, 11 and 15.
# 
# Use five-fold stratified cross-validation to compare
# accuracy, precision, recall and F1-score without
# using the test dataset for hyperparameter tuning.

from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer

# Define K values required by Ironhack

churn_k_values = [1, 3, 5, 7, 9, 11, 15]

churn_results = []

# Configure stratified cross-validation

churn_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define evaluation metrics

churn_scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    )
}

print("Cross-validation experiment configured.")
print("K values:", churn_k_values)
print("Number of folds:", churn_cv.n_splits)

print("=" * 60)
print("CUSTOMER CHURN - KNN EXPERIMENTS")
print("=" * 60)

for k in churn_k_values:

    # Create preprocessing and model pipeline

    churn_pipeline = Pipeline([
        ("preprocessing", clone(churn_preprocessor)),
        ("model", KNeighborsClassifier(n_neighbors=k))
    ])

    # Evaluate using training data only

    scores = cross_validate(
        churn_pipeline,
        X_churn_train,
        y_churn_train,
        cv=churn_cv,
        scoring=churn_scoring
    )

    # Calculate mean validation metrics

    acc = scores["test_accuracy"].mean()
    prec = scores["test_precision"].mean()
    rec = scores["test_recall"].mean()
    f1 = scores["test_f1"].mean()

    # Store experimental results

    churn_results.append({
        "K": k,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    })

    print(
        f"K={k:2d}: "
        f"Accuracy={acc:.4f}, "
        f"Precision={prec:.4f}, "
        f"Recall={rec:.4f}, "
        f"F1={f1:.4f}"
    )

# Convert experimental results into a DataFrame

churn_results_df = pd.DataFrame(churn_results)

print("=== KNN EXPERIMENTAL RESULTS ===")

display(churn_results_df.round(4))

# Save experimental results

churn_results_df.to_csv(
    "outputs/churn_k_comparison.csv",
    index=False
)

print("Experimental results saved successfully.")

# Identify the best K for each metric

print("=== BEST K BY EVALUATION METRIC ===")

for metric in ["Accuracy", "Precision", "Recall", "F1"]:

    best_row = churn_results_df.loc[
        churn_results_df[metric].idxmax()
    ]

    print(
        f"Best {metric}: "
        f"K={int(best_row['K'])}, "
        f"Score={best_row[metric]:.4f}"
    )

# Select K based on highest F1 score

best_churn_k = int(
    churn_results_df.loc[
        churn_results_df["F1"].idxmax(), "K"
    ]
)

print("\nSelected K:", best_churn_k)

print("Selection criterion: Highest validation F1 score")

print(
    f"Best validation F1: "
    f"{churn_results_df['F1'].max():.4f}"
)

# Compare performance across K values

plt.figure(figsize=(10, 6))

plt.plot(
    churn_results_df["K"],
    churn_results_df["Accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    churn_results_df["K"],
    churn_results_df["Precision"],
    marker="s",
    label="Precision"
)

plt.plot(
    churn_results_df["K"],
    churn_results_df["Recall"],
    marker="^",
    label="Recall"
)

plt.plot(
    churn_results_df["K"],
    churn_results_df["F1"],
    marker="D",
    label="F1 Score"
)

plt.axvline(
    x=best_churn_k,
    color="grey",
    linestyle="--",
    label=f"Selected K = {best_churn_k}"
)

plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Mean Validation Score")

plt.title("Customer Churn - KNN Performance Comparison")

plt.xticks(churn_k_values)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/churn_k_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Create selected KNN model pipeline

best_churn_model = Pipeline([
    ("preprocessing", clone(churn_preprocessor)),
    ("model", KNeighborsClassifier(
        n_neighbors=best_churn_k
    ))
])

# Train the selected configuration

best_churn_model.fit(
    X_churn_train,
    y_churn_train
)

# Generate test predictions

best_churn_pred = best_churn_model.predict(
    X_churn_test
)

# Calculate final metrics for the selected configuration

best_churn_accuracy = accuracy_score(
    y_churn_test, best_churn_pred
)

best_churn_precision = precision_score(
    y_churn_test, best_churn_pred,
    zero_division=0
)

best_churn_recall = recall_score(
    y_churn_test, best_churn_pred,
    zero_division=0
)

best_churn_f1 = f1_score(
    y_churn_test, best_churn_pred,
    zero_division=0
)

print("=== SELECTED KNN MODEL PERFORMANCE ===")

print("Selected K:", best_churn_k)
print(f"Test Accuracy: {best_churn_accuracy:.4f}")
print(f"Test Precision: {best_churn_precision:.4f}")
print(f"Test Recall: {best_churn_recall:.4f}")
print(f"Test F1 Score: {best_churn_f1:.4f}")

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_churn_test,
    best_churn_pred,
    labels=[0, 1]
))

print("\nClassification Report:")

print(classification_report(
    y_churn_test,
    best_churn_pred,
    labels=[0, 1],
    target_names=["No Churn", "Churn"],
    zero_division=0
))

# Compare initial and selected KNN models

churn_model_comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Baseline K=5": [
        churn_test_accuracy,
        churn_precision,
        churn_recall,
        churn_f1
    ],

    f"Selected K={best_churn_k}": [
        best_churn_accuracy,
        best_churn_precision,
        best_churn_recall,
        best_churn_f1
    ]
})

churn_model_comparison["Change (pp)"] = (
    (
        churn_model_comparison[f"Selected K={best_churn_k}"]
        - churn_model_comparison["Baseline K=5"]
    ) * 100
)

display(churn_model_comparison.round(4))

churn_model_comparison.to_csv(
    "outputs/churn_model_comparison.csv",
    index=False
)

# ### Step 6 — Observations and Conclusion
# 
# Seven KNN configurations were evaluated using
# five-fold stratified cross-validation.
# 
# The preprocessing and model training steps were
# combined in a pipeline to prevent data leakage
# during cross-validation.
# 
# Experimental findings:
# 
# 
# 
# Selected model test performance:
# 
# === SELECTED KNN MODEL PERFORMANCE ===  
# 
# 
# Selected K: 9
# Test Accuracy: 0.7857
# Test Precision: 0.6440
# Test Recall: 0.4305
# Test F1 Score: 0.5160
# 
# Confusion Matrix:
# [[946  89]
#  [213 161]]
# 
# Classification Report:
#               precision    recall  f1-score   support
# 
#     No Churn       0.82      0.91      0.86      1035
#        Churn       0.64      0.43      0.52       374
# 
#     accuracy                           0.79      1409
#    macro avg       0.73      0.67      0.69      1409
# weighted avg       0.77      0.79      0.77      1409
# 
# 
# 
# 
# 	Metric	Baseline K=5	Selected K=9	Change (pp)
# 0	Accuracy	0.7644	0.7857	2.1292
# 1	Precision	0.5739	0.6440	7.0056
# 2	Recall	0.4358	0.4305	-0.5348
# 3	F1 Score	0.4954	0.5160	2.0585
# 
# 
# ### Learning Outcome
# 
# Hyperparameter tuning helps identify an appropriate
# model configuration.
# 
# Different evaluation metrics may favor different
# K values.
# 
# For imbalanced classification problems, F1-score
# can provide a more informative selection criterion
# than accuracy alone.
# 
# ### Reusable Rule
# 
# Select hyperparameters using training-data
# cross-validation, never the final test dataset.

# ## Step 7: Analysis and Recommendations
# 
# **Objective:** Interpret the customer churn model
# performance, investigate potential predictive features,
# develop business recommendations and identify
# model limitations.
# 
# Translate machine learning results into actionable
# customer retention strategies.

# Summarize the selected customer churn model

print("=== FINAL CORE MODEL PERFORMANCE ===")

print("Selected K:", best_churn_k)

print(f"Accuracy: {best_churn_accuracy:.2%}")
print(f"Precision: {best_churn_precision:.2%}")
print(f"Recall: {best_churn_recall:.2%}")
print(f"F1 Score: {best_churn_f1:.2%}")

print(f"\nMajority-class baseline: {baseline_accuracy:.2%}")

print(
    f"Accuracy improvement over majority baseline: "
    f"{(best_churn_accuracy - baseline_accuracy)*100:.2f} "
    "percentage points"
)

# Analyze classification errors

final_churn_confusion = confusion_matrix(
    y_churn_test,
    best_churn_pred,
    labels=[0, 1]
)

final_tn, final_fp, final_fn, final_tp = (
    final_churn_confusion.ravel()
)

print("\n=== BUSINESS INTERPRETATION ===")

print("Correctly identified churners:", final_tp)
print("Missed churners:", final_fn)
print("Unnecessary retention alerts:", final_fp)
print("Correctly identified non-churners:", final_tn)

print(f"\nChurn detection rate: {best_churn_recall:.2%}")
print(f"Missed churn rate: {1-best_churn_recall:.2%}")

# Combine training features with the target variable

churn_analysis = X_churn_train.copy()

churn_analysis["Churn"] = y_churn_train

# Select features for business analysis

analysis_features = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling"
]

# Analyze churn rate by feature category

for feature in analysis_features:

    print(f"\n=== CHURN RATE BY {feature.upper()} ===")

    feature_summary = churn_analysis.groupby(feature)["Churn"].agg(
        Customers="count",
        Churned="sum",
        Churn_Rate="mean"
    )

    feature_summary["Churn_Rate"] *= 100

    display(
        feature_summary.sort_values(
            "Churn_Rate",
            ascending=False
        ).round(2)
    )

# Visualize churn rates across selected features

fig, axes = plt.subplots(3, 2, figsize=(14, 15))

axes = axes.ravel()

for idx, feature in enumerate(analysis_features):

    churn_rates = (
        churn_analysis.groupby(feature)["Churn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    churn_rates.plot(
        kind="bar",
        ax=axes[idx],
        color="steelblue"
    )

    axes[idx].set_title(f"Churn Rate by {feature}")
    axes[idx].set_ylabel("Churn Rate (%)")
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylim(0, 100)
    axes[idx].tick_params(axis="x", rotation=25)

plt.tight_layout()

plt.savefig(
    "outputs/churn_feature_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Compare numerical characteristics by churn status

churn_numerical_summary = churn_analysis.groupby("Churn")[
    ["tenure", "MonthlyCharges", "TotalCharges"]
].agg(["mean", "median"])

print("=== NUMERICAL FEATURE ANALYSIS ===")

display(churn_numerical_summary.round(2))

# Calculate correlations with churn

churn_correlations = churn_analysis[
    ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
].corr()["Churn"].drop("Churn")

print("\n=== CORRELATION WITH CHURN ===")

print(churn_correlations.round(4))

# Visualize correlations

churn_correlations.plot(
    kind="barh",
    figsize=(8, 4),
    color="steelblue"
)

plt.title("Numerical Feature Correlation with Churn")
plt.xlabel("Correlation Coefficient")
plt.axvline(0, color="black", linewidth=1)
plt.tight_layout()

plt.savefig(
    "outputs/churn_numerical_correlations.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# ### Business Recommendations
# 
# **1. Contract Optimization**
# 
# Month-to-month customers have a churn rate of 42.75%,
# compared with 11.08% for one-year contracts and 2.87%
# for two-year contracts.
# 
# Evaluate targeted incentives for longer-term contracts
# to improve customer retention.
# 
# **2. Early Customer Lifecycle Management**
# 
# Churning customers have an average tenure of 18.36
# months, compared with 37.59 months for non-churning
# customers.
# 
# Strengthen customer onboarding, early engagement
# and proactive satisfaction monitoring.
# 
# **3. Payment Method Optimization**
# 
# Electronic check customers demonstrate a churn rate
# of 45.74%, compared with 14.92% for automatic credit
# card payments.
# 
# Investigate payment-related friction and evaluate
# incentives for automatic payment adoption.
# 
# **4. Service Quality Improvement**
# 
# Fiber optic customers demonstrate a churn rate of
# 42.09%, compared with 18.69% for DSL customers.
# 
# Investigate service reliability, pricing and
# customer satisfaction.
# 
# **5. Technical Support and Online Security**
# 
# Customers without technical support have a churn
# rate of 41.75%, compared with 15.16% for customers
# with technical support.
# 
# Customers without online security have a churn rate
# of 41.94%, compared with 14.42% for customers with
# online security.
# 
# Evaluate targeted service bundles and improved
# customer support.
# 
# **6. Pricing Strategy**
# 
# Churning customers pay an average monthly charge
# of 74.86, compared with 61.34 for non-churning
# customers.
# 
# Investigate pricing competitiveness and perceived
# customer value.
# 
# **7. Predictive Customer Retention**
# 
# The current KNN model identifies only 43.05% of
# actual churning customers.
# 
# Improve recall and F1 score before relying on
# the model for large-scale retention campaigns.
# 
# **8. Continuous Monitoring and Validation**
# 
# Monitor model performance and evaluate retention
# strategies through controlled experiments.
# 
# Observed associations do not establish causation.
# Business interventions must be validated before
# large-scale implementation.

# ### Model Limitations
# 
# **1. Class Imbalance**
# 
# Approximately 73.46% of customers do not churn.
# Accuracy alone may therefore overstate model
# effectiveness.
# 
# **2. Limited Churn Detection**
# 
# Despite achieving 78.57% accuracy, the selected
# KNN model identifies only 43.05% of actual churners.
# 
# The model misses 213 out of 374 churning customers,
# representing a missed churn rate of 56.95%.
# 
# **3. Feature Scaling**
# 
# The current KNN model uses unscaled numerical
# features. Variables with larger numerical ranges
# may disproportionately influence distance
# calculations.
# 
# **4. Sensitivity to Hyperparameters**
# 
# Model performance depends on the selected number
# of neighbors and distance calculation method.
# 
# **5. High Dimensionality**
# 
# One-hot encoding increases the number of input
# features, potentially reducing the effectiveness
# of distance-based classification.
# 
# **6. Computational Scalability**
# 
# KNN requires comparisons with stored training
# observations during prediction, which may become
# computationally expensive for larger datasets.
# 
# **7. Correlation versus Causation**
# 
# Observed feature relationships do not establish
# causal drivers of customer churn.
# 
# **8. Dataset Generalizability**
# 
# The historical dataset may not represent future
# customer behavior or other telecommunications
# companies.
# 
# **9. Business Cost Limitations**
# 
# Accuracy, precision and recall do not directly
# quantify the financial consequences of missed
# churners or unnecessary retention offers.
# 
# **10. Feature Importance**
# 
# Exploratory analysis identifies potential churn
# predictors but does not directly measure their
# contribution to KNN model performance.

# Save final core model results

churn_final_summary = pd.DataFrame({
    "Metric": [
        "Selected K",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "True Positives"
    ],

    "Value": [
        best_churn_k,
        best_churn_accuracy,
        best_churn_precision,
        best_churn_recall,
        best_churn_f1,
        final_tn,
        final_fp,
        final_fn,
        final_tp
    ]
})

churn_final_summary.to_csv(
    "outputs/churn_final_core_results.csv",
    index=False
)

display(churn_final_summary.round(4))

print("Core model results saved successfully.")

# ### Step 7 — Observations and Conclusion
# 
# #### Model Performance
# 
# The selected unscaled KNN model with K=9 achieved:
# 
# - Accuracy: 78.57%
# - Precision: 64.40%
# - Recall: 43.05%
# - F1 score: 51.60%
# - Majority-class baseline accuracy: 73.46%
# - Accuracy improvement: 5.11 percentage points
# 
# The model correctly identified 161 churning
# customers but missed 213 actual churners.
# 
# #### Key Exploratory Findings
# 
# - Month-to-month customers have a churn rate of
#   42.75%, compared with 2.87% for two-year contracts.
# 
# - Electronic check customers have a churn rate
#   of 45.74%.
# 
# - Fiber optic customers have a churn rate of
#   42.09%, compared with 18.69% for DSL.
# 
# - Customers without technical support or online
#   security demonstrate higher observed churn rates.
# 
# - Paperless billing customers have a churn rate
#   of 33.80%, compared with 16.02% for customers
#   without paperless billing.
# 
# - Churning customers have a shorter average tenure
#   of 18.36 months compared with 37.59 months.
# 
# - Churning customers have higher average monthly
#   charges of 74.86 compared with 61.34.
# 
# #### Numerical Feature Analysis
# 
# Correlation with customer churn:
# 
# - Tenure: -0.3456
# - MonthlyCharges: +0.1980
# - TotalCharges: -0.1938
# 
# Tenure demonstrates the strongest absolute
# correlation among the numerical features analyzed.
# 
# These findings identify potential predictive
# features but do not establish causal relationships
# or definitive model-specific feature importance.
# 
# #### Identified Model Limitation
# 
# The model misses 56.95% of actual churning customers.
# 
# Although the model outperforms the majority-class
# baseline, its limited recall reduces its effectiveness
# as a proactive customer retention solution.
# 
# #### Improvement Hypothesis
# 
# Potential contributing factors include class
# imbalance, unscaled numerical features and
# limitations of distance-based classification.
# 
# Feature scaling may improve distance calculations
# and classification performance.
# 
# This hypothesis will be evaluated experimentally
# using StandardScaler and training-data
# cross-validation during Bonus Challenge 1.
# 
# ### Learning Outcome
# 
# Machine learning evaluation requires both technical
# performance assessment and business interpretation.
# 
# Exploratory analysis supports the identification
# of potential customer risk segments and evidence-based
# business recommendations.
# 
# Accuracy alone is insufficient for evaluating
# imbalanced classification models.
# 
# ### Reusable Rule
# 
# Select evaluation metrics according to business
# objectives and the consequences of prediction errors.
# 
# Validate observed associations before converting
# them into business interventions.
