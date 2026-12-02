
# %%
# Part 2 Customer Churn Prediction
"""
Customer Churn Prediction with KNN
Author: Seema Homkar
Description: Predict whether a telecom customer will churn (leave) using a
             K-Nearest Neighbors classifier, then turn the results into
             business recommendations.
Dataset: Telco Customer Churn (Kaggle / IBM), 7,043 customers
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report)


# %% Step 1: Load and explore the data
print("=" * 60)
print("STEP 1: LOAD AND EXPLORE")
print("=" * 60)

# 1. Load the dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

# 2. Basic structure
print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())
# Note: this shows 0 missing values, BUT 'TotalCharges' is stored as text
# (object) and contains blank strings " " -> handled in Step 2.

# 3. Target distribution
print("\nChurn counts:")
print(df["Churn"].value_counts())
print("\nChurn proportions:")
print(df["Churn"].value_counts(normalize=True).round(3))

baseline = df["Churn"].value_counts(normalize=True)["No"]
print(f"\nBaseline accuracy (always predict 'No churn'): {baseline:.1%}")
print("-> The data is imbalanced, so accuracy alone will be misleading.")


# 4. Visualisations
# --- Chart 1: Churn rate by contract type ---
churn_by_contract = (
    df.groupby("Contract")["Churn"]
      .apply(lambda s: (s == "Yes").mean() * 100)   # % of customers who churned
      .sort_values(ascending=False)
)
print("\nChurn rate by contract type (%):")
print(churn_by_contract.round(1))

plt.figure(figsize=(8, 5))
plt.bar(churn_by_contract.index, churn_by_contract.values)
plt.ylabel("Churn rate (%)")
plt.title("Churn Rate by Contract Type")
for i, v in enumerate(churn_by_contract.values):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center")   # label on top of each bar
plt.tight_layout()
plt.savefig("churn_by_contract.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 'churn_by_contract.png'")

# --- Charts 2 & 3: Tenure and MonthlyCharges split by churn ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, feature in zip(axes, ["tenure", "MonthlyCharges"]):
    ax.hist(df[df["Churn"] == "No"][feature], bins=30, alpha=0.5, label="Stayed")
    ax.hist(df[df["Churn"] == "Yes"][feature], bins=30, alpha=0.5, label="Churned")
    ax.set_xlabel(feature)
    ax.set_ylabel("Number of customers")
    ax.set_title(f"Distribution of {feature} by Churn")
    ax.legend()

plt.tight_layout()
plt.savefig("churn_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 'churn_feature_distributions.png'")

# Quick numeric comparison to back up the charts
print("\nAverage tenure and monthly charges by churn:")
print(df.groupby("Churn")[["tenure", "MonthlyCharges"]].mean().round(1))



# %%
# Step 2: Data Preprocessing
print("\n" + "=" * 60)
print("STEP 2: PREPROCESSING")
print("=" * 60)

# Work on a copy so the original df stays readable for later charts/analysis
df_model = df.copy()

# --- 2.1 Fix the hidden missing values in TotalCharges ---
# TotalCharges is stored as text; some rows contain a blank " " instead of a number.
# errors="coerce" turns anything that isn't a valid number into NaN.
df_model["TotalCharges"] = pd.to_numeric(df_model["TotalCharges"], errors="coerce")

print("\nMissing values after converting TotalCharges to numeric:")
missing = df_model.isnull().sum()
print(missing[missing > 0])

# Look at the rows with missing TotalCharges
blank_rows = df_model[df_model["TotalCharges"].isnull()]
print(f"\nRows with missing TotalCharges: {len(blank_rows)}")
print("Their tenure values:", blank_rows["tenure"].unique())

# Decision: fill with 0 instead of dropping.
# Reason: all these customers have tenure = 0 (they just signed up), so they
# haven't been billed yet -> a total charge of 0 is the true value, not a guess.
# Filling also keeps all 7,043 customers in the dataset.
df_model["TotalCharges"] = df_model["TotalCharges"].fillna(0)
print(f"Missing values remaining: {df_model.isnull().sum().sum()}")

# --- 2.2 Drop customerID (unique ID, no predictive value) ---
df_model = df_model.drop(columns=["customerID"])

# --- 2.3 Convert target to binary: Yes -> 1 (churned), No -> 0 (stayed) ---
df_model["Churn"] = df_model["Churn"].map({"Yes": 1, "No": 0})
print("\nTarget after mapping:")
print(df_model["Churn"].value_counts())

# --- 2.4 Encode categorical (text) columns ---
categorical_cols = df_model.select_dtypes(include="object").columns.tolist()
print(f"\nCategorical columns to encode ({len(categorical_cols)}):")
print(categorical_cols)

# One-hot encoding; drop_first=True removes one redundant column per feature
# (e.g. if Contract_One year = 0 and Contract_Two year = 0 -> it's Month-to-month)
df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

# get_dummies creates True/False columns -> convert to 0/1 integers
bool_cols = df_model.select_dtypes(include="bool").columns
df_model[bool_cols] = df_model[bool_cols].astype(int)

# Check: every column must now be numeric
non_numeric = df_model.select_dtypes(exclude="number").columns.tolist()
print(f"\nNon-numeric columns left: {non_numeric if non_numeric else 'None ✓'}")
print(f"Shape after encoding: {df_model.shape}")

# --- 2.5 Separate features (X) and target (y) ---
X = df_model.drop("Churn", axis=1)
y = df_model["Churn"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print("\nFeature columns:")
print(X.columns.tolist())

# %%
# %% Step 3: Split the data
print("\n" + "=" * 60)
print("STEP 3: TRAIN/TEST SPLIT")
print("=" * 60)

# 80% train / 20% test
# random_state=42 -> same split every run
# stratify=y      -> both sets keep the same churn percentage
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"Test set:     {X_test.shape[0]} samples, {X_test.shape[1]} features")

# Check that the churn percentage is similar in both sets
print(f"\nChurn rate (full data): {y.mean()*100:.1f}%")
print(f"Churn rate (train):     {y_train.mean()*100:.1f}%")
print(f"Churn rate (test):      {y_test.mean()*100:.1f}%")

print("\nTraining target counts:")
print(y_train.value_counts())
print("\nTest target counts:")
print(y_test.value_counts())


# %% Step 3b: Scale the features
print("\n" + "=" * 60)
print("STEP 3b: FEATURE SCALING")
print("=" * 60)

# Before scaling: columns are on very different scales
print("\nBefore scaling (training set, max values):")
print(X_train[["tenure", "MonthlyCharges", "TotalCharges", "Contract_Two year"]].max())

scaler = StandardScaler()

# fit_transform on TRAIN: learns mean/std from training data only, then scales it
X_train_scaled = scaler.fit_transform(X_train)

# transform on TEST: reuses the TRAIN mean/std (no information leaks from test)
X_test_scaled = scaler.transform(X_test)

# Check: each scaled training column should have mean ~0 and std ~1
print(f"\nScaled train mean (should be ~0): {X_train_scaled.mean():.4f}")
print(f"Scaled train std  (should be ~1): {X_train_scaled.std():.4f}")
print(f"Scaled train shape: {X_train_scaled.shape}")
print(f"Scaled test shape:  {X_test_scaled.shape}")

# %%
# %% Step 4: Train the KNN model
print("\n" + "=" * 60)
print("STEP 4: TRAIN KNN")
print("=" * 60)

# k=5: each prediction looks at the 5 most similar training customers
# and uses the majority outcome (churned / stayed)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")
print(f"Trained on {X_train_scaled.shape[0]} customers with {X_train_scaled.shape[1]} features")

# Optional (Bonus Challenge 1): a second model trained on UNSCALED data,
# so you can compare before vs after scaling in Step 5
knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_train, y_train)

# %%
# %% Step 5: Predict and evaluate
print("\n" + "=" * 60)
print("STEP 5: EVALUATION (k=5, scaled data)")
print("=" * 60)

# Predictions on train and test sets
y_train_pred = knn.predict(X_train_scaled)
y_test_pred = knn.predict(X_test_scaled)

# Metrics (1 = churned is the default positive class)
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_confusion = confusion_matrix(y_test, y_test_pred)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Test Accuracy:     {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Precision:    {test_precision:.4f}")
print(f"Test Recall:       {test_recall:.4f}")

# Confusion matrix: row = actual, column = predicted
print("\n=== Confusion Matrix ===")
print("                    Predicted")
print("               Stayed   Churned")
print(f"Actual Stayed    {test_confusion[0,0]:5d}     {test_confusion[0,1]:5d}")
print(f"      Churned    {test_confusion[1,0]:5d}     {test_confusion[1,1]:5d}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=["Stayed", "Churned"]))

# Baseline: a model that always predicts "Stayed"
baseline_acc = 1 - y_test.mean()
print(f"Baseline accuracy (always 'Stayed'): {baseline_acc:.4f}")

# Before vs after scaling (optional, uses knn_unscaled from Step 4)
unscaled_pred = knn_unscaled.predict(X_test)
print("\n=== Effect of scaling (k=5) ===")
print(f"Unscaled: accuracy={accuracy_score(y_test, unscaled_pred):.4f}, "
      f"recall={recall_score(y_test, unscaled_pred):.4f}")
print(f"Scaled:   accuracy={test_accuracy:.4f}, recall={test_recall:.4f}")

# %%
# %% Step 6: Try different k values
print("\n" + "=" * 60)
print("STEP 6: COMPARING K VALUES")
print("=" * 60)

k_values = [1, 3, 5, 7, 9, 11, 15]
cv_results = []

# Choose k using 5-fold cross-validation on the TRAINING data only.
# The test set is not touched while tuning.
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    cv_acc = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy").mean()
    cv_rec = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="recall").mean()
    cv_results.append({"K": k, "CV Accuracy": cv_acc, "CV Recall": cv_rec})
    print(f"K={k:2d}: CV accuracy={cv_acc:.4f}, CV recall={cv_rec:.4f}")

cv_df = pd.DataFrame(cv_results)

# Pick k with the best CV accuracy
best_k = int(cv_df.loc[cv_df["CV Accuracy"].idxmax(), "K"])
print(f"\nBest K by CV accuracy: {best_k}")

# Now evaluate each k on the test set (for the table and chart only,
# the choice of best_k was already made from the CV scores)
test_results = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    test_results.append({
        "K": k,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
    })

results_df = pd.DataFrame(test_results)
results_df = results_df.merge(cv_df, on="K")

print("\n=== Results table (test metrics + CV scores) ===")
print(results_df.round(4).to_string(index=False))

# Final report for the chosen k
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train_scaled, y_train)
y_final_pred = final_knn.predict(X_test_scaled)

print(f"\n=== Final model: k={best_k} (test set) ===")
print(f"Accuracy:  {accuracy_score(y_test, y_final_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_final_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_final_pred):.4f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, y_final_pred))
print(classification_report(y_test, y_final_pred, target_names=["Stayed", "Churned"]))

# Chart: performance vs k
plt.figure(figsize=(10, 6))
plt.plot(results_df["K"], results_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker="s", label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker="^", label="Recall")
plt.axhline(1 - y_test.mean(), color="gray", linestyle="--", label="Baseline accuracy")
plt.axvline(best_k, color="green", linestyle=":", label=f"Chosen k={best_k}")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Score")
plt.title("Churn KNN Performance vs K Value (test set)")
plt.xticks(k_values)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("churn_k_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved 'churn_k_comparison.png'")

# %% [markdown]
# # %% Step 7: Analysis and recommendations
# """
# ==============================================================================
# STEP 7: ANALYSIS AND RECOMMENDATIONS
# ==============================================================================
# 
# 1. MODEL ACCURACY
# -----------------
# Final model: KNN with k = 15 (chosen by 5-fold cross-validation on the
# training data, on scaled features).
# Test accuracy = 77%, precision = 0.5706, recall = 0.5401.
# 
# Accuracy is misleading here. Only about 26.5% of customers churn, so a model
# that always predicts "Stayed" already scores about 73.5% without catching a
# single churner. My model is only a few points above that baseline. More
# importantly, it misses roughly half of the customers who actually leave 
# (for k=5: 187 of 374 missed). Catching churners
# is the whole point of the project, so recall and precision say more about
# this model than accuracy does.
# 
# 
# 2. IMPORTANT FEATURES (from the Step 1 charts and group averages)
# ------------------------------------------------------------------
# KNN does not report feature importance, so these come from exploring the data:
# - Contract type: month-to-month customers churn at about 43%, versus about
#   11% for one-year and about 3% for two-year contracts.
# - Tenure: churners are mostly NEW customers (average tenure about 18 months
#   versus about 38 for customers who stay).
# - Monthly charges: churners pay more on average (about $74 versus about $61).
# 
# 
# 3. RECOMMENDATIONS
# ------------------
# a) Contract upgrades: offer discounts or perks to month-to-month customers
#    who switch to a 1- or 2-year contract. This targets the group with by far
#    the highest churn rate.
# b) Early-life support: add onboarding calls, check-ins and support in a
#    customer's first months, because that is when most churn happens.
# c) Use the model as a screening tool, not a final decision: flag customers
#    it marks as likely churners and send them retention offers. Because
#    precision is only about 57%, roughly half of the flagged customers would
#    have stayed anyway, so keep offers cheap enough that false alarms are
#    acceptable.
# 
# 
# 4. LIMITATIONS
# --------------
# - KNN gives no direct feature importance, so I could not say which features
#   drive its predictions. My feature findings come from charts and averages.
# - Recall is low on this imbalanced dataset. Options to improve it: choose a
#   smaller k, lower the decision threshold, or use class weighting/resampling.
# - KNN is slow on big data: it stores all training data and measures distances
#   to every customer at prediction time, which would not scale to millions of
#   customers.
# - The model is sensitive to feature scaling and to the choice of k, and
#   one-hot encoded columns with many 0/1 features can dilute the distances.
# - I used one train/test split, so the test numbers have some random variation.
# - Next step: compare with logistic regression and random forest (Bonus
#   Challenge 3). They usually do better on this dataset and also show which
#   features matter.
# ==============================================================================
# """


