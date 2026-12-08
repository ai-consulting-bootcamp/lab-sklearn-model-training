Lab Proof: Telco Customer Churn Prediction with KNNReviewer Entry Point | Dataset: WA_Fn-UseC_-Telco-Customer-Churn.csv | Model: K-Nearest Neighbors (KNeighborsClassifier)1. End-to-End Code ExportThe complete, reproducible Python pipeline below executes all seven lab steps—from loading the raw CSV and cleaning hidden blank strings in TotalCharges, to stratified splitting, feature standardization, baseline evaluation ($K=5$), hyperparameter tuning ($K \in \{1, 3, 5, 7, 9, 11, 15\}$), and permutation feature importance analysis."""
Telco Customer Churn Prediction with K-Nearest Neighbors (KNN)
Complete Reproducible Workflow (Steps 1–7)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

# ==========================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ==========================================
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(f"Raw dataset shape: {df.shape}")

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================
# Convert TotalCharges to numeric (coerces 11 blank " " strings to NaN)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df_clean = df.dropna(subset=['TotalCharges']).copy()

# Drop non-predictive unique identifier
df_clean = df_clean.drop('customerID', axis=1)

# Map binary target
df_clean['Churn'] = df_clean['Churn'].map({'No': 0, 'Yes': 1})

# One-hot encode categorical columns
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True, dtype=int)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# ==========================================
# STEP 3: STRATIFIED TRAIN / TEST SPLIT & SCALING
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features after splitting to avoid data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# STEP 4 & 5: BASELINE KNN MODEL (K=5) & EVALUATION
# ==========================================
knn_baseline = KNeighborsClassifier(n_neighbors=5)
knn_baseline.fit(X_train_scaled, y_train)
y_test_pred = knn_baseline.predict(X_test_scaled)

print("\n--- Baseline Model (K=5) ---")
print(f"Test Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Test Precision: {precision_score(y_test, y_test_pred):.4f}")
print(f"Test Recall:    {recall_score(y_test, y_test_pred):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
print("\nClassification Report:\n", classification_report(
    y_test, y_test_pred, target_names=['No Churn (0)', 'Churn (1)']
))

# ==========================================
# STEP 6: HYPERPARAMETER TUNING (K VALUES)
# ==========================================
k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)
    
    results.append({
        'K': k,
        'Train_Acc': accuracy_score(y_train, train_pred),
        'Test_Acc': accuracy_score(y_test, test_pred),
        'Precision': precision_score(y_test, test_pred),
        'Recall': recall_score(y_test, test_pred),
        'F1_Score': f1_score(y_test, test_pred)
    })

results_df = pd.DataFrame(results)
print("\n--- Hyperparameter Comparison ---")
print(results_df.to_string(index=False))

# ==========================================
# STEP 7: FINAL TUNED MODEL (K=11) & FEATURE IMPORTANCE
# ==========================================
best_knn = KNeighborsClassifier(n_neighbors=11)
best_knn.fit(X_train_scaled, y_train)

perm = permutation_importance(
    best_knn, X_test_scaled, y_test, n_repeats=10, random_state=42, scoring='accuracy'
)
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Mean_Accuracy_Drop': perm.importances_mean
}).sort_values('Mean_Accuracy_Drop', ascending=False)

print("\n--- Top 5 Most Important Features (KNN K=11) ---")
print(importance_df.head(5).to_string(index=False))

