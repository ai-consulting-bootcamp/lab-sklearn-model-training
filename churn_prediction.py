"""Telco churn KNN workflow from the Part 2 lab notebook. Run: python churn_prediction.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Step 1: Load and Explore the Data

"""
Customer Churn Prediction with KNN
Author: Belinda Lestari
Description: Predict whether a customer will churn or not using KNN
"""

# Load the Telco Customer Churn dataset (a CSV, so pandas reads it directly)
print("Loading Telco Customer Churn dataset...")
data_path = Path(__file__).with_name('WA_Fn-UseC_-Telco-Customer-Churn.csv')
if not data_path.exists():
    raise FileNotFoundError(f'Dataset not found: {data_path}. Put the CSV beside this script.')
churn = pd.read_csv(data_path)

print("\n" + "="*50)
print("TARGET DISTRIBUTION")
print("="*50)
counts = churn['Churn'].value_counts()
percent = churn['Churn'].value_counts(normalize=True) * 100
print(pd.DataFrame({'Customers': counts, 'Percent': percent.round(1)}))
print(f"\nChurned: {counts['Yes']} ({percent['Yes']:.1f}%)")
print(f"Stayed:  {counts['No']} ({percent['No']:.1f}%)")
print(f"Shape: {churn.shape}")
churn.info()
print(churn.isnull().sum())

churn['TotalCharges'] = pd.to_numeric(churn['TotalCharges'], errors='coerce')

print("\n" + "="*50)
print("KEY FEATURES")
print("="*50)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

axes[0].bar(counts.index, counts.values, color=['tab:blue', 'tab:orange'])
axes[0].set_title('Churn distribution')
axes[0].set_ylabel('Number of customers')

for ax, feature in zip(axes[1:3], ['tenure', 'MonthlyCharges']):
    ax.hist(churn[churn['Churn'] == 'No'][feature], alpha=0.5, label='Stayed', bins=30)
    ax.hist(churn[churn['Churn'] == 'Yes'][feature], alpha=0.5, label='Churned', bins=30)
    ax.set_xlabel(feature)
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of {feature}')
    ax.legend()

churn_rate = churn.groupby('Contract')['Churn'].apply(lambda s: (s == 'Yes').mean() * 100)
print("\nChurn rate by contract type (%):")
print(churn_rate.round(1))
axes[3].bar(churn_rate.index, churn_rate.values, color='tab:orange')
axes[3].set_title('Churn rate by contract type')
axes[3].set_ylabel('Churn rate (%)')

plt.tight_layout()
plt.savefig('churn_key_features.png', dpi=150, bbox_inches='tight')
print("\nSaved visualization to 'churn_key_features.png'")

# Step 2: Data Preprocessing

print("\n" + "="*50)
print("PREPROCESSING")
print("="*50)

# 1. Missing values: to_numeric (Step 1) turned the 11 blank TotalCharges into NaN
missing_rows = churn[churn['TotalCharges'].isnull()]
print(f"Rows with missing TotalCharges: {len(missing_rows)}")
print(f"Their tenure: {missing_rows['tenure'].unique().tolist()}  (brand-new customers)")
churn = churn.dropna(subset=['TotalCharges'])
print(f"After dropping them: {len(churn)} customers")

# 2. Target to 0/1
y = churn['Churn'].map({'No': 0, 'Yes': 1})

# 3. Features: drop the ID (unique per customer, no pattern) and the target
features = churn.drop(columns=['customerID', 'Churn'])

# 4. Encode categorical columns
#    pandas 3 stores text as 'str', so select "not a number" instead of dtype == object
text_cols = features.select_dtypes(exclude='number').columns
binary_cols = [c for c in text_cols if set(features[c].unique()) <= {'Yes', 'No'}]
for col in binary_cols:
    features[col] = features[col].map({'No': 0, 'Yes': 1})
features['gender'] = features['gender'].map({'Female': 0, 'Male': 1})

multi_cols = list(features.select_dtypes(exclude='number').columns)
X = pd.get_dummies(features, columns=multi_cols, drop_first=True, dtype=int)

print(f"\nYes/No columns mapped to 1/0: {binary_cols} + gender")
print(f"One-hot encoded columns: {multi_cols}")
print(f"\nFinal feature matrix X: {X.shape[0]} rows x {X.shape[1]} features")
print(f"Target y: {y.value_counts().to_dict()}  (1 = churned)")

# Step 3: Split the Data

from sklearn.preprocessing import StandardScaler

print("\n" + "="*50)
print("TRAIN / TEST SPLIT")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training set: {X_train.shape[0]} customers, {X_train.shape[1]} features")
print(f"Test set:     {X_test.shape[0]} customers")
print(f"Churn rate in training set: {y_train.mean()*100:.1f}%")
print(f"Churn rate in test set:     {y_test.mean()*100:.1f}%")

# KNN measures distance, so big numbers (TotalCharges up to ~8,700) would drown out
# the 0/1 columns. Fit the scaler on the TRAINING data only, then apply it to both.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFeatures scaled with StandardScaler (fitted on the training set)")

# Step 4: Train a KNN Model

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")

# Step 5: Make Predictions and Evaluate

y_pred = knn.predict(X_test_scaled)

print("=== Model Performance (k=5, scaled) ===")
print(f"Test Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Test Precision: {precision_score(y_test, y_pred):.4f}  (of customers flagged as churn, how many really left)")
print(f"Test Recall:    {recall_score(y_test, y_pred):.4f}  (of customers who left, how many we caught)")

cm = confusion_matrix(y_test, y_pred)
print("\n=== Confusion Matrix ===")
print("                  Predicted stay  Predicted churn")
print(f"Actual stayed   {cm[0,0]:14d}  {cm[0,1]:15d}")
print(f"Actual churned  {cm[1,0]:14d}  {cm[1,1]:15d}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Churned']))

# Comparison: the same model WITHOUT scaling
knn_unscaled = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred_unscaled = knn_unscaled.predict(X_test)
print("=== Without scaling (for comparison) ===")
print(f"Accuracy {accuracy_score(y_test, y_pred_unscaled):.4f}, "
      f"Precision {precision_score(y_test, y_pred_unscaled):.4f}, "
      f"Recall {recall_score(y_test, y_pred_unscaled):.4f}")

# Step 6: Experiment and Improve

from sklearn.metrics import f1_score

print("\n" + "="*50)
print("EXPERIMENTING WITH DIFFERENT K VALUES")
print("="*50)

k_values = [1, 3, 5, 7, 9, 11, 15]
results = []
for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k).fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    results.append({
        'K': k,
        'Accuracy': accuracy_score(y_test, y_pred_temp),
        'Precision': precision_score(y_test, y_pred_temp),
        'Recall': recall_score(y_test, y_pred_temp),
        'F1': f1_score(y_test, y_pred_temp),
    })

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))

# Accuracy is misleading with imbalanced classes, so pick K by F1
best_k = int(results_df.loc[results_df['F1'].idxmax(), 'K'])
print(f"\nBest K by F1: {best_k}")

plt.figure(figsize=(10, 6))
for metric, marker in [('Accuracy', 'o'), ('Precision', 's'), ('Recall', '^'), ('F1', 'D')]:
    plt.plot(results_df['K'], results_df[metric], marker=marker, label=metric)
plt.axhline(0.735, color='grey', linestyle='--', linewidth=1, label="Always say 'No' (accuracy)")
plt.xlabel('K (Number of Neighbors)')
plt.ylabel('Score (churn = positive class)')
plt.title('Churn KNN: performance vs K (scaled features)')
plt.xticks(k_values)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('churn_k_comparison.png', dpi=150, bbox_inches='tight')
print("Saved visualization to 'churn_k_comparison.png'")

# Step 7: Analysis and Recommendations

final_knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_scaled, y_train)
tn, fp, fn, tp = confusion_matrix(y_test, final_knn.predict(X_test_scaled)).ravel()
print(f"Final model K={best_k}: accuracy {(tp + tn) / (tp + tn + fp + fn):.4f}")
print(f"Of {fn + tp} churners in the test set it caught {tp} and missed {fn}.")
print(f"It also flagged {fp} loyal customers as churn risks.")

# Which features move with churn? (KNN has no built-in feature importance)
corr = X.assign(Churn=y).corr()['Churn'].drop('Churn').sort_values()
print("\nMost linked to LEAVING (positive correlation):")
print(corr.tail(5)[::-1].round(3).to_string())
print("\nMost linked to STAYING (negative correlation):")
print(corr.head(5).round(3).to_string())

print("\nRecommendation: prioritize retention work for month-to-month customers and review the service/payment patterns associated with higher churn.")
print("Limitation: this is one stratified holdout evaluation; correlation is association, not causal feature importance.")
