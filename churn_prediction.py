import matplotlib
matplotlib.use('Agg')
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

# Step 1: Load and explore data
df = pd.read_csv('telco_churn.csv')
print(f"Shape: {df.shape}")
print("\nColumns and types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nTarget distribution:")
print(df['Churn'].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for label in ['No', 'Yes']:
    subset = df[df['Churn'] == label]
    axes[0].hist(subset['tenure'], alpha=0.5, label=f'Churn={label}', bins=30)
    axes[1].hist(subset['MonthlyCharges'], alpha=0.5, label=f'Churn={label}', bins=30)

axes[0].set_title('Tenure by Churn')
axes[0].set_xlabel('Tenure (months)')
axes[0].set_ylabel('Count')
axes[0].legend()

axes[1].set_title('Monthly Charges by Churn')
axes[1].set_xlabel('Monthly Charges')
axes[1].set_ylabel('Count')
axes[1].legend()

plt.tight_layout()
plt.savefig('churn_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# Step 2: Preprocess data
df = df.drop('customerID', axis=1)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"\nCoerced NaNs in TotalCharges: {df['TotalCharges'].isnull().sum()}")
df = df.dropna(subset=['TotalCharges'])

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
X = pd.get_dummies(df.drop('Churn', axis=1), drop_first=True)
y = df['Churn']

# Step 3: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4 & 5: Train KNN (k=5) and evaluate
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

print("\n--- Churn Model Performance (k=5) ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Step 6: Experiment with different K values
k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

print("--- K Comparison ---")
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    results.append({'K': k, 'Accuracy': acc, 'Precision': prec, 'Recall': rec})
    print(f"K={k:2d} | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f}")

results_df = pd.DataFrame(results)
best_k = results_df.loc[results_df['Accuracy'].idxmax(), 'K']
print(f"\nBest K: {best_k} (Accuracy: {results_df['Accuracy'].max():.4f})")

plt.figure(figsize=(10, 6))
plt.plot(results_df['K'], results_df['Accuracy'], marker='o', label='Accuracy')
plt.plot(results_df['K'], results_df['Precision'], marker='s', label='Precision')
plt.plot(results_df['K'], results_df['Recall'], marker='^', label='Recall')
plt.xlabel('K')
plt.ylabel('Score')
plt.title('KNN Performance vs K (Telco Churn)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('churn_k_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# Step 7: Basic feature correlation with Churn
corr = df.select_dtypes(include='number').corr()['Churn'].sort_values(ascending=False)
print("\nNumeric correlations with Churn:")
print(corr)
