# %% [markdown]
# PART 1
# 
# Note Malignant and Benign Values Swaped

# %%
%pip install matplotlib scikit-learn

# %%
"""
Breast Cancer Prediction with KNN
Author: Josh Handke
Description: Predict whether a breast tumor is malignant or benign using KNN
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
 
# Load the breast cancer dataset
print("Loading breast cancer dataset...")
cancer_data = load_breast_cancer()
 
# The dataset is a Bunch object with 'data', 'target', 'feature_names', etc.
print(f"\nDataset type: {type(cancer_data)}")
print(f"Number of samples: {len(cancer_data.data)}")
print(f"Number of features: {len(cancer_data.feature_names)}")
print(f"Target classes: {cancer_data.target_names}")
 
# Convert to DataFrame for easier manipulation
df = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
df['target'] = cancer_data.target
 
print("\nFirst few rows:")
print(df.head())
 
print("\nDataset info:")
print(df.info())
 
print("\nTarget distribution:")
print(df['target'].value_counts())
print(f"Malignant (0): {(df['target'] == 0).sum()}")
print(f"Benign (1): {(df['target'] == 1).sum()}")

# %% [markdown]
# Expected outcome: You should see 569 samples, 30 features, and a roughly balanced dataset (around 357 benign, 212 malignant).
# 
# Checkpoint: Verify that your dataset loads correctly and you can see the feature names and target distribution.

# %%
# Basic statistics
print("\n" + "="*50)
print("BASIC STATISTICS")
print("="*50)
print(df.describe())
 
# Check for missing values
print("\n" + "="*50)
print("MISSING VALUES")
print("="*50)
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values found!")
else:
    print(missing[missing > 0])
 
# Visualize feature distributions (select a few key features)
print("\n" + "="*50)
print("FEATURE DISTRIBUTIONS")
print("="*50)
 
# Select a few representative features to visualize
key_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area']
 
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()
 
for idx, feature in enumerate(key_features):
    axes[idx].hist(df[df['target'] == 1][feature], alpha=0.5, label='Benign', bins=30)
    axes[idx].hist(df[df['target'] == 0][feature], alpha=0.5, label='Malignant', bins=30)
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Frequency')
    axes[idx].set_title(f'Distribution of {feature}')
    axes[idx].legend()
 
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
print("Saved visualization to 'feature_distributions.png'")
plt.show()

# %% [markdown]
# Expected outcome: You should see that malignant tumors tend to have larger values for features like radius, perimeter, and area compared to benign tumors.
# 
# Checkpoint: Verify that you can see the statistical summary and the visualization shows clear differences between benign and malignant samples.

# %%
# Separate features and target
X = df.drop('target', axis=1)  # All columns except 'target'
y = df['target']  # Target column
 
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
 
# Split into training and testing sets
# random_state ensures reproducibility
# stratify=y ensures both sets have similar class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)
 
print("\n" + "="*50)
print("DATA SPLIT")
print("="*50)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Training features: {X_train.shape[1]}")
print(f"Test features: {X_test.shape[1]}")
 
# Verify class distribution in both sets
print("\nTraining set target distribution:")
print(y_train.value_counts())
print(f"  Benign (1): {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
print(f"  Malignant (0): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
 
print("\nTest set target distribution:")
print(y_test.value_counts())
print(f"  Benign (1): {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.1f}%)")
print(f"  Malignant (0): {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.1f}%)")

# %% [markdown]
# Expected outcome: You should have approximately 455 training samples and 114 test samples, with similar class distributions in both sets.
# 
# Checkpoint: Verify that your train/test split maintains similar proportions of benign and malignant cases in both sets.

# %%
# Create KNN classifier
# n_neighbors=5 means the model will look at the 5 nearest neighbors to make a prediction
 
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
 
print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")

# %% [markdown]
# Expected outcome: Your model should train without errors.
# 
# Checkpoint: Verify that the model trains successfully and you understand how KNN works conceptually.

# %%
y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)
 
print(f"\nTraining predictions: {len(y_train_pred)}")
print(f"Test predictions: {len(y_test_pred)}")

# %% [markdown]
# Expected outcome: You should see predictions for each test sample, and most should be correct.
# 
# Checkpoint: Verify that predictions are being made and you can see how they compare to actual values.

# %%
# Calculate metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_confusion = confusion_matrix(y_test, y_test_pred)
 
print("=== Model Performance ===")
print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"\nTest Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
 
print("\n=== Confusion Matrix ===")
print("                Predicted")
print("              Malignant  Benign")
print(f"Actual Malignant  {test_confusion[0,0]:4d}      {test_confusion[0,1]:4d}")
print(f"      Benign    {test_confusion[1,0]:4d}      {test_confusion[1,1]:4d}")
 
print("\n=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=cancer_data.target_names))

# %% [markdown]
# Expected outcome: You should achieve accuracy around 90-95%. The confusion matrix shows where the model makes mistakes.
# 
# Checkpoint: Verify that all metrics are calculated correctly and you understand what each metric means:
# 
#     Accuracy: Overall percentage of correct predictions
#     Precision: When we predict malignant, how often are we right?
#     Recall: Of all malignant cases, how many did we catch?

# %%
# Experiment with different K values
print("\n" + "="*50)
print("EXPERIMENTING WITH DIFFERENT K VALUES")
print("="*50)
 
k_values = [1, 3, 5, 7, 9, 11]
results = []
 
for k in k_values:
    # Create and train model
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    
    # Make predictions
    y_pred_temp = knn_temp.predict(X_test)
    
    # Calculate accuracy
    acc = accuracy_score(y_test, y_pred_temp)
    prec = precision_score(y_test, y_pred_temp)
    rec = recall_score(y_test, y_pred_temp)
    
    results.append({
        'K': k,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec
    })
    
    print(f"K={k:2d}: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}")
 
# Find best K
results_df = pd.DataFrame(results)
best_k = results_df.loc[results_df['Accuracy'].idxmax(), 'K']
print(f"\nBest K value: {best_k} (Accuracy: {results_df['Accuracy'].max():.4f})")
 
# Visualize results
plt.figure(figsize=(10, 6))
plt.plot(results_df['K'], results_df['Accuracy'], marker='o', label='Accuracy')
plt.plot(results_df['K'], results_df['Precision'], marker='s', label='Precision')
plt.plot(results_df['K'], results_df['Recall'], marker='^', label='Recall')
plt.xlabel('K (Number of Neighbors)')
plt.ylabel('Score')
plt.title('KNN Performance vs K Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('knn_k_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved visualization to 'knn_k_comparison.png'")
plt.show()

# %% [markdown]
# Expected outcome: You should see that different K values give different performance. Usually, K=5 or K=7 works well, but it depends on the data.
# 
# Checkpoint: Verify that you can see how K affects performance and understand why.

# %% [markdown]
# PART 2

# %% [markdown]
# Cell 1: Loading and inspecting df (Part 2 Step 1)

# %%
"""
Telco Customer Churn Prediction with KNN
Author: Josh Handke
Description: Predict whether a customer will churn using KNN
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Load the Telco Customer Churn dataset
print("Loading Telco Customer Churn dataset...")
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Explore the dataset
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

print("\nFirst few rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Check target distribution
print("\nTarget distribution:")
print(df['Churn'].value_counts())
print(f"No Churn: {(df['Churn'] == 'No').sum()}")
print(f"Churned:  {(df['Churn'] == 'Yes').sum()}")


# %% [markdown]
# 
# Cell 2: Data Exploration & Preprocessing (Part 2 Steps 1–2)

# %%
# --- Data Cleaning & Preprocessing ---
df_clean = df.drop('customerID', axis=1)
df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')

print("\n" + "="*50)
print("MISSING VALUES AFTER TOTALCHARGES CONVERSION")
print("="*50)
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])
df_clean = df_clean.dropna()

# Basic statistics for numeric features
print("\n" + "="*50)
print("BASIC STATISTICS")
print("="*50)
print(df_clean.describe())

# Visualize key numeric feature distributions by Churn
key_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, feature in enumerate(key_features):
    axes[idx].hist(df_clean[df_clean['Churn'] == 'No'][feature], alpha=0.5, label='No Churn', bins=30)
    axes[idx].hist(df_clean[df_clean['Churn'] == 'Yes'][feature], alpha=0.5, label='Churned', bins=30)
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Frequency')
    axes[idx].set_title(f'Distribution of {feature}')
    axes[idx].legend()

plt.tight_layout()
plt.savefig('telco_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# Convert target to binary (0/1) and encode categorical features
df_clean['Churn'] = df_clean['Churn'].map({'No': 0, 'Yes': 1})
X = pd.get_dummies(df_clean.drop('Churn', axis=1), drop_first=True)
y = df_clean['Churn']


# %% [markdown]
# 
# Cell 3: Splitting, Scaling, Training & Evaluating (K=5) (Part 2 Steps 3–5)

# %%
# --- Step 3: Split the Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (essential for KNN distance calculations)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "="*50)
print("DATA SPLIT")
print("="*50)
print(f"Training set size: {X_train_scaled.shape[0]} samples")
print(f"Test set size: {X_test_scaled.shape[0]} samples")
print(f"Number of features: {X_train_scaled.shape[1]}")

# --- Step 4 & 5: Train KNN (n_neighbors=5) & Evaluate ---
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

y_train_pred = knn.predict(X_train_scaled)
y_test_pred = knn.predict(X_test_scaled)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_confusion = confusion_matrix(y_test, y_test_pred)

print("\n=== Model Performance (K=5) ===")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Test Accuracy:     {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Precision:    {test_precision:.4f}")
print(f"Test Recall:       {test_recall:.4f}")

print("\n=== Confusion Matrix ===")
print("                  Predicted")
print("              No Churn  Churned")
print(f"Actual No Churn  {test_confusion[0,0]:4d}     {test_confusion[0,1]:4d}")
print(f"       Churned   {test_confusion[1,0]:4d}     {test_confusion[1,1]:4d}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=['No Churn', 'Churned']))


# %% [markdown]
# 
# Cell 4: Experiment with Different K Values (Part 2 Step 6)
# 

# %%
# --- Step 6: Experiment with Different K Values ---
k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred_temp)
    prec = precision_score(y_test, y_pred_temp)
    rec = recall_score(y_test, y_pred_temp)
    
    results.append({'K': k, 'Accuracy': acc, 'Precision': prec, 'Recall': rec})
    print(f"K={k:2d}: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}")

results_df = pd.DataFrame(results)
best_k = results_df.loc[results_df['Accuracy'].idxmax(), 'K']
print(f"\nBest K value: {best_k} (Accuracy: {results_df['Accuracy'].max():.4f})")

plt.figure(figsize=(10, 6))
plt.plot(results_df['K'], results_df['Accuracy'], marker='o', label='Accuracy')
plt.plot(results_df['K'], results_df['Precision'], marker='s', label='Precision')
plt.plot(results_df['K'], results_df['Recall'], marker='^', label='Recall')
plt.xlabel('K (Number of Neighbors)')
plt.ylabel('Score')
plt.title('Telco Churn: KNN Performance vs K Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('telco_knn_k_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# %% [markdown]
# ### Step 7: Analysis and Recommendations
# 
# #### 1. What is the model's accuracy?
# * **Baseline Model (`K=5`):** Achieved a test accuracy of **75.34%** (with 0.5362 precision and 0.5348 recall for churned customers).
# * **Tuned Model (`K=15`):** Increasing `K` reduced overfitting and improved test accuracy to **77.11%** (with 0.5734 precision and 0.5428 recall), making `K=15` the best choice among the tested values.
# 
# #### 2. What features seem most important?
# * **Tenure:** Customers in their first few months (0–5 months) show the highest churn rate, while long-term customers (60+ months) rarely leave.
# * **Monthly Charges:** Churn is concentrated among customers with higher monthly bills ($70–$110), whereas customers on lower-cost plans (~$20/month) have much higher retention.
# * **Contract Type & Services:** Month-to-month contracts and fiber-optic internet plans typically show higher churn compared to one- or two-year contracts.
# 
# #### 3. What would you recommend to the company based on your model?
# * **Target Early-Tenure Customers:** Offer onboarding check-ins, loyalty perks, or promotional discounts during a customer's first 3–6 months to get them past the high-risk window.
# * **Incentivize Longer Contracts:** Encourage month-to-month customers—especially those paying over $70/month—to switch to annual contracts using bundled discounts.
# * **Proactive Retention Outreach:** Use the model to flag high-risk accounts for targeted retention offers before they cancel, since retaining an existing customer is cheaper than acquiring a new one.
# 
# #### 4. What are the limitations of your model?
# * **Low Recall on Churned Customers (~54%):** Because the dataset is imbalanced (~73.5% No Churn vs. ~26.5% Churned), the model misses nearly half of the customers who actually leave (false negatives).
# * **No Built-in Feature Importance:** Unlike tree-based models (e.g., Random Forest), KNN relies on distance calculations and does not directly score which features drive predictions.
# * **Curse of Dimensionality & Scaling Sensitivity:** One-hot encoding expanded the dataset to 30 features, which dilutes Euclidean distance in KNN and makes predictions slower as the dataset grows.
# 


