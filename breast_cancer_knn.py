#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

print("sklearn version:", sklearn.__version__)


# Author:kruthika
# Description: Predict whether a breast tumor is malignant or benign using KNN

# In[3]:


"""
Breast Cancer Prediction with KNN
Author: [Your Name]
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


# In[4]:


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
    axes[idx].hist(df[df['target'] == 0][feature], alpha=0.5, label='Benign', bins=30)
    axes[idx].hist(df[df['target'] == 1][feature], alpha=0.5, label='Malignant', bins=30)
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Frequency')
    axes[idx].set_title(f'Distribution of {feature}')
    axes[idx].legend()

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
print("Saved visualization to 'feature_distributions.png'")
plt.show()


# In[5]:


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
print(f"  Benign (0): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
print(f"  Malignant (1): {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")

print("\nTest set target distribution:")
print(y_test.value_counts())
print(f"  Benign (0): {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.1f}%)")
print(f"  Malignant (1): {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.1f}%)")


# In[6]:


# Create KNN classifier
# n_neighbors=5 means the model will look at the 5 nearest neighbors to make a prediction

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")


# In[7]:


y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)

print(f"\nTraining predictions: {len(y_train_pred)}")
print(f"Test predictions: {len(y_test_pred)}")


# In[8]:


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
print("              Benign  Malignant")
print(f"Actual Benign    {test_confusion[0,0]:4d}      {test_confusion[0,1]:4d}")
print(f"      Malignant  {test_confusion[1,0]:4d}      {test_confusion[1,1]:4d}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=cancer_data.target_names))


# In[9]:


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


# # Part 2: Customer Churn Prediction

# In[10]:


import os
print(os.getcwd())


# In[11]:


import os
print(os.listdir())


# In[12]:


churn_df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


# In[13]:


print: churn_df.head()


# In[14]:


print: churn_df.shape


# In[15]:


churn_df.head()


# In[16]:


churn_df.shape


# In[17]:


churn_df.info()


# In[18]:


churn_df.isnull().sum()


# In[19]:


churn_df['Churn'].value_counts()


# In[20]:


value_counts(normalize=True)


# In[21]:


churn_df['Churn'].value_counts(normalize=True)


# In[22]:


churn_df.boxplot(column='tenure', by='Churn')


# In[28]:


churn_df['TotalCharges'] = pd.to_numeric(churn_df['TotalCharges'], errors='coerce')


# In[29]:


churn_df['TotalCharges'] = churn_df['TotalCharges'].fillna(0)
print(churn_df['TotalCharges'].isnull().sum())   # should print 0


# In[30]:


churn_df = churn_df.drop(columns=['customerID'])
print(churn_df.shape)   # should print (7043, 20)


# In[31]:


print(churn_df['Churn'].unique())   # check first: should show ['No' 'Yes']
churn_df['Churn'] = churn_df['Churn'].map({'No': 0, 'Yes': 1})
print(churn_df['Churn'].value_counts())   # should show 5174 and 1869


# In[32]:


y = churn_df['Churn']
X = churn_df.drop(columns=['Churn'])
X = pd.get_dummies(X, drop_first=True)
print(X.shape)   # should be about (7043, 30)
print("Text columns left:", (X.dtypes == 'object').any())   # should print False


# In[34]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("\nChurn share in training set:")
print(y_train.value_counts(normalize=True))
print("\nChurn share in test set:")
print(y_test.value_counts(normalize=True))


# In[35]:


from sklearn.preprocessing import StandardScaler


# In[36]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[37]:


knn_churn = KNeighborsClassifier(n_neighbors=5)
knn_churn.fit(X_train_scaled, y_train)


# In[38]:


y_pred_churn = knn_churn.predict(X_test_scaled)
print("Number of predictions:", len(y_pred_churn))   # should print 1409


# In[39]:


print("=== Model Performance ===")
print("Accuracy: ", accuracy_score(y_test, y_pred_churn))
print("Precision:", precision_score(y_test, y_pred_churn))
print("Recall:   ", recall_score(y_test, y_pred_churn))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred_churn))

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred_churn, target_names=['Stayed', 'Churned']))


# In[40]:


k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    results.append({
        'k': k,
        'accuracy': accuracy_score(y_test, pred),
        'precision': precision_score(y_test, pred),
        'recall': recall_score(y_test, pred)
    })

results_df = pd.DataFrame(results)
print(results_df.round(4))


# In[41]:


plt.plot(results_df['k'], results_df['accuracy'], marker='o', label='Accuracy')
plt.plot(results_df['k'], results_df['recall'], marker='o', label='Recall')
plt.xlabel('K (number of neighbors)')
plt.ylabel('Score')
plt.title('KNN performance for different K')
plt.legend()
plt.grid(True)
plt.savefig('k_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# My best model used K = 11 and reached 77.3% accuracy. Predicting "everyone stays"
# would already give 73.5%, so the model is only modestly better (about 3.8 points).
# It caught about 54.8% of real churners (recall), and about 57.6% of the customers
# it flagged as churners really left (precision).
# Recall for churners is only about 55%, so the model misses nearly half of the
# customers who leave.

# In[42]:


print("Churn rate by contract type:")
print(churn_df.groupby('Contract')['Churn'].mean().round(3))

print("\nChurn rate by internet service:")
print(churn_df.groupby('InternetService')['Churn'].mean().round(3))

print("\nChurn rate by payment method:")
print(churn_df.groupby('PaymentMethod')['Churn'].mean().round(3))

print("\nAverage tenure and monthly charges, stayed (0) vs churned (1):")
print(churn_df.groupby('Churn')[['tenure', 'MonthlyCharges']].mean().round(1))


# In[43]:


best = KNeighborsClassifier(n_neighbors=11).fit(X_train_scaled, y_train)
print(confusion_matrix(y_test, best.predict(X_test_scaled)))


# **2. Important features.**
# Contract type is the clearest signal: month-to-month customers churned at 42.7%,
# compared with 11.3% on one-year and 2.8% on two-year contracts. Fiber optic customers
# churned at 41.9% (DSL: 19.0%), and electronic check payers at 45.3% (automatic
# payments: about 15-17%). Churners had a much lower average tenure (18.0 vs 37.6 months)
# and paid more per month ($74.4 vs $61.3). These are associations, not proof of cause.
# 
# **3. Recommendations.**
# - Offer incentives to move month-to-month customers onto one- or two-year contracts.
# - Focus retention effort on new customers, since churners average only 18 months of tenure.
# - Investigate why fiber optic customers leave (price? service quality?).
# - Encourage automatic payment methods over electronic check.
# - Use the model as a screening tool to decide whom to contact first. It finds only
#   about 55% of churners and 4 in 10 flagged customers would have stayed, so offers
#   should be cheap enough to justify some wasted contacts.
