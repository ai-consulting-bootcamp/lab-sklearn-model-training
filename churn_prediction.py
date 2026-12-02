"""
Customer Churn Prediction with KNN
Author: Chris
Description: Predict whether a telecom customer will churn (leave) using KNN.

Data: Telco Customer Churn from Kaggle (blastchar/telco-customer-churn).
Put WA_Fn-UseC_-Telco-Customer-Churn.csv in the same folder as this script,
or download it with kagglehub (see the notebook churn_prediction.ipynb).
The notebook contains the outputs, charts and written analysis for each step.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report


# # Part 2: Customer Churn Prediction with KNN
#
# Lab: sklearn Model Training + Evaluation


# ## Step 1: Load and Explore the Data
#
# Data: Telco Customer Churn from Kaggle (`blastchar/telco-customer-churn`).

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.head())

df.info()

print(df.shape)

print(df.isnull().sum())

print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True) * 100)

plt.hist(df[df['Churn'] == 'Yes']['tenure'], alpha=0.5, label='Churned', bins=30)
plt.hist(df[df['Churn'] == 'No']['tenure'], alpha=0.5, label='Stayed', bins=30)
plt.xlabel('Tenure (months)') 
plt.ylabel('Customers')
plt.title('Tenure of churned vs stayed customers')
plt.legend()
plt.show()

pd.crosstab(df['Contract'], df['Churn'], normalize='index').plot(kind='bar', stacked=True)
plt.title('Churn rate by contract type')          
plt.ylabel('Proportion')         
plt.legend(title='Churn', loc='upper left', bbox_to_anchor=(1, 1))
plt.xticks(rotation=0)    
plt.show()


# **My observations (Step 1):**
#
# - About 73.5% stayed and 26.5% left. Which means 1 in 4 customers left and 3 in 4 stayed.
# - The classes are imbalanced, so accuracy alone can mislead. A model that always says "No" would score about 73.5% accuracy and find no churners.
# - Month-to-month customers churn far more than customers with longer contracts.
# - Customers who churn tend to leave early: the tenure chart shows most churners in the first months, while customers who stay are spread out and peak at about 70 months.
# - `df.info()` shows `TotalCharges` as text (`str`) and not as a number, so it needs to be converted to a number in Step 2.


# ## Step 2: Data Preprocessing

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df['TotalCharges'].isnull().sum()

df['TotalCharges'] = df['TotalCharges'].fillna(0)

df['TotalCharges'].isnull().sum()

df = df.drop(columns=['customerID'])

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print(df['Churn'].value_counts())

df['Partner'] = df['Partner'].map({'Yes': 1, 'No': 0})
df['Dependents'] = df['Dependents'].map({'Yes': 1, 'No': 0})
df['PhoneService'] = df['PhoneService'].map({'Yes': 1, 'No': 0})
df['PaperlessBilling'] = df['PaperlessBilling'].map({'Yes': 1, 'No': 0})
df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})

df = pd.get_dummies(df, columns=['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'], drop_first=True, dtype=int)

df.info()

X = df.drop('Churn', axis=1)  # All columns except 'Churn'
y = df['Churn']  # Churn column
 
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

print('Churn' in X.columns)


# **My observations (Step 2):**
#
# - 11 customers had a blank TotalCharges; all have tenure 0, so I filled them with 0.
# - I dropped `customerID`, because it only identifies a customer and says nothing about whether they will leave.
# - `Churn` is now 1 for customers who left and 0 for those who stayed. Churners are the group I care about, so precision and recall measure them by default and I do not need `pos_label` (the opposite of Part 1).
# - The five columns with two values (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) are now 0/1. The ten columns with more than two values were one-hot encoded with `drop_first=True`, so the table has 31 columns, all numeric, and `X` has 30 input columns.
# - Six of the new columns (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies "No internet service") all say the same thing as `InternetService_No`: 1,526 customers have no internet. They are redundant, but they do no harm.
# - The numbers have very different scales: `tenure` goes up to 72, `MonthlyCharges` up to about 119 and `TotalCharges` up to about 8,700, while most other columns are 0 or 1. KNN uses distances, so I should scale the features before comparing results (bonus Challenge 1).


# ## Step 3: Split the Data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y
)

print(X_train.shape, X_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())


# *0 = stayed
# 1 = churned*


# **My observations (Step 3):**
#
# - The split gives 5,634 training and 1,409 test customers, and both sets have the same churn rate (26.5%) thanks to stratify.
# - The test set stays hidden until the evaluation, so the final score is fair.


# ## Step 4: Train a KNN Model

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
 
print("KNN classifier trained successfully!")
print(f"Number of neighbors (k): {knn.n_neighbors}")


# **My observations (Step 4):**
#
# - The model trained without errors and printed `KNN classifier trained successfully!` and `Number of neighbors (k): 5`. 
# - KNN predicts a new customer by finding the 5 most similar customers in the training data and going with the majority. 
# - It was trained on the training set only (5634 customers), so the 1409 test customers are still unseen.


# ## Step 5: Make Predictions and Evaluate

y_train_pred = knn.predict(X_train)
y_test_pred = knn.predict(X_test)
 
print(f"\nTraining predictions: {len(y_train_pred)}")
print(f"Test predictions: {len(y_test_pred)}")
print("Model's guess:", list(y_test_pred[:10]))
print("True answer:  ", list(y_test.values[:10]))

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
print("                  Stayed    Churned")
print(f"Actual Stayed    {test_confusion[0,0]:4d}      {test_confusion[0,1]:4d}")
print(f"       Churned   {test_confusion[1,0]:4d}      {test_confusion[1,1]:4d}")
 
print("\n=== Classification Report ===")
print(classification_report(y_test, y_test_pred, target_names=['stayed', 'churned']))


# **My observations (Step 5):**
# - Test accuracy is 76.6%, but the baseline of always predicting "stayed" gives 73.5%, so accuracy alone is misleading.
# - Recall for churners is 43%: the model missed 213 of 374 churners.
# - Precision for churners is 58%: of 278 customers flagged, 117 were false alarms.


# ## Step 6: Experiment and Improve

# Experiment with different K values
print("\n" + "="*50)
print("EXPERIMENTING WITH DIFFERENT K VALUES")
print("="*50)
 
k_values = [1, 3, 5, 7, 9, 11, 15]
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
plt.savefig('churn_k_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved visualization to 'churn_k_comparison.png'")
plt.show()


# **My observations (Step 6):**
# - The lab says recall matters for churn, but the code picks the best K by accuracy only. These point in opposite directions.
# - No K reaches even 50% recall. Changing K doesn't fix the real weakness of this model.


# ## Step 7: Analysis and Recommendations

# Evidence for the tenure pattern (df is already numeric; Churn: 1 = churned, 0 = stayed)
print(df.groupby('Churn')['tenure'].agg(['mean', 'median']).round(1))
print()
print("Share of customers with tenure of 12 months or less:")
print((df['tenure'] <= 12).groupby(df['Churn']).mean().mul(100).round(1))


# **1. What is the model's accuracy?**
#
# - The baseline model (K = 5, unscaled features) has a test accuracy of 76.58% (training accuracy 82.77%). Across the K values I tried, test accuracy goes from 71.19% (K = 1) to 78.99% (K = 15).
# - Always predicting "stayed" would be right 73.5% of the time, so the model is only a few points better than doing nothing.
# - For churners, K = 5 has precision 0.58 and recall 0.43. No K reaches 50% recall (the best is 0.4545 at K = 1).
#
# **2. Which features seem most important?**
#
# - **Tenure:** churners leave early. Their median tenure is much lower than for customers who stayed (see the table above), and the tenure chart shows most churn in the first months.
# - **Contract type:** month-to-month customers churn about 43%, one-year customers about 11% and two-year customers about 3% (Step 1 chart).
# - I only looked at these two features in charts. I did not measure the importance of the other columns, such as monthly charges or payment method.
#
# **3. What would I recommend to the company?**
#
# - Focus retention work on new customers, especially in the first 12 months (for example a check-in call or an onboarding offer), because that is when most churn happens.
# - Encourage month-to-month customers to move to a one-year or two-year contract (for example with a discount), because those customers churn far less.
# - Do not rely on this model alone to find customers who will leave: it finds fewer than half of them. Use it as a rough screening tool, together with simple rules based on tenure and contract type, until the model is improved.
#
# **4. What are the limitations of my model?**
#
# - Low recall: with K = 5 the model missed 213 of the 374 churners in the test set.
# - The features are not scaled, and KNN uses distances, so columns with big numbers (`TotalCharges`, `tenure`, `MonthlyCharges`) count more than the 0/1 columns. I did not test whether scaling helps.
# - I compared K values on the test set, so the best accuracy (0.7899 at K = 15) may be slightly too optimistic.
# - I used one train/test split and one algorithm (KNN), so the results may change with another split. I did not try other models.
# - The data is imbalanced (26.5% churn), and accuracy hides this. The model does well on customers who stay and poorly on customers who leave.
# - This is data from one company and the results may not apply to other companies.
