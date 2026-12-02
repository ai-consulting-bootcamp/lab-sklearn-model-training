# %%
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.shape)
df.head()

# %%
df.info()
print(df.isnull().sum().sum(), "missing values")
print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True))

# %%
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df['TotalCharges'].isnull().sum(), "blank TotalCharges")
print(df[df['TotalCharges'].isnull()][['customerID', 'tenure', 'TotalCharges']])

# %%
df['TotalCharges'] = df['TotalCharges'].fillna(0)
print(df['TotalCharges'].isnull().sum(), "missing left")
print(df['TotalCharges'].dtype)

# %%
churn_by_contract = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
print(churn_by_contract.round(1))
churn_by_contract.plot(kind='bar')
plt.ylabel('% of customers')
plt.title('Churn by contract type')
plt.show()

# %%
y = (df['Churn'] == 'Yes').astype(int)
X = df.drop(columns=['customerID', 'Churn'])
X = pd.get_dummies(X, drop_first=True)

print(X.shape)
print(y.value_counts())
X.head()

# %%
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training size:", len(X_train))
print("Test size:", len(X_test))
print("Churn rate in train:", y_train.mean().round(3))
print("Churn rate in test:", y_test.mean().round(3))

# %%
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['stayed', 'churned']))

# %%
for k in [1, 3, 5, 7, 9, 11, 15]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    rec = recall_score(y_test, pred)
    prec = precision_score(y_test, pred)
    print(f"k={k}: accuracy={acc:.3f}, precision={prec:.3f}, recall={rec:.3f}")

# %%
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

for k in [1, 3, 5, 7, 9, 11, 15]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    rec = recall_score(y_test, pred)
    prec = precision_score(y_test, pred)
    print(f"k={k}: accuracy={acc:.3f}, precision={prec:.3f}, recall={rec:.3f}")

# %% [markdown]
# ## Step 7: Analysis and recommendations
# 1. Best k: k=11 is best because it gives a steadier decision (it asks 11 neighbours), and it had the highest accuracy (0.773) and tied for the most churners found (55%).
# 2. Mistakes: the model still misses about 45% of customers who leave. Missing a leaver is the worst mistake, because the company can no longer offer incentives to keep them.
# 3. Recommendation: move month-to-month customers (43% churn) to a one-year contract with monthly payments, so they keep the flexibility of paying monthly but commit for a year. Use the model to target the customers it flags as likely leavers.


