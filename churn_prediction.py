# %% Load the customer records and inspect the original data
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
df = pd.read_csv(folder / "Telco-Customer-Churn.csv")
print("Rows and columns:", df.shape)
print(df.head().to_string(index=False))
print(df.dtypes)
print(df["Churn"].value_counts())

# %% Prepare features and inspect missing values
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Missing values per column:")
print(df.isna().sum())
print(df.describe().round(2))
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# %% Explore contract and tenure patterns on the training data
training = X_train.assign(churn=y_train)
rates = training.groupby("Contract")["churn"].mean().mul(100)
print("Churn by contract (%):", rates.round(1))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
rates.plot.bar(ax=axes[0], rot=15, ylabel="Customers who left (%)", title="Churn by contract")
training.boxplot(column="tenure", by="churn", ax=axes[1])
axes[1].set(xlabel="Churn (0 = stayed, 1 = left)", ylabel="Months", title="Tenure by outcome")
fig.suptitle("")
fig.tight_layout()
plt.show()

# %% Train a five-neighbor baseline, then compare k using training folds
numeric = X_train.select_dtypes(include="number").columns
categorical = X_train.select_dtypes(exclude="number").columns
prepare = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])
model = make_pipeline(prepare, KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    model, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15]},
    scoring=["accuracy", "precision", "recall", "f1"], refit="f1", cv=folds
)
search.fit(X_train, y_train)
scores = pd.DataFrame(search.cv_results_)
print(scores[["param_kneighborsclassifier__n_neighbors", "mean_test_accuracy",
              "mean_test_precision", "mean_test_recall", "mean_test_f1"]].round(3).to_string(index=False))
print("Chosen k:", search.best_params_)

# %% Evaluate once on the held-out customers
pred = search.predict(X_test)
print("Test customers:", len(y_test))
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("Precision for churn:", round(precision_score(y_test, pred), 3))
print("Recall for churn:", round(recall_score(y_test, pred), 3))
print("Confusion matrix (rows actual, columns predicted; stayed then left):")
print(confusion_matrix(y_test, pred, labels=[0, 1]))
print(classification_report(y_test, pred, target_names=["Stayed", "Left"], digits=3))
