# Lab Proof - sklearn Model Training & Evaluation

## Goal & Artifacts

Goal: Train and evaluate K-Nearest Neighbors (KNN) classifiers on the breast cancer dataset (Part 1) and the Telco Customer Churn dataset (Part 2).

Files added:
- Part 1: [`part1_breast_cancer.py`](./part1_breast_cancer.py), [`feature_distributions.png`](./feature_distributions.png), [`knn_k_comparison.png`](./knn_k_comparison.png)
- Part 2: [`churn_prediction.py`](./churn_prediction.py), [`telco_churn.csv`](./telco_churn.csv), [`churn_distributions.png`](./churn_distributions.png), [`churn_k_comparison.png`](./churn_k_comparison.png)

---

## Part 1: Breast Cancer Prediction (Guided)

Run command:
```bash
python part1_breast_cancer.py
```

Input: `load_breast_cancer()` from `sklearn.datasets` (569 samples, 30 numeric features, 0 missing values; split 80/20 stratified into 455 train / 114 test).

Evidence & Output (`k=5`):
- Train Accuracy: `0.9473`
- Test Accuracy: `0.9123` (91.23%)
- Test Precision: `0.9429`
- Test Recall: `0.9167`
- Confusion Matrix:
  ```
  [[38  4]
   [ 6 66]]
  ```

K comparison (`[1, 3, 5, 7, 9, 11]`):
- `K=1`: Acc `0.9211`, Prec `0.9565`, Rec `0.9167`
- `K=3`: Acc `0.9298`, Prec `0.9444`, Rec `0.9444`
- `K=5`: Acc `0.9123`, Prec `0.9429`, Rec `0.9167`
- `K=7`: Acc `0.9298`, Prec `0.9444`, Rec `0.9444`
- `K=9`: Acc `0.9386`, Prec `0.9452`, Rec `0.9583`
- `K=11`: Acc `0.9386`, Prec `0.9452`, Rec `0.9583`
- Best K: `9` (93.86% test accuracy, saved in [`knn_k_comparison.png`](./knn_k_comparison.png)).

---

## Part 2: Customer Churn Prediction (Independent)

Run command:
```bash
python churn_prediction.py
```

Input: [`telco_churn.csv`](./telco_churn.csv) (7,043 rows, 21 columns). Dropped `customerID`, converted `TotalCharges` to numeric and dropped 11 rows with missing values, mapped `Churn` to `0/1`, one-hot encoded categoricals, split 80/20 stratified (5,625 train / 1,407 test), and scaled features with `StandardScaler` fit on training data.

Evidence & Output (`k=5`):
- Test Accuracy: `0.7534` (75.34%)
- Test Precision: `0.5362`
- Test Recall: `0.5348`
- Confusion Matrix:
  ```
  [[860 173]
   [174 200]]
  ```

K comparison (`[1, 3, 5, 7, 9, 11, 15]`):
- `K=1`: Acc `0.7249`, Prec `0.4835`, Rec `0.5107`
- `K=3`: Acc `0.7441`, Prec `0.5178`, Rec `0.5455`
- `K=5`: Acc `0.7534`, Prec `0.5362`, Rec `0.5348`
- `K=7`: Acc `0.7491`, Prec `0.5279`, Rec `0.5321`
- `K=9`: Acc `0.7655`, Prec `0.5595`, Rec `0.5535`
- `K=11`: Acc `0.7697`, Prec `0.5694`, Rec `0.5481`
- `K=15`: Acc `0.7711`, Prec `0.5734`, Rec `0.5428`
- Best K: `15` (77.11% test accuracy, saved in [`churn_k_comparison.png`](./churn_k_comparison.png)).

### Analysis & Recommendations

- **Important features:** `tenure` has the strongest negative correlation with churn (`-0.354`), meaning newer customers churn more often. `MonthlyCharges` (`+0.193`) and `SeniorCitizen` (`+0.151`) correlate positively with churn.
- **Recommendations:** Target retention offers (e.g., contract discounts or onboarding check-ins) at new customers with low tenure and high monthly charges.
- **Failure / Limitation hit:** `TotalCharges` loaded as `object` instead of numeric because 11 rows had blank strings, which had to be coerced and dropped. Also, because churn is imbalanced (~26.5% churn) and KNN only reaches ~54% recall at `K=15`, nearly half of actual churners are missed.

---

## Reusable Rule

Always inspect `dtypes` and coerce numeric-looking string columns before splitting or scaling, and fit scalers only on the training split to avoid data leakage.
