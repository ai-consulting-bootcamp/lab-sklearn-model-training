# Lab Proof

## 1. Goal and Changed Artifacts
- **Goal:** Train and evaluate KNN classifiers on the sklearn breast cancer dataset (Part 1) and the Telco Customer Churn dataset (Part 2), comparing `K` values.
- **Artifacts:**
  - Part 1: [`breast_cancer_knn.py`](./breast_cancer_knn.py), [`feature_distributions.png`](./feature_distributions.png), [`knn_k_comparison.png`](./knn_k_comparison.png)
  - Part 2: [`churn_prediction.py`](./churn_prediction.py), [`data/telco_churn.csv`](./data/telco_churn.csv), [`churn_distributions.png`](./churn_distributions.png), [`churn_knn_k_comparison.png`](./churn_knn_k_comparison.png)

## 2. Run and Evidence
- **Part 1 command:** `.venv/bin/python3 breast_cancer_knn.py`
  - Input: `load_breast_cancer()` (569 samples, 30 features, 80/20 stratified split).
  - Evidence (`K=5`): Test Accuracy `0.9123`, Precision `0.9429`, Recall `0.9167`. Best `K=9` reached `0.9386` accuracy.
- **Part 2 command:** `.venv/bin/python3 churn_prediction.py`
  - Input: `data/telco_churn.csv` (7,043 rows, 30 encoded features, `StandardScaler`).
  - Evidence (`K=5`): Test Accuracy `0.7473`, Precision `0.5253`, Recall `0.5000`. Best `K=11` reached `0.7729` accuracy (`0.5481` recall).

## 3. Final Output
- Part 1 exceeded the >90% test accuracy target (`93.86%` at `K=9`).
- Part 2 identified `tenure`, `InternetService_Fiber optic`, `Contract_Two year`, and `PaymentMethod_Electronic check` as top churn correlates.

## 4. Limitation
- In Part 2, `TotalCharges` had 11 blank strings hidden as `object` dtype, and class imbalance (`26.5%` churn) kept KNN recall at `0.5481` even at `K=11`.

## 5. Reusable Rule
- Always inspect `object` numeric columns with `pd.to_numeric(..., errors="coerce")` and scale features with `StandardScaler` (fit on train only) before training distance-based models like KNN.
