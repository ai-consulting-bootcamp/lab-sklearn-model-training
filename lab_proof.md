# Lab proof — sklearn Model Training + Evaluation

## 1. Goal and artifacts

The goal is to train and evaluate a KNN classifier on two problems: breast cancer prediction (Part 1, guided) and customer churn prediction (Part 2, independent).

**Part 1 artifacts:**

- [`BPC_Predication.ipynb`](./BPC_Predication.ipynb) — Steps 1–7, corrected labels, conclusions per step, re-executed.
- [`feature_distributions.png`](./feature_distributions.png) — feature distributions by class.
- [`knn_k_comparison.png`](./knn_k_comparison.png) — K chosen by cross-validation.

**Part 2 artifacts:**

- [`churn_prediction.py`](./churn_prediction.py) — complete script, one block per step.
- [`churn_prediction.ipynb`](./churn_prediction.ipynb) — same workflow in notebook format, with executed outputs.
- [`Telco-Customer-Churn.csv`](./Telco-Customer-Churn.csv) — dataset downloaded from the IBM mirror.
- [`churn_distributions.png`](./churn_distributions.png), [`churn_k_comparison.png`](./churn_k_comparison.png) — exploratory and K comparison plots.

## 2. Run and evidence

### Part 1 — breast cancer

**Workflow:** the notebook follows Steps 1–7 of the guided exercise: load, explore, split, train, predict, evaluate, and choose K.


**Evidence produced:**

```text
Training set size: 455 samples
Test set size: 114 samples

Test Accuracy: 0.9123 (91.23%)
Test Precision: 0.8636
Test Recall: 0.9048

                Predicted
                 Malignant  Benign
Actual Malignant        38       4
Actual Benign            6      66

K= 5: CV Accuracy = 0.9407 (+/- 0.0149)

Best K by cross-validation: 5 (Accuracy: 0.9407)
```

The label convention was also verified: `0 = malignant`, `1 = benign`, matching `cancer_data.target_names`.

### Part 2 — churn

**Input:** `Telco-Customer-Churn.csv`, 7,043 rows and 21 columns, 26.5% churn. `TotalCharges` is stored as text and has 11 blank values; every one belongs to a customer with `tenure = 0`, so they were filled with 0 instead of dropping the rows.


**Evidence produced (excerpt from the output):**

```text
Churn rate: 26.5%
Train: 5634 rows | Test: 1409 rows | churn rate train: 26.5% | test: 26.5%
Features after encoding: 30

K= 1: CV F1 = 0.4704 (+/- 0.0245)
K= 5: CV F1 = 0.5333 (+/- 0.0061)
K=15: CV F1 = 0.5771 (+/- 0.0107)
K=51: CV F1 = 0.5994 (+/- 0.0229)
K=71: CV F1 = 0.5965 (+/- 0.0190)

Best K by CV F1: 51 (F1 = 0.5994)

--- K=5 on the test set ---
Accuracy:  0.7473
Precision: 0.5253
Recall:    0.5000
F1:        0.5123

--- K=51 on the test set ---
Accuracy:  0.7857
Precision: 0.5957
Recall:    0.5989
F1:        0.5973

Comparison on the test set
Model         Accuracy  Precision   Recall      F1
K=5             0.7473     0.5253   0.5000  0.5123
K=51            0.7857     0.5957   0.5989  0.5973
```

## 3. Final output

**Part 1 — breast cancer, K = 5 chosen by cross-validation:**

| Metric | Value |
|---|---|
| Test accuracy | 91.23% |
| Precision (malignant) | 86.36% |
| Recall (malignant) | 90.48% |
| F1 (malignant) | 88% |

The model misses 4 of 42 malignant tumors and raises 6 false alarms out of 114 samples.

**Part 2 — churn, K = 5 (starting point) versus K = 51 (chosen by cross-validation):**

| Metric (test) | K = 5 | K = 51 |
|---|---|---|
| Accuracy | 74.73% | 78.57% |
| Precision (churn) | 52.53% | 59.57% |
| Recall (churn) | 50.00% | 59.89% |
| F1 (churn) | 51.23% | 59.73% |

Tuning K added 8.5 F1 points and almost 10 recall points, which means 37 more churners were caught in the test set.

Test confusion matrix: 224 churners detected, 150 missed, 152 false alarms, and 883 non-churners correctly classified.

**Churn data analysis:**

- Month-to-month contracts have 42.7% churn; one-year, 11.3%; two-year, 2.8%.
- Fiber optic has 41.9% churn, against 19.0% for DSL and 7.4% for customers without internet.
- Customers who churned have 18.0 months of tenure on average; customers who stayed, 37.6.

**Recommendations:** prioritize retention for month-to-month, fiber optic, and new customers. The model works as a screening tool, not as an automatic decision: almost 40% of real churners are not detected.

## 4. Failure or limitation

**Part 1:** the model misses 4 of the 42 malignant tumors in the test set (recall 90.48%) and raises 6 false alarms. The test set has only 114 samples, so a single case moves accuracy by about 0.9 point. In a screening context, the false negative is the costly error, so 90.48% recall is good but not sufficient to replace a medical review.

**Part 2:** the 78.57% accuracy is only 5 points above the 73.5% baseline, which is simply predicting "no churn" for everyone. The 59.89% recall means 150 of the 374 churners in the test set receive no retention action.

The Part 2 cross-validation standard deviation is about 0.02, so K = 31, 41, 51, and 61 are statistically tied; the choice of 51 is a peak inside a plateau, not a unique optimum. The starting K = 5 scored only 1.2 points above the baseline and caught half of the churners, so leaving K at the default would have produced a misleadingly acceptable model. KNN also provides no feature importance, and with 30 one-hot columns the distances lose discriminating power (curse of dimensionality).

**Documentation issue found:** the instructions state `1 = malignant` and `0 = benign`, but `load_breast_cancer` uses the opposite. The labels were corrected in the notebook and in the instruction files. Without that fix, precision and recall described the benign class while being read as if they described the malignant one.

## 5. Reusable rule for the next lab

Choose hyperparameters with cross-validation on the training set and use the test set once, at the end. Both parts follow this rule: K is chosen by cross-validation on the training set, and the test set is used only for the final metrics.
