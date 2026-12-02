# Lab proof – sklearn Model Training and Evaluation (Day 3)

**Author:** Anca Irimia

## 1. Lab goal and artifacts

**Goal:** train and evaluate KNN classifiers with scikit-learn.

- **Part 1 (guided):** predict whether a breast tumour is malignant or benign.
- **Part 2 (unguided):** predict whether a telecom customer will churn.

| File | What it is |
|---|---|
| [`churn_prediction.ipynb`](churn_prediction.ipynb) | Notebook with both parts: code, output, charts and observations after each step |

## 2. One run: input and evidence

**Run:** Part 2 cells in `churn_prediction.ipynb`, kernel `ironhack312`.

**Input:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle "Telco Customer Churn": 7,043 rows, 21 columns, target `Churn` (Yes/No).

**Evidence (notebook output; the charts are in the notebook):**

- **Data:** shape `(7043, 21)`; churn `No 5174 / Yes 1869`, which is 26.5% churn.
- **Hidden missing values:** `TotalCharges` is text with 11 blank values. After conversion they became NaN and the rows were dropped, leaving 7,032 rows and 30 numeric features.
- **Split:** 5,625 training rows and 1,407 test rows; the churn rate is 0.266 in both (stratified, `random_state=42`).
- **KNN with k = 5** on scaled features:

| Metric | Value |
|---|---|
| Training accuracy | 0.8350 |
| Test accuracy | 0.7548 |
| Baseline ("always no churn") | 0.7342 |
| Churn precision | 0.5387 |
| Churn recall | 0.5401 |

Confusion matrix (test set):

|  | Predicted stay | Predicted churn |
|---|---|---|
| **Actual stay** | 860 | 173 |
| **Actual churn** | 172 | 202 |

- **Choosing K:** K was selected with 5-fold cross-validation on the training set only, using F1. The test set was not used for tuning.

| K | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 1 | 0.7109 | 0.4592 | 0.4903 | 0.4741 |
| 3 | 0.7445 | 0.5200 | 0.5077 | 0.5136 |
| 5 | 0.7614 | 0.5545 | 0.5217 | 0.5376 |
| 7 | 0.7644 | 0.5610 | 0.5251 | 0.5424 |
| 9 | 0.7733 | 0.5773 | 0.5512 | 0.5638 |
| 11 | 0.7756 | 0.5823 | 0.5538 | 0.5676 |
| **15** | **0.7815** | **0.5925** | **0.5726** | **0.5823** |

## 3. Final output

**Part 2 – final churn model:** KNN with **K = 15** on scaled features. Test set:

| Metric | Value |
|---|---|
| Accuracy | **0.7711** |
| Churn precision | 0.5734 |
| Churn recall | 0.5428 |
| Churners caught | 203 of 374 |
| False alarms | 151 |

**Which features matter** (churn rate per group):

| Feature | Churn rate |
|---|---|
| Contract | month-to-month 0.427, one year 0.113, two year 0.028 |
| Tenure | 0–12 months 0.474, more than 48 months 0.095 |
| Payment method | electronic check 0.453, other methods 0.152–0.191 |
| Internet service | fiber optic 0.419, DSL 0.190, none 0.074 |
| Tech support / Online security | none 0.416 / 0.418, with the service 0.152 / 0.146 |
| Senior citizen | 0.417 vs 0.236 |
| Gender / Phone service | almost no difference (0.269 vs 0.262 / 0.249 vs 0.267) |

**Recommendations for the company:**

1. Move month-to-month customers to one-year or two-year contracts with incentives.
2. Focus retention on the first 12 months, when churn is highest.
3. Encourage automatic payment instead of electronic check.
4. Promote or bundle tech support and online security.
5. Investigate why fiber optic customers leave.
6. Use the model's at-risk list for targeted offers. About 4 in 10 flagged customers would have stayed anyway, so each offer must cost less than a retained customer is worth.

**Part 1 – breast cancer:** K = 5 gave 91.23% test accuracy, which meets the >90% success criterion. The best K was **9**: 93.86% accuracy, tied with K = 11.

## 4. Failures and limitations

- **Failure 1 – environment:** in my first notebook, the `day_1` kernel failed with `ModuleNotFoundError: No module named 'numpy'`. Cause: the packages were not installed in that kernel's environment. Fix: I switched to the `ironhack312` kernel, which has numpy, pandas, matplotlib and scikit-learn.
- **Failure 2 – wrong dataset file:** the first CSV, `...Telco-Customer-Churn-selected-columns.csv`, had only 10 columns and **no `Churn` column**. The target was missing, so I downloaded the full Kaggle file with 21 columns.
- **Data issue:** `TotalCharges` looked complete (`isnull()` = 0), but it was text with 11 blank values. `pd.to_numeric(errors='coerce')` exposed them.
- **Label trap in Part 1:** in sklearn's breast cancer data, **0 = malignant and 1 = benign**, the opposite of the lab text. The template's labels and its precision/recall are therefore for the benign class. Malignant recall is 0.90 (38 of 42 caught).
- **Notes vs output:** my first draft of the Part 2 observations used numbers from another run that differed slightly from my notebook at k = 5 (201 vs 202 churners caught). I corrected the notes to match my own output.
- **Model limitations (Part 2):**
  - Churn recall is 0.5428, so almost half of the churners are missed.
  - Accuracy is only about 4 points above the baseline, because the classes are imbalanced.
  - K = 15 was the largest value tested and the scores were still rising.
  - KNN does not explain individual predictions; the feature analysis is based on group churn rates.
  - The data is one company at one point in time.

## 5. Reusable rule for the next lab

Before training, check three things: the target column exists, the data types are right (numbers stored as text hide missing values), and what each label value means. Choose hyper-parameters with cross-validation on the training set, use the test set only once at the end, and write observations only from my own output.
