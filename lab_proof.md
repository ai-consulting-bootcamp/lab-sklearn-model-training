# Lab Proof – sklearn Model Training + Evaluation

**Author:** Seema Homkar
**Lab:** sklearn Model Training + Evaluation (KNN)

## 1. Lab goal and artifacts

**Goal:** Train and evaluate K-Nearest Neighbors classifiers on the breast cancer dataset (Part 1, guided) and on the Telco customer churn dataset (Part 2, independent), choose k without touching the test set, and turn the churn results into business recommendations.

**Files I created or changed:**
- [part1_breast_cancer.ipynb](part1_breast_cancer.ipynb): Part 1 notebook (breast cancer, Steps 1–7) Also contains the churn code.
- [churn_prediction.py](churn_prediction.py): Part 2 script (churn prediction, Steps 1–7 with the analysis at the end)
- [Telco-Customer-Churn.csv](Telco-Customer-Churn.csv): churn dataset (7,043 rows, 21 columns)
- [churn_output.txt](churn_output.txt): full console output of the Part 2 run
- Charts: `feature_distributions.png`, `knn_k_comparison.png` (Part 1); `churn_by_contract.png`, `churn_feature_distributions.png`, `churn_k_comparison.png` (Part 2)

## 2. Input / run and evidence

**Part 2 run:** `python churn_prediction.py` on `Telco-Customer-Churn.csv`.
- 80/20 split with `test_size=0.2`, `random_state=42`, `stratify=y` → 5,634 training and 1,409 test customers, 26.5% churn in each set.
- Features scaled with `StandardScaler` (fitted on the training set only).
- k chosen with 5-fold cross-validation on the training data only.

**Data checks:**
- `isnull()` reported 0 missing values, but `TotalCharges` was stored as text. After `pd.to_numeric(..., errors="coerce")` there were 11 missing values, all for customers with `tenure = 0`. I filled them with 0 because those customers have not been billed yet.
- The data is imbalanced: 5,174 stayed (73.5%) and 1,869 churned (26.5%). A model that always predicts "Stayed" would score 73.5% accuracy.

**Churn patterns from the charts and group averages:**

| Group | Finding |
|---|---|
| Month-to-month contract | 42.7% churn |
| One-year contract | 11.3% churn |
| Two-year contract | 2.8% churn |
| Average tenure | 18.0 months (churned) vs 37.6 months (stayed) |
| Average monthly charges | $74.4 (churned) vs $61.3 (stayed) |

**Baseline model (k=5, scaled data):**
```
Training Accuracy: 0.8342 (83.42%)
Test Accuracy:     0.7473 (74.73%)
Test Precision:    0.5253
Test Recall:       0.5000

=== Confusion Matrix ===
                    Predicted
               Stayed   Churned
Actual Stayed      866       169
      Churned      187       187
```

**Effect of scaling (k=5):**
```
Unscaled: accuracy=0.7658, recall=0.4305
Scaled:   accuracy=0.7473, recall=0.5000
```

**Comparing k values (5-fold CV on training data, and test-set metrics):**
```
 K  Accuracy  Precision  Recall  CV Accuracy  CV Recall
 1    0.7161     0.4667  0.4866       0.7153     0.5003
 3    0.7438     0.5177  0.5080       0.7481     0.5023
 5    0.7473     0.5253  0.5000       0.7625     0.5171
 7    0.7594     0.5499  0.5160       0.7725     0.5331
 9    0.7693     0.5679  0.5481       0.7765     0.5498
11    0.7729     0.5758  0.5481       0.7797     0.5552
15    0.7700     0.5706  0.5401       0.7851     0.5719
```

![Churn k comparison](churn_k_comparison.png)
![Churn rate by contract type](churn_by_contract.png)
![Churn feature distributions](churn_feature_distributions.png)

**Part 1 (breast cancer) evidence:** see [part1_breast_cancer.ipynb](part1_breast_cancer.ipynb), where all outputs are saved

## 3. Final output

**Part 2 (churn), final model: k = 15** (highest 5-fold CV accuracy, 0.7851, on the training data):

| Metric | Test set |
|---|---|
| Accuracy | 0.7700 |
| Precision | 0.5706 |
| Recall | 0.5401 |

```
Confusion matrix:
[[883 152]
 [172 202]]
```
- The model catches 202 of the 374 churners (54%) and misses 172.
- It raises 152 false alarms: customers flagged as churners who actually stayed.
- Accuracy of 77.0% is only 3.5 points above the 73.5% "always Stayed" baseline, so accuracy alone overstates the model.
- Compared with k=5 (recall 0.50, precision 0.53), k=15 improved both precision and recall.


**Recommendations for the company:**
1. **Move month-to-month customers to longer contracts.** They churn at 42.7% versus 2.8% for two-year contracts. Offer discounts or perks for switching.
2. **Support customers early.** Churners have an average tenure of 18 months versus 37.6 for customers who stay, so onboarding calls and early check-ins could prevent losses.
3. **Review pricing for high-bill customers.** Churners pay more per month ($74.4 vs $61.3), so a loyalty discount or bundle could help.
4. **Use the model as a screening tool.** About 57% of flagged customers really churn, so retention offers should be cheap enough that false alarms are acceptable.

## 4. Failure / limitation

- **Low churn recall:** even with the chosen k, the model misses 172 of 374 churners (46%). KNN struggles on this imbalanced data, and accuracy hides the problem because "always Stayed" already scores 73.5%.
- **Hidden missing values:** `TotalCharges` was stored as text with 11 blank strings, so `df.isnull().sum()` showed 0 missing values. I only found it by checking the data types.
- **k = 15 is the edge of the tested range.** CV accuracy was still rising at the largest value (0.7851), so a larger k might do better. I did not test it because the lab specifies [1, 3, 5, 7, 9, 11, 15].
- **Scaling had a mixed effect at k=5:** it lowered accuracy (0.7658 → 0.7473) but raised recall (0.4305 → 0.5000). I kept it because recall matters more here.
- **KNN gives no feature importance,** so the feature findings above come from charts and group averages, not from the model. The `InternetService` column (fibre optic) was not checked in my charts.
- [Add one Part 1 limitation if you found one, e.g. a template mistake or a label mix-up.]

## 5. One reusable rule for my next lab

Check the data types and class balance before trusting a result: look at `dtypes` for hidden text columns, compare accuracy with the "always predict the majority" baseline, scale after splitting, and choose settings like k with cross-validation, never on the test set.