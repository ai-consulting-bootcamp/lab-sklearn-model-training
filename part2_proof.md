# Day 3 Lab – Part 2: Customer Churn Prediction

**Objective:** Evaluate KNN for customer churn prediction and assess its potential for customer retention.

**Dataset:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Steps 1–3 – Data preparation

- **Exploration:** 7,043 customers, 21 columns, no duplicate rows or explicitly missing values. 5,174 stayed (73.46%); 1,869 left (26.54%).
- **Cleaning:** Converted `TotalCharges` to numeric; filled 11 invalid values with zero because all affected customers had zero tenure (unverified assumption). Removed `customerID`, one-hot encoded categorical features and mapped Churn: No=0, Yes=1. Preserved original data; no rows removed.
- **Split:** 45 predictive features; 5,634 training and 1,409 test samples (80/20, stratified, seed 42). No remaining missing or non-numerical values.

## Steps 4–6 – Baseline model (Experiment A)

Trained unscaled KNN with K=5. Generated 5,634 training and 1,409 test predictions. Six of the first ten test predictions were correct (illustrative only).

Test accuracy was 76.44%, compared with 73.46% for always predicting No Churn. Recall was only 43.58%, motivating further experiments.

## Step 7 – Improvement experiments

**B – Scaling:** Applied StandardScaler to all 45 features, fitting on training data only. Kept K=5 to isolate scaling's effect. Recall improved, but accuracy and precision decreased.

**C – K optimization:** Tested six K values using five-fold cross-validation (30 fits) on training data only. A Pipeline fitted scaling within each fold. Mean F1-score was the selection metric.

| K | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.7135 | 0.4624 | 0.4916 | 0.4765 |
| 3 | 0.7425 | 0.5157 | 0.5050 | 0.5100 |
| 5 | 0.7598 | 0.5507 | 0.5217 | 0.5354 |
| 7 | 0.7717 | 0.5749 | 0.5391 | 0.5561 |
| **9** | **0.7733** | **0.5777** | **0.5478** | **0.5620** |
| 11 | 0.7728 | 0.5766 | 0.5478 | 0.5615 |

![Cross-validation results](churn_knn_k_comparison.png)

K=9 had the highest mean F1-score; K=11 was nearly tied. The selected model was refitted on all training samples.

### Final comparison (test set)

| Metric | A: Unscaled K=5 | B: Scaled K=5 | C: Scaled K=9 |
|---|---:|---:|---:|
| Training accuracy | 82.80% | 83.39% | 81.79% |
| Test accuracy | 76.44% | 74.88% | **76.86%** |
| Precision | **57.39%** | 52.72% | 56.74% |
| Recall | 43.58% | 51.87% | **54.01%** |
| F1 | 0.4954 | 0.5229 | **0.5534** |
| True positives | 163 | 194 | 202 |
| False positives | 121 | 174 | 154 |
| False negatives | 211 | 180 | 172 |
| True negatives | 914 | 861 | 881 |

C versus A: +0.42 percentage points accuracy, +10.43 points recall, +11.7% relative F1 improvement, 39 more true positives and 33 more false positives. Training-test gap decreased from 6.36 to 4.93 points.

Evidence: [Model comparison CSV](churn_model_comparison.csv).

## Step 8 – Conclusions and recommendations

C achieved the highest test accuracy, recall and F1 among the tested models. Accuracy exceeded the majority-class baseline by 3.40 percentage points. Scaling alone did not improve every metric.

**Business use:** Human-reviewed retention campaigns, personalized offers and customer service prioritization. Conduct a controlled pilot to measure actual retention outcomes and costs.

**Limitations:** 172 of 374 departing customers missed; 154 false positives. Class imbalance, unverified zero-charge assumption, encoding before splitting, scaling binary features, limited K values and reused test data restrict conclusions. No external validation or actual business cost data. Fit categorical encoding on training data in future.

**Next steps:** Compare algorithms, address imbalance, refine preprocessing and validate on new data. The model is a proof of concept, not production-ready.

## Code origin

| Category | Implementation |
|---|---|
| Original Day 3 lab requirements | Explore, prepare, split, train, evaluate, compare K and interpret results |
| Adapted from Part 1 | Split, training, predictions, metrics, confusion matrices, K loop and plots |
| Own implementation | Cleaning, encoding, majority baseline, experiment comparison, F1-based selection, CSV export and recommendations |
| Optional improvements | Stratification, scaling, F1, cross-validation and Pipeline |

Main implementation: [day3_sklearn_model_training.ipynb](day3_sklearn_model_training.ipynb).
