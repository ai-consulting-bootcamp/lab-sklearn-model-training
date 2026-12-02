# Lab Proof: sklearn Model Training + Evaluation (KNN)

**Author:** Simon Deichsel · **Lab:** M1.03 · **Date:** 2026-12-02

## 1. Lab goal and artifacts

Goal: run the full ML workflow (load → explore → preprocess → split → train → predict → evaluate → tune K) with a K-Nearest Neighbors classifier. Part 1 uses the breast cancer dataset. Part 2 predicts telecom customer churn.

| File | What it is |
|---|---|
| [`part1_breast_cancer_knn.ipynb`](part1_breast_cancer_knn.ipynb) | Part 1, guided: breast cancer KNN, Steps 1–7 |
| [`churn_prediction.py`](churn_prediction.py) | Part 2, unguided: churn KNN, Steps 1–7 (`# %%` cells, also runs as a plain script) |
| [`data/Telco-Customer-Churn.csv`](data/Telco-Customer-Churn.csv) | Telco Customer Churn dataset, 7,043 rows (same file as on Kaggle, from IBM's public GitHub mirror) |
| [`screenshots/`](screenshots/) | Run evidence |
| `*.png` | Plots saved by the code |

**How to run:** `python churn_prediction.py` (pandas, scikit-learn and matplotlib needed). For Part 1, open the notebook and Run All.

---

## 2. Part 1: Breast cancer (guided)

**Input:** `load_breast_cancer()`, 569 samples, 30 features, 212 malignant and 357 benign. No missing values.
80/20 stratified split (`random_state=42`): 455 train and 114 test samples.

> ⚠️ Label check: in sklearn **0 = malignant, 1 = benign**. The lab text says the opposite. I computed precision and recall for **malignant** with `pos_label=0`, because missing a cancer is the critical error.

**Result, KNN k=5** ([screenshot](screenshots/02_cancer_metrics.jpg)):

| Metric | Value |
|---|---|
| Train accuracy | 0.947 |
| **Test accuracy** | **0.912** ✅ (>90%) |
| Precision (malignant) | 0.864 |
| Recall (malignant) | 0.905 |

Confusion matrix (test): of 42 malignant tumors, 38 were caught and **4 were missed** (predicted benign). 6 benign tumors were flagged as malignant (false alarms).

**K experiment** ([test-set table](screenshots/03_k_comparison.jpg), [cross-validation](screenshots/04_cross_validation.jpg)):

| K | 1 | 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|---|
| Train acc | **1.000** | 0.954 | 0.947 | 0.947 | 0.945 | 0.941 |
| 5-fold CV acc (train only) | 0.912 | 0.934 | **0.936** | 0.932 | 0.934 | 0.934 |
| Test acc | 0.921 | 0.930 | 0.912 | 0.930 | 0.939 | 0.939 |

- K=1 gets 100% train accuracy because every point is its own nearest neighbor. That is memorization, not learning.
- Cross-validation on the training set chooses **K=5**. On the test set K=5 looks worst, but the gap is only 3 of 114 patients. Choosing K by test accuracy would tune to noise (lab Tip 1), so I kept the cross-validated choice.

---

## 3. Part 2: Customer churn (unguided)

### Run and evidence

**Input:** `data/Telco-Customer-Churn.csv`, 7,043 customers and 21 columns. **26.5% churn** (1,869 Yes, 5,174 No), so the data is imbalanced.

**Exploration** ([screenshot](screenshots/05_churn_eda.png), [`churn_eda.png`](churn_eda.png)):

| Segment | Churn rate |
|---|---|
| Month-to-month contract | **42.7%** |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Pays by electronic check | **45.3%** |
| Pays by credit card or bank transfer (automatic) | 15–17% |
| Tenure ≤ 12 months | **47.4%** |
| Tenure > 48 months | 9.5% |

**Preprocessing**
1. `TotalCharges` was stored as text, and 11 rows contained `" "`. I converted it with `pd.to_numeric(errors="coerce")`. All 11 rows had `tenure = 0` (new customers, never billed), so I filled them with **0**, not the median.
2. Dropped `customerID` (an identifier, no signal).
3. Mapped `Churn` and the Yes/No columns to 1/0, and `gender` to 1/0.
4. One-hot encoded 10 multi-category columns (`pd.get_dummies(drop_first=True)`), giving **30 numeric features**.
5. 80/20 stratified split (`random_state=42`): 5,634 train and 1,409 test rows, both with 26.5% churn.

### Results

| Model | Train acc | Test acc | Precision (churn) | Recall (churn) |
|---|---|---|---|---|
| Baseline: always predict "No" | – | 0.735 | – | 0.00 |
| KNN k=5, unscaled | 0.828 | 0.766 | 0.579 | 0.430 |
| KNN k=5, scaled (`StandardScaler`) | 0.834 | 0.747 | 0.525 | 0.500 |
| **Final: KNN k=15, scaled** | 0.813 | **0.770** | **0.571** | **0.537** |

K selection with 5-fold cross-validation on the training set ([`churn_k_comparison.png`](churn_k_comparison.png)):

| K | 1 | 3 | 5 | 7 | 9 | 11 | 15 |
|---|---|---|---|---|---|---|---|
| CV accuracy | 0.714 | 0.748 | 0.763 | 0.773 | 0.777 | 0.779 | **0.784** |
| Test recall | 0.487 | 0.511 | 0.500 | 0.519 | 0.548 | 0.551 | 0.537 |

### Final output

**Final model: KNN, K=15, scaled. Test accuracy 77.0%, precision 0.57, recall 0.54.** The confusion matrix on 1,409 test customers:
- 201 of 374 churners caught, 173 missed.
- 151 false alarms among 1,035 loyal customers.

### Interpretation

- **Accuracy alone is misleading.** Always predicting "No" already scores 73.5%. The model adds about 3.5 points of accuracy, but its real value is that it finds 54% of churners, where the baseline finds none.
- **Scaling: an unexpected result.** At k=5, scaling *lowered* accuracy (76.6% → 74.7%) but *raised* churn recall (0.43 → 0.50). Without scaling, `TotalCharges` (range 0–8,700) dominates the distance and the model mostly predicts "stays". With scaling, all 30 features count. For churn, catching leavers matters more, so I kept scaling.
- **Larger K helps here.** CV accuracy rises steadily up to K=15 because a larger K smooths out noisy neighbors. The curve hasn't peaked yet, so K > 15 is worth testing next.
- **Most important features** (correlation with churn, [`churn_feature_correlation.png`](churn_feature_correlation.png)):
  - Linked to staying: tenure (−0.35), two-year contract (−0.30).
  - Linked to churning: fiber optic internet (+0.31), electronic check payment (+0.30), monthly charges (+0.19), paperless billing (+0.19), senior citizen (+0.15).

### Business recommendations

1. **Move month-to-month customers onto contracts.** Their churn rate is 42.7%, against 2.8% on two-year contracts. Use a discount or bonus for signing 1–2 years.
2. **Protect the first year.** Churn is 47.4% in the first 12 months. Invest in onboarding and early check-ins.
3. **Promote automatic payment.** Electronic-check customers churn at 45.3%, against about 15% for automatic payers.
4. **Investigate fiber optic customers.** They have the highest churn correlation among services, possibly because of price or quality.
5. **Use the model as a shortlist, not a verdict.** Send retention offers to the customers it flags (57% are real churners) and accept that it still misses about half.

### Limitations

- The model misses 46% of churners, and KNN has no probability threshold that is easy to tune here.
- KNN gives no feature importances. The correlations show association, not causation.
- All scaled features weigh equally in the distance, including weak ones like `gender`.
- The results come from a single test split of 1,409 customers. Another split would shift them by about 1–2 points.
- Next step: compare with `LogisticRegression` or `RandomForestClassifier` (Bonus Challenge 3).

---

## 4. Failure I hit

**Symptom:** running the churn script in the VS Code Interactive Window raised `NameError: name 'df' is not defined`.
**Cause:** the Interactive Window started in the workspace root, not the lab folder. So `pd.read_csv("data/...")` failed first with `FileNotFoundError`, `df` was never created, and every later cell then raised the `NameError`.
**Fix:** the script now switches to its own folder (`os.chdir(Path(__file__).parent)`) before loading the data, so it works from anywhere.

A second issue was the hidden missing values: `df.isnull().sum()` reported **0**, because the blanks in `TotalCharges` were the string `" "`. They only showed up after converting the column to numbers.

## 5. Reusable rules for my next lab

1. **When I see a `NameError`, scroll up to the first error.** The real cause is usually an earlier cell that failed.
2. **Check `dtypes` before trusting `isnull()`.** A numeric column stored as text hides its missing values.
3. **Compare against a "dumb" baseline, and tune on cross-validation, never on the test set.**
