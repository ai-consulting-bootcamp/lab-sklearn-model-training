# Lab Proof: sklearn Model Training + Evaluation (KNN)

**Author:** Roots · **Bootcamp:** Ironhack AI Consulting & Integrations · **Date:** 2026-12-02

## 1. Lab goal and artifacts

**Goal:** Build two KNN classifiers with scikit-learn, following load → explore → split → train → evaluate.
1. **Part 1:** malignant vs. benign tumors (sklearn breast cancer dataset).
2. **Part 2:** whether a telecom customer churns (Telco Customer Churn, 7,043 customers).

**Artifacts I created:**

| File | What it is |
|---|---|
| [`part1_breast_cancer_knn.py`](part1_breast_cancer_knn.py) | Part 1: guided exercise, Steps 1–7 |
| [`churn_prediction.py`](churn_prediction.py) | Part 2: churn model (required deliverable) |
| [`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`](data/WA_Fn-UseC_-Telco-Customer-Churn.csv) | Input dataset |
| [`results/part1_output.txt`](results/part1_output.txt) · [`results/churn_output.txt`](results/churn_output.txt) | Full terminal logs from both runs |
| [`results/part1_k_results.csv`](results/part1_k_results.csv) · [`results/churn_k_results.csv`](results/churn_k_results.csv) | k-comparison tables |
| [`results/churn_feature_correlation.csv`](results/churn_feature_correlation.csv) | Each feature's correlation with churn |
| [`figures/`](figures/) | Charts (distributions, k comparison, churn drivers) |

## 2. Run, input and evidence

**Command:**

```bash
pip install -r requirements.txt
python part1_breast_cancer_knn.py | tee results/part1_output.txt
python churn_prediction.py       | tee results/churn_output.txt
```

**Inputs:** `load_breast_cancer()` (569 × 30) and `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 × 21).
Both splits are 80/20, `stratify=y`, `random_state=42`.

### Part 1: breast cancer (test set, 114 samples)

| Model | Accuracy | Precision | Recall (malignant) |
|---|---|---|---|
| KNN k=5, raw features | 0.912 | 0.971 | 0.786 |
| KNN k=5, StandardScaler | **0.956** | **0.974** | **0.905** |

- Scaling made the model better. Missed malignant tumors dropped from 9 to 4.
- KNN measures distance, so without scaling, `mean area` (values around 650) drowns out small features like smoothness (values around 0.1).
- Best k from 5-fold cross-validation on the **training set** was **k = 7** (CV accuracy 0.969). On the test set, k=5 and k=7 tie (0.956).
- Chart: `figures/knn_k_comparison.png`. Malignant tumors clearly have bigger radius, perimeter and area (`figures/feature_distributions.png`).

### Part 2: customer churn (test set, 1,409 customers, 26.5% churn)

| Model | Accuracy | Precision | Recall (churn) | F1 |
|---|---|---|---|---|
| Always predict "Stay" (reference) | 0.735 | – | 0.000 | – |
| KNN k=5, raw features | 0.766 | 0.579 | 0.430 | 0.494 |
| KNN k=5, StandardScaler | 0.747 | 0.525 | 0.500 | 0.512 |
| **KNN k=15, StandardScaler (final)** | **0.770** | **0.571** | **0.540** | **0.555** |

k comparison (5-fold CV on train): F1 goes up steadily, from 0.470 at k=1 to 0.576 at k=15. Chart: `figures/churn_k_comparison.png`.

**Preprocessing decisions:**
- `TotalCharges` was stored as text. Converting it to numbers revealed **11 blank values**.
- All 11 belong to customers with `tenure = 0` (not billed yet), so I filled them with 0.
- I dropped `customerID`.
- I mapped Yes/No columns to 1/0 and one-hot encoded the multi-category columns (`drop_first=True`), giving 30 numeric features.

## 3. Final output

**Final churn model:** scaled KNN, k=15. Test accuracy is **77.0%**, and it catches **54.0% of churners** (202 of 374), with 57% precision.

**What drives churn** (correlation with churn, `figures/churn_feature_correlation.png`):
- More churn: fiber optic internet (+0.31), electronic check payment (+0.30), high monthly charges (+0.19), paperless billing (+0.19), senior citizens (+0.15).
- Less churn: long tenure (−0.35), two-year contract (−0.30), no internet service (−0.23).

**Recommendations to the company:**
1. Turn month-to-month customers into 1- or 2-year contracts, for example with a discount or a perk. Contract type is the strongest lever.
2. Focus retention on the first months of tenure, when churn risk is highest (onboarding calls, early-life offers).
3. Look into the fiber optic offer. It has the highest churn despite being the premium service, which may point to a price or quality problem.
4. Move electronic-check payers to automatic payment (card or bank transfer).
5. Use the model to rank customers by risk and send the top of the list to the retention team, rather than treating its output as yes/no.

## 4. Failure, limitation or open question

- **Failure I hit (Part 1):** the lab template says malignant = 1. In sklearn it is the opposite: `target_names = ['malignant', 'benign']`, so **0 = malignant**. Using the template as written, "precision" and "recall" would measure the *benign* class. I fixed it with `df['target'] = 1 - cancer_data.target`.
- **Hidden missing values (Part 2):** `df.isnull()` reported 0 missing values. The 11 blanks only showed up after `pd.to_numeric(..., errors='coerce')`.
- **Model limitation:** KNN misses about half of the churners (172 false negatives). Accuracy looks fine (77%), but a model that always predicts "Stay" already gets 73.5%. KNN also gives no feature importance and is slow on large datasets.
- **Reproducibility:** the same code with `random_state=42` gave slightly different churn results on another machine (77.0% vs 76.9% accuracy, 202 vs 200 churners caught). KNN breaks ties between equally distant neighbors in a way that depends on the library version. The numbers in this file come from my run on my Mac (logs in `results/`). Next time I'll record exact versions with `pip freeze > requirements.txt`.
- **Open question:** the best k (15) is the **largest value tested**, so a higher k might do even better. Next, I would try k up to around 50, use `class_weight`-capable models (Logistic Regression, Random Forest), and tune the decision threshold to raise recall.

## 5. Reusable rule for my next lab

> **Choose hyperparameters with cross-validation on the training set only, scale features before any distance-based model, and check the label encoding before trusting precision/recall.**
