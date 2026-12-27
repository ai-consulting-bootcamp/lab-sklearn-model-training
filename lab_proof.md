# Lab M1.03 – Scikit-Learn Model Training and Evaluation

**Author:** Isata Dionne Koroma  
**Programme:** Ironhack – AI Consulting & Integration  
**Module:** Week 1 – Machine Learning  
**Date:** 27 December 2026

## 1. Objective

The objective of this lab is to implement, train, evaluate
and optimise supervised machine learning classification
models using Python, Pandas, Matplotlib and Scikit-Learn.

Two classification use cases were investigated:

- Part 1: Breast Cancer Prediction
- Part 2: Telecommunications Customer Churn Prediction

## 2. Deliverables

### Part 1 – Breast Cancer Prediction

- [Jupyter Notebook](breast_cancer_prediction.ipynb)
- [Feature Distributions](feature_distributions.png)
- [KNN Performance Comparison](knn_k_comparison.png)

### Part 2 – Customer Churn Prediction

- [Python Implementation](churn_prediction.py)
- [Churn Distribution](churn_distribution.png)
- [Feature Distributions](churn_feature_distributions.png)
- [KNN Performance Comparison](churn_knn_k_comparison.png)

## 3. Reproducibility

### Environment

- Python 3.11.13
- Anaconda
- Pandas
- Scikit-Learn
- Matplotlib
- Jupyter Notebook
- Visual Studio Code

Both experiments used an 80/20 stratified train-test
split with random_state=42.

### Part 1 – Execution

Open breast_cancer_prediction.ipynb and select Run All.

The breast cancer dataset is included in Scikit-Learn
and contains 569 samples and 30 input features.

### Part 2 – Execution

Dataset source:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Download and extract the dataset and place the following
CSV file in the project directory:

WA*Fn-UseC*-Telco-Customer-Churn.csv

The raw dataset is intended to remain local unless
redistribution permission is confirmed.

Activate the Python environment and execute:

```bash
conda activate ai-consulting
python churn_prediction.py
```

## 4. Evidence of Successful Execution

### Part 1 – Breast Cancer Prediction

| Metric              | Result |
| ------------------- | -----: |
| Training samples    |    455 |
| Testing samples     |    114 |
| Selected K          |      5 |
| Training accuracy   | 94.73% |
| Test accuracy       | 91.23% |
| Malignant precision | 86.36% |
| Malignant recall    | 90.48% |
| Malignant F1-score  | 88.37% |

Confusion matrix:

| Actual / Predicted | Malignant | Benign |
| ------------------ | --------: | -----: |
| Malignant          |        38 |      4 |
| Benign             |         6 |     66 |

The model correctly classified 104 of 114 test samples.

The original Scikit-Learn target encoding was verified:
0 represents malignant and 1 represents benign.

### Part 2 – Customer Churn Prediction

The dataset contained 7,043 customers and 21 columns.

- Training samples: 5,634
- Testing samples: 1,409
- Retained customers: 5,174
- Churned customers: 1,869
- Missing values after cleaning: 0

| Metric          |  K = 5 | K = 15 |
| --------------- | -----: | -----: |
| Test accuracy   | 75.87% | 77.93% |
| Churn precision | 54.43% | 58.77% |
| Churn recall    | 55.88% | 56.42% |
| Churn F1-score  | 55.15% | 57.57% |

K = 15 was selected using the highest mean validation
F1-score among the seven tested configurations.

Actual terminal output:

```text
Best K value: 15

Optimised Confusion Matrix:
[[887 148]
 [163 211]]
```

The optimised model correctly classified 1,098 of
1,409 test customers.

## 5. Visual Evidence

### Breast Cancer – KNN Performance

![Breast Cancer KNN Comparison](knn_k_comparison.png)

### Customer Churn – Class Distribution

![Customer Churn Distribution](churn_distribution.png)

### Customer Churn – KNN Performance

![Customer Churn KNN Comparison](churn_knn_k_comparison.png)

## 6. Challenges and Limitations

### Data quality

Eleven hidden missing values were discovered in
TotalCharges after numerical conversion.

All affected customers had zero months of tenure.
The missing values were replaced with zero based on
the assumption that no charges had accumulated yet.
This assumption was not independently verified.

### Class imbalance

Only 26.54% of customers churned. Therefore, accuracy
alone was insufficient for evaluating the model.

Precision, recall, F1-score and confusion matrices
were also examined.

### Model limitations

The breast cancer model missed four malignant samples.
The optimised churn model missed 163 actual churners.

The breast cancer model used unscaled features, which
is a limitation for a distance-based algorithm.

Neither model should be considered ready for
real-world deployment without further validation.

## 7. Reusable Rule

Fit preprocessing and machine learning models using
training data only.

Use cross-validation for hyperparameter selection
and reserve testing data for performance evaluation.

Evaluate multiple metrics rather than relying
exclusively on accuracy.

## 8. AI Assistance

ChatGPT was used as a learning assistant for code
guidance, explanations, debugging, interpretation
of results and documentation.

The code was entered and executed locally in VS Code,
and the actual outputs were reviewed step by step.

## 9. Learning Reflections

### 9.1 Understanding the Machine Learning Workflow

Data must be explored and prepared before training
a machine learning model because poor-quality data
can lead to unreliable predictions.

Data exploration helps identify missing values,
class imbalance and inconsistencies. Preprocessing
improves data quality and prepares the information
for the machine learning algorithm.

### 9.2 Training and Testing Datasets

The training dataset is used to teach the classification
model to recognise patterns in the data.

The testing dataset is used to evaluate the trained
model on previously unseen examples.

Keeping these datasets separate helps prevent data
leakage and allows an assessment of the model's
ability to generalise to new data.

Both experiments used an 80/20 stratified split.

### 9.3 Understanding the KNN Algorithm

K-Nearest Neighbours (KNN) is a supervised machine
learning algorithm that classifies new observations
based on their similarity to existing labelled
observations.

The parameter K determines how many nearest
neighbours are considered.

With uniform weighting, the majority class among
these neighbours determines the predicted class.

For example, if three out of five nearest customers
churned, the model predicts churn for the new customer.

### 9.4 Understanding Evaluation Metrics

Accuracy measures the proportion of correct predictions.

Precision measures how many predicted positive
observations are actually positive.

Recall measures how many actual positive observations
are correctly identified.

The F1-score balances precision and recall.

A confusion matrix identifies true positives,
true negatives, false positives and false negatives.

Accuracy alone is insufficient because classification
errors have different clinical and business consequences.

From my healthcare background, false negatives are
particularly concerning in cancer detection because
they can result in missed diagnoses and delayed therapy,
which may have fatal consequences.

Therefore, recall is an important evaluation metric
when assessing AI models for healthcare applications.

### 9.5 Understanding Data Preprocessing

KNN calculates numerical distances between observations.
Therefore, categorical information must be converted
into a suitable numerical representation.

One-Hot Encoding transforms categorical features
without introducing an artificial numerical order.

StandardScaler standardises numerical features to
reduce the disproportionate influence of features
with larger numerical ranges.

During this lab, eleven hidden missing values were
identified and handled in the customer churn dataset.

A preprocessing pipeline was implemented to ensure
consistent transformations and prevent data leakage.

### 9.6 Hyperparameter Optimisation and Cross-Validation

Hyperparameter optimisation involves evaluating
different model configurations to identify the
most suitable performing model.

Five-fold stratified cross-validation was used
to compare different K values using training data.

For breast cancer prediction, K = 5 was selected
based on validation accuracy.

For customer churn prediction, K = 15 was selected
based on the highest validation F1-score because
of class imbalance.

The selected models were evaluated on separate
testing data.

Hyperparameter optimisation can improve model
performance but does not guarantee perfect accuracy.

Further validation and continuous evaluation are
necessary before real-world deployment.
