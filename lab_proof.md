# M1.03 — Sklearn Model Training and Evaluation

## 1. Lab Goal

The objective of this lab was to develop, evaluate and improve supervised machine learning classification models using Python, pandas, matplotlib and scikit-learn.

The lab addresses two classification problems:

- Breast cancer prediction using K-Nearest Neighbors (KNN).
- Customer churn prediction using KNN and alternative classification algorithms.

The implementation covers all 14 core exercise steps, five bonus challenges and six learning reflection questions.

## 2. Deliverables and Supporting Evidence

| Artifact | Description |
|---|---|
| [Combined Jupyter Notebook](sklearn_model_training_evaluation.ipynb) | Complete implementation, experimental results, visualizations, conclusions and academic reflections |
| [Customer Churn Python Script](churn_prediction.py) | Independent implementation of the core customer churn exercise |
| [Experimental Outputs](outputs/) | Evaluation tables, charts and analytical results |
| [Screenshot Evidence](screenshots/) | Supporting evidence of execution and experimental findings |
| [Lab Instructions](instructions.md) | Original exercise requirements |
| [Assessment Rubric](rubric.md) | Lab assessment criteria |

## 3. Input Data and Execution

### Part 1 — Breast Cancer Dataset

- Source: sklearn.datasets.load_breast_cancer()
- Observations: 569
- Input features: 30
- Training observations: 455
- Testing observations: 114
- Target encoding: 0 = Benign, 1 = Malignant

The target encoding was explicitly aligned with the classification terminology used throughout the exercise.

### Part 2 — Customer Churn Dataset

- Source: [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Input: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Customer observations: 7,043
- Original columns: 21
- Model input features before encoding: 19
- Training observations: 5,634
- Testing observations: 1,409
- Target encoding: 0 = No Churn, 1 = Churn

### Reproducibility

- Train/test split: 80/20
- Stratified sampling
- Random state: 42
- Five-fold stratified cross-validation
- Preprocessing fitted exclusively on training data

The notebook contains the code, execution outputs and findings for each experiment.

The customer churn script can be executed using:

```bash
MPLBACKEND=Agg python churn_prediction.py
```

## 4. Core Exercise Results

### Part 1 — Breast Cancer Prediction

The breast cancer classification exercise covered data loading, exploratory analysis, stratified sampling, KNN training, prediction, model evaluation and hyperparameter experimentation.

The following K values were evaluated:

`1, 3, 5, 7, 9, 11`

Model selection was based on validation accuracy rather than test-set performance.

Subsequent feature scaling increased mean cross-validation accuracy from 93.85% to 96.92%.

Detailed predictions, classification reports, confusion matrices and K comparison results are available in the combined notebook.

### Part 2 — Customer Churn Prediction

The customer churn exercise included data quality investigation, numerical conversion, categorical encoding, feature selection, stratified sampling, model training and business analysis.

The following K values were evaluated:

`1, 3, 5, 7, 9, 11, 15`

K=9 was selected based on the highest mean validation F1 score.

### Actual Core Model Output

```text
=== FINAL CORE MODEL PERFORMANCE ===
Selected K: 9
Accuracy: 78.57%
Precision: 64.40%
Recall: 43.05%
F1 Score: 51.60%

Majority-class baseline: 73.46%
Accuracy improvement over majority baseline:
5.11 percentage points

Correctly identified churners: 161
Missed churners: 213
Unnecessary retention alerts: 89
Correctly identified non-churners: 946

Churn detection rate: 43.05%
Missed churn rate: 56.95%
```

Confusion matrix:

```text
[[946  89]
 [213 161]]
```

Supporting evidence:

- [K value experimental results](outputs/churn_k_comparison.csv)
- [K value comparison chart](outputs/churn_k_comparison.png)
- [Core model results](outputs/churn_final_core_results.csv)
- [Feature analysis](outputs/churn_feature_analysis.png)

### Exploratory Business Findings

| Customer characteristic | Observed churn rate |
|---|---:|
| Electronic check payment | 45.74% |
| Month-to-month contract | 42.75% |
| Fiber optic internet | 42.09% |
| No online security | 41.94% |
| No technical support | 41.75% |
| Paperless billing | 33.80% |
| Two-year contract | 2.87% |

Churning customers had shorter average tenure and higher average monthly charges.

These associations support further investigation of customer retention strategies but do not establish causal relationships.

## 5. Bonus Challenges

### Bonus 1 — Feature Scaling

StandardScaler was applied to investigate the sensitivity of KNN to numerical feature scales.

Actual cross-validation results:

| Dataset | Configuration | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Breast Cancer | Unscaled | 0.9385 | 0.9455 | 0.8882 | 0.9154 |
| Breast Cancer | Scaled | 0.9692 | 0.9879 | 0.9294 | 0.9575 |
| Customer Churn | Unscaled | 0.7806 | 0.6279 | 0.4274 | 0.5081 |
| Customer Churn | Scaled | 0.7778 | 0.5856 | 0.5585 | 0.5716 |

Key findings:

- Breast cancer validation accuracy improved by 3.07 percentage points.
- Customer churn validation recall improved by 13.11 percentage points.
- Customer churn validation F1 improved by 6.35 percentage points.

Feature scaling was retained based on validation performance.

Evidence:

- [Cross-validation scaling results](outputs/scaling_cross_validation.csv)
- [Scaling comparison visualization](outputs/feature_scaling_comparison.png)

### Bonus 2 — Feature Importance Analysis

All 19 original churn input features were individually evaluated using leave-one-feature-out experiments and five-fold cross-validation.

Baseline validation F1: 0.5716.

Top contributing features:

| Feature removed | F1 after removal | Importance (pp) |
|---|---:|---:|
| Contract | 0.5570 | 1.4596 |
| OnlineSecurity | 0.5586 | 1.2952 |
| tenure | 0.5590 | 1.2607 |
| StreamingTV | 0.5600 | 1.1542 |
| TotalCharges | 0.5609 | 1.0713 |

Removing PaperlessBilling increased validation F1 from 0.5716 to 0.5846.

Top correlations with churn:

| Feature | Correlation |
|---|---:|
| Contract_Month-to-month | 0.4064 |
| OnlineSecurity_No | 0.3464 |
| tenure | -0.3456 |
| TechSupport_No | 0.3391 |
| InternetService_Fiber optic | 0.3127 |

The experiments demonstrate that statistical correlation and model-specific predictive importance are different concepts.

Evidence:

- [Feature importance results](outputs/churn_feature_importance.csv)
- [Feature importance chart](outputs/churn_feature_importance.png)
- [Feature correlations](outputs/churn_feature_correlations.csv)
- [Correlation visualization](outputs/churn_top_feature_correlations.png)

### Bonus 3 — Alternative Classification Algorithms

Four classifiers were compared using consistent preprocessing and cross-validation conditions:

- K-Nearest Neighbors
- Logistic Regression
- Random Forest
- Support Vector Classifier

Logistic Regression was selected based on mean validation F1 score.

Actual selected classifier output:

```text
=== SELECTED CLASSIFIER - TEST PERFORMANCE ===
Model: Logistic Regression
Accuracy: 0.8055
Precision: 0.6572
Recall: 0.5588
F1 Score: 0.6040

Confusion Matrix:
[[926 109]
 [165 209]]
```

Compared with the original unscaled KNN model, Logistic Regression identified 48 additional churners and reduced false negatives by 22.54%.

Evidence:

- [Algorithm comparison results](outputs/churn_algorithm_comparison.csv)
- [Algorithm comparison chart](outputs/churn_algorithm_comparison.png)

### Bonus 4 — Advanced Evaluation

The selected Logistic Regression classifier was evaluated using:

- ROC curve and ROC-AUC
- Precision-recall curve and Average Precision
- Five-fold stratified cross-validation
- Learning curves

Actual learning curve results:

```text
Final training F1: 0.6023
Final validation F1: 0.5931
Generalization gap: 0.0092
```

The initial generalization gap was 0.0502, which decreased to 0.0092 as the training dataset size increased.

The learning curves showed no strong evidence of persistent overfitting. Validation performance stabilized around 59–60% F1.

Evidence:

- [ROC and precision-recall curves](outputs/churn_roc_precision_recall.png)
- [Advanced cross-validation results](outputs/churn_advanced_cross_validation.csv)
- [Learning curve results](outputs/churn_learning_curve.csv)
- [Learning curve visualization](outputs/churn_learning_curve.png)

### Bonus 5 — Business Impact Analysis

Classification errors were assigned hypothetical business costs:

- False negative: EUR 500
- False positive: EUR 50

The classification threshold was optimized using out-of-fold training probabilities.

Actual test-set business impact:

| Metric | Default | Optimized |
|---|---:|---:|
| Threshold | 0.50 | 0.08 |
| Accuracy | 0.8055 | 0.5869 |
| Precision | 0.6572 | 0.3882 |
| Recall | 0.5588 | 0.9652 |
| F1 Score | 0.6040 | 0.5537 |
| True Positives | 209 | 361 |
| False Positives | 109 | 569 |
| False Negatives | 165 | 13 |
| True Negatives | 926 | 466 |
| Estimated Cost (EUR) | 87,950 | 34,950 |

Actual execution output:

```text
Estimated cost before optimization: EUR 87,950.00
Estimated cost after optimization: EUR 34,950.00
Estimated savings: EUR 53,000.00
Cost reduction: 60.26%
Additional churners identified: 152
Additional false positives: 460
```

Threshold optimization substantially improved churn detection while reducing estimated classification error costs under the assumed cost structure.

Evidence:

- [Threshold optimization experiments](outputs/churn_threshold_optimization.csv)
- [Business impact results](outputs/churn_business_impact.csv)
- [Business optimization charts](outputs/churn_business_optimization.png)

## 6. Failure or Limitation and Improvement

### Observed Limitation

The original unscaled KNN model achieved 78.57% accuracy but only 43.05% recall.

It missed 213 out of 374 actual churners, representing a missed churn rate of 56.95%.

### Potential Causes

- Class imbalance.
- Differences in numerical feature scales.
- Limitations of distance-based classification.

### Corrective Experiments

1. Applied StandardScaler.
2. Evaluated all 19 original features through individual removal experiments.
3. Compared alternative classification algorithms.
4. Selected Logistic Regression using validation F1.
5. Optimized the classification threshold using hypothetical business costs.

### Before and After Results

| Metric | Original KNN | Logistic Regression | Cost-optimized Logistic Regression |
|---|---:|---:|---:|
| Accuracy | 78.57% | 80.55% | 58.69% |
| Precision | 64.40% | 65.72% | 38.82% |
| Recall | 43.05% | 55.88% | 96.52% |
| F1 Score | 51.60% | 60.40% | 55.37% |
| Identified churners | 161 | 209 | 361 |
| Missed churners | 213 | 165 | 13 |

The optimized model identified 200 additional churners compared with the original unscaled KNN model.

The improvement involved explicit trade-offs in accuracy, precision, false-positive predictions and operational workload.

## 7. Final Output and Business Recommendations

The lab produced a complete machine learning workflow covering data preparation, classification, experimental optimization, advanced evaluation and business impact analysis.

The preferred statistical classifier was Logistic Regression at its default threshold.

Under the hypothetical business cost assumptions, the threshold of 0.08 achieved:

- Recall: 96.52%
- Missed churners: 13
- Estimated classification error cost: EUR 34,950
- Estimated cost reduction: 60.26% compared with default Logistic Regression

Recommended business actions:

- Investigate targeted incentives for monthly-contract customers.
- Strengthen early customer engagement and onboarding.
- Evaluate technical support and online security service offerings.
- Investigate payment-related friction and pricing competitiveness.
- Prioritize retention interventions using churn risk and customer value.
- Validate financial assumptions through controlled retention campaigns.

The optimized threshold flags approximately 66% of test customers for retention interventions. Operational capacity and actual intervention costs must therefore be evaluated before deployment.

The estimated cost reduction is hypothetical and does not represent realized financial savings.

## 8. Methodological Improvements

The following methodological decisions were implemented:

- Explicit target label mapping.
- Stratified train/test splitting.
- Training-only preprocessing.
- Cross-validation for K selection.
- Pipeline-based model evaluation.
- Feature removal analysis using validation F1.
- Algorithm selection using consistent validation conditions.
- Threshold optimization using out-of-fold training predictions.

The original KNN experiment template was adapted to avoid using test data for hyperparameter selection, in accordance with the lab's progressive instructions.

The test dataset was used for reporting experimental performance, not for selecting K, features, classifiers or thresholds.

## 9. Learning Reflection

All six learning reflection questions are addressed in the combined notebook:

1. Machine learning workflow.
2. Importance of train/test separation.
3. KNN algorithm, strengths and weaknesses.
4. Evaluation metrics and their business relevance.
5. Data preprocessing challenges.
6. Model selection and hyperparameter experimentation.

## 10. Reusable Rule for Future Labs

Fit preprocessing transformations and select model configurations using training data and cross-validation.

Never select hyperparameters or classification thresholds using final test results.

Evaluate machine learning solutions against relevant business objectives and the consequences of incorrect predictions rather than accuracy alone.

## 11. Submission Evidence

- [Complete Notebook](sklearn_model_training_evaluation.ipynb)
- [Customer Churn Python Script](churn_prediction.py)
- [Experimental Results and Visualizations](outputs/)
- [Screenshot Evidence](screenshots/)
- [Independent Python Script Execution Log](outputs/churn_script_run.txt)
- [Dataset download and setup instructions](data/README.md)
