# Day 3 Lab Proof

## Goal and artifacts
Completed the breast-cancer KNN workflow in `lab_model_sklearn_Blestari.ipynb` Part 1 and the Telco churn workflow in Part 2. The standalone Part 2 workflow is in `churn_prediction.py`.

## Run and evidence
Input: `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows, 21 columns).

Commands: run all cells in `lab_model_sklearn_Blestari.ipynb`, or run `python churn_prediction.py` from this folder. Both completed successfully after the CSV was placed beside the files. The notebook and script save `churn_key_features.png` and `churn_k_comparison.png`.

Evidence: 11 blank `TotalCharges` values converted to missing and removed; the final matrix has 7,032 rows and 30 encoded features. With a stratified 80/20 split and training-only scaling, K=5 achieved 0.7541 accuracy, 0.5374 precision, and 0.5374 recall. Testing K values 1, 3, 5, 7, 9, 11, and 15 selected K=11 by churn F1 (0.5586); the final model achieved 0.7697 accuracy, caught 205 of 374 test churners, missed 169, and flagged 155 non-churners.

## Conclusion
Month-to-month contracts have the highest observed churn rate (42.7%, versus 11.3% for one-year and 2.8% for two-year contracts). Retention outreach could prioritize month-to-month customers. KNN correlation analysis shows associations only; it does not establish causes.

## Failure or limitation
The first clean run stopped because the CSV was missing from the working folder. After adding the dataset, all 15 notebook code cells and the standalone script ran successfully. Model results use one train/test split, and churn recall remains limited (about 55% at K=11).

## Reusable rule
For distance-based models, fit preprocessing such as scaling on training data only, then apply the fitted transform to test data.

## Part 1: Breast Cancer KNN evidence

### Step 1: Load and explore the data
- [Dataset loaded and inspected](evidence/part1-step-1-data-loading.png)

### Step 2: Explore the data
- [Summary statistics](evidence/part1-step-2-statistics.png)
- [Feature distribution plots](evidence/part1-step-2-feature-distributions.png)

### Step 3: Split the data
- [Train/test split and class distributions](evidence/part1-step-3-data-split.png)

### Step 4: Train the KNN model
- [KNN model trained with k=5](evidence/part1-step-4-train-knn.png)

### Step 5: Make predictions
- [Training and test predictions](evidence/part1-step-5-predictions.png)

### Step 6: Evaluate model performance
- [Accuracy, precision, recall, confusion matrix, and classification report](evidence/part1-step-6-evaluation.png)

### Step 7: Experiment with different K values
- [K comparison results](evidence/part1-step-7-k-comparison.png)
- [K comparison chart](evidence/part1-step-7-k-comparison-chart.png)

## Part 2: Telco Customer Churn evidence

- Step 1: [Load and explore the data](evidence/telco-step-1-load-and-explore.png)
- Step 2: [Data preprocessing](evidence/telco-step-2-data-preprocessing.png)
- Step 3: [Split the data](evidence/telco-step-3-split-data.png)
- Step 4: [Train the KNN model](evidence/telco-step-4-train-knn.png)
- Step 5: [Make predictions and evaluate](evidence/telco-step-5-predictions-and-evaluation.png)
- Step 6: [Experiment and improve](evidence/telco-step-6-experiment-and-improve.png)
- Step 7: [Analysis and recommendations](evidence/telco-step-7-analysis-and-recommendations.png)
