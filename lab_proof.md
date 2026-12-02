# Lab Proof – sklearn Model Training and Evaluation

## 1. Lab Goal and Artifacts

The goal of this lab was to build and evaluate K-Nearest Neighbors (KNN) classification models using two datasets:

- Breast cancer prediction using the Scikit-learn dataset.
- Customer churn prediction using the Telco Customer Churn dataset.

Artifacts created or updated:

- [Breast cancer prediction notebook](breast_cancer_prediction.ipynb)
- [Customer churn prediction notebook](churn_prediction.ipynb)
- [Customer churn Python script](churn_prediction.py)
- [Telco Customer Churn dataset](WA_Fn-UseC_-Telco-Customer-Churn.csv)

## 2. Run, Input and Evidence

**Input:** Telco Customer Churn CSV dataset containing 7,043 customer records and 21 columns.

**Workflow:** Loaded and explored the dataset, handled missing values, encoded categorical variables, scaled features, split the data into training, validation and test sets, and trained KNN models.

**Experiment:** Tested K values of 1, 3, 5, 7, 9, 11 and 15 using the validation dataset.

**Evidence:** The validation results showed that K=11 achieved the highest validation accuracy of 78.88%, precision of 60.85% and recall of 57.19%.

## 3. Final Output

The final churn model used K=11 and was evaluated on the separate test dataset.

- Test accuracy: 77.36%
- Churn precision: 57.70%
- Churn recall: 55.08%

The model correctly identified 206 of the 374 customers who churned.

Compared with the initial K=5 model, the final model improved accuracy, precision and recall.

The breast cancer model achieved 92.11% test accuracy using K=3.

## 4. Failure, Limitation and Learning

**Failure encountered:** Initially, Python could not locate the CSV file because the working directory was different from the project folder. I also encountered a `NameError` when using `__file__` inside a Jupyter Notebook.

**Resolution:** Checked the current working directory, inspected the project folder and updated the file path.

**Model limitation:** The churn model still missed 168 customers who actually churned. Its recall of 55.08% means further improvements are needed before operational use.

## 5. Reusable Rule

Always keep the test dataset separate when selecting model parameters. Use a validation dataset to compare models and tune parameters, then evaluate the selected model on the untouched test dataset.The corrected Jupyter notebook was executed successfully.
Its results matched the standalone Python script, including
the selected K=11 and final test accuracy of 77.36%.