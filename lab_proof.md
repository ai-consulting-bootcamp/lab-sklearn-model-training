
# Lab Proof - sklearn Model Training + Evaluation

**Author:** Ha Son Phuong

## 1. Lab Goal and Artifact

The goal of this lab was to understand how to train,
evaluate and improve a machine learning model using KNN.

I worked on two use cases: breast cancer prediction
and customer churn prediction.

### Project Files

- [Jupyter Notebook](./LAB_sklearn_Model_Training_Evaluation.ipynb)
- [Customer Churn Python Script](./churn_prediction.py)
- [Customer Churn Dataset](./customer_churn.csv)

## 2. Input and Evidence

In Part 1, I used the sklearn breast cancer dataset
containing 569 samples and 30 features.

I split the data into 80% training and 20% testing data
and trained a KNN model with K=5.

The model achieved:

- Training accuracy: 94.95%
- Test accuracy: 91.23%
- Precision: 97.06%
- Recall: 78.57%

The model correctly classified 104 out of 114 samples
but missed 9 actual cancer cases.

![Breast cancer model evaluation](./screenshot_1.png)

I also experimented with different K values. K=11
achieved the highest observed accuracy of 94.74%.

![K comparison](./knn_k_comparison.png)

## 3. Final Output

In Part 2, I applied the same machine learning workflow
to predict customer churn.

After preprocessing, the dataset contained 7,032
customers and 45 numerical features.

I compared different K values using validation data.

### Model Performance

| Metric | K=5 | K=15 |
|---|---:|---:|
| Test Accuracy | 74.98% | 76.69% |
| Precision | 53.57% | 59.91% |
| Recall | 44.12% | 37.17% |
| Missed churners | 209 | 235 |

Although K=15 achieved higher accuracy and precision,
it identified fewer customers who actually left.

![Customer churn model comparison](./churn_k_comparison.png)

![Final results](./screenshot_2.png)

### Business Findings

- Customers who left had a shorter average tenure
  (17.98 months compared to 37.65 months).
- Customers who left paid higher monthly charges
  (74.44 compared to 61.31).
- Month-to-month customers had a churn rate of 42.71%.
- One-year contract customers had a churn rate of 11.28%.
- Two-year contract customers had a churn rate of 2.85%.

### Business Recommendations

I would recommend improving customer onboarding,
reviewing pricing and testing incentives for longer-term
contracts.

I would also prioritize improving recall before using
the model for customer retention campaigns.

## 4. Failure and Limitations

During Part 1, I discovered that the malignant and
benign labels in the provided code were reversed.

I corrected the target values using:

    df['target'] = 1 - cancer_data.target

I also corrected the class names in the classification
report.

![Incorrect target labels](./screenshot_3.png)

Other limitations:

- The customer churn dataset is imbalanced.
- Feature scaling was not applied.
- Only one machine learning algorithm was tested.
- In Part 1, test data was used to compare K values.
  This may lead to overly optimistic evaluation results.
- The customer characteristics show associations
  with churn but do not prove causation.

## 5. Reusable Rule

In future AI projects, I will verify the dataset labels
and evaluate the model using more than just accuracy.

I will choose evaluation metrics based on the business
objective and the consequences of incorrect predictions.

Higher accuracy does not automatically mean that
a model is more valuable for the business.
