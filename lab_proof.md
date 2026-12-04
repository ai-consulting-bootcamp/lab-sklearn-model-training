# Telco churn lab

Predict customer churn using KNN. Review the [executed notebook](Day_3Churnpractice_AlexDragon.ipynb), [script](churn_prediction.py), and [input CSV](Telco-Customer-Churn.csv).

Run `python churn_prediction.py` with pandas, matplotlib and scikit-learn installed. Input was 7,043 customer records from [IBM](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). Five-fold validation selected k=15 by F1. On 1,409 held-out records, accuracy was 77.8%, churn precision 58.4%, and churn recall 56.4%.

The model caught 211 of 374 customers who left and missed 163. Among 361 flagged customers, 150 stayed. Churn rates in training were 42.7% for monthly contracts and 2.9% for two-year contracts. Pilot low-cost outreach to monthly customers and compare retention with a control group. These historical data cannot establish that changing contracts prevents churn.

Reusable rule: choose k on the training folds and reserve the test set for final evaluation.
