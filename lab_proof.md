# Lab Proof: sklearn Model Training and Evaluation

## Lab goal and artifact changed
The goal was to train and evaluate K-Nearest Neighbors (KNN) classifiers with sklearn. Part 1 used the breast cancer dataset (guided). Part 2 used the Telco customer churn dataset (unguided).

Artifact: [knn_breast_cancer.ipynb](knn_breast_cancer.ipynb), which holds both parts, my code and my written observations. Supporting files:
- [WA_Fn-UseC_-Telco-Customer-Churn.csv](WA_Fn-UseC_-Telco-Customer-Churn.csv) (churn data)
- [feature_distributions.png](feature_distributions.png)
- [knn_k_comparison.png](knn_k_comparison.png)

## One run and the evidence
Run: I opened the notebook in VS Code with the `myenv` kernel (Python 3.12) and ran the cells in order.

Part 1 result (breast cancer, k=5): test accuracy [PART 1 ACCURACY]. See Step 6 of Part 1 in the notebook.

Part 2 input: the churn data after cleaning (11 blank `TotalCharges` rows dropped, `customerID` dropped, `Churn` mapped to 0/1, categories one-hot encoded), split 80/20 with `random_state=42` and `stratify`. That gave 5625 training and 1407 test customers.

Evidence, k=5 on the test set:

```
Accuracy:  0.7463
Precision: 0.5281
Recall:    0.4278

                  Predicted
              No churn   Churn
Actual No churn    890      143
       Churn       214      160
```

Evidence for choosing k (5-fold cross-validation on the training data only):

```
K= 1: Accuracy=0.7113, Precision=0.4582, Recall=0.4722, F1=0.4650
K= 3: Accuracy=0.7524, Precision=0.5405, Recall=0.4562, F1=0.4945
K= 5: Accuracy=0.7639, Precision=0.5742, Recall=0.4368, F1=0.4954
K= 7: Accuracy=0.7767, Precision=0.6145, Recall=0.4321, F1=0.5071
K= 9: Accuracy=0.7822, Precision=0.6356, Recall=0.4247, F1=0.5089
K=11: Accuracy=0.7835, Precision=0.6447, Recall=0.4147, F1=0.5044
K=15: Accuracy=0.7828, Precision=0.6494, Recall=0.3987, F1=0.4935
```

## Final output
The best k by F1 score was 9. Test results with k=9:

```
Best K by F1 score: 9

=== Test results with k=9 ===
Accuracy:  0.7626
Precision: 0.5763
Recall:    0.4037
```

The model gets 76% accuracy, but only about 73% of customers don't churn, so it is only a little better than always guessing "No churn". Recall is about 0.40, so it misses most churners. In the data, month-to-month contracts (42.7% churn), fiber optic (41.9%) and electronic check payment (45.3%) had the highest churn rates.

## Failure or limitation
Failure: the first notebook cell stopped with the error `No module named 'matplotlib'`, a library needed for the charts. I had already installed it once, but the notebook still couldn't find it. I downloaded the libraries again, restarted the notebook, and it worked.

## Reusable rule
If the notebook says a library is missing even though I installed it, download the libraries again and restart the notebook.
