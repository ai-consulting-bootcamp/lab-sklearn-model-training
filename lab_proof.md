# Lab Proof: sklearn Model Training + Evaluation

## 1. Lab goal and file changed
Goal: train a KNN model to predict whether a tumor is malignant or benign (Part 1), then predict customer churn (Part 2).
Files: `breast_cancer_knn.ipynb` (Part 1), `churn_prediction.py` (Part 2).

## 2. One run and its evidence
Run: Step 1, load the breast cancer data.
Evidence: 569 samples, 30 features, 357 benign and 212 malignant.

![Step 1 output, part 1: samples, features, classes](proof_images/step1_load.png)
![Step 1 output, part 2: target distribution](proof_images/step1_distribution.png)
![Step 1 summary: output with my observations](proof_images/step1_proof.png)

Run: Step 2 code cell in `breast_cancer_knn.ipynb` (`df.describe()`, a missing-values check, and histograms of 4 features).

Result: there are no missing values. Malignant tumors have larger mean radius, mean perimeter and mean area than benign tumors, and the two groups overlap only a little. Mean texture overlaps a lot, so it separates the groups less well.

![Step 2 output, part 1: statistics table](proof_images/step2_missing1.png)
![Step 2 output, part 2: no missing values](proof_images/step2_missing2.png)
![Step 2 feature charts: malignant vs benign](proof_images/step2_charts.png)

Run: Step 3 code cell in `breast_cancer_knn.ipynb`. It separates the features (X) from the target (y) and splits them 80% / 20% with `train_test_split(test_size=0.2, random_state=42, stratify=y)`.

Result: 455 training samples and 114 test samples. Because of `stratify=y`, both sets have almost the same mix of classes. The training set has 170 malignant (37.4%) and 285 benign (62.6%). The test set has 42 malignant (36.8%) and 72 benign (63.2%). The model only learns from the training set, and the test set stays hidden until the evaluation.

![Step 3 train/test split output](proof_images/step3_split.png)

Run: Step 4 code cell in `breast_cancer_knn.ipynb`. It creates `KNeighborsClassifier(n_neighbors=5)` and trains it with `knn.fit(X_train, y_train)`.

Result: the model trained without errors and printed `KNN classifier trained successfully!` and `Number of neighbors (k): 5`. KNN predicts a new patient by finding the 5 closest training patients (by their 30 measurements) and taking the most common diagnosis among them. It was trained on the training set only (455 patients), so the 114 test patients are still unseen.

![Step 4 KNN training output](proof_images/step4_train.png)

Run: Step 5 code cell in `breast_cancer_knn.ipynb`. It runs `knn.predict` on the training set and on the test set. I also printed the first 10 test predictions next to the true labels.

Result: the model made 455 predictions for the training set and 114 for the test set. In the first 10 test patients, the model's guess matched the true diagnosis in 9 cases. It missed one (it predicted malignant, 0, where the true label was benign, 1). The full accuracy, precision and recall are calculated in Step 6.

![Step 5 predictions output](proof_images/step5_predict.png)

Run: Step 6 code cell in `breast_cancer_knn.ipynb`. It calculates accuracy, precision, recall, the confusion matrix and the classification report for the test set. I added `pos_label=0` to `precision_score` and `recall_score`, so they measure the malignant class (0) and not benign (1), which is the default. I also swapped the confusion matrix labels so Malignant comes first, because sklearn orders the classes 0, 1.

Result: test accuracy is 91.23% (training accuracy 94.73%). For malignant tumors, precision is 0.8636 and recall is 0.9048. The confusion matrix is:

| | Predicted malignant | Predicted benign |
|---|---|---|
| Actually malignant (42) | 38 | 4 |
| Actually benign (72) | 6 | 66 |

The model found 38 of 42 malignant tumors and missed 4. Of its 44 malignant predictions, 6 were false alarms. Test accuracy is above the lab's 90% target, but only by about one point.

![Step 6 performance metrics](proof_images/step6_evaluate.png)

Run: Step 7 code cell in `breast_cancer_knn.ipynb`. It trains one KNN model for each K in 1, 3, 5, 7, 9 and 11, and records test accuracy, precision and recall. Precision and recall use `pos_label=0`, so they measure the malignant class.

Result:

| K | Accuracy | Precision (malignant) | Recall (malignant) |
|---|---|---|---|
| 1 | 0.9211 | 0.8667 | 0.9286 |
| 3 | 0.9298 | 0.9048 | 0.9048 |
| 5 | 0.9123 | 0.8636 | 0.9048 |
| 7 | 0.9298 | 0.9048 | 0.9048 |
| 9 | 0.9386 | 0.9268 | 0.9048 |
| 11 | 0.9386 | 0.9268 | 0.9048 |

The best K by test accuracy is 9 (0.9386). K = 11 gives the same scores, and the code reports the first one. The differences between K values are small: the test set has 114 patients, so one patient changes accuracy by about 0.9 percentage points. Recall for malignant stays at 0.9048 for most K values, so changing K mostly changed precision. K = 5, the starting value, was the lowest accuracy of the six.

![Step 7 K values output and chart](proof_images/step7_k_values.png)

### Part 2: customer churn
Data: Telco Customer Churn from Kaggle (`blastchar/telco-customer-churn`), downloaded with `kagglehub` and saved as `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to the notebook. Work is in `churn_prediction.ipynb`.

Run: Part 2, Step 1 (load and explore) in `churn_prediction.ipynb`. I loaded the CSV with `pd.read_csv`, checked `df.shape`, `df.info()` and `df.isnull().sum()`, counted the `Churn` classes with `value_counts()`, and drew two charts: tenure for churned vs stayed customers, and churn rate by contract type.

Result: the data has 7,043 customers and 21 columns. `df.info()` shows no missing values. `TotalCharges` is read as text (`str`) and not as a number, so it must be converted in Step 2. The target is imbalanced: 5,174 customers stayed (73.46%) and 1,869 churned (26.54%). A model that always predicts "No" would be about 73.5% accurate and find no churners. In the tenure chart, churned customers are concentrated in the first months, while stayed customers are spread out and peak at about 70 months. In the contract chart, month-to-month customers churn most (about 43%), one-year customers about 11% and two-year customers about 3%.

![Part 2 Step 1: churn class counts](proof_images/part2_step1_target.png)
![Part 2 Step 1: tenure of churned vs stayed customers](proof_images/part2_step1_tenure.png)
![Part 2 Step 1: churn rate by contract type](proof_images/part2_step1_contract.png)

Run: Part 2, Step 2 (data preprocessing) in `churn_prediction.ipynb`. I converted `TotalCharges` to a number with `pd.to_numeric(..., errors='coerce')` and filled the 11 blank values with 0, dropped `customerID`, mapped `Churn` to 1 (Yes) and 0 (No), mapped the two-value columns (`Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `gender`) to 0/1, and one-hot encoded the 10 columns with more than two values using `pd.get_dummies(..., drop_first=True, dtype=int)`. Then I split the table into `X` (all columns except `Churn`) and `y` (`Churn`).

Result: all 11 blank `TotalCharges` values belonged to customers with tenure 0 (not billed yet), so filling them with 0 keeps all 7,043 customers. After preprocessing, `df.info()` shows 31 columns, all numeric and with no missing values. `X` has shape (7043, 30) and `y` has shape (7043,). `'Churn' in X.columns` prints `False`, so the target is not in the inputs. `Churn` is 1 for customers who left, so precision and recall will measure churners by default and I do not need `pos_label` in Part 2.

![Part 2 Step 2: X and y shapes and the check that Churn is not in X](proof_images/part2_step2.png)
![Part 2 Step 2: df.info() after preprocessing, 31 numeric columns and no missing values](proof_images/part2_step2_info.png)

Run: Part 2, Step 3 (split the data) in `churn_prediction.ipynb`. I split `X` and `y` with `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` and printed the shapes and the class counts of the training and test sets. In `y`, 0 means the customer stayed and 1 means the customer churned.

Result: the training set has 5,634 customers and the test set has 1,409, with 30 columns each. Training set: 4,139 stayed and 1,495 churned. Test set: 1,035 stayed and 374 churned. Because of `stratify=y`, both sets have the same churn rate as the full data (26.5%). The model will learn only from the training set, and the test set stays hidden until the evaluation.

![Part 2 Step 3: train/test split sizes and class counts](proof_images/part2_step3.png)

Run: Part 2, Step 4 (train a KNN model) in `churn_prediction.ipynb`. I created `KNeighborsClassifier(n_neighbors=5)` and trained it with `knn.fit(X_train, y_train)`. I did not scale the features, so this is a baseline model.

Result: the model trained without errors and printed `KNN classifier trained successfully!` and `Number of neighbors (k): 5`. For a new customer, KNN finds the 5 most similar customers in the training data (by their 30 columns) and goes with the majority. It was trained on the training set only (5,634 customers), so the 1,409 test customers are still unseen.

![Part 2 Step 4: KNN training output](proof_images/part2_step4.png)

Run: Part 2, Step 5 (make predictions and evaluate) in `churn_prediction.ipynb`. I ran `knn.predict` on the training and test sets, printed the first 10 test predictions next to the true labels, and calculated accuracy, precision, recall, the confusion matrix and the classification report. Churn is 1, so precision and recall measure churners by default and I did not use `pos_label`. The confusion matrix is printed in the order stayed (0), churned (1).

Result: the model made 5,634 predictions for the training set and 1,409 for the test set. In the first 10 test customers it got 6 right: 3 false alarms (predicted churn, but the customer stayed) and 1 missed churner. On the whole test set, accuracy is 82.77% (training) and 76.58% (test). For churners, precision is 0.5791 and recall is 0.4305. The confusion matrix is:

| | Predicted stayed | Predicted churned |
|---|---|---|
| Actually stayed (1,035) | 918 | 117 |
| Actually churned (374) | 213 | 161 |

The model found 161 of 374 churners and missed 213. Of the 278 customers it flagged as churners, 117 stayed. A model that always predicts "stayed" would be right 73.5% of the time, so 76.58% accuracy is only about 3 points better than that, and accuracy alone hides how many churners are missed.

![Part 2 Step 5: predictions and first 10 comparisons](proof_images/part2_step5_predictions.png)
![Part 2 Step 5: metrics, confusion matrix and classification report](proof_images/part2_step5_metrics.png)

Run: Part 2, Step 6 (experiment with K values) in `churn_prediction.ipynb`. I trained one KNN model for each K in 1, 3, 5, 7, 9, 11 and 15, and recorded test accuracy, precision and recall for churners (no `pos_label`, because churn is 1). I also drew a chart of the three scores against K, saved as `churn_k_comparison.png`.

Result:

| K | Accuracy | Precision (churn) | Recall (churn) |
|---|---|---|---|
| 1 | 0.7119 | 0.4570 | 0.4545 |
| 3 | 0.7622 | 0.5657 | 0.4492 |
| 5 | 0.7658 | 0.5791 | 0.4305 |
| 7 | 0.7814 | 0.6260 | 0.4385 |
| 9 | 0.7885 | 0.6532 | 0.4332 |
| 11 | 0.7871 | 0.6623 | 0.4037 |
| 15 | 0.7899 | 0.6726 | 0.4064 |

The best K by accuracy is 15 (0.7899), as the code picks it. Accuracy and precision go up as K grows, but recall goes down: K = 1 has the best recall (0.4545) and K = 15 has 0.4064. So the best K depends on the metric. For churn, recall matters, because a missed churner is a lost customer. No K reaches 50% recall, so changing K does not fix the main weakness of this model: it misses more than half of the churners.

![Part 2 Step 6: scores for each K and the chart](proof_images/part2_step6.png)

Run: Part 2, Step 7 (analysis and recommendations) in `churn_prediction.ipynb`. I added one small cell with the tenure numbers, and then wrote my answers to the four questions of the lab in a markdown cell. The same code is in the script `churn_prediction.py`, which I ran from start to end.

Result (summary of my answers):
- Accuracy: 76.58% on the test set for K = 5 (71.19% to 78.99% across K = 1 to 15). Always predicting "stayed" gives 73.5%. For churners, precision is 0.58 and recall is 0.43 at K = 5, and no K reaches 50% recall.
- Important features: tenure and contract type. Churners have a median tenure of 10 months, against 38 for customers who stayed, and 55.5% of churners left within 12 months, against 22.2% of the customers who stayed. Month-to-month customers churn about 43%, one-year customers about 11% and two-year customers about 3%. I did not measure the importance of the other columns.
- Recommendations: focus retention on customers in their first 12 months, encourage month-to-month customers to take longer contracts, and do not rely on this model alone, because it finds fewer than half of the churners.
- Limitations: low recall, unscaled features, K chosen on the test set, one split and one algorithm, imbalanced data.

The full answers are in the last cells of the notebook.

## 3. Final output
Part 1 (breast cancer, KNN): with k=5 the test accuracy is 91.23%, malignant precision 0.8636, malignant recall 0.9048, confusion matrix [[38, 4], [6, 66]]. Across K = 1 to 11 the best test accuracy is 93.86% at K = 9. Part 2 (customer churn, KNN): the baseline model with k=5 has a test accuracy of 76.58%, churn precision 0.5791 and churn recall 0.4305, with confusion matrix [[918, 117], [213, 161]]. Across K = 1 to 15 the best test accuracy is 78.99% at K = 15, but the best churn recall is only 0.4545 (K = 1), so the model misses more than half of the churners.

## 4. One failure or limitation
Problem: the lab says malignant = 1 and benign = 0, and its template prints and charts use those labels. In this dataset it is the opposite. `cancer_data.target_names` is `['malignant', 'benign']`, so 0 = malignant (212 samples) and 1 = benign (357 samples). The course staff confirmed the template mixes this up.

What I changed: I corrected the labels in the Step 1 print lines, in the Step 2 chart legends and in the Step 3 class distribution prints. The numbers did not change, only the names.

What I did in Step 6: `precision_score` and `recall_score` measure class 1 by default, which here is benign. I used `pos_label=0` so they measure malignant, and I fixed the confusion matrix labels too.

Limitation: in Step 7 I picked the best K by comparing test accuracy, as the lab template does. The lab's own tip says not to use the test set to tune k. Because of this, the 93.86% for K = 9 may be slightly too optimistic. A cleaner way would be to choose K with cross-validation on the training set only. 

Limitation (Part 2, Step 6): I again compared K values on the test set, which is what the lab asks for but goes against its own tip not to tune on the test data. The accuracy of 0.7899 at K = 15 may be slightly too optimistic. I also chose to report all three metrics, because the K that is best for accuracy (15) is not the best for recall (1).

## 5. One reusable rule for my next lab
When the lab's template and the data disagree, check the real values first (for example target_names) before trusting the labels.