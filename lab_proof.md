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

Step 6 code cell in `breast_cancer_knn.ipynb`. It calculates accuracy, precision, recall, the confusion matrix and the classification report for the test set. I added `pos_label=0` to `precision_score` and `recall_score`, so they measure the malignant class (0) and not benign (1), which is the default. I also swapped the confusion matrix labels so Malignant comes first, because sklearn orders the classes 0, 1.

Result: test accuracy is 91.23% (training accuracy 94.73%). For malignant tumors, precision is 0.8636 and recall is 0.9048. The confusion matrix is:

| | Predicted malignant | Predicted benign |
|---|---|---|
| Actually malignant (42) | 38 | 4 |
| Actually benign (72) | 6 | 66 |

The model found 38 of 42 malignant tumors and missed 4. Of its 44 malignant predictions, 6 were false alarms. Test accuracy is above the lab's 90% target, but only by about one point.

![Step 6 performance metrics](proof_images/step6_evaluate.png)

## 3. Final output
Part 1 (breast cancer, KNN with k=5): test accuracy 91.23%, malignant precision 0.8636, malignant recall 0.9048, confusion matrix [[38, 4], [6, 66]]. (Step 7 and Part 2 results will be added later.)

## 4. One failure or limitation
Problem: the lab says malignant = 1 and benign = 0, and its template prints and charts use those labels. In this dataset it is the opposite. `cancer_data.target_names` is `['malignant', 'benign']`, so 0 = malignant (212 samples) and 1 = benign (357 samples). The course staff confirmed the template mixes this up.

What I changed: I corrected the labels in the Step 1 print lines, in the Step 2 chart legends and in the Step 3 class distribution prints. The numbers did not change, only the names.

What I did in Step 6: `precision_score` and `recall_score` measure class 1 by default, which here is benign. I used `pos_label=0` so they measure malignant, and I fixed the confusion matrix labels too.

## 5. One reusable rule for my next lab
(One sentence, for example: "Restart and Run All before taking screenshots.")