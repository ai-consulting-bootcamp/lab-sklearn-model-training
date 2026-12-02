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

(Steps 2 to 7 go here later: one line each plus a screenshot.)

## 3. Final output
(The final results go here: accuracy, the confusion matrix, the best K, and the churn results.)

## 4. One failure or limitation
Problem: the lab says malignant = 1 and benign = 0, and its template prints and charts use those labels. In this dataset it is the opposite. `cancer_data.target_names` is `['malignant', 'benign']`, so 0 = malignant (212 samples) and 1 = benign (357 samples). The course staff confirmed the template mixes this up.

What I changed: I corrected the labels in the Step 1 print lines and in the Step 2 chart legends. The numbers did not change, only the names.

What I will do in Step 6: `precision_score` and `recall_score` measure class 1 by default, which here is benign. I will use `pos_label=0` so they measure malignant, and I will fix the confusion matrix labels too.

## 5. One reusable rule for my next lab
(One sentence, for example: "Restart and Run All before taking screenshots.")