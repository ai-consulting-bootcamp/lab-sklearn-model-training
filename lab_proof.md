# Lab proof: sklearn Model Training + Evaluation

## Reviewer summary (the five items)

1. **Lab goal and artifact.** Goal: learn the machine learning workflow (load, explore, split, train, evaluate) with KNN in scikit-learn. Part 1: predict malignant vs benign tumors (breast cancer dataset). Part 2: predict customer churn (Telco dataset). Artifacts: `breast_cancer_knn.ipynb`, `churn_prediction.ipynb` and `churn_prediction.py`.
2. **One run with evidence.** Part 1, k=5 on the 114 test rows: accuracy 0.956, confusion matrix `[[38, 5], [0, 71]]` (38 malignant found, 5 missed). Split 80/20 with `random_state=42` (455 train / 114 test). Details in "Part 1 results" below.
3. **Final output.** Part 1 best: k=11, accuracy 0.982, only 2 malignant cases missed. Part 2 best: scaled KNN with k=11, accuracy 0.773, precision 0.576, recall 0.548 (finds about 55% of churners, up from 43% without scaling). Recommendation: move month-to-month customers (43% churn) to a one-year contract with monthly payments.
4. **One failure or limitation.** In Part 2 the model still misses about 45% of customers who leave, and accuracy (0.773) is only a little above the 73.5% of always guessing "stayed". Also, `TotalCharges` was text with hidden blanks and the first `get_dummies` gave 6,559 columns instead of 30 (items 6 and 9 below).
5. **One reusable rule.** Check the data yourself before trusting it or the lab text (`target_names`, `df.info()`, column count), re-run all cells below after re-running an early cell, and judge a model by recall and the confusion matrix, not only accuracy.

---

## Mistakes and fixes

1. **Part 1, Step 1, ModuleNotFoundError: No module named 'numpy'.** The first import cell failed because the `Day_1` environment had no numpy, pandas, matplotlib or scikit-learn installed. Fix: install them into `Day_1` and restart the kernel. (screenshot 01)
2. **Part 1, Step 1, typo in the install command.** I typed `pip install ... scikit-lear` (missing the final "n"). pip said `No matching distribution found for scikit-lear`. Fix: type `scikit-learn` in full.
3. **Part 1, Step 1, installed in the wrong environment.** My terminal showed `(base)`, not `(Day_1)`, so pip used the Mac's user Python 3.9 ("Defaulting to user installation"). Fix: run `conda activate Day_1` first, then install.
4. **Part 1, Step 1, `pip` belonged to the wrong Python.** Even after `conda activate Day_1`, `pip install ...` printed paths with `Python/3.9`, so it still used the Mac's built-in Python and the notebook still said `No module named 'numpy'`. Fix: run `python -m pip install numpy pandas matplotlib scikit-learn`, which uses the Python of the active environment, then restart the kernel. (screenshot 02)

5. Part 1 Step 1: the lab template prints "Malignant (1): 357 / Benign (0): 212", but sklearn target_names is [malignant, benign], so 0 = malignant (212 samples) and 1 = benign (357 samples). The lab text has the labels swapped. I noticed it by comparing the printed labels with target_names.
   Fix: in the two print lines I changed the labels AND the condition so they match: "Malignant (0)" counts `== 0` and "Benign (1)" counts `== 1`. Output now: Malignant (0): 212, Benign (1): 357. (First I only changed the words and it printed Malignant (0): 357, which was still wrong because the condition did not match.)

## Part 1 results (breast cancer, KNN)

- **Split:** 80/20 with `random_state=42` gave 455 training rows and 114 test rows.
- **First model (k=5):** accuracy 0.956, precision 0.934, recall 1.0 for benign. Confusion matrix `[[38, 5], [0, 71]]`. The model correctly found 38 of 43 malignant cases and missed 5 (called them benign).
- **k comparison (accuracy / malignant cases missed):** k=1: 0.930 / 6; k=3: 0.930 / 5; k=5: 0.956 / 5; k=7: 0.956 / 4; k=9: 0.956 / 4; k=11: 0.982 / 2.
- **Best:** k=11 with accuracy 0.982 and only 2 malignant cases missed.

## Limitations and lessons

- **Limitation 1:** Accuracy hides the important mistake. Missing a malignant tumor is much worse than a false alarm, so malignant recall (0.88 at k=5) matters more than accuracy.
- **Limitation 2:** k=11 was the largest value I tried, so a higher k might be even better. I also picked k by looking at the test set, which is a little like peeking; a separate validation set would be better.
- **Reusable rule:** Always check the labels yourself (`target_names`) before trusting the lab text, and always look at the confusion matrix, not only accuracy.

- **Part 1 Step 2 (data exploration, added after the review marked it not attempted):** `df.describe()` showed the 30 features have very different scales (for example `mean area` averages about 655, `mean smoothness` about 0.096), which is why scaling matters for KNN. There are 0 missing values. The `target` mean is 0.627, so 62.7% of samples are benign and 37.3% malignant. The histogram of `mean radius` by target shows malignant tumors tend to be bigger than benign ones.

## Part 2 (Telco churn): mistakes and fixes

6. **Part 2, Step 1, `TotalCharges` was text.** `df.info()` showed `TotalCharges` as `str` (text) even though it holds money amounts, and `isnull()` reported 0 missing, because the blanks were spaces, not real empty cells. Fix: `pd.to_numeric(df['TotalCharges'], errors='coerce')` turned the blanks into NaN and found 11 rows. All 11 have `tenure` 0 (brand-new customers who haven't been billed), so I filled them with 0 with `fillna(0)` instead of deleting the rows. After the fix: 0 missing, dtype `float64`.
7. **Part 2, Step 1, class balance.** 7,043 customers: 73.5% stayed (No) and 26.5% churned (Yes). The data is lopsided, so I must use `stratify` when splitting so both piles keep the same mix.
8. **Part 2, Step 1, `NameError: name 'plt' is not defined`.** In the new notebook I ran the plot cell without importing matplotlib. Fix: add `import matplotlib.pyplot as plt` to the first cell, run it, and re-run the plot cell.
9. **Part 2, Step 2, 6,559 columns instead of about 30.** After `pd.get_dummies` the shape was `(7043, 6559)`. Cause: I re-ran the first cell (to add the `plt` import), which reloaded the CSV and turned `TotalCharges` back into text, so `get_dummies` made one column per different amount. Fix: re-run the `TotalCharges` fix cell first, then the preprocessing cell. Rule: after re-running an early cell, re-run every cell below it (or use Run All).

## Part 2 findings

- **Churn by contract type (Step 1 visualization):** Month-to-month customers churn the most (about 43%), one-year customers about 11%, two-year customers about 3%. Longer contracts mean fewer customers leave, so the company could offer incentives to move month-to-month customers to longer contracts.

## Part 2 results (Telco churn, KNN, no scaling)

- **Preprocessing:** dropped `customerID`, `Churn` -> 1 (Yes) / 0 (No), `pd.get_dummies(drop_first=True)`. Final shape (7043, 30).
- **Split:** 80/20, `random_state=42`, `stratify=y`: 5634 train / 1409 test, churn rate 0.265 in both.
- **k=5 baseline:** accuracy 0.766, precision 0.579, recall 0.430. Confusion matrix `[[918, 117], [213, 161]]`: 213 churners missed, 161 found.
- **Baseline to beat:** always predicting "stayed" gives 73.5% accuracy, so 76.6% is only a small improvement.
- **k comparison (accuracy / precision / recall):** k=1: 0.712/0.457/0.455; k=3: 0.762/0.566/0.449; k=5: 0.766/0.579/0.430; k=7: 0.781/0.626/0.439; k=9: 0.789/0.653/0.433; k=11: 0.787/0.662/0.404; k=15: 0.789/0.670/0.401.
- **Best k:** 9 (top accuracy 0.789 and better recall than k=15). The model still finds only about 43% of churners.
- **Likely reason it is weak:** features are not scaled, so `tenure`/`TotalCharges` dominate the distance. Next idea: scale the features (bonus challenge 1).

## Bonus 1: feature scaling (StandardScaler)

- **Method:** `StandardScaler` fitted on the training set only (`fit_transform` on train, `transform` on test) to avoid data leakage, then the same k loop.
- **Scaled results (accuracy / precision / recall):** k=1: 0.716/0.467/0.487; k=3: 0.744/0.518/0.508; k=5: 0.747/0.525/0.500; k=7: 0.759/0.550/0.516; k=9: 0.769/0.568/0.548; k=11: 0.773/0.576/0.548; k=15: 0.770/0.571/0.540.
- **Comparison:** best unscaled (k=9) was 0.789 / 0.653 / 0.433; best scaled (k=11) is 0.773 / 0.576 / 0.548. Accuracy dropped about 1.6 points, but recall for churners rose from 0.43 to 0.55, so the model finds many more customers who leave, at the cost of more false alarms.
- **Conclusion:** scaled KNN with k=11 is better for churn because missing a leaving customer costs more than a false alarm. Accuracy alone would have picked the worse model.
