
**Part 2 - classification report interpretations**

Training predictions: 5634
Test predictions: 1409
=== Model Performance ===
Training Accuracy: 82.68% **The model performance is weak even on data it already knows**
Test Accuracy: 76.65% **When testing with unknonw test data, the performance drops of 6 points, signalling a weak model**
Test Precision: 0.5784 **The model is right about future churn predictions only 58% of the time**
Test Recall: 0.4439 **The model spotted only 44% (166) clients who really churned among the total of 374**

=== Confusion Matrix ===
                 Predicted
              Stayed  Churned
Actual Stayed    914   121
       Churned   208   166

=== Classification Report ===
              precision    recall  f1-score   support

      stayed       0.81      0.88      0.85      1035 **number of clients who really stayed**
     churned       0.58      0.44      0.50       374 **number of clients who really churned** 

    accuracy                           0.77      1409
   macro avg       0.70      0.66      0.67      1409
weighted avg       0.75      0.77      0.76      1409

**Step 6**

==================================================
EXPERIMENTING WITH DIFFERENT K VALUES
==================================================
K= 1: Accuracy=0.7154, Precision=0.4632, Recall=0.4545
K= 3: Accuracy=0.7601, Precision=0.5600, Recall=0.4492
K= 5: Accuracy=0.7665, Precision=0.5784, Recall=0.4439
K= 7: Accuracy=0.7864, Precision=0.6377, Recall=0.4519
K= 9: Accuracy=0.7899, Precision=0.6512, Recall=0.4492
K=11: Accuracy=0.7864, Precision=0.6502, Recall=0.4225
K=15: Accuracy=0.7892, Precision=0.6711, Recall=0.4037

Best K value: 9 (Accuracy: 0.7899)
Saved visualization to 'knn_k_comparison.png'