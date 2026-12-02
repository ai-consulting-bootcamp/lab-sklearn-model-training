# Model Training - Lab Proof

## Code/Workflow 
- Python Notebook: [Model Training Notebook](model_training.ipynb)

### Part 1 (Guided)
Step 1: Setting Up and Loading Data
- Imported the required libraries, loaded the breast cancer dataset, and checked its basic structure and target counts.
- There is a slight imbalance between benign and malignant cases (357/212)

Step 2: Data Exploration
- No missing values were found
- The historgrams show that the two classes partly overlap in the middle
- The histograms also show that malignant further to the left with higher frequences and benign sits further to the right with lower counts and wider spread

Step 3: Splitting the Data
- Both training and test set have similar distributions at around 36%/37% for benign and 62%/63% for malignant 

Step 4:
- Training was successful and is set to look at the 5 nearest neighbors

Step 5:
- I was met with an ErrorText; fixed it by removing # befor the function
- All samples received a training or testing prediction (Training predictions: 455, Test predictions: 114)

Step 6:
- Training accuracy is a little higher then test accuracy
- Overall 104 correct predictions out of 114
- Classification report indicates balanced performance across both classes with minor errors

Step 7:
- Performance varied across different K values, with K=9 and K=11 achieving the highest test accuracy
- Accuracy and recall follow a similar pattern while precision stays somewhat steady

### Part 2 (Unguided)
Step 1:
- Downloaded the Telco Customer Churn dataset from GitHub
- Loaded dataset; no need to transform, it's already a Pandas DataFrame
- Tried to reuse and adapt code from Part 1 (First few rows, Dataset Info, Missing Values, Target Distribution)
- Checked the columns and chose tenure for visualization

Step 2:
- No standard missing values (NAN/null) but 'TotalCharges' contained blank spaces
- Changed Churn from 'Yes' and 'No' to '1' and '0'
- Removed 'customerID' and 'Churn' because the ID isn't useful and Churn is what I want to predict

Step 3: 
- Split the data into 80% training and 20% testing group
- Improved markdown and renamed labels for better understanding

Step 4:
- Reused the code from Part 1 to create KNN classifier and made the model look at the 5 nearest neighbors to make a prediction

Step 5:
- Reused code from Part 1 to generate predictions for the test set
- Calculated accuracy, precision, and recall and created a classification report
- Interpreted the results in markdown

Step 6:
- Reused code from Part 1 and tested KNN k values using a loop
- Selected the best k value and documented the trade-offs between overall accuracy, catching churners, and avoiding false alarms

Step 7:
- Recorded test-set accuracy alongside precision, recall, and confusion matrix counts
- Outlined feature exploration notes, practical recommendations for the company, and model limitations