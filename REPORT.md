# Malligai Fibernet – Customer Churn Prediction and Support Ticket Classification

## 1. Project Summary
This project develops a machine learning solution for Malligai Fibernet. It predicts customer churn and classifies customer support tickets into four categories: billing, no connection, slow speed, and installation. Python, Pandas, Scikit-learn, Matplotlib, and Pytest were used.

## 2. Data Cleaning and EDA
The original customer dataset contained 621 rows. Data cleaning handled missing churn labels, duplicate customer IDs, invalid tenure values, inconsistent labels, and missing internet speed values. After cleaning, 600 customer records remained. The churn rate was 26.3%, and 31 values were missing in the average speed column. Exploratory data analysis was used to understand churn patterns across payment modes, support calls, and other customer details.

## 3. Churn Model and Fairness
Four models were evaluated: Dummy Classifier, Logistic Regression, balanced Logistic Regression, and Decision Tree. The balanced Logistic Regression model achieved 0.680 accuracy, 0.429 precision, 0.600 recall, and 0.500 F1-score. It identified 24 churners, compared with 15 identified by regular Logistic Regression. This is useful because missing a customer who may leave can be costly. The area-wise results were also checked to identify differences in model performance. The leakage experiment using `final_bill_raised` produced unusually high results because it contains information that may only be available after the prediction point. Therefore, it should not be used as a normal prediction feature.

## 4. Ticket Classifier
A TF-IDF and Multinomial Naive Bayes pipeline was developed for ticket classification. The model achieved 0.967 accuracy and 0.963 macro F1-score on the test set. A confidence threshold was added so uncertain predictions can be sent to a human support agent.

## 5. Bug Fix Summary
Six bugs were fixed: inconsistent Yes/No label handling, data leakage during scaling, threshold equality, incorrect confusion matrix counts, division by zero in precision and recall, and incorrect F1-score calculation. Each fix was tested and committed separately.

## 6. Next Improvements
Future improvements include testing more models, collecting more customer and ticket data, improving low-confidence predictions, monitoring fairness across customer groups, and evaluating models on new data. SMOTE was not used in this version.

## 7. AI Use Declaration
AI tools were used for guidance, code suggestions, debugging, and test-case development. The generated suggestions were reviewed and checked by running the project scripts, comparing outputs, and executing automated tests. The final implementation and results were verified by the student.