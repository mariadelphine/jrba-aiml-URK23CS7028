# Malligai Fibernet – Customer Churn Prediction and Support Ticket Classification

## 1. Project Summary
This project develops a machine learning solution for Malligai Fibernet. It predicts customer churn and classifies customer support tickets into four categories: billing, no connection, slow speed, and installation. Python, Pandas, Scikit-learn, Matplotlib, and Pytest were used.

## 2. Data Cleaning and EDA

The original customer dataset contained 621 rows. Data cleaning removed 5 records with missing churn labels, 12 duplicate customer IDs, and 4 records with invalid tenure values. After cleaning, 600 customer records remained. The average speed column contained 31 missing values, which were handled during preprocessing.

### Rows Removed During Cleaning

| Reason | Rows |
|---|---:|
| Missing churn labels | 5 |
| Duplicate customer IDs | 12 |
| Invalid tenure values | 4 |
| **Total rows removed** | **21** |

### Exploratory Data Analysis

The EDA charts show churn rates by payment mode and support calls.

![Churn percentage by payment mode and support calls](out/eda.png)

Three patterns were observed:

1. **Payment mode:** Cash customers had the highest churn rate (approximately 38%), followed by UPI (24%) and AutoPay (16%).
2. **Support calls:** Churn generally increased with support calls, reaching approximately 71% among customers with five support calls.
3. **Late payments:** Customers with two late payments had a churn rate of 36.9%, compared with 23.1% among customers with no late payments.

**Data limitation:** The dataset contains only 600 cleaned customer records, and 31 average-speed values were missing. Some groups are very small; for example, only two customers had four late payments. Therefore, their churn percentages may not be reliable indicators of wider customer behaviour.

## 3. Churn Model and Fairness

Four models were evaluated using a stratified 75:25 train-test split: Dummy Classifier, Logistic Regression, balanced Logistic Regression, and Decision Tree. The training set contained 450 rows and the test set contained 150 rows.

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |

### Cost-Based Model Selection

The assessment assigns a cost of ₹50 for a false positive and ₹8,388 for a false negative.

Cost = (FP × ₹50) + (FN × ₹8,388)

| Model | FP | FN | Total error cost |
|---|---:|---:|---:|
| Baseline | 0 | 40 | ₹3,35,520 |
| Logistic Regression | 5 | 25 | ₹2,09,950 |
| Balanced Logistic Regression | 32 | 16 | ₹1,35,808 |
| Decision Tree | 6 | 32 | ₹2,68,716 |

Balanced Logistic Regression was selected because it had the lowest error cost among the valid models. It identified 24 out of 40 actual churners, compared with 15 identified by regular Logistic Regression. Although its accuracy was lower, missing a customer who may churn is much more costly under the assessment's cost assumptions.

### Cross-Validation

The cross-validation mean F1-score was 0.527, with a standard deviation of 0.055.

### Fairness Check

| Area type | Customers | Actual churn (%) | Predicted churn (%) | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5 | 36.8 | 0.500 |
| Urban | 82 | 26.8 | 37.8 | 0.682 |

The recall was lower for Rural customers than Urban customers. This means the model missed a larger proportion of actual Rural churners. This difference should be investigated and monitored to support fair treatment.

### Data Leakage

The leakage experiment using `final_bill_raised` achieved an unusually high accuracy of 0.993 and an F1-score of 0.987. This feature may contain information available only after the prediction point. Including it would cause data leakage and produce misleading results. Therefore, it was excluded from the normal prediction model.

## 4. Ticket Classifier

A support ticket classification model was developed using TF-IDF and Multinomial Naive Bayes. It classifies tickets into four categories: billing, installation, no connection, and slow speed.

### Model Performance

The model achieved:
- Accuracy: **0.967 (96.7%)**
- Macro F1-score: **0.963 (96.3%)**

### Confusion Matrix

Rows represent actual categories and columns represent predicted categories. The category order is billing, installation, no_connection, and slow_speed.

| Actual / Predicted | Billing | Installation | No Connection | Slow Speed |
|---|---:|---:|---:|---:|
| Billing | 17 | 0 | 0 | 0 |
| Installation | 1 | 10 | 1 | 0 |
| No Connection | 0 | 0 | 16 | 0 |
| Slow Speed | 0 | 0 | 0 | 15 |

### Top Five Words for Each Category

| Category | Important words |
|---|---|
| Billing | bill, for, but, payment, month |
| Installation | new, connection, installation, to, new connection |
| No Connection | internet, no, no internet, since, working |
| Slow Speed | slow, speed, very, the, mbps |

### Incorrect Prediction and Human Review

One installation ticket, "bill paid, please activate connection soon", was incorrectly classified as billing. Another installation ticket containing the words "connection" and "no_connection" was incorrectly classified as no_connection.

These errors occur because different ticket categories can contain similar words. Therefore, human review is important to verify uncertain predictions and prevent tickets from being sent to the wrong support team.

A confidence threshold of 0.5 was implemented. Predictions below this threshold are marked as `needs_human` and referred to a support agent.

## 5. Bug Fix Summary
Six bugs were fixed: inconsistent Yes/No label handling, data leakage during scaling, threshold equality, incorrect confusion matrix counts, division by zero in precision and recall, and incorrect F1-score calculation. Each fix was tested and committed separately.
### Hardest Bug: Threshold Equality

The hardest bug was handling predictions exactly equal to the classification threshold. Initially, the condition did not classify a probability equal to the threshold correctly. I fixed it by changing the comparison to include equality (`>=`). I verified the fix using a test case where the prediction probability was exactly equal to the threshold.

## 6. Next Improvements
Future improvements include testing more models, collecting more customer and ticket data, improving low-confidence predictions, monitoring fairness across customer groups, and evaluating models on new data. SMOTE was not used in this version.

## 7. AI Use Declaration
AI tools were used for guidance, code suggestions, debugging, and test-case development. The generated suggestions were reviewed and checked by running the project scripts, comparing outputs, and executing automated tests. The final implementation and results were verified by the student.