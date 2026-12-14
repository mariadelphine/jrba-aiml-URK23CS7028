# Model Card – Malligai Fibernet Customer Churn Prediction

## 1. What the Model Does

This model predicts whether a Malligai Fibernet customer is likely to leave the company in the next month. It helps the company identify customers who may need a retention call. The model is a decision-support tool and should not make customer decisions automatically.

## 2. Data

The model uses the cleaned customer dataset containing 600 records. The data was divided into 450 training rows and 150 testing rows using stratified splitting with random_state=42. The features include tenure, monthly fee, average speed, outages, support calls, late payments, plan and payment mode. Customer ID, area, area type and final_bill_raised were excluded from the normal model.

## 3. Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Dummy Classifier | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

Balanced Logistic Regression detected 24 churners out of 40 in the test set, while regular Logistic Regression detected 15. Its higher recall makes it useful when missing a customer who may leave is costly.

## 4. Fairness Check

The fairness check compared model performance across rural and urban customers. Rural customers had 26.5% actual churn and 0.500 recall. Urban customers had 26.8% actual churn and 0.682 recall. Although area type was not used as a model feature, the difference in recall needs attention. MFN should investigate other data patterns and monitor performance across groups before using the model.

## 5. Limitations and Safe Use

The dataset contains only 600 cleaned customer records, so the results may not represent all future customers. Missing average-speed values and limited data can affect predictions. The leakage experiment produced unusually high results because final_bill_raised contains information related to the outcome and may not be available at prediction time. It must not be used in the normal model. The model should support human decisions, not automatically disconnect customers or deny services. Its performance should be checked regularly using new data.