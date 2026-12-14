
# Malligai Fibernet – Customer Churn Prediction and Support Ticket Classification

**JRBA Practical Assessment | AI/ML Developer | Fresher**

## 1. Project Overview

This project uses machine learning to help Malligai Fibernet understand customer churn and classify customer support tickets.

It contains two main components:

- **Customer Churn Prediction:** Cleans customer data, performs exploratory data analysis (EDA), trains classification models, evaluates performance, and compares predictions across area types.
- **Support Ticket Classification:** Uses TF-IDF and Multinomial Naive Bayes to classify customer messages into support categories.

## 2. Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Pytest
- Git and GitHub

## 3. Project Structure

```text
JRBA_AIML_Project/
│
├── data/
│   ├── raw/
│   │   ├── customers.csv
│   │   └── tickets.csv
│   ├── customers.csv
│   └── tickets.csv
│
├── out/
│   ├── customers_clean.csv
│   ├── eda.png
│   └── metrics.json
│
├── tests/
│   └── test_ml.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── ml_utils.py
├── prep.py
├── train.py
├── tickets.py
├── requirements.txt
└── README.md
```

## 4. Installation

Clone the repository:

```bash
git clone https://github.com/mariadelphine/jrba-aiml-URK23CS7028.git
cd jrba-aiml-URK23CS7028
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. How to Run

### Step 1: Data Cleaning and EDA

```bash
python prep.py
```

Generates:
- `out/customers_clean.csv`
- `out/eda.png`

### Step 2: Customer Churn Prediction

```bash
python train.py
```

Generates:
- `out/metrics.json`
- Model evaluation results
- Area-wise fairness report

### Step 3: Support Ticket Classification

```bash
python tickets.py "My internet connection is not working"
```

The classifier predicts a support category or recommends human support when confidence is low.

## 6. Model Evaluation

Four churn prediction models are compared:

- Dummy Classifier
- Logistic Regression
- Balanced Logistic Regression
- Decision Tree

Evaluation metrics include accuracy, precision, recall, F1-score, and confusion matrix.

Five-fold stratified cross-validation is also performed.

The ticket classifier uses TF-IDF features and Multinomial Naive Bayes.

## 7. Testing

Run the test suite:

```bash
python -m pytest -v
```

The project includes 17 automated tests covering data preparation, machine learning utilities, ticket classification, model training, error handling, and temporary file handling.

## 8. Important Considerations

- Data preprocessing is fitted only on training data to prevent data leakage.
- A fixed random state of 42 is used for reproducibility.
- The `final_bill_raised` feature is included in a separate leakage experiment and is not used in the normal churn model.
- A human-support fallback is available for low-confidence ticket predictions.

## 9. AI Usage Declaration

AI tools were used to assist with selected coding, debugging, test development, and documentation tasks. AI-generated suggestions were reviewed, tested, and verified against the assessment requirements.

