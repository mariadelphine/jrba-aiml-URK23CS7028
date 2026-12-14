
# AI-assisted (ChatGPT). Verified against JRBA Task 2 requirements.

import json
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# Split data into training and testing sets.
def split_data(customers):
    X = customers[FEATURES]
    y = customers[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )


# Create preprocessing and machine learning pipeline.
def build_pipeline(model):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# Calculate model evaluation metrics.
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, predictions, zero_division=0), 3
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }


# Train and evaluate four machine learning models.
def train_models(customers):
    X_train, X_test, y_train, y_test = split_data(customers)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42,
        ),
    }

    results = {}

    for name, model in models.items():
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)

        results[name] = evaluate_model(
            pipeline, X_test, y_test
        )

    return results, X_train, X_test, y_train, y_test


# Perform five-fold cross-validation.
def cross_validate_model(X_train, y_train):
    model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )

    return {
        "mean_f1": round(float(scores.mean()), 3),
        "std_f1": round(float(scores.std()), 3),
    }


# Demonstrate data leakage using final_bill_raised.
def leakage_experiment(customers):
    X = customers[FEATURES + ["final_bill_raised"]]
    y = customers[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    leakage_preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NUMERIC,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL + ["final_bill_raised"],
        ),
    ])

    model = Pipeline([
        ("preprocessor", leakage_preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    model.fit(X_train, y_train)

    return evaluate_model(model, X_test, y_test)


# Compare churn prediction performance by area type.
def group_report(customers, X_train, X_test, y_train, y_test):
    model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report_data = pd.DataFrame({
        "area_type": customers.loc[X_test.index, "area_type"],
        "actual": y_test,
        "predicted": predictions,
    })

    rows = []

    for area, group in report_data.groupby("area_type"):
        actual_churners = group["actual"].sum()

        correctly_predicted = (
            (group["actual"] == 1) &
            (group["predicted"] == 1)
        ).sum()

        recall = (
            correctly_predicted / actual_churners
            if actual_churners > 0 else 0
        )

        rows.append({
            "area_type": area,
            "customers": len(group),
            "actual_churn_pct": round(
                group["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                group["predicted"].mean() * 100, 1
            ),
            "recall": round(recall, 3),
        })

    return pd.DataFrame(rows)


# Main execution function.
def main():
    customers = pd.read_csv("out/customers_clean.csv")

    results, X_train, X_test, y_train, y_test = train_models(
        customers
    )

    results["cross_validation"] = cross_validate_model(
        X_train, y_train
    )

    results["leakage"] = leakage_experiment(customers)

    fairness = group_report(
        customers, X_train, X_test, y_train, y_test
    )

    Path("out").mkdir(exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print("\nModel results:")

    for name, metrics in results.items():
        print(name, metrics)

    print("\nArea-wise fairness report:")
    print(fairness.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
