import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_encode_labels_normalizes_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_scaler_fits_only_training_data():
    X = np.array([[1], [2], [3], [4], [100], [6], [7], [8]])
    y = [0, 0, 0, 0, 1, 1, 1, 1]

    _, _, _, _, scaler = ml_utils.split_and_scale(X, y)

    X_train, _, _, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    assert scaler.mean_[0] == pytest.approx(X_train.mean())



def test_confusion_counts_fp_fn():
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 0, 0, 1, 0, 0]

    tn, fp, fn, tp = ml_utils.confusion_counts(y_true, y_pred)

    assert tn == 2
    assert fp == 1
    assert fn == 2
    assert tp == 1



def test_precision_recall_zero_division():
    y_true = [0, 0, 0]
    y_pred = [0, 0, 0]

    precision, recall = ml_utils.precision_recall(y_true, y_pred)

    assert precision == 0.0
    assert recall == 0.0


def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(0.8, 0.4) == 0.533



def test_clean_customers_has_no_duplicate_ids(customers):
    assert customers["customer_id"].is_unique


def test_churn_rate_by_returns_percentages(customers):
    result = prep.churn_rate_by(customers, "payment_mode")

    assert result.index.is_monotonic_increasing
    assert result.between(0, 100).all()
    assert result.name == "churned"




def test_clean_text_removes_punctuation():
    assert tickets.clean_text(" HELLO!!!  Internet   Problem. ") == (
        "hello internet problem"
    )


def test_ticket_model_predicts_known_category():
    model = tickets.build_text_model()

    texts = [
        "I have a problem with my monthly bill",
        "I need help with my monthly payment",
        "The bill amount is incorrect",
        "My payment was not accepted",
    ]
    labels = ["billing", "billing", "billing", "billing"]

    model.fit(texts, labels)

    category, probability = tickets.predict_ticket(
        model, "My monthly bill is incorrect"
    )

    assert category == "billing"
    assert 0 <= probability <= 1


def test_ticket_low_confidence_goes_to_human():
    model = tickets.build_text_model()

    model.fit(
        ["internet connection problem", "slow internet speed"],
        ["no_connection", "slow_speed"],
    )

    category, probability = tickets.predict_ticket(
        model, "internet", threshold=1.0
    )

    assert category == "needs_human"



def test_split_data_uses_75_25_split(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    assert len(X_train) == 450
    assert len(X_test) == 150
    assert len(y_train) == 450
    assert len(y_test) == 150


def test_build_pipeline_handles_model():
    from sklearn.linear_model import LogisticRegression

    pipeline = train.build_pipeline(LogisticRegression(max_iter=1000))

    assert "preprocessor" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_train_models_returns_four_models(customers):
    results, X_train, X_test, y_train, y_test = train.train_models(customers)

    assert set(results.keys()) == {
        "baseline",
        "logistic",
        "logistic_balanced",
        "tree",
    }
    assert len(X_train) == 450
    assert len(X_test) == 150

def test_load_raw_missing_file_raises_error():
    with pytest.raises(FileNotFoundError):
        prep.load_raw("data/missing_file.csv")



def test_load_raw_reads_temporary_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("customer_id,churned\nC001,Yes\n")

    result = prep.load_raw(csv_file)

    assert len(result) == 1
    assert result.loc[0, "customer_id"] == "C001"
    assert result.loc[0, "churned"] == "Yes"
