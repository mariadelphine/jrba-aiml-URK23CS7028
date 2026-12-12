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
