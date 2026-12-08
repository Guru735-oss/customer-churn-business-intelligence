from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import pytest

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" /
    "best_churn_model.joblib"
)

METADATA_PATH = (
    BASE_DIR / "models" /
    "model_metadata.json"
)

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "telco_customer_churn_clean.csv"
)

REPORT_DIR = (
    BASE_DIR / "reports" /
    "machine_learning"
)


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata():
    with open(METADATA_PATH, encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="module")
def sample_data(metadata):

    df = pd.read_csv(DATA_PATH)

    return df[
        metadata["input_features"]
    ].head(20)


@pytest.fixture(scope="module")
def predictions():

    return pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_metadata_exists():
    assert METADATA_PATH.exists()


def test_model_can_predict(model, sample_data):

    predictions = model.predict(sample_data)

    assert len(predictions) == len(sample_data)


def test_prediction_classes(model, sample_data):

    predictions = model.predict(sample_data)

    assert np.isin(predictions, [0, 1]).all()


def test_probability_range(model, sample_data):

    probabilities = model.predict_proba(
        sample_data
    )

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_probability_sum(model, sample_data):

    probabilities = model.predict_proba(
        sample_data
    )

    assert np.allclose(
        probabilities.sum(axis=1),
        1
    )


def test_no_target_leakage(metadata):

    forbidden_features = {
        "customer_id",
        "churn",
        "churn_flag",
        "customer_status",
        "churned_monthly_charges",
        "retained_monthly_charges"
    }

    features = set(metadata["input_features"])

    assert features.isdisjoint(
        forbidden_features
    )


def test_model_metrics(metadata):

    metrics = metadata["test_metrics"]

    required_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    }

    assert required_metrics.issubset(metrics)

    for metric in required_metrics:
        assert 0 <= metrics[metric] <= 1


def test_train_test_split(metadata):

    assert metadata["training_records"] == 5634
    assert metadata["testing_records"] == 1409


def test_exported_predictions(predictions):

    assert len(predictions) == 1409

    assert predictions[
        "customer_id"
    ].is_unique

    assert predictions[
        "predicted_churn"
    ].isin([0, 1]).all()

    assert predictions[
        "churn_probability"
    ].between(0, 1).all()


def test_accuracy_reconciliation(
    metadata,
    predictions
):

    calculated_accuracy = accuracy_score(
        predictions["actual_churn"],
        predictions["predicted_churn"]
    )

    assert np.isclose(
        calculated_accuracy,
        metadata["test_metrics"]["accuracy"]
    )


def test_roc_auc_reconciliation(
    metadata,
    predictions
):

    calculated_auc = roc_auc_score(
        predictions["actual_churn"],
        predictions["churn_probability"]
    )

    assert np.isclose(
        calculated_auc,
        metadata["test_metrics"]["roc_auc"],
        rtol=0,
        atol=0.001
    )