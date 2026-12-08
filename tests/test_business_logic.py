from pathlib import Path
import pandas as pd
import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "telco_customer_churn_clean.csv"
)


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(DATA_PATH)


def test_churned_customer_count(dataset):
    assert dataset["churn_flag"].sum() == 1869


def test_retained_customer_count(dataset):
    retained = (dataset["churn_flag"] == 0).sum()
    assert retained == 5174


def test_customer_count_reconciliation(dataset):

    churned = (dataset["churn_flag"] == 1).sum()
    retained = (dataset["churn_flag"] == 0).sum()

    assert churned + retained == len(dataset)


def test_churn_rate(dataset):

    churn_rate = dataset["churn_flag"].mean() * 100

    assert round(churn_rate, 2) == 26.54


def test_retention_rate(dataset):

    retention_rate = (
        1 - dataset["churn_flag"].mean()
    ) * 100

    assert round(retention_rate, 2) == 73.46


def test_revenue_reconciliation(dataset):

    total = dataset["monthly_charges"].sum()

    churned = dataset[
        "churned_monthly_charges"
    ].sum()

    retained = dataset[
        "retained_monthly_charges"
    ].sum()

    assert np.isclose(
        total,
        churned + retained,
        rtol=0,
        atol=0.01
    )


def test_churned_revenue_logic(dataset):

    expected = (
        dataset["monthly_charges"] *
        dataset["churn_flag"]
    )

    assert np.allclose(
        dataset["churned_monthly_charges"],
        expected
    )


def test_retained_revenue_logic(dataset):

    expected = (
        dataset["monthly_charges"] *
        (1 - dataset["churn_flag"])
    )

    assert np.allclose(
        dataset["retained_monthly_charges"],
        expected
    )


def test_customer_status_consistency(dataset):

    expected = np.where(
        dataset["churn_flag"] == 1,
        "Churned",
        "Retained"
    )

    assert (
        dataset["customer_status"] == expected
    ).all()


def test_churn_retention_percentage(dataset):

    churn = dataset["churn_flag"].mean()
    retention = 1 - churn

    assert np.isclose(churn + retention, 1)