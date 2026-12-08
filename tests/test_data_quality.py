from pathlib import Path
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "telco_customer_churn_clean.csv"
)


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(DATA_PATH)


def test_dataset_exists():
    assert DATA_PATH.exists()


def test_total_records(dataset):
    assert len(dataset) == 7043


def test_unique_customer_ids(dataset):
    assert dataset["customer_id"].is_unique


def test_no_missing_values(dataset):
    assert dataset.isna().sum().sum() == 0


def test_valid_churn_flags(dataset):
    assert dataset["churn_flag"].isin([0, 1]).all()


def test_valid_tenure(dataset):
    assert dataset["tenure"].between(0, 72).all()


def test_valid_monthly_charges(dataset):
    assert (dataset["monthly_charges"] >= 0).all()


def test_valid_total_charges(dataset):
    assert (dataset["total_charges"] >= 0).all()


def test_required_columns(dataset):

    required_columns = {
        "customer_id",
        "tenure",
        "contract",
        "monthly_charges",
        "total_charges",
        "churn_flag",
        "customer_status"
    }

    assert required_columns.issubset(dataset.columns)


def test_no_duplicate_rows(dataset):
    assert dataset.duplicated().sum() == 0