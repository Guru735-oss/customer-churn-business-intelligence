from pathlib import Path
import re
import json
import pandas as pd
import numpy as np

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_PATH = (
    BASE_DIR / "data" / "raw" /
    "telco_customer_churn.csv"
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "data_quality"

OUTPUT_PATH = (
    PROCESSED_DIR / "telco_customer_churn_clean.csv"
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. EXTRACT DATA
# ==========================================

def extract_data():

    df = pd.read_csv(RAW_PATH)

    print("\n--- DATA EXTRACTION ---")
    print(f"Records extracted: {len(df)}")
    print(f"Original columns: {len(df.columns)}")

    return df


# ==========================================
# 2. STANDARDIZE COLUMN NAMES
# ==========================================

def standardize_columns(df):

    df = df.copy()

    def to_snake_case(name):
        name = re.sub(
            r"([A-Z]+)([A-Z][a-z])",
            r"\1_\2",
            name
        )

        name = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1_\2",
            name
        )

        return name.lower()

    df.columns = [
        to_snake_case(col) for col in df.columns
    ]

    print("\n--- COLUMN STANDARDIZATION ---")
    print("Column names converted to snake_case.")

    return df


# ==========================================
# 3. CLEAN DATA
# ==========================================

def clean_data(df):

    df = df.copy()

    # Remove unnecessary whitespace
    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[column] = df[column].str.strip()

    # Identify duplicate customer IDs
    duplicate_ids = int(
        df["customer_id"].duplicated().sum()
    )

    if duplicate_ids > 0:
        raise ValueError(
            f"Found {duplicate_ids} duplicate customer IDs."
        )

    # Convert numerical columns
    numeric_columns = [
        "senior_citizen",
        "tenure",
        "monthly_charges",
        "total_charges"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    missing_total_charges = int(
        df["total_charges"].isna().sum()
    )

    # Impute missing charges only for new customers
    imputation_mask = (
        df["total_charges"].isna()
        & df["tenure"].eq(0)
    )

    df["total_charges_imputed"] = (
        imputation_mask.astype(int)
    )

    df.loc[
        imputation_mask,
        "total_charges"
    ] = 0.0

    imputed_count = int(imputation_mask.sum())

    quality_summary = {
        "duplicate_customer_ids": duplicate_ids,
        "missing_total_charges_before":
            missing_total_charges,
        "total_charges_imputed": imputed_count,
        "missing_total_charges_after":
            int(df["total_charges"].isna().sum())
    }

    print("\n--- DATA CLEANING ---")

    for key, value in quality_summary.items():
        print(f"{key}: {value}")

    return df, quality_summary


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

def engineer_features(df):

    df = df.copy()

    # Binary churn indicator
    df["churn_flag"] = df["churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Customer status
    df["customer_status"] = df["churn"].map({
        "Yes": "Churned",
        "No": "Retained"
    })

    # Customer tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49+ Months"
        ]
    )

    # Monthly spending groups
    df["monthly_charge_group"] = pd.cut(
        df["monthly_charges"],
        bins=[-1, 35, 70, 100, np.inf],
        labels=[
            "Budget",
            "Standard",
            "Premium",
            "High Value"
        ]
    )

    # Senior citizen category
    df["senior_citizen_label"] = (
        df["senior_citizen"].map({
            0: "Non-Senior Citizen",
            1: "Senior Citizen"
        })
    )

    # Count subscribed services
    service_columns = [
        "phone_service",
        "multiple_lines",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies"
    ]

    df["service_count"] = (
        df[service_columns].eq("Yes")
        .sum(axis=1)
    )

    # Monthly charges associated with churn
    df["churned_monthly_charges"] = np.where(
        df["churn_flag"] == 1,
        df["monthly_charges"],
        0.0
    )

    # Monthly charges associated with retention
    df["retained_monthly_charges"] = np.where(
        df["churn_flag"] == 0,
        df["monthly_charges"],
        0.0
    )

    print("\n--- FEATURE ENGINEERING ---")
    print("Customer segmentation features created.")
    print("Revenue analysis features created.")
    print("Churn indicator created.")

    return df


# ==========================================
# 5. VALIDATE TRANSFORMED DATA
# ==========================================

def validate_data(df):

    errors = []

    if df.empty:
        errors.append("Dataset is empty.")

    if df["customer_id"].isna().any():
        errors.append("Missing customer IDs.")

    if df["customer_id"].eq("").any():
        errors.append("Blank customer IDs.")

    if df["customer_id"].duplicated().any():
        errors.append("Duplicate customer IDs.")

    if not df["churn"].isin(["Yes", "No"]).all():
        errors.append("Invalid churn values.")

    if not df["senior_citizen"].isin([0, 1]).all():
        errors.append("Invalid senior citizen values.")

    if df.isna().any().any():
        errors.append("Dataset contains missing values.")

    if (df["tenure"] < 0).any():
        errors.append("Negative customer tenure.")

    if (df["monthly_charges"] < 0).any():
        errors.append("Negative monthly charges.")

    if (df["total_charges"] < 0).any():
        errors.append("Negative total charges.")

    if not df["service_count"].between(0, 8).all():
        errors.append("Invalid service count.")

    revenue_reconciled = np.isclose(
        df["monthly_charges"].sum(),
        df["churned_monthly_charges"].sum()
        + df["retained_monthly_charges"].sum()
    )

    if not revenue_reconciled:
        errors.append("Monthly charges do not reconcile.")

    print("\n--- DATA VALIDATION ---")

    if errors:

        for error in errors:
            print(f"[FAIL] {error}")

        raise ValueError("Data validation failed.")

    print("[PASS] Customer IDs are unique.")
    print("[PASS] No missing values.")
    print("[PASS] Churn values are valid.")
    print("[PASS] Numerical values are valid.")
    print("[PASS] Monthly charges reconciled.")
    print("[PASS] All validation checks passed.")

    return True


# ==========================================
# 6. SAVE OUTPUTS
# ==========================================

def save_outputs(df, quality_summary, source_rows):

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    quality_summary.update({
        "source_records": source_rows,
        "processed_records": len(df),
        "processed_columns": len(df.columns),
        "remaining_missing_values":
            int(df.isna().sum().sum()),
        "churned_customers":
            int(df["churn_flag"].sum()),
        "retained_customers":
            int(df["churn_flag"].eq(0).sum()),
        "churn_rate":
            round(float(df["churn_flag"].mean() * 100), 2),
        "validation_status": "PASSED"
    })

    with open(
        REPORT_DIR / "data_quality_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            quality_summary,
            file,
            indent=4
        )

    pd.DataFrame(
        list(quality_summary.items()),
        columns=["Metric", "Value"]
    ).to_csv(
        REPORT_DIR / "data_quality_summary.csv",
        index=False
    )

    print("\n--- OUTPUT FILES ---")
    print(f"Cleaned dataset: {OUTPUT_PATH}")
    print(f"Quality reports: {REPORT_DIR}")


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    print("=" * 60)
    print("CUSTOMER CHURN DATA TRANSFORMATION PIPELINE")
    print("=" * 60)

    df = extract_data()

    source_rows = len(df)

    df = standardize_columns(df)

    df, quality_summary = clean_data(df)

    df = engineer_features(df)

    validate_data(df)

    save_outputs(
        df,
        quality_summary,
        source_rows
    )

    print("\n--- FINAL SUMMARY ---")
    print(f"Source records: {source_rows}")
    print(f"Processed records: {len(df)}")
    print(f"Processed columns: {len(df.columns)}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Churned customers: {df['churn_flag'].sum()}")
    print(f"Churn rate: {df['churn_flag'].mean() * 100:.2f}%")

    print("\n" + "=" * 60)
    print("DATA TRANSFORMATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()