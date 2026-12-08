from pathlib import Path
import pandas as pd
import numpy as np

from sqlalchemy import text
from config import engine

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "telco_customer_churn_clean.csv"
)

TABLE_NAME = "customers"


# ==========================================
# 1. READ CLEANED DATA
# ==========================================

def read_cleaned_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n--- DATA EXTRACTION ---")
    print(f"Records found: {len(df)}")
    print(f"Columns found: {len(df.columns)}")

    return df


# ==========================================
# 2. VALIDATE BEFORE LOADING
# ==========================================

def validate_before_load(df):

    print("\n--- PRE-LOAD VALIDATION ---")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.shape[1] != 30:
        raise ValueError("Expected 30 columns.")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if not df["churn_flag"].isin([0, 1]).all():
        raise ValueError("Invalid churn flags.")

    print("[PASS] Dataset is not empty.")
    print("[PASS] Expected column count verified.")
    print("[PASS] No missing values.")
    print("[PASS] Customer IDs are unique.")
    print("[PASS] Churn flags are valid.")


# ==========================================
# 3. LOAD DATA INTO MYSQL
# ==========================================

def load_to_mysql(df):

    print("\n--- MYSQL DATA LOADING ---")

    # All operations run inside a transaction.
    # Errors trigger rollback.
    with engine.begin() as connection:

        existing_count = connection.execute(
            text("SELECT COUNT(*) FROM customers")
        ).scalar()

        print(f"Existing records: {existing_count}")

        # Full refresh strategy
        connection.execute(
            text("DELETE FROM customers")
        )

        df.to_sql(
            name=TABLE_NAME,
            con=connection,
            if_exists="append",
            index=False,
            chunksize=500,
            method="multi"
        )

        # Verify inserted records
        loaded_count = connection.execute(
            text("SELECT COUNT(*) FROM customers")
        ).scalar()

        if loaded_count != len(df):
            raise ValueError(
                "Source and database record counts differ."
            )

        # Verify churn counts
        database_churned = connection.execute(
            text(
                "SELECT SUM(churn_flag) FROM customers"
            )
        ).scalar()

        if database_churned != int(df["churn_flag"].sum()):
            raise ValueError("Churn counts do not match.")

        # Verify monthly charges
        database_revenue = connection.execute(
            text(
                "SELECT SUM(monthly_charges) FROM customers"
            )
        ).scalar()

        if not np.isclose(
            float(database_revenue),
            df["monthly_charges"].sum(),
            rtol=0,
            atol=0.01
        ):
            raise ValueError("Monthly charges do not match.")

        print(f"Records loaded: {loaded_count}")
        print("[PASS] Record counts reconciled.")
        print("[PASS] Churn counts reconciled.")
        print("[PASS] Monthly charges reconciled.")

    print("[PASS] Database transaction committed.")


# ==========================================
# 4. DATABASE SUMMARY
# ==========================================

def database_summary():

    query = text("""
        SELECT
            COUNT(*) AS total_customers,

            SUM(churn_flag) AS churned_customers,

            SUM(
                CASE WHEN churn_flag = 0
                THEN 1 ELSE 0 END
            ) AS retained_customers,

            ROUND(
                AVG(churn_flag) * 100, 2
            ) AS churn_rate,

            ROUND(
                SUM(monthly_charges), 2
            ) AS total_monthly_charges,

            ROUND(
                SUM(churned_monthly_charges), 2
            ) AS churned_monthly_charges,

            ROUND(
                AVG(tenure), 2
            ) AS average_tenure

        FROM customers
    """)

    with engine.connect() as connection:

        result = pd.read_sql(query, connection)

    print("\n--- DATABASE KPI SUMMARY ---")

    for column in result.columns:
        print(f"{column}: {result[column].iloc[0]}")


# ==========================================
# 5. MAIN PIPELINE
# ==========================================

def main():

    print("=" * 60)
    print("CUSTOMER CHURN - MYSQL DATA LOADING")
    print("=" * 60)

    try:

        df = read_cleaned_data()

        validate_before_load(df)

        load_to_mysql(df)

        database_summary()

        print("\n" + "=" * 60)
        print("DATA LOADING COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as error:

        print(f"\n[ERROR] {error}")
        raise

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()