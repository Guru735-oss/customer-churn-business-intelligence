from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"
REPORT_DIR = BASE_DIR / "reports" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Visualization settings
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("CUSTOMER CHURN - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 2. Dataset overview
print("\n--- DATASET OVERVIEW ---")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("\n--- FIRST FIVE RECORDS ---")
print(df.head().to_string())

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

# 3. Data quality assessment
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- DUPLICATE CUSTOMER IDs ---")
print(df["customerID"].duplicated().sum())

# Convert TotalCharges for analysis only
original_charges = df["TotalCharges"].copy()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\n--- INVALID OR MISSING TOTAL CHARGES ---")
print(df["TotalCharges"].isna().sum())

print("\n--- NUMERICAL SUMMARY ---")
print(df.describe().to_string())

# 4. Churn analysis
total_customers = len(df)
churned_customers = df["Churn"].eq("Yes").sum()
retained_customers = df["Churn"].eq("No").sum()

churn_rate = churned_customers / total_customers * 100
retention_rate = retained_customers / total_customers * 100

print("\n--- CUSTOMER KPIs ---")
print(f"Total Customers: {total_customers}")
print(f"Churned Customers: {churned_customers}")
print(f"Retained Customers: {retained_customers}")
print(f"Churn Rate: {churn_rate:.2f}%")
print(f"Retention Rate: {retention_rate:.2f}%")

# 5. Revenue analysis
total_monthly_charges = df["MonthlyCharges"].sum()

churned_monthly_charges = df.loc[
    df["Churn"] == "Yes", "MonthlyCharges"
].sum()

retained_monthly_charges = df.loc[
    df["Churn"] == "No", "MonthlyCharges"
].sum()

print("\n--- REVENUE ANALYSIS ---")
print(f"Total Monthly Charges: ${total_monthly_charges:,.2f}")
print(f"Churned Customer Charges: ${churned_monthly_charges:,.2f}")
print(f"Retained Customer Charges: ${retained_monthly_charges:,.2f}")
print(f"Average Monthly Charge: ${df['MonthlyCharges'].mean():.2f}")
print(f"Average Tenure: {df['tenure'].mean():.2f} months")

# 6. Customer segmentation
df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0})

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, np.inf],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49+ Months"]
)

segment_columns = [
    "gender",
    "SeniorCitizen",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "TenureGroup"
]

segment_reports = []

for column in segment_columns:

    summary = df.groupby(
        column, observed=True
    ).agg(
        TotalCustomers=("customerID", "count"),
        ChurnedCustomers=("ChurnFlag", "sum"),
        ChurnRate=("ChurnFlag", "mean"),
        MonthlyCharges=("MonthlyCharges", "sum")
    ).reset_index()

    summary["ChurnRate"] *= 100
    summary["ChurnRate"] = summary["ChurnRate"].round(2)

    print(f"\n--- CHURN BY {column.upper()} ---")
    print(summary.to_string(index=False))

    summary.to_csv(
        REPORT_DIR / f"churn_by_{column.lower()}.csv",
        index=False
    )

    segment_reports.append(summary)

# 7. Save KPI report
kpi_summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Churned Customers",
        "Retained Customers",
        "Churn Rate (%)",
        "Retention Rate (%)",
        "Total Monthly Charges",
        "Churned Customer Monthly Charges",
        "Retained Customer Monthly Charges",
        "Average Monthly Charge",
        "Average Tenure"
    ],
    "Value": [
        total_customers,
        churned_customers,
        retained_customers,
        round(churn_rate, 2),
        round(retention_rate, 2),
        round(total_monthly_charges, 2),
        round(churned_monthly_charges, 2),
        round(retained_monthly_charges, 2),
        round(df["MonthlyCharges"].mean(), 2),
        round(df["tenure"].mean(), 2)
    ]
})

kpi_summary.to_csv(
    REPORT_DIR / "kpi_summary.csv",
    index=False
)

# 8. Visualization helper
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

# Chart 1: Customer churn distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Churn",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

save_chart("01_churn_distribution.png")

# Chart 2: Churn rate by contract
contract_churn = (
    df.groupby("Contract")["ChurnFlag"]
    .mean()
    .mul(100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=contract_churn,
    x="Contract",
    y="ChurnRate",
    hue="Contract",
    palette="viridis",
    legend=False
)

plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Contract Type")

save_chart("02_churn_by_contract.png")

# Chart 3: Tenure distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=24,
    multiple="layer"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")

save_chart("03_tenure_distribution.png")

# Chart 4: Monthly charges by churn
plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Monthly Charges by Churn Status")
plt.ylabel("Monthly Charges ($)")

save_chart("04_monthly_charges.png")

# Chart 5: Churn rate by internet service
internet_churn = (
    df.groupby("InternetService")["ChurnFlag"]
    .mean()
    .mul(100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=internet_churn,
    x="InternetService",
    y="ChurnRate",
    hue="InternetService",
    palette="magma",
    legend=False
)

plt.title("Churn Rate by Internet Service")
plt.ylabel("Churn Rate (%)")

save_chart("05_internet_service.png")

# Chart 6: Churn rate by payment method
payment_churn = (
    df.groupby("PaymentMethod")["ChurnFlag"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=payment_churn,
    x="ChurnRate",
    y="PaymentMethod",
    hue="PaymentMethod",
    palette="coolwarm",
    legend=False
)

plt.title("Churn Rate by Payment Method")
plt.xlabel("Churn Rate (%)")

save_chart("06_payment_method.png")

# Chart 7: Churn by tenure group
tenure_churn = (
    df.groupby("TenureGroup", observed=True)["ChurnFlag"]
    .mean()
    .mul(100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=tenure_churn,
    x="TenureGroup",
    y="ChurnRate",
    hue="TenureGroup",
    palette="crest",
    legend=False
)

plt.title("Churn Rate by Tenure Group")
plt.xlabel("Customer Tenure")
plt.ylabel("Churn Rate (%)")

save_chart("07_churn_by_tenure.png")

# Chart 8: Correlation heatmap
numeric_columns = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "ChurnFlag"
]

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Numerical Feature Correlation")

save_chart("08_correlation_heatmap.png")

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("Reports saved to:", REPORT_DIR)
print("=" * 60)