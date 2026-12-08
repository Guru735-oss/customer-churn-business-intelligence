from pathlib import Path
import json
import joblib
import pandas as pd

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

# Load trained model
model = joblib.load(MODEL_PATH)

# Load feature configuration
with open(
    METADATA_PATH,
    encoding="utf-8"
) as file:
    metadata = json.load(file)

features = metadata["input_features"]

# Load customer data
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("CUSTOMER CHURN PREDICTION")
print("=" * 50)

customer_id = input(
    "Enter Customer ID: "
).strip()

customer = df[
    df["customer_id"] == customer_id
]

if customer.empty:

    print("Customer ID not found.")

else:

    X = customer[features]

    prediction = int(model.predict(X)[0])

    probability = float(
        model.predict_proba(X)[0, 1]
    )

    if probability > 0.60:
        risk = "High"
    elif probability > 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    print("\n--- CUSTOMER DETAILS ---")
    print(f"Customer ID: {customer_id}")
    print(f"Contract: {customer['contract'].iloc[0]}")
    print(f"Tenure: {customer['tenure'].iloc[0]} months")

    print(
        f"Monthly Charges: "
        f"${customer['monthly_charges'].iloc[0]:.2f}"
    )

    print("\n--- MODEL PREDICTION ---")
    print(f"Model: {metadata['model_name']}")

    print(
        "Predicted Status:",
        "Churned" if prediction == 1 else "Retained"
    )

    print(f"Churn Score: {probability:.2%}")
    print(f"Prediction Band: {risk}")

print("=" * 50)