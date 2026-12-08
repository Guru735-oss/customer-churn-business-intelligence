# Customer Churn and Business Intelligence Analysis

An end-to-end data analytics and machine learning project
designed to analyze customer churn, identify retention
opportunities, and support data-driven business decisions.

## Project Overview

This project integrates Python, MySQL, Power BI, and
machine learning to transform raw telecommunications
customer data into actionable business insights.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- MySQL
- SQLAlchemy
- Microsoft Power BI
- Scikit-learn
- Pytest
- Git and GitHub

## Project Architecture

```mermaid
flowchart TD
    A[Raw Telco Customer Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Transformation]
    C --> D[Processed Customer Dataset]
    D --> E[MySQL Database]
    E --> F[SQL Business Analytics]
    F --> G[Power BI Dashboards]
    D --> H[Machine Learning Pipeline]
    H --> I[Model Evaluation]
    I --> J[Customer Churn Prediction]
    D --> K[Automated Testing]
    J --> K
    K --> L[Execution Logs]
```

## Key Project Highlights

- Processed 7,043 customer records.
- Transformed 21 original columns into 30 columns.
- Corrected 11 missing total charge values.
- Achieved zero missing values after preprocessing.
- Developed 15 SQL business analytics queries.
- Created five reusable SQL views.
- Built three interactive Power BI dashboard pages.
- Compared three machine learning algorithms.
- Successfully executed 32 automated tests.
- Automated six pipeline stages with execution logging.

## Business KPIs

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Churn Rate | 26.54% |
| Retention Rate | 73.46% |
| Total Monthly Charges | $456,116.60 |
| Churned Customer Charges | $139,130.85 |
| Average Monthly Charge | $64.76 |
| Average Customer Tenure | 32.37 months |

## Key Business Insights

- Month-to-month customers recorded a churn rate
  of 42.71%, compared with 2.83% for two-year contracts.
- Customers with tenure of 0–12 months recorded
  the highest tenure-group churn rate of 47.44%.
- Fiber optic customers recorded a churn rate of 41.89%.
- Electronic check users recorded a churn rate of 45.29%.
- Customers without technical support recorded a
  churn rate of 41.64%.

These findings represent observed associations
rather than proven causal relationships.

## Power BI Dashboards

### Executive Overview

![Executive Overview](screenshots/executive_overview.png)

### Customer Analysis

![Customer Analysis](screenshots/customer_analysis.png)

### Retention Insights

![Retention Insights](screenshots/retention_insights.png)

## Machine Learning

The following classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

The models were compared using five-fold stratified
cross-validation, with ROC-AUC as the selection metric.

The selected model was evaluated on a separate
20% held-out test dataset.

### Model Evaluation

![Model Comparison](reports/machine_learning/01_model_comparison.png)

![Confusion Matrix](reports/machine_learning/02_confusion_matrix.png)

![ROC Curve](reports/machine_learning/03_roc_curve.png)

![Feature Importance](reports/machine_learning/04_feature_importance.png)

## Automated Testing

The project includes 32 automated tests:

| Test Category | Tests |
|---|---:|
| Data Quality | 10 |
| Business Logic | 10 |
| Machine Learning | 12 |
| Total | 32 |

## Pipeline Automation

The centralized pipeline performs:

1. Exploratory data analysis
2. Data cleaning and transformation
3. MySQL connection verification
4. MySQL data loading
5. Machine learning model training
6. Automated testing

Execution logs are generated for monitoring
and troubleshooting.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Guru735-oss/customer-churn-business-intelligence.git
cd customer-churn-business-intelligence
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the IBM Telco Customer Churn dataset
and place it at:

data/raw/telco_customer_churn.csv

Create the MySQL database and tables using
sql/create_tables.sql.

Copy .env.example to .env and configure
your local MySQL credentials.

## Run the Project

Execute the complete automated pipeline:

```bash
python run_pipeline.py
```

Create the analytical SQL views using
sql/create_views.sql.

Run automated tests:

```bash
python -m pytest tests/ -v
```

Run customer churn prediction:

```bash
python src/predict_churn.py
```

Open the Power BI dashboard, configure the
local MySQL connection, and refresh the data.

## Project Limitations

- The dataset represents a historical customer snapshot.
- Churn scores are not calibrated future probabilities.
- Retention risk bands use illustrative thresholds.
- Business findings do not establish causality.
- Power BI Desktop refresh is performed manually.

## Dataset

IBM Telco Customer Churn sample dataset,
used for educational and analytical purposes.

## Author

Gurukiran Suresh Jambagi

B.E. Artificial Intelligence and Machine Learning

GitHub: https://github.com/Guru735-oss