USE customer_churn_analytics;


-- VIEW 1: EXECUTIVE KPIs

CREATE OR REPLACE VIEW vw_executive_kpis AS

SELECT
    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    COUNT(*) - SUM(churn_flag)
        AS retained_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND((1 - AVG(churn_flag)) * 100, 2)
        AS retention_rate,

    ROUND(SUM(monthly_charges), 2)
        AS total_monthly_charges,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges,

    ROUND(SUM(retained_monthly_charges), 2)
        AS retained_customer_charges,

    ROUND(AVG(tenure), 2)
        AS average_tenure

FROM customers;


-- VIEW 2: CONTRACT PERFORMANCE

CREATE OR REPLACE VIEW vw_contract_analysis AS

SELECT
    contract,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(SUM(monthly_charges), 2)
        AS total_monthly_charges,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges

FROM customers
GROUP BY contract;


-- VIEW 3: TENURE ANALYSIS

CREATE OR REPLACE VIEW vw_tenure_analysis AS

SELECT
    tenure_group,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges

FROM customers
GROUP BY tenure_group;


-- VIEW 4: INTERNET SERVICE ANALYSIS

CREATE OR REPLACE VIEW vw_internet_analysis AS

SELECT
    internet_service,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge

FROM customers
GROUP BY internet_service;


-- VIEW 5: PAYMENT METHOD ANALYSIS

CREATE OR REPLACE VIEW vw_payment_analysis AS

SELECT
    payment_method,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate

FROM customers
GROUP BY payment_method;


-- VERIFY CREATED VIEWS

SHOW FULL TABLES
WHERE Table_type = 'VIEW';