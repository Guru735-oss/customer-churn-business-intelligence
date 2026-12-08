-- =====================================================
-- CUSTOMER CHURN AND BUSINESS INTELLIGENCE ANALYSIS
-- Database: MySQL 8.0
-- =====================================================

USE customer_churn_analytics;


-- =====================================================
-- QUERY 1: OVERALL BUSINESS KPIs
-- =====================================================

SELECT
    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    SUM(CASE
        WHEN churn_flag = 0 THEN 1
        ELSE 0
    END) AS retained_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND((1 - AVG(churn_flag)) * 100, 2)
        AS retention_rate,

    ROUND(AVG(tenure), 2)
        AS average_tenure,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge

FROM customers;


-- =====================================================
-- QUERY 2: CUSTOMER STATUS DISTRIBUTION
-- =====================================================

SELECT
    customer_status,
    COUNT(*) AS customer_count,

    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM customers),
        2
    ) AS percentage

FROM customers
GROUP BY customer_status
ORDER BY customer_count DESC;


-- =====================================================
-- QUERY 3: CHURN BY CONTRACT TYPE
-- =====================================================

SELECT
    contract,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    COUNT(*) - SUM(churn_flag)
        AS retained_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate

FROM customers
GROUP BY contract
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 4: CHURN BY INTERNET SERVICE
-- =====================================================

SELECT
    internet_service,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge

FROM customers
GROUP BY internet_service
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 5: CHURN BY PAYMENT METHOD
-- =====================================================

SELECT
    payment_method,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate

FROM customers
GROUP BY payment_method
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 6: CHURN BY CUSTOMER TENURE
-- =====================================================

SELECT
    tenure_group,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges

FROM customers
GROUP BY tenure_group

ORDER BY FIELD(
    tenure_group,
    '0-12 Months',
    '13-24 Months',
    '25-48 Months',
    '49+ Months'
);


-- =====================================================
-- QUERY 7: OVERALL REVENUE ANALYSIS
-- =====================================================

SELECT
    ROUND(SUM(monthly_charges), 2)
        AS total_monthly_charges,

    ROUND(SUM(retained_monthly_charges), 2)
        AS retained_customer_charges,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges,

    ROUND(
        SUM(churned_monthly_charges) * 100.0 /
        NULLIF(SUM(monthly_charges), 0),
        2
    ) AS churned_revenue_share_pct,

    ROUND(SUM(total_charges), 2)
        AS cumulative_customer_charges

FROM customers;


-- =====================================================
-- QUERY 8: REVENUE ANALYSIS BY CONTRACT
-- =====================================================

SELECT
    contract,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(SUM(monthly_charges), 2)
        AS total_monthly_charges,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges,

    ROUND(
        SUM(churned_monthly_charges) * 100.0 /
        NULLIF(SUM(monthly_charges), 0),
        2
    ) AS churned_revenue_share_pct

FROM customers
GROUP BY contract
ORDER BY churned_customer_charges DESC;


-- =====================================================
-- QUERY 9: CUSTOMER SPENDING SEGMENT ANALYSIS
-- =====================================================

SELECT
    monthly_charge_group,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge,

    ROUND(SUM(churned_monthly_charges), 2)
        AS churned_customer_charges

FROM customers
GROUP BY monthly_charge_group
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 10: CUSTOMER DEMOGRAPHIC ANALYSIS
-- =====================================================

SELECT
    gender,
    senior_citizen_label,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate

FROM customers
GROUP BY gender, senior_citizen_label
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 11: TECHNICAL SUPPORT AND CHURN
-- =====================================================

SELECT
    tech_support,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge

FROM customers
GROUP BY tech_support
ORDER BY churn_rate DESC;


-- =====================================================
-- QUERY 12: SERVICE SUBSCRIPTION ANALYSIS
-- =====================================================

SELECT
    service_count,

    COUNT(*) AS total_customers,

    SUM(churn_flag) AS churned_customers,

    ROUND(AVG(churn_flag) * 100, 2)
        AS churn_rate,

    ROUND(AVG(monthly_charges), 2)
        AS average_monthly_charge

FROM customers
GROUP BY service_count
ORDER BY service_count;


-- =====================================================
-- QUERY 13: SEGMENT RANKING USING CTE AND WINDOW FUNCTION
-- =====================================================

WITH segment_summary AS (

    SELECT
        contract,
        internet_service,

        COUNT(*) AS total_customers,

        SUM(churn_flag) AS churned_customers,

        AVG(churn_flag) * 100
            AS churn_rate,

        SUM(churned_monthly_charges)
            AS churned_customer_charges

    FROM customers

    GROUP BY contract, internet_service

    HAVING COUNT(*) >= 50

)

SELECT
    contract,
    internet_service,
    total_customers,
    churned_customers,

    ROUND(churn_rate, 2) AS churn_rate,

    ROUND(churned_customer_charges, 2)
        AS churned_customer_charges,

    DENSE_RANK() OVER (
        ORDER BY churn_rate DESC
    ) AS churn_rank

FROM segment_summary

ORDER BY churn_rank;


-- =====================================================
-- QUERY 14: RULE-BASED RETENTION PRIORITIZATION
-- =====================================================

WITH customer_risk AS (

    SELECT
        customer_id,
        tenure,
        contract,
        internet_service,
        tech_support,
        monthly_charges,

        (
            CASE
                WHEN contract = 'Month-to-month'
                THEN 2 ELSE 0
            END

            +

            CASE
                WHEN tenure <= 12
                THEN 2 ELSE 0
            END

            +

            CASE
                WHEN tech_support = 'No'
                THEN 1 ELSE 0
            END

            +

            CASE
                WHEN internet_service = 'Fiber optic'
                THEN 1 ELSE 0
            END

        ) AS risk_score

    FROM customers

    WHERE churn_flag = 0

),

risk_classification AS (

    SELECT
        *,

        CASE
            WHEN risk_score >= 5 THEN 'High'
            WHEN risk_score >= 3 THEN 'Medium'
            ELSE 'Low'
        END AS risk_category

    FROM customer_risk

)

SELECT
    risk_category,

    COUNT(*) AS customer_count,

    ROUND(SUM(monthly_charges), 2)
        AS monthly_charges,

    ROUND(AVG(risk_score), 2)
        AS average_risk_score

FROM risk_classification

GROUP BY risk_category

ORDER BY FIELD(
    risk_category,
    'High',
    'Medium',
    'Low'
);


-- =====================================================
-- QUERY 15: DATA QUALITY AND INTEGRITY SUMMARY
-- =====================================================

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT customer_id)
        AS unique_customers,

    COUNT(*) - COUNT(DISTINCT customer_id)
        AS duplicate_customer_ids,

    SUM(total_charges_imputed)
        AS imputed_total_charges,

    SUM(CASE
        WHEN monthly_charges < 0 THEN 1
        ELSE 0
    END) AS invalid_monthly_charges,

    SUM(CASE
        WHEN tenure < 0 THEN 1
        ELSE 0
    END) AS invalid_tenure,

    SUM(CASE
        WHEN churn_flag NOT IN (0, 1) THEN 1
        ELSE 0
    END) AS invalid_churn_flags,

    ROUND(
        SUM(monthly_charges)
        - SUM(churned_monthly_charges)
        - SUM(retained_monthly_charges),
        2
    ) AS revenue_reconciliation_difference

FROM customers;


-- =====================================================
-- END OF BUSINESS ANALYTICS
-- =====================================================