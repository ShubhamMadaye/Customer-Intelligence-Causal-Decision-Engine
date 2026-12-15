-- ============================================================================
-- Customer Intelligence & Causal Decision Engine
-- Analytical SQL Queries (CTEs, Window Functions, Joins, Conditional Rollups)
-- ============================================================================

-- 1. Experimental Arm Performance & Lift Summary (CTE + JOIN + Conditional Aggregation)
WITH arm_metrics AS (
    SELECT
        t.arm_id,
        t.segment_name,
        t.is_treatment,
        COUNT(o.customer_id) AS n_customers,
        SUM(o.visit) AS total_visits,
        SUM(o.conversion) AS total_conversions,
        SUM(o.spend) AS total_spend,
        AVG(CAST(o.visit AS FLOAT)) AS visit_rate,
        AVG(CAST(o.conversion AS FLOAT)) AS conversion_rate,
        AVG(o.spend) AS avg_spend_per_customer,
        CASE
            WHEN SUM(o.conversion) > 0 THEN SUM(o.spend) / SUM(o.conversion)
            ELSE 0.0
        END AS avg_spend_per_converter
    FROM campaign_outcomes o
    JOIN treatment_arms t ON o.arm_id = t.arm_id
    GROUP BY t.arm_id, t.segment_name, t.is_treatment
),
control_baseline AS (
    SELECT
        visit_rate AS ctrl_visit_rate,
        conversion_rate AS ctrl_conv_rate,
        avg_spend_per_customer AS ctrl_avg_spend
    FROM arm_metrics
    WHERE segment_name = 'No E-Mail'
)
SELECT
    a.segment_name,
    a.n_customers,
    a.total_visits,
    ROUND(a.visit_rate * 100.0, 4) AS visit_rate_pct,
    a.total_conversions,
    ROUND(a.conversion_rate * 100.0, 4) AS conversion_rate_pct,
    ROUND((a.conversion_rate - c.ctrl_conv_rate) * 100.0, 4) AS abs_conv_lift_pct,
    ROUND(a.total_spend, 2) AS total_spend,
    ROUND(a.avg_spend_per_customer, 4) AS avg_spend,
    ROUND(a.avg_spend_per_customer - c.ctrl_avg_spend, 4) AS abs_spend_lift,
    ROUND(a.avg_spend_per_converter, 2) AS avg_order_value
FROM arm_metrics a
CROSS JOIN control_baseline c
ORDER BY a.arm_id;

-- 2. Customer-Level RFM-Style Quartile Scoring & Ranking (Window Functions: NTILE, DENSE_RANK)
WITH customer_rfm AS (
    SELECT
        c.customer_id,
        c.recency,
        c.history,
        c.channel,
        c.zip_code,
        t.segment_name,
        o.visit,
        o.conversion,
        o.spend,
        -- Lower recency (more recent) gets higher score (4 = most recent)
        NTILE(4) OVER (ORDER BY c.recency DESC) AS recency_quartile,
        -- Higher historical spend gets higher score (4 = top spenders)
        NTILE(4) OVER (ORDER BY c.history ASC) AS monetary_quartile,
        DENSE_RANK() OVER (PARTITION BY c.channel ORDER BY c.history DESC) AS channel_spend_rank
    FROM customers c
    JOIN campaign_outcomes o ON c.customer_id = o.customer_id
    JOIN treatment_arms t ON o.arm_id = t.arm_id
)
SELECT
    recency_quartile,
    monetary_quartile,
    segment_name,
    COUNT(*) AS n_customers,
    ROUND(AVG(CAST(conversion AS FLOAT)) * 100.0, 4) AS conversion_rate_pct,
    ROUND(AVG(spend), 4) AS avg_spend
FROM customer_rfm
GROUP BY recency_quartile, monetary_quartile, segment_name
ORDER BY monetary_quartile DESC, recency_quartile DESC, segment_name;

-- 3. Merchandising Affinity x Treatment Interaction Analysis
SELECT
    CASE
        WHEN c.mens = 1 AND c.womens = 1 THEN 'Both Mens & Womens'
        WHEN c.mens = 1 THEN 'Mens Only'
        WHEN c.womens = 1 THEN 'Womens Only'
        ELSE 'Neither'
    END AS prior_category_affinity,
    t.segment_name,
    COUNT(*) AS n_customers,
    ROUND(AVG(CAST(o.visit AS FLOAT)) * 100.0, 2) AS visit_rate_pct,
    ROUND(AVG(CAST(o.conversion AS FLOAT)) * 100.0, 3) AS conv_rate_pct,
    ROUND(AVG(o.spend), 4) AS avg_spend
FROM customers c
JOIN campaign_outcomes o ON c.customer_id = o.customer_id
JOIN treatment_arms t ON o.arm_id = t.arm_id
GROUP BY prior_category_affinity, t.segment_name
ORDER BY prior_category_affinity, t.segment_name;
