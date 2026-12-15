-- ============================================================================
-- Customer Intelligence & Causal Decision Engine
-- Relational Database Schema (PostgreSQL / SQLite Compatible)
-- ============================================================================

DROP TABLE IF EXISTS campaign_outcomes;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS treatment_arms;

-- 1. Lookup table for randomized experimental arms
CREATE TABLE treatment_arms (
    arm_id INTEGER PRIMARY KEY,
    segment_name VARCHAR(32) NOT NULL UNIQUE,
    is_treatment INTEGER NOT NULL CHECK (is_treatment IN (0, 1)),
    description VARCHAR(255)
);

-- 2. Pre-treatment customer covariates (strictly isolated from post-treatment outcomes)
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    recency INTEGER NOT NULL CHECK (recency BETWEEN 1 AND 12),
    history_segment VARCHAR(32) NOT NULL,
    history NUMERIC(10, 2) NOT NULL CHECK (history >= 0),
    mens INTEGER NOT NULL CHECK (mens IN (0, 1)),
    womens INTEGER NOT NULL CHECK (womens IN (0, 1)),
    zip_code VARCHAR(16) NOT NULL CHECK (zip_code IN ('Urban', 'Surburban', 'Rural')),
    newbie INTEGER NOT NULL CHECK (newbie IN (0, 1)),
    channel VARCHAR(16) NOT NULL CHECK (channel IN ('Web', 'Phone', 'Multichannel'))
);

-- 3. Experimental assignment and 2-week post-campaign outcomes
CREATE TABLE campaign_outcomes (
    customer_id INTEGER PRIMARY KEY,
    arm_id INTEGER NOT NULL,
    visit INTEGER NOT NULL CHECK (visit IN (0, 1)),
    conversion INTEGER NOT NULL CHECK (conversion IN (0, 1)),
    spend NUMERIC(10, 2) NOT NULL CHECK (spend >= 0),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (arm_id) REFERENCES treatment_arms(arm_id),
    -- Funnel integrity constraints
    CHECK (conversion = 0 OR visit = 1),
    CHECK ((conversion = 1 AND spend > 0) OR (conversion = 0 AND spend = 0))
);

CREATE INDEX idx_outcomes_arm ON campaign_outcomes(arm_id);
CREATE INDEX idx_customers_channel ON customers(channel);
CREATE INDEX idx_customers_zip ON customers(zip_code);
