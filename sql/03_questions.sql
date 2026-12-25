-- Zippto Night Owl: All 12 Business Questions (DuckDB SQL)
-- Follows exact definitions in questions.md:
--   * Night        = 00:00-03:59 IST (is_night = TRUE)
--   * Day          = all other hours (is_night = FALSE)
--   * Since launch = created_at >= 2026-09-28 00:00:00 IST (since_launch = TRUE)
--   * Costs        = cost_sheet.json and cost_rider_by_hour.csv
--   * Night store cost = INR 2,300 per night-enabled store per night since launch,
--                        INCLUDING store-nights with zero orders.

CREATE OR REPLACE TEMP VIEW params AS
SELECT
    gross_margin_on_goods AS gm_rate,
    packaging_cost_per_order AS packaging_cost,
    night_store_cost_per_store_per_night_inr AS night_store_fixed_cost,
    DATE '2026-09-28' AS launch_date
FROM read_json_auto('cost_sheet.json');

CREATE OR REPLACE TEMP VIEW raw_orders AS
SELECT * FROM read_csv_auto('orders.csv');

CREATE OR REPLACE TEMP VIEW clean_orders AS
SELECT * FROM read_parquet('data/orders_with_margin.parquet');

CREATE OR REPLACE TEMP VIEW stores AS
SELECT store_id, city, night_enabled FROM read_csv_auto('stores.csv');

CREATE OR REPLACE TEMP VIEW experiment_assignment AS
SELECT customer_id, experiment_group, assigned_at
FROM read_csv_auto('experiment_assignment.csv');

CREATE OR REPLACE TEMP VIEW store_night_grid AS
SELECT
    s.store_id,
    s.city,
    CAST(t.dt AS DATE) AS order_dt,
    COALESCE(n.store_night_orders, 0) AS store_night_orders,
    p.night_store_fixed_cost
FROM stores AS s
CROSS JOIN generate_series(
    (SELECT launch_date FROM params),
    (SELECT MAX(CAST(order_date AS DATE)) FROM clean_orders WHERE since_launch),
    INTERVAL 1 DAY
) AS t(dt)
CROSS JOIN params AS p
LEFT JOIN (
    SELECT
        store_id,
        CAST(order_date AS DATE) AS order_dt,
        COUNT(*) AS store_night_orders
    FROM clean_orders
    WHERE since_launch AND is_night AND night_enabled
    GROUP BY store_id, CAST(order_date AS DATE)
) AS n
    ON s.store_id = n.store_id
    AND CAST(t.dt AS DATE) = n.order_dt
WHERE s.night_enabled = TRUE;

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders
FROM clean_orders;

-- Q2: What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    RANK() OVER (ORDER BY SUM(gmv - refund_gmv) DESC) AS city_rank,
    city,
    ROUND(SUM(gmv - refund_gmv), 2) AS net_gmv
FROM clean_orders
WHERE since_launch
GROUP BY city
ORDER BY net_gmv DESC;

-- Q3: What share of orders since launch are night orders (%)?
SELECT
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders_since_launch,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_order_share_pct
FROM clean_orders
WHERE since_launch;

-- Q4: What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS avg_order_value_gmv
FROM clean_orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q5: What is the on-time % (delivered within the promised minutes) for night and for day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    SUM(CASE WHEN on_time THEN 1 ELSE 0 END) AS on_time_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * SUM(CASE WHEN on_time THEN 1 ELSE 0 END) / COUNT(*), 2) AS on_time_pct
FROM clean_orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q6: Contribution margin per order for night and day orders since launch (incl. zero-order store-nights)
WITH night_cost AS (
    SELECT
        COUNT(*) AS total_store_nights,
        SUM(CASE WHEN store_night_orders = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
        SUM(night_store_fixed_cost) AS total_night_store_cost
    FROM store_night_grid
)
SELECT
    CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS orders,
    ROUND(AVG(o.net_revenue), 2) AS avg_net_revenue,
    ROUND(AVG(o.rider_cost), 2) AS avg_rider_cost,
    ROUND(AVG(o.packaging_cost), 2) AS avg_packaging_cost,
    ROUND(CASE WHEN o.is_night THEN nc.total_night_store_cost / COUNT(*) ELSE 0.0 END, 2) AS night_store_cost_per_order,
    ROUND(
        (SUM(o.cm_before_night_store) - CASE WHEN o.is_night THEN nc.total_night_store_cost ELSE 0.0 END)
        / COUNT(*),
        2
    ) AS cm_per_order
FROM clean_orders AS o
CROSS JOIN night_cost AS nc
WHERE o.since_launch
GROUP BY o.is_night, nc.total_night_store_cost
ORDER BY o.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_night_cost AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        SUM(CASE WHEN store_night_orders = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
        SUM(night_store_fixed_cost) AS city_night_store_cost
    FROM store_night_grid
    GROUP BY city
)
SELECT
    o.city,
    COUNT(*) AS night_orders,
    cnc.store_nights,
    cnc.zero_order_store_nights,
    ROUND(
        (SUM(o.cm_before_night_store) - cnc.city_night_store_cost) / COUNT(*),
        2
    ) AS night_cm_per_order
FROM clean_orders AS o
JOIN city_night_cost AS cnc
    ON o.city = cnc.city
WHERE o.since_launch AND o.is_night
GROUP BY o.city, cnc.store_nights, cnc.zero_order_store_nights, cnc.city_night_store_cost
ORDER BY night_cm_per_order ASC;

-- Q8: Night repeat rate (% of customers with >=1 night order since launch who placed >=2)
WITH cust_night AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders
    FROM clean_orders
    WHERE since_launch AND is_night
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS customers_with_1plus_night,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS customers_with_2plus_night,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and for day orders since launch
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    ROUND(SUM(refund_gmv), 2) AS total_refund_gmv,
    ROUND(SUM(gmv), 2) AS total_gmv,
    ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct
FROM clean_orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q10: How many duplicate order rows did you remove?
SELECT
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_rows_removed
FROM raw_orders;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE source_system = 'legacy_pos'
  AND created_at LIKE '%Z';

-- Q12: Experiment: night orders per assigned user (free_delivery vs control) since launch and % lift
WITH user_night AS (
    SELECT
        ea.customer_id,
        ea.experiment_group,
        COALESCE(o.night_orders, 0) AS night_orders
    FROM experiment_assignment AS ea
    LEFT JOIN (
        SELECT customer_id, COUNT(*) AS night_orders
        FROM clean_orders
        WHERE since_launch AND is_night
        GROUP BY customer_id
    ) AS o
        ON ea.customer_id = o.customer_id
),
group_stats AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        AVG(night_orders) AS night_orders_per_user
    FROM user_night
    GROUP BY experiment_group
)
SELECT
    g_fd.night_orders_per_user AS free_delivery_orders_per_user,
    g_ctrl.night_orders_per_user AS control_orders_per_user,
    g_fd.assigned_users AS free_delivery_users,
    g_ctrl.assigned_users AS control_users,
    ROUND(
        100.0 * (g_fd.night_orders_per_user - g_ctrl.night_orders_per_user)
        / g_ctrl.night_orders_per_user,
        2
    ) AS lift_pct
FROM group_stats AS g_fd
CROSS JOIN group_stats AS g_ctrl
WHERE g_fd.experiment_group = 'free_delivery'
  AND g_ctrl.experiment_group = 'control';
