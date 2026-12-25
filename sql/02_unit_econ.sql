-- Zippto Night Owl: Unit Economics & Contribution Margin (DuckDB SQL)
-- Reads: data/clean_orders.parquet, stores.csv, cost_rider_by_hour.csv, cost_sheet.json
-- Exact cost_sheet.json rules:
--   Net revenue       = 0.22 * (gmv - discount) + delivery_fee
--   Packaging cost    = 7.00 per order
--   Rider cost        = joined from cost_rider_by_hour.csv on IST hour
--   Night store cost  = 2,300.00 per night-enabled store per night (00:00-03:59 IST)
--                       since launch (2026-09-28), INCLUDING store-nights with zero orders.

CREATE OR REPLACE TEMP VIEW params AS
SELECT
    gross_margin_on_goods AS gm_rate,
    packaging_cost_per_order AS packaging_cost,
    night_store_cost_per_store_per_night_inr AS night_store_fixed_cost,
    DATE '2026-09-28' AS launch_date
FROM read_json_auto('cost_sheet.json');

CREATE OR REPLACE TEMP VIEW stores AS
SELECT store_id, city, night_enabled
FROM read_csv_auto('stores.csv');

CREATE OR REPLACE TEMP VIEW rider_rates AS
SELECT hour, rider_cost_per_order AS rider_cost
FROM read_csv_auto('cost_rider_by_hour.csv');

CREATE OR REPLACE TEMP VIEW base_orders AS
SELECT
    o.*,
    CAST(o.order_date AS DATE) AS order_dt,
    s.night_enabled,
    p.gm_rate,
    p.packaging_cost,
    p.night_store_fixed_cost,
    r.rider_cost,
    p.gm_rate * (o.gmv - o.discount) AS gross_margin_rev,
    p.gm_rate * (o.gmv - o.discount) + o.delivery_fee AS net_revenue,
    (p.gm_rate * (o.gmv - o.discount) + o.delivery_fee)
        - r.rider_cost - p.packaging_cost AS cm_before_night_store,
    CASE
        WHEN o.hour BETWEEN 0 AND 3 THEN '00:00-03:59 (Night)'
        WHEN o.hour BETWEEN 4 AND 5 THEN '04:00-05:59 (Early)'
        WHEN o.hour BETWEEN 6 AND 11 THEN '06:00-11:59 (Morning)'
        WHEN o.hour BETWEEN 12 AND 16 THEN '12:00-16:59 (Afternoon)'
        WHEN o.hour BETWEEN 17 AND 21 THEN '17:00-21:59 (Evening)'
        ELSE '22:00-23:59 (Late Evening)'
    END AS hour_band
FROM read_parquet('data/clean_orders.parquet') AS o
CROSS JOIN params AS p
LEFT JOIN stores AS s
    ON o.store_id = s.store_id
LEFT JOIN rider_rates AS r
    ON o.hour = r.hour;

-- Full (night-enabled store x night date) grid since launch, including zero-order store-nights
CREATE OR REPLACE TEMP VIEW date_spine AS
SELECT CAST(t.dt AS DATE) AS order_dt
FROM generate_series(
    (SELECT launch_date FROM params),
    (SELECT MAX(order_dt) FROM base_orders WHERE since_launch),
    INTERVAL 1 DAY
) AS t(dt);

CREATE OR REPLACE TEMP VIEW night_order_counts AS
SELECT
    store_id,
    order_dt,
    COUNT(*) AS store_night_orders
FROM base_orders
WHERE since_launch AND is_night AND night_enabled
GROUP BY store_id, order_dt;

CREATE OR REPLACE TEMP VIEW store_night_grid AS
SELECT
    s.store_id,
    s.city,
    d.order_dt,
    COALESCE(c.store_night_orders, 0) AS store_night_orders,
    p.night_store_fixed_cost AS night_store_cost_total
FROM stores AS s
CROSS JOIN date_spine AS d
CROSS JOIN params AS p
LEFT JOIN night_order_counts AS c
    ON s.store_id = c.store_id
    AND d.order_dt = c.order_dt
WHERE s.night_enabled = TRUE;

-- Order-level enriched dataset (matches data/orders_with_margin.parquet)
CREATE OR REPLACE TEMP VIEW orders_with_margin AS
SELECT
    b.* EXCLUDE (gm_rate, night_store_fixed_cost),
    CASE
        WHEN b.since_launch AND b.is_night AND b.night_enabled
            THEN COALESCE(g.store_night_orders, 0)
        ELSE 0
    END AS store_night_orders,
    CASE
        WHEN b.since_launch AND b.is_night AND b.night_enabled
             AND g.store_night_orders > 0
            THEN b.night_store_fixed_cost / g.store_night_orders
        ELSE 0.0
    END AS night_store_cost,
    b.cm_before_night_store - CASE
        WHEN b.since_launch AND b.is_night AND b.night_enabled
             AND g.store_night_orders > 0
            THEN b.night_store_fixed_cost / g.store_night_orders
        ELSE 0.0
    END AS contribution_margin
FROM base_orders AS b
LEFT JOIN store_night_grid AS g
    ON b.store_id = g.store_id
    AND b.order_dt = g.order_dt;

CREATE OR REPLACE TEMP VIEW total_night_cost AS
SELECT
    COUNT(*) AS total_store_nights,
    SUM(CASE WHEN store_night_orders = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
    SUM(night_store_cost_total) AS total_night_store_cost
FROM store_night_grid;

-- 1. Night vs Day CM/order bridge since launch (incl. zero-order store-nights)
SELECT
    CASE WHEN o.is_night THEN 'Night (00:00-03:59 IST)' ELSE 'Day (Other Hours)' END AS daypart,
    COUNT(*) AS orders,
    ROUND(AVG(o.gmv), 2) AS avg_gmv,
    ROUND(AVG(o.discount), 2) AS avg_discount,
    ROUND(AVG(o.gross_margin_rev), 2) AS avg_gm_rev_22pct,
    ROUND(AVG(o.delivery_fee), 2) AS avg_delivery_fee,
    ROUND(AVG(o.net_revenue), 2) AS avg_net_revenue,
    ROUND(AVG(o.rider_cost), 2) AS avg_rider_cost,
    ROUND(AVG(o.packaging_cost), 2) AS avg_packaging_cost,
    ROUND(AVG(o.cm_before_night_store), 2) AS cm_before_night_store,
    ROUND(
        CASE WHEN o.is_night THEN t.total_night_store_cost / COUNT(*) ELSE 0.0 END,
        2
    ) AS night_store_cost_per_order,
    ROUND(
        (SUM(o.cm_before_night_store) - CASE WHEN o.is_night THEN t.total_night_store_cost ELSE 0.0 END)
        / COUNT(*),
        2
    ) AS cm_per_order
FROM orders_with_margin AS o
CROSS JOIN total_night_cost AS t
WHERE o.since_launch
GROUP BY o.is_night, t.total_night_store_cost
ORDER BY o.is_night DESC;

-- 2a. Night & Day CM/order by city since launch (incl. zero-order store-nights)
WITH city_night_cost AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        SUM(CASE WHEN store_night_orders = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
        SUM(night_store_cost_total) AS city_night_store_cost
    FROM store_night_grid
    GROUP BY city
)
SELECT
    o.city,
    SUM(CASE WHEN o.is_night THEN 1 ELSE 0 END) AS night_orders,
    ROUND(AVG(CASE WHEN o.is_night THEN o.gmv END), 2) AS night_aov,
    ROUND(AVG(CASE WHEN o.is_night THEN o.cm_before_night_store END), 2) AS night_cm_before_store,
    ROUND(c.city_night_store_cost / NULLIF(SUM(CASE WHEN o.is_night THEN 1 ELSE 0 END), 0), 2) AS store_cost_per_night_order,
    ROUND(
        (SUM(CASE WHEN o.is_night THEN o.cm_before_night_store ELSE 0 END) - c.city_night_store_cost)
        / NULLIF(SUM(CASE WHEN o.is_night THEN 1 ELSE 0 END), 0),
        2
    ) AS night_cm_per_order,
    ROUND(AVG(CASE WHEN NOT o.is_night THEN o.cm_before_night_store END), 2) AS day_cm_per_order,
    ROUND(
        (SUM(o.cm_before_night_store) - c.city_night_store_cost) / COUNT(*),
        2
    ) AS overall_cm_per_order,
    c.zero_order_store_nights
FROM orders_with_margin AS o
JOIN city_night_cost AS c
    ON o.city = c.city
WHERE o.since_launch
GROUP BY o.city, c.city_night_store_cost, c.zero_order_store_nights
ORDER BY night_cm_per_order ASC;

-- 2b. CM/order by hour band since launch
SELECT
    o.hour_band,
    COUNT(*) AS orders,
    ROUND(AVG(o.gmv), 2) AS avg_gmv,
    ROUND(AVG(o.net_revenue), 2) AS avg_net_revenue,
    ROUND(AVG(o.rider_cost), 2) AS avg_rider_cost,
    ROUND(AVG(o.packaging_cost), 2) AS avg_packaging_cost,
    ROUND(
        CASE WHEN o.hour_band = '00:00-03:59 (Night)' THEN t.total_night_store_cost / COUNT(*) ELSE 0.0 END,
        2
    ) AS store_cost_per_order,
    ROUND(
        (SUM(o.cm_before_night_store) - CASE WHEN o.hour_band = '00:00-03:59 (Night)' THEN t.total_night_store_cost ELSE 0.0 END)
        / COUNT(*),
        2
    ) AS cm_per_order
FROM orders_with_margin AS o
CROSS JOIN total_night_cost AS t
WHERE o.since_launch
GROUP BY o.hour_band, t.total_night_store_cost
ORDER BY MIN(o.hour);

-- 3. Break-even orders per store-night required to cover INR 2,300
SELECT
    'ALL NIGHT STORES' AS scope,
    ROUND(AVG(o.cm_before_night_store), 2) AS cm_before_store_per_order,
    ROUND(COUNT(*) * 1.0 / MAX(t.total_store_nights), 2) AS actual_orders_per_store_night,
    ROUND(MAX(p.night_store_fixed_cost) / NULLIF(AVG(o.cm_before_night_store), 0), 2) AS breakeven_orders_per_store_night,
    CEIL(MAX(p.night_store_fixed_cost) / NULLIF(AVG(o.cm_before_night_store), 0)) AS breakeven_orders_ceil
FROM orders_with_margin AS o
CROSS JOIN total_night_cost AS t
CROSS JOIN params AS p
WHERE o.since_launch AND o.is_night
UNION ALL
SELECT
    o.city AS scope,
    ROUND(AVG(o.cm_before_night_store), 2) AS cm_before_store_per_order,
    ROUND(COUNT(*) * 1.0 / MAX(c.store_nights), 2) AS actual_orders_per_store_night,
    ROUND(MAX(p.night_store_fixed_cost) / NULLIF(AVG(o.cm_before_night_store), 0), 2) AS breakeven_orders_per_store_night,
    CEIL(MAX(p.night_store_fixed_cost) / NULLIF(AVG(o.cm_before_night_store), 0)) AS breakeven_orders_ceil
FROM orders_with_margin AS o
JOIN (
    SELECT city, COUNT(*) AS store_nights
    FROM store_night_grid
    GROUP BY city
) AS c
    ON o.city = c.city
CROSS JOIN params AS p
WHERE o.since_launch AND o.is_night
GROUP BY o.city;
