SELECT
    item_id,
    ANY_VALUE(dept_id) AS dept_id,
    ANY_VALUE(cat_id) AS cat_id,
    store_id,
    COUNT(*) AS n_days,
    SUM(sales) AS total_sales,
    AVG(sales) AS avg_daily_sales,
    STDDEV_SAMP(sales) AS std_daily_sales,
    MIN(date) AS first_date,
    MAX(date) AS last_date,
    SUM(revenue) AS total_revenue
FROM daily_sales
GROUP BY item_id, store_id
