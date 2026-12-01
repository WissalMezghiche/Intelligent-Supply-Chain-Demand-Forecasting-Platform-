SELECT
    s.item_id,
    s.dept_id,
    s.cat_id,
    s.store_id,
    s.state_id,
    CAST(s.date AS DATE) AS date,
    s.sales,
    c.weekday,
    c.wday,
    c.month,
    c.year,
    c.event_name,
    c.event_type,
    p.sell_price,
    s.sales * p.sell_price AS revenue,
    s.data_origin
FROM sales s
LEFT JOIN calendar c ON CAST(s.date AS DATE) = CAST(c.date AS DATE)
LEFT JOIN prices p
    ON s.item_id = p.item_id
   AND s.store_id = p.store_id
   AND CAST(s.date AS DATE) = CAST(p.date AS DATE)
