SELECT
    po.supplier_id,
    ANY_VALUE(s.supplier_name) AS supplier_name,
    ANY_VALUE(s.country) AS country,
    ANY_VALUE(s.average_lead_time_days) AS average_lead_time_days,
    ANY_VALUE(s.reliability_score) AS reliability_score,
    COUNT(*) AS purchase_order_count,
    SUM(po.order_quantity) AS total_order_quantity,
    AVG(po.unit_cost) AS average_unit_cost,
    SUM(po.order_quantity * po.unit_cost) AS total_procurement_cost,
    AVG(
        CASE
            WHEN po.actual_delivery_date IS NULL THEN NULL
            ELSE date_diff('day', CAST(po.order_date AS DATE), CAST(po.actual_delivery_date AS DATE))
        END
    ) AS average_delivery_days,
    AVG(
        CASE
            WHEN po.actual_delivery_date IS NULL THEN NULL
            ELSE date_diff('day', CAST(po.expected_delivery_date AS DATE), CAST(po.actual_delivery_date AS DATE))
        END
    ) AS average_delay_days,
    AVG(
        CASE
            WHEN po.actual_delivery_date IS NULL THEN NULL
            WHEN CAST(po.actual_delivery_date AS DATE) <= CAST(po.expected_delivery_date AS DATE) THEN 1.0
            ELSE 0.0
        END
    ) AS on_time_delivery_rate
FROM purchase_orders po
LEFT JOIN suppliers s ON po.supplier_id = s.supplier_id
GROUP BY po.supplier_id
