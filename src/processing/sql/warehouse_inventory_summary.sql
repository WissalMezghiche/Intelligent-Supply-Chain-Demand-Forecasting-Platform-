SELECT
    w.warehouse_id,
    ANY_VALUE(w.warehouse_name) AS warehouse_name,
    ANY_VALUE(w.country) AS country,
    ANY_VALUE(w.city) AS city,
    ANY_VALUE(w.capacity) AS capacity,
    COUNT(i.product_id) AS sku_count,
    SUM(i.current_stock) AS total_current_stock,
    SUM(i.available_stock) AS total_available_stock,
    SUM(i.reserved_stock) AS total_reserved_stock,
    SUM(i.current_stock * p.unit_cost) AS inventory_value
FROM inventory i
JOIN warehouses w ON i.warehouse_id = w.warehouse_id
JOIN products p ON i.product_id = p.product_id
GROUP BY w.warehouse_id
