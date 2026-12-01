# Data dictionary

Sample mode creates every table with `src/ingestion/synthetic_generator.py` and seed 42. The company name Helios Retail Europe is fictional. Those rows are not M5 and not UCI.

M5 mode, when the official files are present, keeps M5 item and store identifiers on the sales extract. Costs, suppliers, warehouses, inventory and purchase orders are still a synthetic overlay. M5 store ids are not renamed to European cities.

## sales

| Column | Meaning |
| --- | --- |
| item_id | Product identifier. Equal to `product_id`. |
| dept_id | Department such as FOODS_1. |
| cat_id | FOODS, HOUSEHOLD or HOBBIES in the sample. |
| store_id | Selling location. |
| state_id | Country in the sample. M5 state when M5 is loaded. |
| date | Sales date. |
| sales | Units. Negative rows are removed. Missing days inside a series become zero and are counted in the quality report. |
| data_origin | `synthetic_sample` or `m5`. |

## calendar

`date`, `weekday`, `wday`, `month`, `year`, `event_name`, `event_type`. Sample events are a fixed retail calendar, not the M5 event file.

## prices

`item_id`, `store_id`, `date`, `sell_price`. Sample prices are simulated. M5 prices come from `sell_prices.csv` and are carried across the days of the Walmart week.

## products

`product_id`, `product_name`, `category`, `department`, `unit_cost`, `selling_price`, `minimum_order_quantity`, `active_status`. Unit cost and names are synthetic even if the sales extract is M5. Raw inventory does not use this cost as a fact from M5.

## warehouses

`warehouse_id`, `warehouse_name`, `country`, `city`, `capacity`, `storage_cost_per_unit`, `store_id`. One synthetic warehouse serves each store. This mapping is a modelling choice.

## suppliers

`supplier_id`, `supplier_name`, `country`, `average_lead_time_days`, `reliability_score`, `minimum_order_value`, `capacity_units`. All synthetic.

## product_suppliers

`product_id`, `supplier_id`, `is_primary`. A product has one primary supplier. Some have a second supplier. The link is synthetic.

## inventory

`inventory_id`, `product_id`, `warehouse_id`, `current_stock`, `reserved_stock`, `available_stock`, `safety_stock`, `last_updated`. The raw `safety_stock` column is a placeholder zero. Calculated safety stock is `calculated_safety_stock` on `inventory_position`.

## purchase_orders

`purchase_order_id`, `supplier_id`, `product_id`, `warehouse_id`, `order_quantity`, `unit_cost`, `order_date`, `expected_delivery_date`, `actual_delivery_date`, `order_status`. Status is OPEN, DELIVERED, LATE or CANCELLED. All synthetic.

## Gold outputs

- `daily_sales`: sales joined to calendar and price, with revenue.
- `product_demand_history`: series totals and average daily sales.
- `warehouse_inventory_summary`: stock and inventory value by warehouse.
- `supplier_performance`: delivery time, delay, on-time rate, volume and procurement cost from the synthetic orders.
- `demand_forecasting_features`: model matrix, including lags that are null for the first 28 days.
- `forecasts`: forward 28-day forecast.
- `inventory_position`: calculated stock, safety stock, reorder point and risk.
- `recommendations`: order quantities and the method that produced them.
- `replenishment_analysis`: same recommendation table written for the optimisation stage.
- `supplier_risk`: performance plus the documented risk score.

## UCI transactions

If an Online Retail II file is present, `uci_transactions.parquet` is written to Bronze. It is not used in the demand model.
