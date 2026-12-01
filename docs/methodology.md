# Methodology

## Forecasting

The target is daily sales for a product at a store. The model is a one-step gradient-boosted tree. LightGBM is the primary model. XGBoost is trained on the same matrix and the lower holdout WAPE is selected for the operational forecast. Baselines are a flat naive forecast, a seasonal naive forecast with period 7, and a 7-day moving average that is not updated with predictions.

The split is chronological. With a 28-day horizon the last 28 days are the test origin, the 28 days before that are validation, and everything earlier is training. Rows are not shuffled.

Features at date t use sales from dates before t. Price on date t is treated as known. For dates after the sample cutoff, price is carried forward and event names come from the fixed sample calendar. That event assumption is stated on the forecast.

Confidence intervals are approximate. The residual standard deviation is measured on one-step validation predictions and multiplied by the square root of the horizon day. They are not quantile-model intervals.

## Metrics

- MAE is the average absolute error, in sales units.
- RMSE is the root mean squared error. Large misses count more than they do in MAE.
- WAPE is the sum of absolute errors divided by the sum of absolute actual demand.
- Bias is the average of prediction minus actual. Positive bias means the forecast is high.
- MASE divides the error by the mean absolute seasonal-naive error on the training history of the same series. The reported value is the unweighted mean across series. A zero scale is reported as missing rather than as infinity.

These numbers describe the configured sample or the supplied extract. They are not a Kaggle M5 leaderboard score.

## Inventory

Daily demand standard deviation is the sample standard deviation over the latest 56 observed days. Lead time is the supplier average plus any scenario delta, and it is treated as constant inside the safety-stock formula.

```
safety_stock = Z * sigma_d * sqrt(lead_time_days)
expected_lead_time_demand = sum of the daily forecast over the lead time
reorder_point = expected_lead_time_demand + safety_stock
```

Default Z is 1.65. Assumptions: daily demand draws are independent, lead time does not vary inside the square-root formula, and the normal approximation is weak for intermittent items. Supplier unreliability is handled separately by escalating the risk category when reliability is below 0.75.

Cover is the day the forecast path, plus open purchase-order arrivals, exhausts available stock. Risk bands:

- CRITICAL if available stock is already zero while demand is positive, or cover is at most half the lead time
- HIGH if cover is at most the lead time
- MEDIUM if cover is at most lead time plus the review period
- LOW otherwise

Overstock is a separate flag: cover above 90 days and available stock above 1.5 times the reorder point.

The reorder-point quantity is an order-up-to level of lead-time demand + review-period demand + safety stock, raised to the minimum order quantity. It is not the cost-minimising quantity.

## Optimisation

The CP-SAT model chooses an order quantity and an order flag for each active product-warehouse line. It minimises ordering cost, holding cost on the ending position, and stockout cost. Demand during the lead time that on-hand stock and open orders cannot cover is unavoidable and is not assigned to the new order. Constraints are the procurement budget, remaining warehouse capacity, supplier capacity, minimum order quantity and minimum order value. Inactive products are fixed at zero.

This is one cycle, not a multi-period schedule. The simulator then applies the lead time on a daily clock for the current policy, the reorder-point policy and the optimised policy. If OR-Tools is missing or the solve fails, a greedy fill by stockout penalty is used and marked `heuristic_fallback` with `optimal: false`.

## Assistant

Supported questions are matched to readers over the Gold tables. Every analytical reply names the file it used. Policy questions quote `docs/knowledge`, which contains sample text for the fictional company. The assistant refuses requests to place or change orders.

## References

- Hyndman, R. J. and Koehler, A. B. (2006), "Another look at measures of forecast accuracy".
- LightGBM: https://lightgbm.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/
- OR-Tools CP-SAT: https://developers.google.com/optimization/cp/cp_solver
- DuckDB: https://duckdb.org/docs/
- M5 competition: https://www.kaggle.com/competitions/m5-forecasting-accuracy
- UCI Online Retail II: https://archive.ics.uci.edu/dataset/502/online+retail+ii
