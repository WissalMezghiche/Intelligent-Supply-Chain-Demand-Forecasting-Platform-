# Engineering log

Decisions recorded while building the local platform on a Dell Latitude 5330, Intel Core i5-1245U, about 16 GB installed RAM and about 4 GB free at inspection. Python on the machine is 3.10.0. Docker is not installed. Python 3.11 was not installed.

## Profile

`local_small` is the default because free RAM was low, even though the machine has 16 GB installed. `SCP_PROFILE=local_standard` is available when more memory is free. The sample is 40 products, 5 stores, 400 days, and at most 200 series.

## Data

The sample company is fictional: Helios Retail Europe. Sales end on 2024-12-31 so a later run produces the same history. The forward horizon is the next 28 days, 2025-01-01 through 2025-01-28. Sample sales use an M5-like schema. They are not the Kaggle M5 file. `data/synthetic/SYNTHETIC_DATA.md` lists every synthetic table.

If official M5 files are placed in `data/raw/m5/`, DuckDB selects a reproducible subset and unpivots only those series. Warehouses, suppliers, inventory and purchase orders remain a synthetic overlay keyed by the real item and store ids. M5 store ids are not renamed to European cities. Unit cost is still synthetic. UCI Online Retail II is ingested only when a file is present and is not mixed into the forecast model.

## Pipeline

Bronze uses Polars, with a logged pandas fallback. Unchanged files are skipped using a size and mtime manifest. Silver drops invalid rows, keeps the last duplicate business key, and fills gaps inside each sales series with zero. Gold SQL is in `src/processing/sql`. DuckDB 1.5 rejects prepared parameters in `CREATE VIEW` and `COPY`, so those paths are inlined. Analytical reads still use parameters.

## Forecasting

Lags and rolling statistics use only sales before the prediction date. Price on the prediction date is a known covariate. The model is one-step. The 28-day forecast is recursive and does not read future actuals. Holdout is the last horizon window. Validation is the previous window and is used for early stopping. The model is not refit on the holdout. The selected model is the machine-learning model with the lower WAPE. If a baseline is better, that fact is stored and the baseline is not silently swapped in. Intervals use the validation residual standard deviation times the square root of the horizon day. They are not quantile forecasts.

LightGBM failure stops the pipeline. XGBoost failure is recorded and the pipeline continues with LightGBM.

## Inventory and optimisation

Raw `safety_stock` is a placeholder zero. Calculated safety stock is `Z * sigma * sqrt(lead time)` with Z = 1.65. The reorder-point quantity is an order-up-to level. It is not claimed to be optimal. OR-Tools CP-SAT solves one replenishment cycle. Purchase cost is a budget constraint and is reported separately from the operational objective. If the solver is unavailable, the greedy result is labeled `heuristic_fallback` and `optimal: false`.

## Assistant and serving

The API and the dashboard share `src/serving/queries.py`. The dashboard does not require the API process. The copilot matches a fixed set of questions, names the file it read, and refuses order placement. An API key only rephrases that answer. A failed rephrase is logged and the deterministic answer is kept. Policy retrieval is TF-IDF over `docs/knowledge`.

## Local verification

`python -m src.cli all` on `local_small` finished in 283 seconds. LightGBM holdout WAPE was 0.173 and XGBoost was 0.185, so LightGBM was selected. The forward forecast is 5,600 rows from 2025-01-01 to 2025-01-28. OR-Tools returned OPTIMAL. Those figures are sample-data results and are copied into the README from `evaluation.json`.

Streamlit 1.65 warns that `use_container_width` is deprecated. Charts and tables now use `width="stretch"`. The dashboard was checked again after that change.

## What was not built

Delta Lake, a temporal fusion transformer, and mandatory Spark or Airflow. An optional LSTM module raises `ImportError` when PyTorch is absent. Docker files exist and were not executed on this machine.
