# Architecture

The platform is a local medallion pipeline plus a forecasting model, an inventory policy, a single-period replenishment optimiser, a FastAPI service and a Streamlit control tower. The default path does not need Spark, a GPU, or a paid API.

```mermaid
flowchart LR
    subgraph sources [Sources]
        Sample[Synthetic sample]
        M5[Optional M5 extract]
        UCI[Optional UCI Retail II]
    end
    Sample --> Bronze
    M5 --> Bronze
    UCI --> Bronze
    Bronze --> Silver --> Gold
    Gold --> Features[Feature table]
    Features --> Models[LightGBM and XGBoost]
    Models --> Forecast[28-day recursive forecast]
    Forecast --> Inventory[Inventory and risk]
    Inventory --> Optimiser[OR-Tools replenishment]
    Gold --> API[FastAPI]
    Forecast --> API
    Inventory --> API
    Optimiser --> API
    API --> Dashboard[Streamlit control tower]
    Gold --> Copilot[Deterministic copilot]
```

## Layers

- Bronze stores the source rows as Parquet and adds `source_name`, `source_path` and `ingestion_timestamp`. Unchanged files are skipped unless `--force` is set.
- Silver enforces types, drops invalid rows, removes duplicate business keys, checks foreign keys and fills gaps inside each sales series with zero demand.
- Gold runs the SQL in `src/processing/sql` through DuckDB. Later stages add forecasts, inventory positions, recommendations and supplier risk to the same Gold folder.

## Forecasting

One global model predicts the next day from lags and calendar features. A 28-day forecast is recursive: each predicted day is appended before the next day is built. Holdout actuals are not fed back in. The published metrics use one origin at the start of the last horizon window. Validation is the previous horizon window and is used for early stopping only.

## Inventory and optimisation

Safety stock uses `Z * sigma * sqrt(lead time)`. Risk walks the forecast and open purchase orders. The optimiser is a single-period CP-SAT model. The simulator then replays three policies on the daily forecast. A heuristic result is labeled and is not described as optimal.

## Assistant

The copilot calls fixed readers. It does not accept arbitrary SQL and it cannot place an order. An optional OpenAI-compatible key only rephrases the deterministic answer. Sample policy markdown is retrieved with TF-IDF.

## What is intentionally out of the default path

- PySpark in `pipelines/spark/m5_spark_job.py`
- Airflow in `pipelines/airflow/supply_chain_dag.py`
- The LSTM experiment in `src/forecasting/optional_deep_learning.py`
- A temporal fusion transformer is not implemented
- Delta Lake is not used. Parquet plus DuckDB is the local table format

Docker is provided and was not executed on this machine because Docker is not installed.
