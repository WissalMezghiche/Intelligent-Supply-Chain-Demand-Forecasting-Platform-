<p align="center">
  <img src="docs/images/banner.svg" alt="Intelligent Supply Chain and Demand Forecasting Platform" width="100%">
</p>

<p align="center">
  <a href="https://helios-supply-forecast.streamlit.app/"><img src="https://img.shields.io/badge/Live%20app-open%20dashboard-0F6E56?style=flat-square" alt="Live dashboard"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-0F6E56?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <img src="https://img.shields.io/badge/CPU-only-1F4E79?style=flat-square" alt="CPU only">
  <img src="https://img.shields.io/badge/profile-local__small-C47B2B?style=flat-square" alt="Default profile local_small">
  <img src="https://img.shields.io/badge/horizon-28%20days-0E1C2F?style=flat-square" alt="28 day horizon">
  <img src="https://img.shields.io/badge/data-synthetic%20sample-8C3A4B?style=flat-square" alt="Synthetic sample data">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0E1C2F?style=flat-square" alt="MIT License"></a>
</p>

A local control tower for a fictional European retailer, Helios Retail Europe. It turns daily sales into a 28-day demand forecast, a stockout-risk position, and a replenishment recommendation, then shows the results in FastAPI and Streamlit.

The live dashboard is public :

**https://helios-supply-forecast.streamlit.app/**

The repository is public: [WissalMezghiche/Intelligent-Supply-Chain-Demand-Forecasting-Platform-](https://github.com/WissalMezghiche/Intelligent-Supply-Chain-Demand-Forecasting-Platform-). The folder `published/` is the synthetic sample snapshot, so the hosted dashboard opens without retraining. It is not the Kaggle M5 dataset. Community Cloud runs that app on Python 3.12.

The default path also runs on a CPU laptop. It does not need a GPU, a paid API, Docker, or the Kaggle M5 download.

| | |
| --- | --- |
| Business question | Which products will run short, and how much should be ordered? |
| Forecast | Next 28 days, recursive, no future actuals |
| Decision | Safety stock, reorder point, OR-Tools replenishment |
| Interface | Seven-page Streamlit control tower and a REST API |
| Sample result | LightGBM holdout WAPE **0.173** on 200 series. Not an M5 score. |

## Start here

This page is for someone opening the repository for the first time.

Helios Retail Europe is a fictional company. The platform answers one planning question: **which products will run short in the next 28 days, and how much should each warehouse order?** It does that in public at [helios-supply-forecast.streamlit.app](https://helios-supply-forecast.streamlit.app/). The numbers on that site come from a built-in sample, not from a live retailer and not from the Kaggle M5 contest.

You do not need to train a model to look around. The folder `published/` already holds the sample forecast, the risk table, and the order list. The hosted app copies those files when it starts.

### What each tool is for

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Polars-0E0E0E?style=for-the-badge&logo=polars&logoColor=white" alt="Polars">
  <img src="https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/LightGBM-0F6E56?style=for-the-badge" alt="LightGBM">
  <img src="https://img.shields.io/badge/XGBoost-1F4E79?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/OR--Tools-8C3A4B?style=for-the-badge" alt="OR-Tools">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">
</p>

| Tool | Its job here | Why this step exists |
| --- | --- | --- |
| Python | Runs every stage on the laptop CPU | One language from the sample file to the dashboard |
| pandas and Polars | Hold tables in memory while they are checked and joined | Sales, stock, and orders have to meet before a decision |
| DuckDB | Runs the Gold SQL on Parquet files | The business tables stay files, not a database server |
| scikit-learn | Scores the holdout and builds the seasonal baselines | The boosted models need a simple comparison |
| LightGBM and XGBoost | Learn the next day's demand from past lags | One of them is selected by holdout WAPE |
| OR-Tools | Solves the order quantities under budget and capacity | A reorder point is not the same as a costed purchase plan |
| FastAPI | Serves forecasts, risk, orders, and the copilot as JSON | Another program can read the same tables as the dashboard |
| Streamlit and Plotly | Draw the seven-page control tower | A planner can read the result without calling the API |
| MLflow | Records the training run when the library imports | The experiment file remains even if MLflow is skipped |

PySpark, Airflow, and the optional LSTM are in the repository and are not part of this path.

### Workflow

Each box is one stage. The sentence under the name is the goal of that stage.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Segoe UI, Arial', 'lineColor': '#1F4E79', 'textColor': '#0E1C2F'}}}%%
flowchart TB
    S1["1 · Sample generator\nCreate Helios with a fixed seed"]:::source
    S2["2 · Bronze\nStore the raw rows and when they arrived"]:::layer
    S3["3 · Silver\nFix types, keys, and missing sales days"]:::layer
    S4["4 · Gold in DuckDB\nBuild the tables a planner would recognise"]:::layer
    S5["5 · Features\nUse only information known before that day"]:::model
    S6["6 · Train\nCompare baselines, LightGBM, and XGBoost"]:::model
    S7["7 · Forecast\nRoll the chosen model forward 28 days"]:::model
    S8["8 · Inventory\nTurn the forecast into cover and risk"]:::decision
    S9["9 · OR-Tools\nChoose order quantities inside the budget"]:::decision
    S10["10 · Dashboard, API, copilot\nShow the same files, and do not place an order"]:::serve

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10

    classDef source fill:#E7F4EF,stroke:#0F6E56,color:#0E1C2F
    classDef layer fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    classDef model fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    classDef decision fill:#F8EDEA,stroke:#8C3A4B,color:#0E1C2F
    classDef serve fill:#F4F7F6,stroke:#0E1C2F,color:#0E1C2F
```

| Step | Goal |
| --- | --- |
| 1. Sample | Give every later step a complete retailer: products, stores, warehouses, suppliers, sales, stock, and purchase orders |
| 2. Bronze | Keep an untouched copy of those files, with the source name and the ingestion time |
| 3. Silver | Drop broken rows, reject duplicate keys, and fill gaps in a sales series with zero |
| 4. Gold | Produce daily sales, prices, and the other business tables the model and the dashboard share |
| 5. Features | Add lags and calendar fields that could have been known on that day. Future sales stay out |
| 6. Train | Fit LightGBM and XGBoost, score them on a later holdout, and keep the lower WAPE |
| 7. Forecast | Predict one day, append that prediction, and repeat until 28 days exist. Holdout actuals are not fed back in |
| 8. Inventory | Compute safety stock, reorder point, days of cover, and LOW / MEDIUM / HIGH / CRITICAL |
| 9. Replenishment | Minimise ordering, holding, and stockout cost for one cycle, inside budget, capacity, and minimum-order rules |
| 10. Explain | Open the same result in the dashboard, the API, or the copilot. None of them can send a purchase order |

### How the pieces connect

```mermaid
flowchart LR
    Sales["Daily sales"]:::layer
    Forecast["28-day forecast"]:::model
    Stock["Warehouse stock"]:::decision
    Supplier["Supplier lead time"]:::decision
    Order["Recommended order"]:::serve

    Sales --> Forecast
    Forecast --> Stock
    Supplier --> Stock
    Stock --> Order

    classDef layer fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    classDef model fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    classDef decision fill:#F8EDEA,stroke:#8C3A4B,color:#0E1C2F
    classDef serve fill:#E7F4EF,stroke:#0F6E56,color:#0E1C2F
```

A product is sold in a store. A warehouse holds that product for the store. A supplier ships it. The forecast says how many units the next 28 days need. Stock and open purchase orders say what is already coming. The order is what is still missing, after the budget check. The full column list is in [Data schema](#data-schema).

### Where to click

| Page | Goal of the page |
| --- | --- |
| Executive Overview | See whether the retailer, as calculated, is short or long |
| Demand Forecasting | Check one product's history against its 28-day forecast |
| Inventory Intelligence | Filter stock, cover, and risk |
| Replenishment | Read the order list, or try a budget change without saving it |
| Supplier Analytics | Read the synthetic delivery scorecard |
| AI Copilot | Ask a question and see which file answered it |
| Model Monitoring | Compare holdout error. This is not live production monitoring |

## Contents

1. [Start here](#start-here)
2. [Business problem](#business-problem)
3. [Architecture](#architecture)
4. [Data schema](#data-schema)
5. [Technology](#technology)
6. [Datasets](#datasets)
7. [Install and run](#install-and-run)
8. [Configuration](#configuration)
9. [Pipeline commands](#pipeline-commands)
10. [API](#api)
11. [Dashboard](#dashboard)
12. [Sample results](#sample-results)
13. [Tests and Docker](#tests-and-docker)
14. [Limits and next steps](#limits-and-next-steps)
15. [License](#license)

## Business problem

A retailer with many products, several warehouses, and several suppliers needs three numbers: expected demand, days of cover, and a feasible order quantity. Sales history does not contain warehouses, purchase orders, or supplier lead times. This project keeps that split explicit.

- Demand comes from the built-in sample generator, or from an M5 extract when the official files are supplied.
- Warehouses, suppliers, inventory, costs, and purchase orders are synthetic in both modes.
- The copilot reads the calculated tables. It does not invent stock, forecasts, or supplier scores, and it cannot place an order.

### Objectives

| Decision | What the platform calculates |
| --- | --- |
| Demand | Daily product-store forecast for 28 days, plus naive and seasonal baselines |
| Risk | Cover against the forecast path, then LOW, MEDIUM, HIGH, or CRITICAL |
| Inventory | Safety stock, reorder point, days of cover, overstock flag |
| Replenishment | One-cycle order quantities under budget, capacity, and minimum-order rules |
| Suppliers | On-time rate, delay, and a documented risk score on synthetic orders |
| Explanation | Dashboard, API, and a deterministic copilot that cites the source file |

## Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Segoe UI, Arial', 'lineColor': '#1F4E79', 'textColor': '#0E1C2F'}}}%%
flowchart LR
    Sample["Synthetic sample"]:::source
    M5["Optional M5 extract"]:::source
    Bronze["Bronze\nraw Parquet"]:::layer
    Silver["Silver\ncleaned tables"]:::layer
    Gold["Gold\nbusiness tables"]:::layer
    Features["Leakage-safe\nfeatures"]:::model
    Models["LightGBM\nXGBoost"]:::model
    Forecast["28-day\nforecast"]:::model
    Inventory["Safety stock\nand risk"]:::decision
    Optimiser["OR-Tools\nreplenishment"]:::decision
    API["FastAPI"]:::serve
    Dashboard["Streamlit\ncontrol tower"]:::serve
    Copilot["Deterministic\ncopilot"]:::serve

    Sample --> Bronze
    M5 --> Bronze
    Bronze --> Silver --> Gold
    Gold --> Features --> Models --> Forecast
    Forecast --> Inventory --> Optimiser
    Gold --> API
    Forecast --> API
    Inventory --> API
    Optimiser --> API
    API --> Dashboard
    Gold --> Copilot

    classDef source fill:#E7F4EF,stroke:#0F6E56,color:#0E1C2F
    classDef layer fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    classDef model fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    classDef decision fill:#F8EDEA,stroke:#8C3A4B,color:#0E1C2F
    classDef serve fill:#F4F7F6,stroke:#0E1C2F,color:#0E1C2F
```

Green nodes are sources. Blue nodes are the medallion tables. Amber nodes are the forecast. Red nodes are the inventory decision. The control tower reads the same Gold files as the API, so the dashboard does not require the API process.

### Medallion flow

```mermaid
flowchart LR
    A["CSV\nsample or M5 subset"] --> B["Bronze\n+ ingestion time"]
    B --> C["Silver\ntypes, keys, gaps"]
    C --> D["Gold SQL\nDuckDB"]
    D --> E["Features\nlags before day t"]
    E --> F["Train\nchronological split"]
    F --> G["Forecast\nrecursive 28 days"]
    G --> H["Risk and\nOR-Tools"]

    style A fill:#E7F4EF,stroke:#0F6E56,color:#0E1C2F
    style B fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    style C fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    style D fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    style E fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    style F fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    style G fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    style H fill:#F8EDEA,stroke:#8C3A4B,color:#0E1C2F
```

| Layer | Rule |
| --- | --- |
| Bronze | Keep the source rows. Add source name, path, and ingestion time. Skip unchanged files unless `--force` is set. |
| Silver | Coerce types, drop invalid rows, keep the last duplicate business key, and fill missing days inside a series with zero. |
| Gold | DuckDB SQL in `src/processing/sql` writes the analytical tables. Forecasts, positions, and recommendations are added later. |

More detail is in [docs/architecture.md](docs/architecture.md), formulas in [docs/methodology.md](docs/methodology.md), and columns in [docs/data_dictionary.md](docs/data_dictionary.md).

### Forecast strategy

```mermaid
flowchart TB
    History["Sales strictly before day t"] --> Features["Lags, rolling stats,\ncalendar, known price"]
    Features --> OneStep["One-step tree model"]
    OneStep --> Append["Append the prediction\nas the next day's history"]
    Append --> Features
    OneStep --> Horizon["28 published days\nintervals widen with sqrt of day"]

    style History fill:#E8EEF6,stroke:#1F4E79,color:#0E1C2F
    style Features fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    style OneStep fill:#E7F4EF,stroke:#0F6E56,color:#0E1C2F
    style Append fill:#F8F1E6,stroke:#C47B2B,color:#0E1C2F
    style Horizon fill:#F4F7F6,stroke:#0E1C2F,color:#0E1C2F
```

The last 28 days are the holdout. The 28 days before that are validation for early stopping only. Rows are not shuffled, and the model is not refit on the holdout. The selected model is the tree model with the lower holdout WAPE.

### Stockout bands

Cover is the day the forecast, plus open purchase orders, exhausts available stock.

```mermaid
flowchart LR
    Cover["Days of cover"] --> C["CRITICAL\nno stock, or cover ≤ 0.5 × lead time"]
    Cover --> H["HIGH\ncover ≤ lead time"]
    Cover --> M["MEDIUM\ncover ≤ lead time + review"]
    Cover --> L["LOW\ncover beyond the review window"]

    style C fill:#8C3A4B,stroke:#8C3A4B,color:#F4F7F6
    style H fill:#C47B2B,stroke:#C47B2B,color:#0E1C2F
    style M fill:#E6C56A,stroke:#C4A35A,color:#0E1C2F
    style L fill:#0F6E56,stroke:#0F6E56,color:#F4F7F6
```

A supplier reliability below 0.75 escalates the band by one step. Overstock is a separate flag: cover above 90 days and available stock above 1.5 times the reorder point.

```
safety stock = Z × daily demand standard deviation × sqrt(lead time)
reorder point = expected lead-time demand + safety stock
```

Default Z is 1.65. The reorder-point quantity is an order-up-to level. It is not the cost-minimising quantity. That quantity comes from the OR-Tools model, which minimises ordering, holding, and stockout cost for one cycle.

## Data schema

Sample mode creates every table with seed 42. The company is fictional. Those rows are not M5 and not a live procurement system.

```mermaid
erDiagram
    PRODUCTS ||--o{ INVENTORY : stocked_as
    WAREHOUSES ||--o{ INVENTORY : holds
    PRODUCTS ||--o{ SALES : sold_as
    WAREHOUSES ||--o{ SALES : sells_through
    PRODUCTS ||--o{ PRICES : priced_as
    SUPPLIERS ||--o{ PURCHASE_ORDERS : ships
    PRODUCTS ||--o{ PURCHASE_ORDERS : ordered
    WAREHOUSES ||--o{ PURCHASE_ORDERS : receives
    PRODUCTS ||--o{ FORECASTS : predicted
    PRODUCTS ||--o{ RECOMMENDATIONS : replenished

    PRODUCTS {
        string product_id PK
        string category
        float unit_cost
        int minimum_order_quantity
        bool active_status
    }
    WAREHOUSES {
        string warehouse_id PK
        string store_id
        int capacity
        float storage_cost_per_unit
    }
    SUPPLIERS {
        string supplier_id PK
        int average_lead_time_days
        float reliability_score
        float minimum_order_value
    }
    SALES {
        string item_id
        string store_id
        date date
        float sales
    }
    INVENTORY {
        string product_id FK
        string warehouse_id FK
        float available_stock
        float reserved_stock
    }
    PURCHASE_ORDERS {
        string purchase_order_id PK
        date expected_delivery_date
        string order_status
    }
    FORECASTS {
        string product_id FK
        date forecast_date
        float predicted_demand
    }
```

| Gold table | Grain |
| --- | --- |
| `daily_sales` | Product, store, day, with price and revenue |
| `demand_forecasting_features` | Same grain, with lags that are null for the first 28 days |
| `forecasts` | Product, store, and each of the next 28 days |
| `inventory_position` | Product and warehouse, with calculated safety stock and risk |
| `recommendations` | Product and warehouse order quantity and the method that produced it |
| `supplier_risk` | One row per synthetic supplier |

Raw `safety_stock` is a placeholder zero. Calculated safety stock is `calculated_safety_stock`. In M5 mode the item and store identifiers come from the extract. Cost, stock, suppliers, and purchase orders stay synthetic, and M5 store ids are not renamed to European cities.

## Technology

| Area | Choice |
| --- | --- |
| Processing | Python 3.10+, pandas, Polars, DuckDB, PyArrow, Parquet |
| Forecasting | LightGBM, XGBoost, scikit-learn, seasonal baselines |
| Optimisation | OR-Tools CP-SAT, with a labeled greedy fallback |
| Serving | FastAPI, Pydantic, Streamlit, Plotly |
| Tracking | MLflow when it imports, plus `artifacts/metrics/experiments.json` |
| Tests | pytest |

[LightGBM](https://lightgbm.readthedocs.io/) · [XGBoost](https://xgboost.readthedocs.io/) · [OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver) · [DuckDB](https://duckdb.org/docs/) · [FastAPI](https://fastapi.tiangolo.com/) · [Streamlit](https://docs.streamlit.io/) · [MLflow](https://mlflow.org/docs/latest/index.html) · [Polars](https://docs.pola.rs/) · [M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy) · [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

PySpark and Airflow live under `pipelines/` and are not imported by the default command. LSTM training is optional and needs PyTorch. A temporal fusion transformer is not included.

## Datasets

| Source | Role |
| --- | --- |
| Built-in generator, seed 42 | Default sales, prices, calendar, products, warehouses, suppliers, inventory, and purchase orders |
| Kaggle M5 | Optional. Place `sales_train_validation.csv`, `calendar.csv`, and `sell_prices.csv` in `data/raw/m5/` |
| UCI Online Retail II | Optional file in `data/raw/uci/`. Not used by the forecast model |

The generator writes `data/synthetic/SYNTHETIC_DATA.md` and lists every simulated table. UCI transactions stay in their own Bronze file because the schema does not match the daily product-store forecast. Do not describe synthetic supplier scores as real performance.

## Install and run

Verified on Windows 11, Python 3.10.0, and PowerShell. Python 3.11 is not required.

```powershell
git clone https://github.com/WissalMezghiche/Intelligent-Supply-Chain-Demand-Forecasting-Platform-.git
cd Intelligent-Supply-Chain-Demand-Forecasting-Platform-
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m src.cli all
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

`scripts\run_all.ps1`, `scripts\run_api.ps1`, and `scripts\run_dashboard.ps1` wrap the same steps. On macOS or Linux, the `Makefile` targets `install`, `test`, `pipeline`, `api`, and `dashboard` use `.venv/bin/python`.

The full sample command finished in 283 seconds on a Dell Latitude 5330, Intel Core i5-1245U, 16 GB RAM, with about 4 GB free at inspection.

## Configuration

`config/settings.yaml` holds the profile, seed, horizon, service-level Z, costs, and paths. The default profile is `local_small`: 40 products, 5 stores, 400 days, at most 200 series.

| Profile | Intended machine |
| --- | --- |
| `local_small` | About 8 GB. Default. |
| `local_standard` | About 16 GB with several gigabytes free. Set `SCP_PROFILE=local_standard`. |
| `scalable` | Larger samples and the optional Spark path. |

| Variable | Purpose |
| --- | --- |
| `SCP_PROFILE` | `local_small`, `local_standard`, or `scalable` |
| `SCP_DATA_SOURCE` | `sample` or `m5` |
| `SCP_PROJECT_ROOT` | Repository root when it cannot be inferred |
| `SCP_N_JOBS` | Tree training threads. Default 4 |
| `OPENAI_API_KEY` or `LLM_API_KEY` | Optional. Blank keeps the deterministic copilot |
| `OPENAI_BASE_URL` | OpenAI-compatible base URL |
| `LLM_MODEL` | Used only to rephrase the calculated answer |

Copy `.env.example` to `.env` only when a key is needed. No key is stored in the repository.

## Pipeline commands

`python -m src.cli all` generates the sample, then runs bronze, silver, gold, features, training, the forward forecast, inventory, optimisation, supplier scores, and the EDA report.

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m src.cli generate
.\.venv\Scripts\python.exe -m src.cli bronze --force
.\.venv\Scripts\python.exe -m src.cli silver
.\.venv\Scripts\python.exe -m src.cli gold
.\.venv\Scripts\python.exe -m src.cli train
.\.venv\Scripts\python.exe -m src.cli forecast
.\.venv\Scripts\python.exe -m src.cli inventory
.\.venv\Scripts\python.exe -m src.cli optimize
```

M5 mode, after the three official files are in `data\raw\m5\`:

```powershell
$env:SCP_DATA_SOURCE = "m5"
.\.venv\Scripts\python.exe -m src.cli ingest-m5 --max-series 200
```

DuckDB selects a hash-ordered subset and unpivots only those series. It does not load the full M5 sales file into pandas. A missing UCI file is skipped by `python -m src.cli ingest-uci`. An `.xlsx` file needs `openpyxl`, which is not in the default requirements.

Training writes `artifacts/models/lightgbm.joblib`, `artifacts/models/xgboost.joblib` when that fit succeeds, `artifacts/models/selected_model.json`, and `artifacts/metrics/evaluation.json`. The forecast writes `data/gold/forecasts.parquet`. Inventory and optimisation write `data/gold/inventory_position.parquet`, `data/gold/recommendations.parquet`, and `artifacts/reports/policy_comparison.json`.

Notebooks: [exploratory analysis](notebooks/01_exploratory_data_analysis.ipynb), [forecasting](notebooks/02_demand_forecasting.ipynb), [inventory](notebooks/03_inventory_optimization.ipynb).

## API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Swagger is at `http://127.0.0.1:8000/docs`.

| Method | Path | Role |
| --- | --- | --- |
| GET | `/health` | Profile and whether Gold outputs exist |
| GET | `/api/products` | Product catalog |
| GET | `/api/warehouses` | Warehouses |
| GET | `/api/sales/summary` | Revenue, volume, inventory value, risk count |
| GET | `/api/forecast` | Forecast rows |
| GET | `/api/forecast/{product_id}` | One product, with the horizon total |
| GET | `/api/inventory/summary` | Inventory position summary |
| GET | `/api/inventory/risks` | Risk bands |
| GET | `/api/inventory/recommendations` | Order quantities |
| POST | `/api/inventory/optimize` | Recalculate a scenario. `save` defaults to false |
| GET | `/api/suppliers/performance` | Synthetic supplier scores |
| GET | `/api/models/metrics` | Offline holdout |
| GET | `/api/models/experiments` | Local experiment ledger |
| POST | `/api/copilot/chat` | Grounded answer. Cannot place an order |

Missing Gold data returns 409. Invalid input returns 422.

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

| Page | What it shows |
| --- | --- |
| Executive Overview | Revenue, volume, inventory value, category mix, and risk, all from the loaded tables |
| Demand Forecasting | History, 28-day forecast, interval, and holdout comparison |
| Inventory Intelligence | Stock, safety stock, reorder point, cover, and risk filters |
| Replenishment | Recommended quantities and a scenario that does not overwrite Gold |
| Supplier Analytics | Delivery metrics, labeled as synthetic |
| AI Copilot | Answers with source files, and a refusal if asked to place an order |
| Model Monitoring | Offline holdout only. It does not invent production drift |

<p align="center">
  <img src="docs/images/01_executive_overview.png" alt="Executive overview with revenue, volume, and products at risk" width="32%">
  <img src="docs/images/02_demand_forecasting.png" alt="Demand forecasting selectors and the 28-day window" width="32%">
  <img src="docs/images/06_ai_copilot.png" alt="Copilot page stating that answers come from local tables" width="32%">
</p>

The capture frame is narrower than a desktop window, so some currency figures are clipped in the images. The pages themselves show the full values.

## Sample results

These figures are the `local_small` sample run on this laptop: 200 product-store series, 80,000 daily rows, holdout 2024-12-04 through 2024-12-31, forward window 2025-01-01 through 2025-01-28. They are not a Kaggle M5 leaderboard score. The unrounded file is `artifacts/metrics/evaluation.json`, which is gitignored.

```mermaid
xychart-beta
    title "Holdout WAPE, lower is better"
    x-axis ["LightGBM", "XGBoost", "Moving avg", "Naive", "Seasonal"]
    y-axis "WAPE" 0 --> 0.30
    bar [0.173, 0.185, 0.195, 0.245, 0.260]
```

| Model | MAE | RMSE | WAPE | MASE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM, selected | 2.183 | 3.504 | 0.173 | 1.026 | -0.729 |
| XGBoost | 2.342 | 3.664 | 0.185 | 1.096 | -1.004 |
| Moving average | 2.458 | 4.000 | 0.195 | 1.171 | 0.041 |
| Naive | 3.092 | 5.314 | 0.245 | 1.451 | 0.526 |
| Seasonal naive | 3.286 | 5.649 | 0.260 | 1.552 | 0.041 |

Values are rounded to three decimals. MASE near 1 means the error is close to the seasonal-naive scale on the training history. Negative bias means the tree forecasts were low on this holdout. The moving-average baseline was the best baseline and was still worse than LightGBM.

```mermaid
pie showData
    title "Inventory positions by risk"
    "LOW" : 106
    "MEDIUM" : 47
    "HIGH" : 24
    "CRITICAL" : 23
```

The same snapshot has 28 overstock flags. OR-Tools returned `OPTIMAL`: 103 order lines, 45,642 EUR operational cost, and 154,226 EUR purchase cost inside the 250,000 EUR budget.

```mermaid
xychart-beta
    title "Simulated 28-day service level"
    x-axis ["Current policy", "Reorder point", "Optimised"]
    y-axis "Service level" 0 --> 1
    bar [0.691, 0.796, 0.960]
```

Stock, suppliers, and purchase orders in that comparison are synthetic. The exact rows are in `artifacts/reports/policy_comparison.json`.

On the executive overview, the loaded sample shows 12,961,629 EUR revenue, 887,987 units, 726,108 EUR inventory value, and 47 positions at HIGH or CRITICAL risk.

## Tests and Docker

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest
```

Tests cover ingestion, silver and gold, lag and leakage checks, baselines, a tiny LightGBM fit, safety stock, risk, the solver under a tight budget, the copilot, API errors, a tiny end-to-end pipeline, and Streamlit startup for the overview page. The last full run on this machine exited 0 with 30 passed tests. GitHub Actions runs the same suite on Python 3.10.

```powershell
docker compose up --build
```

Compose starts the API on port 8000 and Streamlit on port 8501, with `./data` and `./artifacts` mounted. Run `python -m src.cli all` before expecting figures. Docker was not installed on the development laptop, so the image was not built here. See [docs/deployment.md](docs/deployment.md).

## Limits and next steps

- The sample is not the M5 competition dataset and not a real supplier network.
- Forecast intervals use the validation residual standard deviation times the square root of the horizon day. They are not quantile intervals.
- The optimiser is one replenishment cycle, not a multi-period schedule.
- A greedy result is stored as `heuristic_fallback` with `optimal: false`.
- The monitoring page is an offline holdout. It does not show production drift.

Later work: multi-period replenishment, quantile intervals, more walk-forward origins, a real M5 run after the official files are downloaded, and production prediction logs before any drift chart.

Suggested repository topics are in [docs/GITHUB.md](docs/GITHUB.md).

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Wissal Mezghiche.
