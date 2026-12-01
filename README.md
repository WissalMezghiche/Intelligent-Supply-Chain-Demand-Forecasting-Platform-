# Intelligent Supply Chain & Demand Forecasting Platform

Local forecasting and replenishment platform for a fictional European retailer, Helios Retail Europe. It builds a medallion data pipeline, forecasts 28 days of product-store demand, scores stockout risk, recommends replenishment quantities, and exposes the results through FastAPI and a Streamlit control tower.

The default path runs on a CPU laptop. It does not need a GPU, a paid API, Docker, or the full M5 download.

## Business problem

A retailer with many products, several warehouses and several suppliers needs to see which items will run out, how much to reorder, and which suppliers are late. Historical sales alone do not contain warehouses, purchase orders or supplier lead times. This project keeps that distinction explicit: demand can come from a sample generator or from an M5 extract, and the operational tables are synthetic.

## Main objectives

1. Predict daily product demand for the next 28 days.
2. Flag products at risk of stockout.
3. Surface volatile demand.
4. Estimate inventory cover, safety stock and reorder points.
5. Recommend replenishment quantities under a budget and warehouse capacity.
6. Score supplier delivery performance on the synthetic purchase orders.
7. Compare inventory policies on cost, stockouts and service level.
8. Explain recommendations from the calculated tables.
9. Show the results in an interactive dashboard.
10. Answer a fixed set of operational questions without inventing numbers.

## Key features

- Sample data generation with seed 42, so the platform runs before any external download.
- Optional M5 subset loader and optional UCI Online Retail II loader.
- Bronze, silver and gold tables in Parquet, with DuckDB SQL for the gold layer.
- Leakage-safe lags and rolling statistics.
- Naive, seasonal naive and moving-average baselines.
- LightGBM and XGBoost, recursive 28-day forecasts, and local evaluation metrics.
- MLflow tracking when it imports, plus a JSON experiment log either way.
- Safety stock, reorder point, stockout risk and an OR-Tools replenishment model.
- A deterministic copilot. An API key is optional and only rephrases the calculated answer.
- FastAPI and a seven-page Streamlit dashboard that read the same Gold files.

## Architecture

```mermaid
flowchart LR
    subgraph sources [Sources]
        Sample[Synthetic sample]
        M5[Optional M5 extract]
    end
    Sample --> Bronze
    M5 --> Bronze
    Bronze --> Silver --> Gold
    Gold --> Features[Feature table]
    Features --> Models[LightGBM and XGBoost]
    Models --> Forecast[28-day forecast]
    Forecast --> Inventory[Risk and safety stock]
    Inventory --> Optimiser[OR-Tools]
    Gold --> API[FastAPI]
    Forecast --> API
    Inventory --> API
    Optimiser --> API
    API --> Dashboard[Streamlit]
    Gold --> Copilot[Deterministic copilot]
```

Detail is in [docs/architecture.md](docs/architecture.md). Formulas are in [docs/methodology.md](docs/methodology.md). Columns are in [docs/data_dictionary.md](docs/data_dictionary.md).

## Technology stack

| Area | Libraries |
| --- | --- |
| Processing | Python 3.10+, pandas, Polars, DuckDB, PyArrow |
| Forecasting | LightGBM, XGBoost, scikit-learn |
| Optimisation | OR-Tools CP-SAT, with a labeled greedy fallback |
| Serving | FastAPI, Pydantic, Streamlit, Plotly |
| Tracking | MLflow and `artifacts/metrics/experiments.json` |
| Tests | pytest |

Official documentation:

- [LightGBM](https://lightgbm.readthedocs.io/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver)
- [DuckDB](https://duckdb.org/docs/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://docs.streamlit.io/)
- [MLflow](https://mlflow.org/docs/latest/index.html)
- [Polars](https://docs.pola.rs/)
- [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

PySpark and Airflow are optional modules. They are not imported by the default pipeline. A temporal fusion transformer is not included. LSTM training is an optional module and requires PyTorch, which is not installed by default.

## Dataset sources

| Source | Role |
| --- | --- |
| Built-in sample generator | Default demand, prices, calendar, products, warehouses, suppliers, inventory and purchase orders |
| Kaggle M5 Forecasting Accuracy | Optional demand extract when `sales_train_validation.csv`, `calendar.csv` and `sell_prices.csv` are in `data/raw/m5/` |
| UCI Online Retail II | Optional transaction file in `data/raw/uci/`. Not used by the forecast model |

## Dataset limitations

The sample is not M5 and not a real procurement system. `data/synthetic/SYNTHETIC_DATA.md` is written by the generator and lists every synthetic table. In M5 mode the sales identifiers come from the extract, but cost, stock, suppliers, warehouses and purchase orders are still synthetic. Do not report those figures as real supplier performance. UCI transactions are kept separate because the schema and the business context do not match the daily product-store forecast.

## Installation

Verified on Windows 11 with Python 3.10.0 and PowerShell. The code targets Python 3.10 or newer. Python 3.11 is not required.

```powershell
cd "C:\Users\DELL Latitude 5330\Desktop\Intelligent Supply Chain & Demand Forecasting Platform"
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`scripts\run_all.ps1` creates the virtual environment if needed, installs dependencies, and runs the pipeline. Quote the path. It contains spaces and an ampersand.

On macOS or Linux the `Makefile` targets `install`, `test`, `pipeline`, `api` and `dashboard` use `.venv/bin/python`.

## Configuration

`config/settings.yaml` holds the profile, seed, horizon, service-level Z, costs and paths. The default profile is `local_small`: 40 products, 5 stores, 400 days, at most 200 series.

| Profile | Intended machine |
| --- | --- |
| `local_small` | About 8 GB, and the default on this laptop |
| `local_standard` | About 16 GB with several gigabytes free |
| `scalable` | Larger samples and the optional Spark path |

Environment variables, also listed in `.env.example`:

| Variable | Purpose |
| --- | --- |
| `SCP_PROFILE` | `local_small`, `local_standard` or `scalable` |
| `SCP_DATA_SOURCE` | `sample` or `m5` |
| `SCP_PROJECT_ROOT` | Repository root if it cannot be inferred |
| `SCP_N_JOBS` | Tree training threads. Default 4 |
| `OPENAI_API_KEY` or `LLM_API_KEY` | Optional. Blank keeps the deterministic copilot |
| `OPENAI_BASE_URL` | OpenAI-compatible base URL |
| `LLM_MODEL` | Chat model used only to rephrase |

No API key is stored in the repository.

## Data ingestion

Sample mode:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m src.cli generate
.\.venv\Scripts\python.exe -m src.cli bronze --force
.\.venv\Scripts\python.exe -m src.cli silver
.\.venv\Scripts\python.exe -m src.cli gold
```

`python -m src.cli all` runs generation, bronze, silver, gold, features, training, the forward forecast, inventory, optimisation, supplier scores and the EDA report.

M5 mode, after the three official files are in `data/raw/m5/`:

```powershell
$env:SCP_DATA_SOURCE = "m5"
.\.venv\Scripts\python.exe -m src.cli ingest-m5 --max-series 200
.\.venv\Scripts\python.exe -m src.cli bronze --force
.\.venv\Scripts\python.exe -m src.cli silver
.\.venv\Scripts\python.exe -m src.cli gold
```

The loader does not read the full M5 sales file into pandas. DuckDB selects a hash-ordered subset, then only those series are unpivoted. Download instructions: https://www.kaggle.com/competitions/m5-forecasting-accuracy

UCI, optional:

```powershell
.\.venv\Scripts\python.exe -m src.cli ingest-uci
```

A missing file is skipped. An `.xlsx` file needs `openpyxl`, which is not in the default requirements.

## Training

```powershell
.\.venv\Scripts\python.exe -m src.cli features
.\.venv\Scripts\python.exe -m src.cli train
```

Training writes:

- `artifacts/models/lightgbm.joblib`
- `artifacts/models/xgboost.joblib` when that fit succeeds
- `artifacts/models/selected_model.json`
- `artifacts/metrics/evaluation.json`
- `artifacts/metrics/backtest_predictions.parquet`
- `artifacts/metrics/experiments.json`

The split is chronological. The last 28 days are the holdout. The previous 28 days are validation for early stopping. Rows are not shuffled. The selected model is the lower holdout WAPE among the trained tree models.

## Forecasting

```powershell
.\.venv\Scripts\python.exe -m src.cli forecast
```

The operational forecast starts the day after the last actual sale. Each predicted day is appended before the next day is built. Future actuals are not used. Approximate intervals widen with the square root of the horizon day. They are not quantile-model intervals. Output: `data/gold/forecasts.parquet` and `artifacts/forecasts/forecast_28d.parquet`.

Notebook: `notebooks/02_demand_forecasting.ipynb`.

## Optimization

```powershell
.\.venv\Scripts\python.exe -m src.cli inventory
.\.venv\Scripts\python.exe -m src.cli optimize
```

Inventory writes safety stock, reorder points and risk to `data/gold/inventory_position.parquet`. Optimisation overwrites `data/gold/recommendations.parquet` and writes `artifacts/reports/optimization.json` and `artifacts/reports/policy_comparison.json`.

The solver minimises ordering cost, holding cost and stockout cost for one replenishment cycle. It respects remaining warehouse capacity, supplier capacity, minimum order quantity, minimum order value and the procurement budget. A greedy result is stored with method `heuristic_fallback` and `optimal: false`. It is not an optimal solution.

The comparison replays three policies on the forecast horizon: leave current open orders as they are, order with the reorder-point rule, and order with the solver quantities.

Notebook: `notebooks/03_inventory_optimization.ipynb`.

## API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Swagger is at http://127.0.0.1:8000/docs.

| Method | Path |
| --- | --- |
| GET | `/health` |
| GET | `/api/products` |
| GET | `/api/warehouses` |
| GET | `/api/sales/summary` |
| GET | `/api/forecast` |
| GET | `/api/forecast/{product_id}` |
| GET | `/api/inventory/summary` |
| GET | `/api/inventory/risks` |
| GET | `/api/inventory/recommendations` |
| POST | `/api/inventory/optimize` |
| GET | `/api/suppliers/performance` |
| GET | `/api/models/metrics` |
| GET | `/api/models/experiments` |
| POST | `/api/copilot/chat` |

Missing Gold data returns 409. Invalid input returns 422. The copilot cannot place orders.

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

The dashboard reads the Gold files directly. The API process does not have to be running.

| Page | Contents |
| --- | --- |
| Executive Overview | Revenue, volume, inventory value, risk and category charts from the loaded tables |
| Demand Forecasting | Product and store selectors, history, 28-day forecast, holdout comparison |
| Inventory Intelligence | Stock, safety stock, reorder point, cover and risk filters |
| Replenishment Optimization | Recommendations and a scenario form that recalculates without saving over the Gold file |
| Supplier Analytics | Delivery metrics on synthetic purchase orders |
| AI Copilot | Grounded answers, sources, and a refusal if asked to place an order |
| Model Monitoring | Offline holdout metrics. It does not invent production drift |

## Docker

`docker compose up --build` starts the API on port 8000 and Streamlit on port 8501. Both mount `./data` and `./artifacts`. Run `python -m src.cli all` on the host or inside the API container before expecting figures.

Docker was not installed on the development laptop, so the image was not built or run here. If `docker` is not recognised, install Docker Desktop and reopen the terminal. More notes are in [docs/deployment.md](docs/deployment.md).

## Testing

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest
```

Tests cover ingestion, silver and gold, lag and leakage checks, baselines, a tiny LightGBM fit, safety stock, risk, the solver under a tight budget, the copilot, API errors, a tiny end-to-end pipeline, and Streamlit startup for the overview page. They use a temporary project root. They do not read the full M5 file.

GitHub Actions is in `.github/workflows/tests.yml` and runs pytest on Python 3.10.

## Performance results

The figures below come from the local sample run on this machine. They are not an M5 leaderboard score and they are not a production accuracy claim. The file of record is `artifacts/metrics/evaluation.json`, which is gitignored.

Command: `python -m src.cli all` with profile `local_small` and `data_source=sample`.

Machine: Dell Latitude 5330, 12th Gen Intel Core i5-1245U, 16 GB installed RAM, Windows 11, Python 3.10.0, CPU only. Free RAM at inspection was about 4 GB, which is why `local_small` is the default.

The run finished in 283 seconds. It used 200 product-store series, 80,000 daily rows, a holdout from 2024-12-04 through 2024-12-31, and a forward forecast from 2025-01-01 through 2025-01-28 (5,600 forecast rows). LightGBM was selected because its holdout WAPE was lower than XGBoost. The moving-average baseline was the best baseline and was still higher than LightGBM (`baseline_wape_lower_than_selected` is false).

Holdout metrics from `artifacts/metrics/evaluation.json`:

| Model | MAE | RMSE | WAPE | MASE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 2.183 | 3.504 | 0.173 | 1.026 | -0.729 |
| XGBoost | 2.342 | 3.664 | 0.185 | 1.096 | -1.004 |
| Moving average | 2.458 | 4.000 | 0.195 | 1.171 | 0.041 |
| Naive | 3.092 | 5.314 | 0.245 | 1.451 | 0.526 |
| Seasonal naive | 3.286 | 5.649 | 0.260 | 1.552 | 0.041 |

Values are rounded to three decimals. MASE near 1 means the error is close to the seasonal-naive scale on the training history. Negative bias means the tree forecasts were low on this holdout.

Inventory on the synthetic snapshot: 106 LOW, 47 MEDIUM, 24 HIGH, 23 CRITICAL, 28 overstock flags. The OR-Tools solve was `ortools_cp_sat` with status OPTIMAL, 103 order lines, operational cost 45,642 EUR and purchase cost 154,226 EUR inside the 250,000 EUR budget. On the 28-day forecast simulation, service level was 0.691 with no new orders, 0.796 with the reorder-point policy, and 0.960 with the optimised quantities. Stock, suppliers and purchase orders in that comparison are synthetic. The exact rows are in `artifacts/reports/policy_comparison.json`.

## Screenshots

Screenshots from the local Streamlit session. The capture frame is narrower than a desktop window, so some currency figures are clipped in the image. The page itself shows the full values.

![Executive overview](docs/images/01_executive_overview.png)

![Demand forecasting](docs/images/02_demand_forecasting.png)

![Supply chain copilot](docs/images/06_ai_copilot.png)

## Future improvements

- Multi-period replenishment instead of a single cycle.
- Quantile models for the forecast intervals.
- More than one walk-forward origin on a larger machine.
- Delta Lake if a cloud table format is required.
- A real M5 training run once the official files are downloaded.
- Production prediction logging before any drift chart is added.

## Repository description

Suggested GitHub description and topics are in [docs/GITHUB.md](docs/GITHUB.md).

Large data, model files, metrics and `.env` are gitignored. Do not commit API keys.
