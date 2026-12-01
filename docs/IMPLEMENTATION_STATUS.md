# Implementation status

Updated after the local sample run on 1 December 2026.

## Environment

- Windows 11, Dell Latitude 5330, Intel Core i5-1245U, 16 GB installed, about 4 GB free at inspection.
- Python 3.10.0. Python 3.11 is not installed. The tested commands use 3.10.
- Docker is not installed. The Compose file was not built here.
- Git is installed. No commit was created.
- Profile: `local_small`.

## Definition of done

- [x] Project structure created.
- [x] Sample dataset generation works. Seed 42, 80,000 sales rows, history 2023-11-28 to 2024-12-31.
- [x] M5 ingestion is implemented and covered by a unit test on a tiny wide file. The official Kaggle files are not on this machine, so a full M5 extract was not run.
- [x] Bronze, silver and gold ran on the sample. Silver report `passed: true`.
- [x] DuckDB gold queries wrote daily sales, product history, warehouse summary and supplier performance.
- [x] Feature engineering wrote 80,000 rows and 200 series. Lag and leakage tests passed.
- [x] Naive, seasonal naive and moving-average baselines were scored on the holdout.
- [x] LightGBM training completed. Selected model. Holdout WAPE 0.173.
- [x] XGBoost training completed. Holdout WAPE 0.185.
- [x] Forecast evaluation wrote `artifacts/metrics/evaluation.json`.
- [x] 28-day forecast written: 5,600 rows, 2025-01-01 to 2025-01-28.
- [x] Inventory analytics wrote 200 positions.
- [x] Safety stock and reorder points are calculated. Raw safety stock stays a placeholder zero.
- [x] Stockout risk: 106 LOW, 47 MEDIUM, 24 HIGH, 23 CRITICAL. The dashboard CRITICAL filter showed 23 positions.
- [x] OR-Tools CP-SAT returned OPTIMAL, 103 order lines. A live API call with a 10,000 EUR budget and `save: false` also returned OPTIMAL and stayed under the budget.
- [x] Supplier analytics ran on the synthetic purchase orders and the page says the suppliers are simulated.
- [x] The copilot answered a stockout question from `inventory_position.parquet` and `forecasts.parquet`, and refused a request to place an order. No API key is configured.
- [x] Optional LLM rephrase is documented in `.env.example`. A failed rephrase is logged.
- [x] FastAPI is running at http://127.0.0.1:8000. `/health` reported data, forecast, inventory and model ready. OpenAPI lists every required path.
- [x] Streamlit is running at http://127.0.0.1:8502. Port 8501 was already taken by another Python process, so this verification used 8502.
- [x] Executive overview, demand forecasting, inventory filter, replenishment, supplier analytics, copilot and model monitoring were opened. The model page states that the figures are an offline holdout.
- [x] `pytest` exited 0. The default run reported 30 passed and one Starlette/httpx deprecation warning.
- [x] The integration tests, including the tiny pipeline and the overview page test, passed.
- [x] README includes the sample-run metrics, labeled as sample data on this machine.
- [x] Architecture, data dictionary, methodology, model evaluation and deployment docs are written.
- [x] The PowerShell pipeline command completed in 283 seconds.
- [x] Docker files are present and were not executed, because Docker is not installed.
- [x] No invented leaderboard score. The metrics above are the sample holdout.
- [x] No API key is hardcoded.
- [x] Notebooks were executed against the built Gold tables: EDA volume 887,987, selected model lightgbm, solver `ortools_cp_sat` with `optimal = True`.

## Not claimed

- Docker image build or `docker compose up`.
- A run on the official M5 files.
- UCI ingestion. No file was present, and the loader skipped it.
- Production model drift.
- Python 3.11 on this laptop.
