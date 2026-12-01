# Deployment

Two ways to run the project are documented. Option A was executed on this laptop. Option B is configuration only: Docker was not installed, so the image was not built here.

## Option A — Windows PowerShell

From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.cli all
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

`scripts\run_all.ps1`, `scripts\run_api.ps1` and `scripts\run_dashboard.ps1` wrap the same commands. The shell must be able to run `py -3.10`. This machine has Python 3.10.0. Python 3.11 is not required for the code that was tested.

Set `SCP_PROFILE=local_standard` only when several gigabytes of RAM are free. The default is `local_small`.

Optional M5 files go in `data\raw\m5\`. Then:

```powershell
$env:SCP_DATA_SOURCE = "m5"
.\.venv\Scripts\python.exe -m src.cli ingest-m5 --max-series 200
.\.venv\Scripts\python.exe -m src.cli bronze --force
.\.venv\Scripts\python.exe -m src.cli silver
.\.venv\Scripts\python.exe -m src.cli gold
.\.venv\Scripts\python.exe -m src.cli train
.\.venv\Scripts\python.exe -m src.cli forecast
.\.venv\Scripts\python.exe -m src.cli inventory
.\.venv\Scripts\python.exe -m src.cli optimize
.\.venv\Scripts\python.exe -m src.cli suppliers
```

Download instructions: https://www.kaggle.com/competitions/m5-forecasting-accuracy

Optional UCI file: place a CSV or xlsx in `data\raw\uci\` and run `python -m src.cli ingest-uci`. An xlsx file needs `openpyxl`, which is not in the default requirements. The main pipeline continues if the file is absent.

Optional LLM rephrase: copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Leave it blank to keep the deterministic copilot.

## Option B — Docker

Docker Compose builds the API and the dashboard from `docker/Dockerfile`. Both mount `./data` and `./artifacts`.

```powershell
docker compose up --build
```

The API listens on port 8000 and Streamlit on port 8501. Run the pipeline once on the host, or exec into the API container and run `python -m src.cli all`, before expecting the dashboard to show figures.

If Docker says the command is not recognised, install Docker Desktop and reopen the terminal. That was the state of this laptop during development.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions runs the same command on Python 3.10.

## Spark and Airflow

Neither is started by the default command. See `docs/architecture.md`.
