"""Optional Airflow DAG.

Airflow is not required for the laptop workflow and is not installed by default.
The local orchestrator is `python -m src.cli all`.
"""

from __future__ import annotations

from datetime import datetime

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except ImportError:  # pragma: no cover - Airflow is optional
    DAG = None
    BashOperator = None


if DAG is not None and BashOperator is not None:
    with DAG(
        dag_id="supply_chain_local_pipeline",
        start_date=datetime(2024, 1, 1),
        schedule=None,
        catchup=False,
        tags=["supply-chain"],
    ) as dag:
        BashOperator(
            task_id="run_local_pipeline",
            bash_command="python -m src.cli all",
        )
