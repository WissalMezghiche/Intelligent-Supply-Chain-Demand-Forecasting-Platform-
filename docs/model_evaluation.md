# Model evaluation

The evaluation file is `artifacts/metrics/evaluation.json`. It is produced by `python -m src.cli train` and is not stored in git.

The holdout is a single 28-day origin at the end of the available history. `walk_forward_origins` is 1 in `local_small`. Additional origins would retrain; that cost is left to the larger profiles and is not claimed as a result here.

Backtest rows are in `artifacts/metrics/backtest_predictions.parquet`. The forward forecast, which starts the day after the last actual sale, is in `data/gold/forecasts.parquet`. Holdout accuracy does not describe that forward window, because those dates have no actuals yet.

Model files:

- `artifacts/models/lightgbm.joblib`
- `artifacts/models/xgboost.joblib` when training succeeds
- `artifacts/models/selected_model.json` points at the lower-WAPE machine-learning model

MLflow writes under `artifacts/mlruns` when the import succeeds. The same run is always appended to `artifacts/metrics/experiments.json`, including when MLflow cannot log.

The monitoring page shows this offline holdout. It does not show production drift, because production predictions were not collected.

## Sample run on this laptop

Profile `local_small`, source `sample`, 200 series, holdout 2024-12-04 to 2024-12-31, 5,600 predictions. Selected model: LightGBM (`lightgbm-20261201170233`). The moving-average baseline WAPE was higher than the selected model. Rounded from `evaluation.json`:

| Model | MAE | RMSE | WAPE | MASE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 2.183 | 3.504 | 0.173 | 1.026 | -0.729 |
| XGBoost | 2.342 | 3.664 | 0.185 | 1.096 | -1.004 |
| Moving average | 2.458 | 4.000 | 0.195 | 1.171 | 0.041 |
| Naive | 3.092 | 5.314 | 0.245 | 1.451 | 0.526 |
| Seasonal naive | 3.286 | 5.649 | 0.260 | 1.552 | 0.041 |

These figures describe the synthetic sample on this machine. They are not an M5 leaderboard score.
