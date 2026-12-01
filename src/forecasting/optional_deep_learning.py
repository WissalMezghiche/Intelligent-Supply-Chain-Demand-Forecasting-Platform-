"""Optional LSTM experiment.

This module is not used by the default pipeline. PyTorch is intentionally absent
from requirements.txt because a CPU laptop does not need it for the operational
forecast. A Temporal Fusion Transformer is not bundled: a correct TFT stack is
large, and the project standard is the LightGBM recursive forecaster.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def train_lstm_experiment(
    series: np.ndarray,
    lookback: int = 28,
    horizon: int = 7,
    epochs: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a small LSTM on one univariate series and return the loss history.

    The series must already be a chronological 1-D array. This function does not
    read project data by itself and is not called by `python -m src.cli all`.
    """
    if not torch_available():
        raise ImportError(
            "PyTorch is not installed. The operational forecaster is LightGBM. "
            "Install torch separately before running this experiment."
        )
    import torch
    from torch import nn

    values = np.asarray(series, dtype=np.float32)
    if len(values) <= lookback + horizon:
        raise ValueError("Series is too short for the requested lookback and horizon")
    torch.manual_seed(seed)
    windows = []
    targets = []
    for end in range(lookback, len(values) - horizon + 1):
        windows.append(values[end - lookback : end])
        targets.append(values[end : end + horizon])
    inputs = torch.tensor(np.array(windows)[:, :, None])
    outputs = torch.tensor(np.array(targets))

    class SmallLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
            self.output = nn.Linear(16, horizon)

        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            encoded, _state = self.lstm(batch)
            return self.output(encoded[:, -1, :])

    model = SmallLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    history: list[float] = []
    model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), outputs)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    return {"epochs": epochs, "loss_history": history, "final_loss": history[-1], "backend": "torch-lstm"}
