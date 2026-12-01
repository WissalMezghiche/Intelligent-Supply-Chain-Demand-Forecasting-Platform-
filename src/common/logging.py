"""Logging setup shared by the CLI, API and training jobs."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

import yaml

from src.common.config import Settings, package_root


def configure_logging(settings: Settings | None = None) -> None:
    """Configure console and file logging from config/logging.yaml."""
    root = settings.project_root if settings is not None else package_root()
    log_dir = root / "artifacts" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "config" / "logging.yaml"
    if not cfg_path.exists():
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        return
    with cfg_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    file_handler = config.get("handlers", {}).get("file", {})
    file_handler["filename"] = str(Path(log_dir) / "platform.log")
    logging.config.dictConfig(config)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
