"""Load YAML settings and resolve project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.common.exceptions import ConfigurationError

PROFILE_KEYS = (
    "n_products",
    "n_stores",
    "n_suppliers",
    "n_days",
    "max_series",
    "train_max_rows",
    "lgb_n_estimators",
    "lgb_learning_rate",
    "lgb_num_leaves",
    "lgb_min_child_samples",
    "xgb_n_estimators",
    "xgb_learning_rate",
    "xgb_max_depth",
    "walk_forward_origins",
    "optimizer_time_limit_seconds",
)

REQUIRED_PATHS = (
    "data",
    "artifacts",
    "raw_sample",
    "raw_m5",
    "raw_uci",
    "bronze",
    "silver",
    "gold",
    "synthetic",
    "models",
    "metrics",
    "reports",
    "forecasts",
    "knowledge",
)


def package_root() -> Path:
    """Return the repository root that contains this source tree."""
    return Path(__file__).resolve().parents[2]


def memory_status() -> tuple[int | None, int | None]:
    """Return total and available physical memory in bytes on Windows."""
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None
        return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except Exception:
        return None, None


@dataclass
class ProfileConfig:
    """Resource profile that controls sample size and model cost."""

    name: str
    n_products: int
    n_stores: int
    n_suppliers: int
    n_days: int
    max_series: int
    train_max_rows: int
    lgb_n_estimators: int
    lgb_learning_rate: float
    lgb_num_leaves: int
    lgb_min_child_samples: int
    xgb_n_estimators: int
    xgb_learning_rate: float
    xgb_max_depth: int
    walk_forward_origins: int
    optimizer_time_limit_seconds: float


@dataclass
class Settings:
    """Resolved application settings."""

    project_name: str
    profile_name: str
    profile: ProfileConfig
    random_seed: int
    forecast_horizon: int
    service_level_z: float
    review_period_days: int
    ordering_cost: float
    stockout_penalty_per_unit: float
    holding_cost_per_unit_day: float
    procurement_budget: float
    currency: str
    data_source: str
    sample_end_date: str
    project_root: Path
    paths: dict[str, str]
    total_memory_bytes: int | None = None
    available_memory_bytes: int | None = None

    def resolve(self, key: str) -> Path:
        if key not in self.paths:
            raise ConfigurationError(f"Unknown path key '{key}'")
        return self.project_root / self.paths[key]

    def ensure_directories(self) -> None:
        for key in self.paths:
            self.resolve(key).mkdir(parents=True, exist_ok=True)
        (self.resolve("artifacts") / "logs").mkdir(parents=True, exist_ok=True)


def _profile(name: str, raw: dict[str, Any]) -> ProfileConfig:
    missing = [key for key in PROFILE_KEYS if key not in raw]
    if missing:
        raise ConfigurationError(f"Profile '{name}' is missing keys: {missing}")
    values = {key: raw[key] for key in PROFILE_KEYS}
    return ProfileConfig(name=name, **values)


def load_settings(
    profile: str | None = None,
    project_root: Path | str | None = None,
    config_path: Path | str | None = None,
) -> Settings:
    """Load settings from YAML, then apply environment and argument overrides."""
    env_root = os.environ.get("SCP_PROJECT_ROOT")
    if project_root is not None:
        root = Path(project_root)
    elif env_root:
        root = Path(env_root)
    else:
        root = package_root()
    root = root.resolve()

    cfg_path = Path(config_path) if config_path else root / "config" / "settings.yaml"
    if not cfg_path.exists():
        raise ConfigurationError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigurationError("settings.yaml must contain a mapping")

    profile_name = profile or os.environ.get("SCP_PROFILE") or raw.get("profile") or "local_small"
    profiles = raw.get("profiles") or {}
    if profile_name not in profiles:
        known = ", ".join(sorted(profiles))
        raise ConfigurationError(f"Unknown profile '{profile_name}'. Available profiles: {known}")

    data_source = os.environ.get("SCP_DATA_SOURCE") or raw.get("data_source") or "sample"
    if data_source not in {"sample", "m5"}:
        raise ConfigurationError("data_source must be 'sample' or 'm5'")

    paths = dict(raw.get("paths") or {})
    missing_paths = [key for key in REQUIRED_PATHS if key not in paths]
    if missing_paths:
        raise ConfigurationError(f"settings.yaml is missing paths: {missing_paths}")

    total, available = memory_status()
    materialize_published_snapshot(root)
    return Settings(
        project_name=str(raw.get("project_name", "Intelligent Supply Chain & Demand Forecasting Platform")),
        profile_name=profile_name,
        profile=_profile(profile_name, profiles[profile_name]),
        random_seed=int(raw.get("random_seed", 42)),
        forecast_horizon=int(raw.get("forecast_horizon", 28)),
        service_level_z=float(raw.get("service_level_z", 1.65)),
        review_period_days=int(raw.get("review_period_days", 7)),
        ordering_cost=float(raw.get("ordering_cost", 25.0)),
        stockout_penalty_per_unit=float(raw.get("stockout_penalty_per_unit", 8.0)),
        holding_cost_per_unit_day=float(raw.get("holding_cost_per_unit_day", 0.02)),
        procurement_budget=float(raw.get("procurement_budget", 250000.0)),
        currency=str(raw.get("currency", "EUR")),
        data_source=str(data_source),
        sample_end_date=str(raw.get("sample_end_date", "2024-12-31")),
        project_root=root,
        paths=paths,
        total_memory_bytes=total,
        available_memory_bytes=available,
    )


def materialize_published_snapshot(root: Path) -> None:
    """Copy the committed sample snapshot when a fresh checkout has no Gold tables.

    Generated Parquet is not part of a normal clone. ``published/`` holds the
    synthetic sample outputs so a hosted app can open without retraining.
    An existing ``data/gold/daily_sales.parquet`` is left unchanged.
    """
    import shutil

    published = root / "published"
    if not (published / "data").exists():
        return
    if (root / "data" / "gold" / "daily_sales.parquet").exists():
        return
    for folder in ("data", "artifacts"):
        source = published / folder
        if source.exists():
            shutil.copytree(source, root / folder, dirs_exist_ok=True)


def n_jobs() -> int:
    """Thread count for tree models. Defaults to a laptop-safe value."""
    raw = os.environ.get("SCP_N_JOBS", "4")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError("SCP_N_JOBS must be an integer") from exc
    return max(1, value)
