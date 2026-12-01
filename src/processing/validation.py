"""Schema checks, duplicate detection and data-quality reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.common.exceptions import DataValidationError
from src.processing.schemas import BUSINESS_KEYS, TABLES, ColumnSpec


@dataclass
class TableQuality:
    table: str
    rows_in: int
    rows_out: int = 0
    duplicates_removed: int = 0
    invalid_removed: int = 0
    missing_dates_filled: int = 0
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "duplicates_removed": self.duplicates_removed,
            "invalid_removed": self.invalid_removed,
            "missing_dates_filled": self.missing_dates_filled,
            "issues": self.issues,
        }


def require_columns(frame: pd.DataFrame, table: str) -> None:
    """Raise if a required column is absent."""
    specs = TABLES[table]
    missing = [spec.name for spec in specs if spec.required and spec.name not in frame.columns]
    if missing:
        raise DataValidationError(f"{table} is missing required columns: {missing}")


def coerce_types(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Coerce known columns to the declared kinds. Unknown extra columns are kept."""
    specs: tuple[ColumnSpec, ...] = TABLES[table]
    result = frame.copy()
    for spec in specs:
        if spec.name not in result.columns:
            if spec.required:
                raise DataValidationError(f"{table} is missing column {spec.name}")
            continue
        if spec.kind == "string":
            result[spec.name] = result[spec.name].astype("string")
        elif spec.kind == "float":
            result[spec.name] = pd.to_numeric(result[spec.name], errors="coerce")
        elif spec.kind == "int":
            numeric = pd.to_numeric(result[spec.name], errors="coerce")
            result[spec.name] = numeric.round().astype("Int64")
        elif spec.kind == "date":
            result[spec.name] = pd.to_datetime(result[spec.name], errors="coerce")
        elif spec.kind == "bool":
            result[spec.name] = result[spec.name].map(_as_bool)
        else:
            raise DataValidationError(f"Unsupported column kind {spec.kind}")
    return result


def _as_bool(value: object) -> bool | pd.NA:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "active"}:
        return True
    if text in {"0", "false", "no", "n", "inactive"}:
        return False
    return pd.NA


def drop_duplicate_keys(frame: pd.DataFrame, table: str) -> tuple[pd.DataFrame, int]:
    keys = [key for key in BUSINESS_KEYS[table] if key in frame.columns]
    if not keys:
        return frame, 0
    before = len(frame)
    cleaned = frame.drop_duplicates(subset=keys, keep="last")
    return cleaned, before - len(cleaned)


def null_violations(frame: pd.DataFrame, table: str) -> pd.Series:
    """Return a boolean mask of rows that violate non-null constraints."""
    mask = pd.Series(False, index=frame.index)
    for spec in TABLES[table]:
        if spec.nullable or spec.name not in frame.columns:
            continue
        mask = mask | frame[spec.name].isna()
    return mask
