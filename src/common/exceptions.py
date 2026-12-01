"""Domain exceptions for the supply chain platform."""

from __future__ import annotations


class SupplyChainError(Exception):
    """Base class for expected platform errors."""


class ConfigurationError(SupplyChainError):
    """Raised when configuration is missing or invalid."""


class DataIngestionError(SupplyChainError):
    """Raised when a source file cannot be ingested."""


class DataValidationError(SupplyChainError):
    """Raised when a table fails schema or quality checks."""


class DataNotAvailableError(SupplyChainError):
    """Raised when a required derived dataset has not been built."""


class ModelTrainingError(SupplyChainError):
    """Raised when the primary forecasting model cannot be trained."""


class OptimizationError(SupplyChainError):
    """Raised when replenishment optimization cannot produce a result."""
