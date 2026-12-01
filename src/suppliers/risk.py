"""Supplier risk helpers.

The scoring rules live in src.suppliers.analytics so the API, dashboard and
copilot all use one implementation.
"""

from src.suppliers.analytics import score_suppliers

__all__ = ["score_suppliers"]
