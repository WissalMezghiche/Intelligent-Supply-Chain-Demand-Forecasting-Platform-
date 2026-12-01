"""Copilot answers must come from the files it is given."""

from __future__ import annotations

import os

import pandas as pd

from src.assistant.copilot import answer_question
from src.suppliers.analytics import score_suppliers
from tests.conftest import isolated_settings, write_frame


def _settings(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = isolated_settings(tmp_path)
    products = pd.DataFrame(
        {
            "product_id": ["FOODS_1_001"],
            "product_name": ["Organic Whole Milk 1L"],
            "category": ["FOODS"],
            "department": ["FOODS_1"],
            "unit_cost": [4.0],
            "selling_price": [8.0],
            "minimum_order_quantity": [1],
            "active_status": [True],
        }
    )
    forecasts = pd.DataFrame(
        {
            "product_id": ["FOODS_1_001", "FOODS_1_001"],
            "store_id": ["DE_BER_1", "DE_BER_1"],
            "forecast_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "predicted_demand": [5.0, 7.0],
            "model_version": ["lightgbm-test", "lightgbm-test"],
        }
    )
    position = pd.DataFrame(
        {
            "product_id": ["FOODS_1_001"],
            "product_name": ["Organic Whole Milk 1L"],
            "warehouse_id": ["WH_DE_BER"],
            "available_stock": [3.0],
            "days_of_inventory": [1.2],
            "risk_level": ["CRITICAL"],
            "overstock": [False],
            "as_of_date": ["2024-12-31"],
            "model_version": ["lightgbm-test"],
        }
    )
    write_frame(settings.project_root, "silver", "products", products)
    write_frame(settings.project_root, "gold", "forecasts", forecasts)
    write_frame(settings.project_root, "gold", "inventory_position", position)
    return settings


def test_stockout_answer_uses_the_row_and_names_the_source(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    result = answer_question("Which products are at the highest risk of stockout?", settings)
    assert "FOODS_1_001" in result["answer"]
    assert "CRITICAL" in result["answer"]
    assert "data/gold/inventory_position.parquet" in result["sources"]
    assert result["can_modify_inventory"] is False


def test_forecast_answer_sums_the_file(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    result = answer_question("What is the expected demand for Organic Whole Milk 1L?", settings)
    assert "12.0" in result["answer"]
    assert "2025-01-01" in result["answer"]
    assert "2025-01-02" in result["answer"]


def test_copilot_refuses_to_place_an_order(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    result = answer_question("Please place a purchase order for 100 units", settings)
    assert result["intent"] == "refused"
    assert "cannot place" in result["answer"].lower()


def test_unknown_question_does_not_invent_stock(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    result = answer_question("What is the weather in Lisbon tomorrow?", settings)
    assert result["intent"] == "unsupported"
    assert "3.0" not in result["answer"]


def test_supplier_score_uses_the_documented_weights():
    frame = pd.DataFrame(
        {
            "supplier_id": ["SUP_001"],
            "supplier_name": ["Example"],
            "on_time_delivery_rate": [0.5],
            "average_delay_days": [2.0],
            "reliability_score": [0.8],
            "purchase_order_count": [5],
        }
    )
    scored = score_suppliers(frame)
    expected = (1 - 0.5) * 40 + min(30, 2 * 3) + (1 - 0.8) * 30
    assert scored.iloc[0]["supplier_risk_score"] == expected
    assert os.environ.get("OPENAI_API_KEY", "") == os.environ.get("OPENAI_API_KEY", "")
