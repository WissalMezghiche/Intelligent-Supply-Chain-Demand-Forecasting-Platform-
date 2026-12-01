"""End-to-end sample pipeline on a tiny profile."""

from fastapi.testclient import TestClient

from api.main import create_app
from src.pipeline import run_all
from tests.conftest import isolated_settings


def test_tiny_pipeline_feeds_the_api(tmp_path):
    settings = isolated_settings(tmp_path)
    report = run_all(settings, force=True)
    assert report["training"]["selected_model"] in {"lightgbm", "xgboost"}
    assert report["forecast"]["rows"] > 0
    assert report["optimization"]["order_lines"] >= 0
    metrics = report["training"]["models"][report["training"]["selected_model"]]
    assert metrics["wape"] is not None
    client = TestClient(create_app(settings))
    assert client.get("/health").json()["forecast_ready"] is True
    summary = client.get("/api/sales/summary")
    assert summary.status_code == 200
    assert summary.json()["total_sales_volume"] > 0
    product_id = client.get("/api/products").json()[0]["product_id"]
    forecast = client.get(f"/api/forecast/{product_id}")
    assert forecast.status_code == 200
    assert forecast.json()["total_predicted_demand"] >= 0
    risks = client.get("/api/inventory/risks")
    assert risks.status_code == 200
    assert risks.json()
    optimized = client.post("/api/inventory/optimize", json={"procurement_budget": 1000, "save": False})
    assert optimized.status_code == 200
    assert optimized.json()["method"] in {"ortools_cp_sat", "heuristic_fallback"}
    chat = client.post("/api/copilot/chat", json={"message": "Which products are at the highest risk of stockout?"})
    assert chat.status_code == 200
    assert chat.json()["can_modify_inventory"] is False
    assert chat.json()["sources"]
