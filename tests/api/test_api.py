"""API contract tests."""

from fastapi.testclient import TestClient

from api.main import create_app
from tests.conftest import isolated_settings


def test_health_and_missing_data(tmp_path):
    client = TestClient(create_app(isolated_settings(tmp_path)))
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["data_ready"] is False
    missing = client.get("/api/products")
    assert missing.status_code == 409
    assert missing.json()["error_code"] == "data_not_available"


def test_invalid_chat_and_optimize_payloads(tmp_path):
    client = TestClient(create_app(isolated_settings(tmp_path)))
    assert client.post("/api/copilot/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/copilot/chat", json={}).status_code == 422
    assert client.post("/api/inventory/optimize", json={"procurement_budget": -5}).status_code == 422


def test_unknown_route(tmp_path):
    client = TestClient(create_app(isolated_settings(tmp_path)))
    assert client.get("/api/does-not-exist").status_code == 404
