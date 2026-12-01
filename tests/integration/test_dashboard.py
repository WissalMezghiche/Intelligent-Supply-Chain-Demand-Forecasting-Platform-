"""Dashboard modules import, and a page stops cleanly when data is absent."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.common import money


def test_money_format():
    assert money(None, "EUR") == "Not available"
    assert "EUR" in money(1200, "EUR")


def test_overview_page_handles_missing_data():
    page = Path(__file__).resolve().parents[2] / "dashboard" / "pages" / "1_Executive_Overview.py"
    app = AppTest.from_file(str(page), default_timeout=30)
    app.run()
    assert not app.exception
