.PHONY: install test sample pipeline api dashboard

PYTHON ?= .venv/bin/python

install:
	python -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest

sample:
	$(PYTHON) -m src.cli generate

pipeline:
	$(PYTHON) -m src.cli all

api:
	$(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py
