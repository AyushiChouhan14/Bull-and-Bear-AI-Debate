PYTHON ?= python3
VENV ?= venv
BIN := $(VENV)/bin

.PHONY: setup run test

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install mypy

run:
	$(BIN)/streamlit run app/main.py

test:
	$(BIN)/pytest
	$(BIN)/mypy
