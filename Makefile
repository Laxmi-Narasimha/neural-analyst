PYTHON ?= python3
VENV_PYTHON := .venv/bin/python

.PHONY: help setup dev test demo

help:
	@echo "make setup   create the backend virtualenv and install all dependencies (PYTHON=python3.12 to choose the interpreter)"
	@echo "make dev     run the API on :8000 and the web app on :3000"
	@echo "make test    run the backend test suite"
	@echo "make demo    load the sample datasets and serve the app on :3002"

setup:
	./scripts/setup.sh "$(PYTHON)"

dev:
	./scripts/dev.sh

test:
	cd backend && $(VENV_PYTHON) -m pytest

demo:
	cd backend && $(VENV_PYTHON) -m demo serve
