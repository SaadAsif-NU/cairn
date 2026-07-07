.PHONY: install test lint format format-check typecheck check clean

install:
	pip install -e ".[dev]"

test:
	pytest --cov=cairn --cov-report=term-missing --cov-fail-under=85

lint:
	ruff check cairn tests

format:
	ruff format cairn tests

format-check:
	ruff format --check cairn tests

typecheck:
	mypy cairn

check: lint format-check typecheck test

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
