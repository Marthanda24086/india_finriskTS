.PHONY: setup check test lint format download validate clean

setup:
	uv venv --python 3.12 .venv
	uv pip install -e ".[dev]"

check: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest tests/ -v

download:
	uv run python scripts/download_data.py --config configs/data.yaml

validate:
	uv run python scripts/validate_data.py --config configs/data.yaml

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
