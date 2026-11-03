.PHONY: setup check test lint format download validate features baselines ml deep regimes uncertainty figures predict benchmark-hardware dashboard clean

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

features:
	uv run python scripts/build_features.py --config configs/features.yaml

baselines:
	uv run python scripts/run_baselines.py

ml:
	uv run python scripts/run_ml_experiments.py

deep:
	uv run python scripts/run_deep_experiments.py

regimes:
	uv run python scripts/run_regime_experiments.py

uncertainty:
	uv run python scripts/run_uncertainty_experiments.py

figures:
	uv run python scripts/generate_phase7_figures.py

predict:
	uv run python scripts/predict_live.py

benchmark-hardware:
	uv run python scripts/benchmark_nvidia_gpu.py
	uv run python scripts/benchmark_amd_npu.py

dashboard:
	uv run streamlit run dashboard/app.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
