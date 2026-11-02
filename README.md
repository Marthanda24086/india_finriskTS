# IndiaFinTS-Risk

Reproducible research framework for short-horizon (5-trading-day) volatility forecasting and adaptive uncertainty calibration on Indian financial markets (NIFTY 50, NIFTY Bank, India VIX).

## Project Mission
Can modern multivariate time-series ML and foundation models improve short-horizon volatility forecasting over econometric models, and can regime-aware adaptive uncertainty calibration keep their forecast intervals reliable when market conditions change?

> **Note**: This is NOT a price-prediction project. Null and negative results (e.g. GARCH beating deep models) are valid, publishable findings. We never claim predictive alpha or profitable strategies.

## Non-Negotiable Contract
See [AGENTS.md](AGENTS.md) for the core operating rules (R1 to R12):
- R1: No fabrication.
- R2: Verify before use (logged in `docs/sources.md`).
- R3: Honest execution.
- R4: Time safety (origin $t$ closes at 15:30 IST; no future peeking).
- R5: Test lock (final test set frozen from the start).
- R6: No hand-typed numbers (all generated from disk artifacts).
- R7: Full reproducibility (seeds, configs, data hashes, git commit).
- R8: Laptop-first (CPU runnable).
- R9: Terms and licenses respected.
- R10: Smallest credible version first.
- R11: Gate discipline.
- R12: Teach as you build.

## Quickstart

```bash
# 1. Setup virtual environment
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"

# 2. Run quality checks
uv run ruff check .
uv run pytest tests/ -v

# 3. Download and validate market data
uv run python scripts/download_data.py --config configs/data.yaml
```
