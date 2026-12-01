# 14 — DASHBOARD

> **Status: ❌ BROKEN (audit F1).** `dashboard/app.py` (148 lines, Streamlit) cannot run. Two
> independent blockers: `streamlit` is not installed and not declared, and three dictionary keys are
> wrong on the first render. This file documents exactly what it intends to do, why it fails, and the
> fix.

---

## 1. What it is meant to be

A single-page Streamlit app with tabs for:
1. **Hardware telemetry** — CPU/GPU/NPU summary from the monitor classes.
2. **Model leaderboard** — QLIKE/MSE per model from the saved tables.
3. **Conformal bands** — forecast with interval ribbon over time.
4. **VaR backtest** — breach markers on a return series.

---

## 2. Blocker 1 — the dependency does not exist

```
$ .venv/Scripts/python -c "import streamlit"
ModuleNotFoundError: No module named 'streamlit'
```

- `streamlit` is **not** in `pyproject.toml`.
- It **is** referenced in `README.md` and the `Makefile` (`make dashboard`).
- `dashboard/app.py` imports it on line 1, so `make dashboard` fails before any Python logic runs.

So a reader who follows the README gets `ModuleNotFoundError: No module named 'streamlit'`. That is the
first failure, and it hides the second.

**Fix:** add `streamlit = ">=1.40"` to `[project.optional-dependencies] dashboard` (not core), and
update the README to `uv pip install -e ".[dev,dashboard]"`.

---

## 3. Blocker 2 — three KeyErrors

The monitor classes and the dashboard disagree about key names:

| Dashboard reads | Actual key from `get_summary()` | Source |
|---|---|---|
| `cpu_summary['process_memory_mb']` | `process_ram_rss_mb` | `hardware/cpu_monitor.py` |
| `gpu_summary["cuda_available"]` | `gpu_detected` | `hardware/gpu_monitor.py` |
| `gpu_summary['allocated_vram_mb']` | `vram_used_mib` | `hardware/gpu_monitor.py` |
| `gpu_summary.get('compute_capability')` | *not provided at all* | `hardware/gpu_monitor.py` |

There is also a wrong filename:

```python
fig_var = Path("reports/figures/var_backtest_exceedances.png")   # does not exist
# actual: reports/figures/var_backtest_breaches.png
```

**Root cause:** the dashboard was written against an imagined monitor API, not the implemented one.
Nothing in the test suite imports `dashboard/app.py`, so nothing caught it.

**Fix, in six lines:**

```python
cpu_rss   = cpu_summary.get("process_ram_rss_mb", 0.0)
gpu_ok    = gpu_summary.get("gpu_detected", False)
vram_mib  = gpu_summary.get("vram_used_mib", 0.0)
cc        = gpu_summary.get("compute_capability")          # omit the display if None
fig_var   = Path("reports/figures/var_backtest_breaches.png")
if not fig_var.exists():
    st.info("Run scripts/run_uncertainty_experiments.py to generate this figure.")
```

`.get()` with defaults rather than `[]` is the whole lesson: a dashboard must degrade gracefully,
because it is the artefact a reader sees first.

---

## 4. Architecture (as intended)

```
dashboard/app.py
  ├── @st.cache_data  hardware summaries   ← hardware.cpu_monitor / gpu_monitor / npu_monitor
  ├── reads reports/tables/*.md            ← parsed with pd.read_markdown or manual split
  ├── reads runs/*_validation_preds.parquet
  ├── reads reports/figures/*.png          ← st.image
  └── renders st.metric / st.dataframe / st.line_chart per tab
```

No server-side state, no database, no auth. It is a static viewer over artefacts that already exist.

**Design weakness:** parsing markdown tables back into DataFrames is fragile (a column rename breaks
the dashboard silently). The better architecture writes those numbers to JSON/parquet at run time and
has the dashboard read those. That is the fix to make when you touch it:

```python
# in each run_*.py, alongside the markdown:
json.dump(metrics_dict, open(f"reports/metrics/{phase}.json", "w"), indent=2)
# dashboard reads reports/metrics/*.json
```

That also serves R6 (no hand-typed numbers in reports) better than markdown scraping.

---

## 5. How to fix it, in order

1. `pyproject.toml`: add the `dashboard` extra with `streamlit`.
2. Install: `uv pip install -e ".[dev,dashboard]"`.
3. Fix the four key names and the filename (§3).
4. Add a smoke test — the cheapest possible guard:

```python
# tests/test_dashboard.py
def test_dashboard_imports_and_summaries_have_expected_keys():
    from indiafints.hardware.cpu_monitor import CPUMonitor
    from indiafints.hardware.gpu_monitor import GPUMonitor
    cpu = CPUMonitor().get_summary()
    gpu = GPUMonitor().get_summary()
    assert "process_ram_rss_mb" in cpu
    assert "gpu_detected" in gpu
    assert "vram_used_mib" in gpu
```

That test does not import Streamlit (avoiding a heavy dependency in CI) but it would have caught three
of the four defects.

5. Run `streamlit run dashboard/app.py` and confirm all four tabs render with the existing artefacts.

---

## 6. What a good version would add

| Feature | Value |
|---|---|
| Model selector driving the conformal ribbon | makes Phase 7 explorable |
| Regime shading on the forecast plot | makes Phase 6 visible |
| A "forecast at origin $t$" input | connects to `predict_live.py` |
| Interval-score column next to coverage | stops "wide = good" |
| `n_evaluated` per model | exposes F5/F7 |
| Explicit "PROVISIONAL" banner if any input artefact is missing | prevents silent empty charts |

---

## 7. Why this matters more than its size

The dashboard is the only interactive artefact. When someone opens this repository, `make dashboard` is
the first thing they try. A `ModuleNotFoundError` followed by a `KeyError` communicates "this project
does not run", regardless of how good the underlying research is. Fixing it is Priority 0 in
[../operations/08_UPGRADING_THE_PROJECT.md](../operations/08_UPGRADING_THE_PROJECT.md) for exactly that
reason — not because dashboards are important, but because *credibility* is.

---

## 8. Exercises

1. **Reproduce the failure.** Run `make dashboard` and record the exact error. Then
   `.venv/Scripts/python -m streamlit run dashboard/app.py` and record the first `KeyError`.
2. **Fix it.** Apply §5 and confirm all four tabs render. Screenshot the leaderboard tab for `docs/`.
3. **Add the smoke test.** Write `tests/test_dashboard.py` as in §5.4 and confirm it passes and would
   have failed before the fix (revert one key name temporarily).
4. **Move to JSON.** Emit `reports/metrics/phase4.json` from `run_ml_experiments.py` and have the
   dashboard read it instead of the markdown. Confirm the numbers are identical to the table.
5. **Add a chart.** Add a regime-shaded forecast plot: one line for $\hat{RV}$, one for realised,
   background spans coloured by regime. That is the single most informative visual the project could
   have.

---

## 9. Next

[15_EXPERIMENT_TRACKING.md](15_EXPERIMENT_TRACKING.md) — what is recorded, and what a run manifest
would add.
