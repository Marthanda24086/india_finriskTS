# 15 — EXPERIMENT TRACKING

> **Status: 🟡 Partial.** Artefacts are written to disk in a consistent layout, and environment/git
> helpers exist — but `configs/experiments.yaml` is never read, no run ID is recorded, no metric log
> exists, and `get_environment_info()` has no call site (audit F12).

---

## 1. What is actually recorded today

| Artefact | Path | Written by |
|---|---|---|
| Baseline metrics + DM | `reports/tables/phase3_baseline_results.md` | `run_baselines.py` |
| ML metrics + H1 ablation | `reports/tables/phase4_ml_results.md`, `phase4_h1_ablation.md` | `run_ml_experiments.py` |
| Deep metrics | `reports/tables/phase5_deep_results.md` | `run_deep_experiments.py` |
| Regime tables | `reports/tables/phase6_regime_results.md` | `run_regime_experiments.py` |
| Coverage + VaR backtest | `reports/tables/phase7_conformal_coverage.md`, `phase7_risk_backtest.md` | `run_uncertainty_experiments.py` |
| Figures | `reports/figures/*.png` | all of the above |
| Prediction sets | `runs/*_validation_preds.parquet` | `run_ml_experiments.py` (3 files) |
| Hardware benchmark | `reports/optimization/*.json`, `*.csv`, `*.md` | `scripts/benchmark_*.py` |
| Model checkpoint | `models/checkpoints/mlp_volatility.onnx` | `models/mlp_onnx.py` |

That is a coherent **file-based** tracking scheme: one script per phase, deterministic output paths,
markdown tables that render on GitHub. For a single-researcher project it is sufficient, and better
than a half-configured MLflow.

---

## 2. What is missing

| Item | Status | Consequence |
|---|---|---|
| **Run ID / timestamp** | ❌ | you cannot tell whether `phase4_ml_results.md` reflects today's code |
| **Config snapshot** | ❌ | hyper-parameters used are hardcoded in the script, not recorded |
| **Environment record** | ⚠️ functions exist, never called | `get_environment_info()` and `get_git_commit_hash()` are dead code |
| **Data hash in results** | ⚠️ hashes exist in `data/raw/manifest.json`, never copied to results | cannot prove which data a table came from |
| **Metric log** | ❌ | no time series of "QLIKE over successive runs" |
| **Seeds** | ⚠️ partial — `random_state=42` everywhere, but EGARCH is unseeded (F4) | one model is not reproducible |
| **Per-model `n_evaluated`** | ❌ | fabricated rows are invisible (F5, F7) |
| `configs/experiments.yaml` | ❌ never read | the experiment IDs in it are decorative |

---

## 3. The minimum viable upgrade (R7 compliance, ~30 lines)

Add one helper and call it from each `run_*.py`:

```python
# src/indiafints/utils/run_manifest.py
import hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, torch

def write_run_manifest(out_dir: Path, phase: str, config: dict, data_paths: list[str]) -> Path:
    manifest = {
        "phase": phase,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip(),
        "git_dirty": bool(subprocess.run(["git", "diff", "--quiet"]).returncode),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "torch": torch.__version__},
        "cuda_executable": None,   # fill if torch present
        "config": config,
        "data_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for p in data_paths},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{phase}_{manifest['timestamp_utc'][:19].replace(':','')}.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path
```

Then in each script, immediately after loading the data:

```python
write_run_manifest(Path("runs/manifests"), "phase4",
                   config={"lightgbm": {"n_estimators": 200, "learning_rate": 0.03,
                                        "max_depth": 4, "num_leaves": 15}},
                   data_paths=["data/processed/train_features_scaled.parquet"])
```

This satisfies R7 (config, seed, commit, data hash, versions) with no new dependency and no service.
Note `git_dirty`: an uncommitted working tree is the single most common reason a "reproducible" run is
not reproducible, and it costs one subprocess call to record.

---

## 4. Seeds

| Component | Seeded? |
|---|---|
| `LinearVolatilityModel` | ✅ `random_state=42` |
| `TreeVolatilityModel` | ✅ `random_state=42` |
| `DeepVolatilityModel` | ✅ `torch.manual_seed(self.seed)` at network build |
| `RollingConformalPredictor` | ✅ deterministic (no RNG) |
| **EGARCH multi-step simulation** | ❌ **unseeded** — audit F4 |
| `RandomForestRegressor(n_jobs=-1)` | ⚠️ deterministic given `random_state`, but thread scheduling can change float summation order in rare cases |

Fix F4:

```python
np.random.seed(42)          # before self.fitted_res.forecast(method="simulation", ...)
```
and record in the results table caption: "EGARCH figures are Monte-Carlo estimates over 250 paths with
seed 42."

---

## 5. Reproducing a reported number

The chain that must hold:

```
data hash → feature build → split parquets → model config → prediction parquet → metric function
```

Today you can reproduce a number by rerunning the script, but you cannot *prove* it matches, because
the config and hash are not attached to the output. With §3 in place the chain becomes:

```
python scripts/run_ml_experiments.py
# → runs/manifests/phase4_20261104T120000.json  (commit, hash, config)
# → reports/tables/phase4_ml_results.md
```

and a reviewer can diff the manifest against their own run. That is what R7 actually asks for.

See [../operations/06_REPRODUCIBILITY.md](../operations/06_REPRODUCIBILITY.md) for the full protocol.

---

## 6. Is a tracking service worth it?

No, at this scale. MLflow, W&B or DVC would each add a dependency, a store and a UI for a project with
~10 runs. The rule of thumb: adopt a tracker when you cannot answer "which run produced this number?"
from the filesystem alone. Here you can (one script per phase), so the file-based scheme is correct —
it just needs the manifest. Record this decision; it is the kind of thing a reviewer asks about.

---

## 7. Exercises

1. **Manifest.** Implement §3, call it from `run_baselines.py`, and inspect the JSON. Does `git_dirty`
   come out `true` on your working tree right now?
2. **Prove reproducibility.** Run `run_baselines.py` twice and diff the two markdown tables. Which
   rows differ, and does the difference match the unseeded-EGARCH prediction?
3. **Seed EGARCH.** Add `np.random.seed(42)`, rerun twice, and confirm the tables are now identical.
4. **Hash chain.** Add the training-data SHA-256 to the manifest and to the table caption. Then modify
   one value in a parquet and confirm the hash changes and the old manifest no longer matches.
5. **Metric log.** Append `{timestamp, phase, model, qlike}` to `runs/metrics.csv` on every run. After
   three runs, plot QLIKE over time — is your model drifting or is the data?

---

## 8. Where to go next

Implementation ends here. Continue with the hardware handbook at
[../hardware/01_SYSTEM_HARDWARE.md](../hardware/01_SYSTEM_HARDWARE.md), or the research handbook at
[../research/01_RESEARCH_OBJECTIVES.md](../research/01_RESEARCH_OBJECTIVES.md).
