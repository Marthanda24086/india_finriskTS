# DOCUMENTATION VALIDATION

What was checked while writing this documentation set, what could not be checked, and how to
re-verify it yourself. This file exists so that no claim in `docs/` is taken on trust.

**Documentation set completed:** 5 November 2026
**Repository state:** branch `opt/hardware-acceleration`, HEAD `072be10`, working tree dirty
(`docs/` untracked).

---

## 1. Method

| Activity | How | Coverage |
|---|---|---|
| Source inspection | every file under `src/indiafints/` (22 modules) and `scripts/` (14) read in full | complete |
| Test inventory | `grep -c "^def test_"` per file | 68 functions in 11 files |
| Dataset inspection | `pandas.read_parquet` on every file in `data/` | all files |
| Result inspection | every `reports/tables/*.md` and `reports/optimization/*` read | all |
| Environment probe | live Python + torch + onnxruntime queries | see §3 |
| Config inspection | all 5 YAML files read, and each key's consumer traced | all |
| Claim tracing | every number in `docs/` traced to a saved file | see §4 |

Nothing in this documentation set was written from the project plan, from `PROGRESS.md`, or from
`reports/FINAL_REPORT.md` alone. Where those documents disagree with the code, the code wins and
the disagreement is recorded as an audit finding.

---

## 2. Inventory of the documentation set

| Directory | Files | Purpose |
|---|---|---|
| `docs/` (root) | 11 | `00`–`06` core sequence, `README.md`, `hypotheses.md`, `sources.md`, this file |
| `docs/concepts/` | 17 | mathematics and finance theory |
| `docs/implementation/` | 15 | how the code implements each stage |
| `docs/hardware/` | 10 | the specific machine, measured |
| `docs/research/` | 9 | objectives, hypotheses, literature, design, inference, limitations |
| `docs/operations/` | 8 | commands, config, data, models, troubleshooting, reproducibility, testing, upgrades |
| `docs/learning/` | 8 | 12-week roadmap plus seven study modules |
| `docs/templates/` | 6 | experiment, paper, model card, upgrade, bug, weekly progress |
| `docs/theory/` | 8 | per-phase notes written during execution (pre-existing, not replaced) |
| **Total Markdown** | **92** | verified with `find . -name "*.md" \| wc -l` |
| `docs/diagrams/` | 5 | Mermaid `.mmd` sources (also inlined in `03_SYSTEM_ARCHITECTURE.md`) |

---

## 3. Verified by execution

| Check | Command | Result |
|---|---|---|
| Test count | `grep -h "^def test_" tests/*.py \| wc -l` | **68** |
| Test files | `ls tests/test_*.py \| wc -l` | **11** |
| Raw row counts | parquet read | NSEI 4 619, NSEBANK 4 634, INDIAVIX 4 572 |
| Aligned panel | parquet read | **4 619 × 23** |
| Feature/target shapes | parquet read | train (2 869, 65)/(2 869, 6); validation (498, 65)/(498, 6); test (1 187, 65)/(1 187, 6) |
| Feature group counts | `feature_metadata.json` | returns 25, volatility 25, cross_asset 15 → **65** |
| Target columns | parquet read | `target_rv_5d`, `target_rvol_5d`, `target_log_rvol_5d`, `target_annualized_rvol_5d`, `target_parkinson_5d`, `target_garman_klass_5d` |
| Split boundaries | index min/max | 2008-03-28→2019-12-31 / 2020-01-01→2021-12-31 / 2022-01-03→2026-10-23 |
| Prediction files | parquet read | 498 × 5, 498 × 7, 498 × 6 |
| Raw hashes | `manifest.json` | three SHA-256 values recorded (docs/operations/03 §2) |
| Python | live probe | 3.12.13 |
| torch | live probe | 2.14.1+cu130, CC (12, 0), executable |
| ONNX Runtime providers | live probe | `DmlExecutionProvider`, `CPUExecutionProvider` — **no NPU provider** |
| Streamlit | import probe | **absent** → F1 confirmed |
| Config consumers | code trace | `models.yaml` and `experiments.yaml` unread → F12 confirmed |

---

## 4. Claims deliberately not asserted

These would be **fabrication** under Rule R1, so they are marked as unverified rather than filled
in.

| Topic | Status in this documentation |
|---|---|
| NPU execution | **unverified.** No `VitisAIExecutionProvider` installed; the "NPU" benchmark runs DirectML, which likely targets the iGPU. Stated as such everywhere (F14). |
| 50 TOPS | vendor rating, not measured. Never quoted as a benchmark result. |
| Foundation models (H4) | **not tested**, no code. Every mention says so (F3). |
| ES backtest | absent. H7's ES clause is untested (F17). |
| Dashboard behaviour | **not verified** — it cannot start. Described from source reading only. |
| `docs/sources.md` version table | stale (F11); superseded by the live probe in `operations/06` §2. |
| Exact EGARCH values | Monte-Carlo, unseeded; quoted from the saved table with that caveat. |
| Intraday realised variance | absent by design; the target is a close-to-close proxy. |
| Any citation not opened | marked **UNVERIFIED** in `research/03_LITERATURE_REVIEW.md`. |

---

## 5. Known inconsistencies inside the repository

Recorded, not silently fixed (fixing them is U3 in `operations/08`):

| # | Inconsistency | Where | Finding |
|---|---|---|---|
| 1 | "9-point validation" vs 8 implemented checks | `data/validation.py` docstring | audit §1 |
| 2 | H4 = foundation models vs H4 = "domain realism" | `hypotheses.md` vs `FINAL_REPORT.md` | F3 |
| 3 | "55 tests" badge vs 68 tests | `README.md` | F11 |
| 4 | torch `+cu126` vs installed `+cu130` | `docs/sources.md` | F11 |
| 5 | Three regime threshold definitions | detector / uncertainty script / `predict_live` | F6 |
| 6 | H1 ablation column counts 50/59 vs actual 44/52 | `phase4_h1_ablation.md` | §1 audit |
| 7 | `configs/models.yaml` `garch.dist: skewt` vs `StudentsT` in code | `models/garch.py` | F12 |
| 8 | `var_backtest_exceedances.png` vs `var_backtest_breaches.png` | `dashboard/app.py` | F1 |

The documentation set describes the repository **as it is**, including these. It does not
describe an intended future state as if it existed.

---

## 6. Re-verifying this set

```bash
# 1. every internal link resolves
cd docs && for f in $(find . -name "*.md"); do
  grep -o '](\([^)]*\.md\))' "$f" | sed 's/](//;s/)//' | while read l; do
    [ -e "$(dirname "$f")/$l" ] || echo "BROKEN: $f -> $l"
  done
done

# 2. counts still match
grep -h "^def test_" ../tests/test_*.py | wc -l
find . -name "*.md" | wc -l

# 3. the environment is still the audited one
../.venv/Scripts/python.exe -c "import torch;print(torch.__version__)"

# 4. the leakage gate still passes
uv run pytest ../tests/test_no_leakage.py -q
```

If counts have moved, update the specific table that quotes them — do not add a new claim about
"the current state" somewhere else.

---

## 7. What this set is and is not

**Is:** a description of 109 tracked files, 68 tests, 4 619 days of data, 12 evaluated models, 7
hypotheses and their actual verdicts — with the defects named.

**Is not:** a report of results. `reports/tables/*.md` contains the numbers; this set explains
where they come from, how far to trust them, and what would change them.
