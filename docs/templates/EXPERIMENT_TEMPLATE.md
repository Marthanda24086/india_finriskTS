# EXPERIMENT TEMPLATE

Copy this file to `docs/experiments/EXP_<id>_<slug>.md` **before** writing code. If you cannot
fill a section, the experiment is not designed yet.

Rules this template enforces: **R1** (no fabrication), **R3** (honest execution), **R4** (time
safety), **R5** (test lock), **R6** (no hand-typed numbers), **R7** (reproducibility).

---

## 1. Identity

| Field | Value |
|---|---|
| Experiment ID | `EXP-____` |
| Author | |
| Date opened | |
| Hypothesis | H_ (see [../hypotheses.md](../hypotheses.md)) — or new: attach the pre-registration |
| Parent phase | Phase _ |
| Status | 📋 designed / 🔄 running / ✅ complete / ⚠️ failed / ❌ abandoned |

## 2. Question and falsification

**Question.** One sentence, ending in a question mark.

**H0.** The null in terms of a measurable quantity (e.g. "QLIKE_A − QLIKE_B ≤ 0 in population").

**Falsification condition.** The exact numeric outcome that would make me say the hypothesis is
wrong. Write it now, not after seeing results.

**What I expect, and why.** One paragraph. This is the prediction that makes the test meaningful.

## 3. Design

| Item | Value |
|---|---|
| Target | `rv_5d` / `rvol` / other |
| Forecast origin | 15:30 IST close of $t$ |
| Train window | 2008-01-01 → 2019-12-31 |
| Selection window | validation 2020-01-01 → 2021-12-31 |
| Test window | 2022-01-01 → 2026-11-01 (**frozen**) |
| Number of test reads | 1 |
| Primary metric | QLIKE (proxy-robust) |
| Secondary metrics | |
| Statistical test | DM with Newey–West, lag = $h-1$ = 4 |
| Multiple-comparison handling | |
| Seed | 42 |

**Confounders I am controlling for.** List them (regime change, overlapping labels, proxy noise,
hyper-parameter search, survivorship in the index).

**Confounders I am *not* controlling for.** List them honestly; they belong in the limitations.

## 4. Implementation record

| Field | Value |
|---|---|
| Files touched | |
| Config changes | |
| New dependencies | (name + version + licence) |
| Git commit at run | |
| Data hash (`data/raw/manifest.json`) | |
| Command | `uv run python scripts/...` |
| Runtime | |
| Peak RAM / VRAM | |

## 5. Results (filled only from saved outputs)

> Every number below must be copy-pasted from `reports/tables/*.md` or computed by a script.
> Never type a number you remember.

| Model | QLIKE | MSE | DM vs baseline | p | n evaluated |
|---|---|---|---|---|---|
| | | | | | |

**Figure(s):** `reports/figures/____.png`

**Anomalies observed.** Include anything that surprised you, including bugs you fixed mid-run and
what that implies for the earlier numbers.

## 6. Verdict

- [ ] Supported
- [ ] Rejected
- [ ] Partially rejected (state which part)
- [ ] Not tested (state why)

**One-paragraph statement** a sceptical reviewer would accept, including the effect size and its
uncertainty.

## 7. Limitations specific to this experiment

1.
2.

## 8. What would change my mind

The experiment that would overturn this result (a different loss, a longer sample, a regime
split). If nothing could, you are not doing research.
