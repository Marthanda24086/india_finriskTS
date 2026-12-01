# BUG REPORT TEMPLATE

Save as `docs/bugs/BUG-<nnn>_<slug>.md` and cross-reference the audit finding (F1–F20) it
belongs to. A bug report without a reproduction command is a complaint.

---

## Identity

| Field | Value |
|---|---|
| Bug ID | `BUG-___` |
| Related audit finding | F__ |
| Severity | **P0** wrong output / unusable feature · **P1** trust · **P2** quality · **P3** scope |
| Reported by / date | |
| Component | `src/indiafints/____` or `scripts/____` |
| Status | open / diagnosed / fixed / cannot reproduce |

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 (26300) |
| Python | 3.12.13 |
| torch | 2.14.1+cu130 |
| Commit | `git rev-parse --short HEAD` |
| Install | `uv sync` / `uv pip install -e ".[dev]"` |

## Reproduction

Exact, copy-pasteable, minimal:

```bash
uv run python -c "
from indiafints.____ import ____
print(____)
"
```

**Observed output**

```
```

**Expected output**

```
```

## Diagnosis

The cause, with file and line. Distinguish the **trigger** from the **defect** — a `KeyError`
from a renamed metric is a defect in one caller, but a silently wrong number is a defect in the
producer.

```
# file: src/indiafints/____.py:___
```

## Impact

| Question | Answer |
|---|---|
| Which reported numbers are affected? | |
| Are they still in `reports/tables/`? | |
| Does it invalidate a hypothesis verdict? | |
| Silence or noise? | does it fail loudly, or quietly return a plausible wrong value? |

## Proposed fix

One paragraph plus the file list. If the fix touches splits, targets or evaluation, an
[UPGRADE_PROPOSAL](UPGRADE_PROPOSAL_TEMPLATE.md) is required first.

## Regression test

```python
def test____():
    """Fails before the fix, passes after."""
```

## Verification after fix

```bash
uv run pytest tests/test____.py -v
uv run python scripts/____.py    # and the affected report regenerated
```
