# UPGRADE PROPOSAL TEMPLATE

Use before starting any change that touches data, splits, targets, evaluation or a reported
number. Small refactors do not need this; anything that could move a number in
`reports/tables/` does.

Save as `docs/proposals/UP-<nnn>_<slug>.md`.

---

## 1. Summary

| Field | Value |
|---|---|
| Proposal ID | `UP-___` |
| Title | |
| Author / date | |
| Defect or gap addressed | F__, G__, or "new capability" |
| Priority | P0 / P1 / P2 / P3 |
| Estimated effort | hours |
| Touches reported numbers? | yes / no |
| Requires re-running | list the `make` targets |

## 2. Problem

What is wrong **today**, with file and symbol. Include the observable symptom and, where
possible, the command that shows it.

```
# reproduction
$ uv run python ...
Traceback / wrong value
```

## 3. Why it matters

State the consequence in one of these forms:

- *A reported number is wrong or unverifiable.*
- *A claimed guarantee does not hold.*
- *A documented workflow cannot run.*
- *A capability the research design needs is absent.*

If none apply, the change is cosmetic — say so and stop.

## 4. Proposed change

**Minimal version.** The smallest edit that fixes the cause, not the symptom.

| File | Change | Lines (approx.) |
|---|---|---|
| | | |

**What I will deliberately not do.** Scope fences. (e.g. "will not add hyper-parameter search;
that is UP-012".)

## 5. Effect on results

| Question | Answer |
|---|---|
| Do saved predictions change? | |
| Do reported QLIKE values change? | |
| Are any hypotheses re-evaluated? | |
| Does the test split get read again? | (if yes, R5 requires disclosure) |
| Are prior reports marked superseded? | |

If the change alters a headline number, the old table must be kept and labelled, not overwritten.

## 6. Tests

| New test | Asserts | Would fail before the fix? |
|---|---|---|
| | | |

Acceptance criterion in one sentence, stated so that a stranger can check it:

> After this change, `____` returns `____` for input `____`.

## 7. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| | | |

## 8. Decision

- [ ] Approved
- [ ] Approved with changes:
- [ ] Deferred (reason):
- [ ] Rejected (reason):

**Reviewer / date:**
