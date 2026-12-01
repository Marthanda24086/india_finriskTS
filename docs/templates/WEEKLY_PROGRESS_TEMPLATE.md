# WEEKLY PROGRESS TEMPLATE

One page per week. Optimised for the reader who asks "did the number move, and do you now believe
something you did not believe last week?" — not for listing hours.

Save as `docs/progress/2026-W__.md`.

---

## Week __ (__, __ 2026)

| Field | Value |
|---|---|
| Phase | Phase _ |
| Hypothesis in flight | H_ |
| Git range | `____..____` |
| Hours | |

## What changed in the repository

| Type | Item |
|---|---|
| New | |
| Changed | |
| Fixed | F__ |
| Deleted | |

## What I ran

| Command | Result | Runtime |
|---|---|---|
| `make ____` | pass / fail | |

Only list runs that actually happened. A command you started and abandoned goes in "What did not
work".

## Numbers that moved

| Metric | Before | After | Is the change real? (noise/real/unknown) |
|---|---|---|---|
| | | | |

If a number moved and you cannot say why, that is the headline of the week.

## What did not work

The failed attempts, with the cause. This section is why the log is worth keeping.

## What I now believe

One statement you would defend in a seminar, and one you no longer believe.

- **New belief:**
- **Abandoned belief:**

## Leakage and integrity check (every week, no exceptions)

- [ ] Test split touched this week? **no** / yes → disclose in [../research/08_RESEARCH_LIMITATIONS.md](../research/08_RESEARCH_LIMITATIONS.md)
- [ ] Any number typed by hand into a report? → regenerate
- [ ] Any feature added with information after 15:30 IST of $t$? → revert
- [ ] `uv run pytest tests/test_no_leakage.py -v` green

## Next week

| Priority | Task | Done when |
|---|---|---|
| 1 | | |
| 2 | | |

## Blockers

| Blocker | Who / what unblocks it | Since |
|---|---|---|
| | | |
