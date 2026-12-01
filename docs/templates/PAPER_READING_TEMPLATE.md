# PAPER READING TEMPLATE

One page per paper. Fill it within 48 hours of reading; after that you are reconstructing
memories rather than recording them. File as `docs/papers/<FirstAuthor><Year>_<slug>.md` and add
to [../research/03_LITERATURE_REVIEW.md](../research/03_LITERATURE_REVIEW.md).

Rule **R2** applies: if you cannot verify the venue, year or arXiv ID, write **UNVERIFIED** —
never guess a citation.

---

## Metadata

| Field | Value |
|---|---|
| Title | |
| Authors | |
| Venue / arXiv ID | |
| Year | |
| Link | |
| Licence / access | open / paywalled / preprint |
| Read on | |
| Depth | skim / method / full replication |

## The problem it solves

Three sentences maximum. What was broken or unknown before this paper?

## The core idea

Explain it to someone who knows the maths but not this literature. Include the one equation that
matters, typeset.

$$
\text{key equation here}
$$

## Assumptions that must hold

| Assumption | Holds for Indian daily index data? | Why / why not |
|---|---|---|
| | | |

This table is the most valuable part of the note. Most papers fail here, not in the algebra.

## Evidence

| Item | Value |
|---|---|
| Data used | markets, frequency, sample length |
| Sample size | |
| Baseline beaten? | |
| Effect size | |
| Statistical test | |
| Robustness checks | |

## What transfers to this project

- **Directly usable:** (name the module it would change)
- **Usable with modification:** (what modification)
- **Not usable:** (why — usually data frequency or sample size)

## What I do not believe

The specific claim you doubt, and the check that would settle it. "The result may be
sample-specific" is not a doubt; "the DM test assumes non-overlapping losses but their target
overlaps by 5 days" is.

## One-sentence takeaway

> ...

## Citation block (verified)

```bibtex
@article{,
  title   = {},
  author  = {},
  journal = {},
  year    = {},
  volume  = {},
  pages   = {}
}
```
