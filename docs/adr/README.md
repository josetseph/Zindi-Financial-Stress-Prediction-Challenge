# Architecture Decision Records (ADRs)

One file per decision. ADRs are never deleted: when a decision changes, write a new ADR and set the old one's status to `Superseded by ADR-XXXX`.

**Statuses:** `Proposed` (not settled yet) · `Accepted` · `Superseded by ADR-XXXX`

## How to add one
1. Copy [`template.md`](template.md) to `NNNN-short-title.md` using the next number.
2. Fill in Context, Decision and Consequences.
3. Add a row to the index below.

## Index
| # | Title | Status | Date |
|---|---|---|---|
| [0001](0001-project-setup-and-reproducibility.md) | Project setup & reproducibility | Accepted | 2026-10-20 |
| [0002](0002-validation-and-modelling-rules.md) | Validation & modelling rules | Accepted (final) | 2026-10-26 |
| [0003](0003-metric-probe-constant-submissions.md) | Metric probe with constant submissions | Accepted | 2026-10-21 |
| [0004](0004-feature-set-v1.md) | Feature set v1 (recent-vs-older windows) | Accepted | 2026-10-26 |
| [0005](0005-model-choice.md) | Model choice | Accepted | 2026-11-03 |
| [0006](0006-calibration.md) | Calibration | Accepted | 2026-11-03 |
| [0007](0007-ensembling-and-finals.md) | Feature set v2, ensembling, finals | Accepted | 2026-11-04 |
| [0008](0008-exploration-distillation-finals.md) | Exhaustive exploration, blend finals | Accepted | 2026-11-07 |
| [0009](0009-structural-probit.md) | Structural 7-factor probit (Stage 10) | Accepted | 2026-11-12 |
