# Decisions & Change Log

Append-only and newest first. Every experiment gets a row in the table below, **including failures**. Every decision gets an ADR in [`docs/adr/`](adr/README.md).

## Experiment log
| Date | Who | Run name | Change vs parent | CV logloss | CV AUC | Public LB | Keep? |
|---|---|---|---|---|---|---|---|
| 2026-10-20 | josetseph | sample_submission | constant 0.5 (metric probe) | 0.69315 | 0.5 | 0.101028053 | probe |
| 2026-10-20 | josetseph | baseline_lgb | LGBM, raw + trend/flow feats (275), 5-fold strat, seed 42 | 0.24738 | 0.90863 | – | ✅ parent |
| 2026-10-20 | josetseph | SampleSubmission | Sample file as uploaded: 0.5 for every row (not a model) | – | 0.5 | 0.10103 | 🔬 used as a metric-probe point |
| 2026-10-26 | alice | (no new run) | Added `score()` to train.py. baseline_lgb CV score = **0.71394** | 0.24743 | 0.90861 | 0.72033 | ✅ metric known, see ADR-0003 |
| 2026-10-21 | alice | probe const_0.10 | Metric probe: 0.10 for every row (not a model) | – | 0.5 | 0.36140 | 🔬 probe only, never a final |
| 2026-10-21 | alice | probe const_0.15 | Metric probe: 0.15 for every row (not a model) | – | 0.5 | 0.37374 | 🔬 probe only, never a final |
| 2026-10-21 | alice | baseline_lgb (repro) | Same code, Alice's Mac, Python 3.12. LB: ll 0.24276 / AUC 0.91282 | 0.24743 | 0.90861 | 0.72033 | ✅ Alice's reference |

## Decisions
Decisions are recorded as ADRs (Architecture Decision Records), one file per topic, in [`docs/adr/`](adr/README.md). Copy [`adr/template.md`](adr/template.md) to add one, or update an existing ADR if the decision belongs to its topic.

| # | Title | Status | Date |
|---|---|---|---|
| [0003](adr/0003-metric-probe-constant-submissions.md) | Metric probe with constant submissions | Accepted, done | 2026-10-21 |
| [0002](adr/0002-validation-and-modelling-rules.md) | Validation & modelling rules | Accepted (CV revisit in Stage 1) | 2026-10-20 |
| [0001](adr/0001-project-setup-and-reproducibility.md) | Project setup & reproducibility | Accepted | 2026-10-20 |
