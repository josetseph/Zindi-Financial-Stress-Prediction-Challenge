# Decisions & Change Log

Append-only and newest first. Every experiment gets a row in the table below, **including failures**. Every decision gets an ADR in [`docs/adr/`](adr/README.md).

## Experiment log
| Date | Who | Run name | Change vs parent | CV logloss | CV AUC | Public LB | Keep? |
|---|---|---|---|---|---|---|---|
| 2026-10-20 | josetseph | sample_submission | constant 0.5 (metric probe) | 0.69315 | 0.5 | 0.101028053 | probe |
| 2026-10-20 | josetseph | baseline_lgb | LGBM, raw + trend/flow feats (275), 5-fold strat, seed 42 | 0.24738 | 0.90863 | – | ✅ parent |
| 2026-10-21 | alice | probe const_0.10 | Metric probe: 0.10 for every row (not a model) | – | 0.5 | 0.36140 | 🔬 probe only, never a final |
| 2026-10-21 | alice | probe const_0.15 | Metric probe: 0.15 for every row (not a model) | – | 0.5 | 0.37374 | 🔬 probe only, never a final |
| 2026-10-21 | alice | baseline_lgb (repro) | Same code, Alice's Mac, Python 3.12. CV score 0.71394. LB: ll 0.24276 / AUC 0.91282 | 0.24743 | 0.90861 | 0.72033 | ✅ Alice's reference |
| 2026-10-26 | josetseph | cv_10fold | baseline_lgb with 10 folds (CV-scheme test). Score 0.71645, not comparable to 5-fold | 0.24556 | 0.91017 | – | 🔬 ADR-0002 |
| 2026-10-26 | josetseph | cv_seed44 | baseline_lgb, seed 44 (noise floor). Score 0.71471 | 0.24675 | 0.90882 | – | 🔬 ADR-0002 |
| 2026-10-26 | josetseph | cv_seed43 | baseline_lgb, seed 43 (noise floor). Score 0.71500 | 0.24660 | 0.90919 | – | 🔬 ADR-0002 |
| 2026-10-26 | josetseph | verify_baseline | Re-ran baseline after the PR #1 merge. CV score 0.71399 | 0.24738 | 0.90863 | – | ✅ Joseph's reference |
| 2026-10-26 | josetseph | e1_raw_only | raw columns only, no engineered features (ADR-0004) | 0.27374 | 0.88517 | – | ❌ |
| 2026-10-26 | josetseph | e2_no_raw | baseline groups without raw m-columns | 0.24676 | 0.90910 | – | 🔬 |
| 2026-10-26 | josetseph | e3_win | + `win` group (recent 3 vs older 3 months). Score 0.72947 | 0.23544 | 0.91723 | – | ✅ |
| 2026-10-26 | josetseph | e4_win_win2 / _avg / _act / _share | + one group each on top of win. 0.72903 / 0.73022 / 0.72934 / 0.73019 | – | – | – | ❌ noise |
| 2026-10-26 | josetseph | e5_wsplit | + other window splits. 0.72938 | 0.23550 | 0.91714 | – | ❌ |
| 2026-10-26 | josetseph | e5_combo(_noraw) | win+avg+share, with/without raw. 0.73008 / 0.73024. 3-seed mean (no raw) 0.73017 | 0.23486 | 0.91769 | – | ❌ = feat_v1, more feats |
| 2026-10-26 | josetseph | e6_rel | + ARPU/segment-relative. 0.73016 | 0.23492 | 0.91765 | – | ❌ noise |
| 2026-10-26 | josetseph | **feat_v1** | trend+flow+win, no raw (167 feats). Score 0.72995. 3-seed mean **0.73017** | 0.23509 | 0.91754 | 0.735425596 | ✅ **new parent** (ADR-0004) |

## Decisions
Decisions are recorded as ADRs (Architecture Decision Records), one file per topic, in [`docs/adr/`](adr/README.md). Copy [`adr/template.md`](adr/template.md) to add one, or update an existing ADR if the decision belongs to its topic.

| # | Title | Status | Date |
|---|---|---|---|
| [0004](adr/0004-feature-set-v1.md) | Feature set v1 (recent-vs-older windows) | Accepted | 2026-10-26 |
| [0003](adr/0003-metric-probe-constant-submissions.md) | Metric probe with constant submissions | Accepted, done | 2026-10-21 |
| [0002](adr/0002-validation-and-modelling-rules.md) | Validation & modelling rules | Accepted (final) | 2026-10-26 |
| [0001](adr/0001-project-setup-and-reproducibility.md) | Project setup & reproducibility | Accepted | 2026-10-20 |
