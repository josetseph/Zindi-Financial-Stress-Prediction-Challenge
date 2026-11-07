# ADR-0008: Exhaustive exploration and the blend finals (Stage 8)

- **Status:** Accepted
- **Date:** 2026-11-07
- **Owner:** Joseph

## Context
After Stage 7 our best was `m54_blend` (CV 0.73421, LB 0.73877), and the top 4 public scores were 0.7425–0.7429. We tested every path we could think of, using `src/explore.py`. It logs every run, including failures, to `docs/explore_results.csv`.

**Protocol:** screen on seed 42, confirm on seeds 43/44, and judge the final recipe once on seeds 45/46, which played no part in selection.

## What we found
| Idea | Result (5-fold CV) | Verdict |
|---|---|---|
| Parent: tuned CatBoost, feature set v2 | 0.73375 (s42); 0.73355 (s45/46) | Baseline |
| Feature selection inside each fold (recursive, RFE-20) for the neural net | 0.729 → 0.73445 (s42), 0.73425 (s43) | ✅ The main discovery. Selection helps non-tree models far more than CatBoost |
| Same for EBM | 0.72975 → 0.73354 | ✅ Blend member |
| FT-Transformer on RFE-20, 2 layers | 0.7347–0.7349 on all 5 seeds | ✅ Blend member. Larger versions were not reliably better: the 96-token one ran 0.73354–0.73511 |
| Distillation: net trained on 30% label + 70% inner-out-of-fold CatBoost | 0.73558–0.73575 on all 5 seeds (mean about 0.7357) | Best single model, but adds about +0.00004 to the blend, so not used |
| Second-stage stack on blend members | 0.73706 / 0.73686 vs linear 0.73718 | ❌ |
| Per-segment models, monotonic constraints, sequence nets (≤ 0.708), pseudo-labels, test-row features | All at or below parent, or within noise | ❌ |
| 15 feature groups, month-by-month shape features and raw columns, added under the distilled net | Best 0.73569 vs baseline 0.73565–0.73572 | ❌ No new signal |
| Boosting on the blend's residuals with every column | Logloss 0.2292 → 0.2305 | ❌ A simple model finds nothing left |

- Several CatBoost settings have no effect at all: `bagging_temperature`, `min_data_in_leaf` and MVS sampling give exactly the parent's score.
- High-value customers (9% of rows, 13% of the loss) are much harder: AUC 0.875 vs about 0.92. Selecting features per segment did not help.

## Decision: finals
- **A: `m61_blend6_5seed.csv`.** Six models (two CatBoost, FT-Transformer, two nets, EBM), weights fit per seed, logits averaged over seeds 42–46. Held-out seeds 45/46 **0.73670**, averaged OOF 0.73727, LB 0.740473.
- **B: `m60_blend6.csv`.** Six-model blend on seed 42 only. Nested 0.73676, LB 0.740731.
- We lead with CV (ADR-0007), which covers all 40,000 rows. m60 stays because it has the best public LB. The two files correlate at 0.9995, so the choice between them should matter little.

## What the leaderboard told us
- m60 confirmed the gains are real: LB +0.00196 over m54 for CV +0.00255.
- m61 came in **0.00026 below m60**, though CV has it +0.0005 ahead, and we had predicted 0.7413. No bug found: test IDs align and the means match. Subsampling the OOFs shows a swing that low 2–5% of the time at a 20–30% public share, so either we were unlucky or the seed-averaging gain is smaller than CV says. We can't tell which.
- A single file's score moves by ±0.0046–0.0074 on a public subset of that size, so the steady CV→LB gap of about +0.004 may just mean the public rows are easy. Expect movement on the private LB.

## Consequences
- We appear to have reached a ceiling of about 0.737 CV with these features. The top public score would need about 0.7389 CV at the current gap, and no path we tested points there.
- Blending keeps paying only through different model families. Adding members now gains under 0.0001 each.

## Reproducibility
`./reproduce.sh` goes from raw CSVs to both finals. It uses `explore.py --force`, which writes to `logs/forced_results.csv` so the tracked log stays as the record of the original runs. Thread counts are pinned because torch results can depend on them.

Verified 2026-11-07: a full run took about 2 h on 8 cores and reproduced both finals and all 33 member prediction files byte-for-byte, compared against the files actually submitted. Same machine and existing environment; not tested on another machine or a fresh clone.
