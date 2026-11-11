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

## Update 2026-11-10: zero-aware features and EBM teachers (waves 10-15)
- `g_dgp` makes contrasts well-behaved when a window is zero. It lifted EBM on the top 30 features from 0.73375 to 0.73599 (seed 42), far more than any other model.
- EBM without interactions scores 0.73586, so the signal is largely additive.
- A PLR net trained on 0.3 x label + 0.7 x an EBM teacher's inner-fold prediction scores 0.73693 alone, and 0.73730 with `seg` features, above the old six-model blend (0.73695). Same-seed runs are in `docs/explore_results.csv`.
- Final C (`m64_blend9_5seed`): five m61 members, `w_ebm_seg`, `v_sel30`, `u_seg`, `u_plr64`. Picked on seed 42, then blend gain over m61's recipe was +0.00183, +0.00123, +0.00144, +0.00127 on seeds 43-46, with 45 and 46 untouched.
- No gain: RealMLP, TabM, TabICL and TabPFN (fold 0 blend change within about 0.0002), deduplicating features before selection (worse), DAE and contrastive additions once EBM members are in, calibration variants, segment and dynamic blend weights, per-position quotas.
- m64 public LB 0.741806, +0.00133 over m61, against a CV gain of +0.00127. `reproduce.sh` rebuilt m60, m61 and m64 byte-for-byte.
- Wave 16 (stronger teachers, combined student settings): best single `r_trans` 0.73780, but the best addition to m64's blend was only +0.00008 on seed 42, below the +0.001 bar. Not adopted. More distillation variants on these features look exhausted.
- Wave 17 (`hs`, `hl` groups): terms picked by greedy logistic selection from a 1,940-term hinge library read off the EBM curves. Nearly all strong terms compare months 1-3 with months 4-6. 60 terms alone reach 0.72426 in logistic regression, so a simple formula does not explain the label. As inputs, `q_u_hs` is the best single model at 0.73795, but the best addition to m64's blend was +0.00024 on seed 42, below the +0.001 bar. Not adopted.
- Wave 18 (`p_g2` runs): a net taught by an EBM-taught net. Stopped after one fold (0.74722 against 0.74701 and 0.74739 for its first-generation parents on that fold), since the full wave would have taken about 13 hours.

### Ideas tested in the Stage 9 strategy review, no usable gain
| Idea | Result (seed 42 unless noted) |
|---|---|
| Customer and wave features | Not used: DQ risk, and direct tests showed no benefit |
| "Memorization proof" from sibling labels | Not significant (z = -1.15) |
| Segment-conditioned blend, tail floor | -0.0002 to -0.0003, and no change |
| TabPFN v2, RealMLP, TabICL, TabM, TabR | Fold 0 blend change within 0.0002 (TabR: 0.73549 alone, -0.00004 on m64's recipe) |
| Sibling-relative features (row vs same-profile rows) | LightGBM 0.73245 against 0.73286 |
| Residual scans of m64 (single features, category x feature) | No miscalibration beyond a calibrated null |
| Boosting from m64 on all features / 228 targeted features | -0.00003 to -0.00015 |
| Blind scan of 154k feature pairs | Within the null; the apparent +0.0019 was a selection leak (-0.006 nested) |
| Per-wave prior alignment | +0.00002 to +0.00003, noise |
| Composite-metric blending | 0.73670 against 0.73676 |
| Hard-positive audit | 650 rows cause 22.5% of the loss but look like noise; new LGBM AUC on them is below m60's |
| DeepSets on profiles | 0.7202 against 0.72188 |
| Contrastive profile embedding | +0.00036 on CatBoost alone, not in the final |
| Denoising autoencoder | 0.73463 against 0.73426; +0.00017 on the old blend, about 0 on the new |
| Pairwise AUC loss | 0.7339, no better than parent |
| Change-point features | 0.73425, no gain |
| Dynamic uncertainty blend | -0.00004 to -0.0001 |
| Calibration variants | At or below uncalibrated |
