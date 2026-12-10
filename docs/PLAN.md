# Plan: stages & experiments

**Rule:** every experiment changes one thing against a named parent run, gets logged in `DECISIONS.md` and is judged on **OOF logloss first, AUC second**. Run a change on 3 seeds before accepting a gain below ~0.001 logloss as real. Only submit runs that improve CV, and use the LB to check that CV and LB agree, never to tune.

## Stage 0: Setup & baseline ✅
- [x] Repo skeleton, uv env, baseline LGBM (OOF ll 0.2474 / AUC 0.9086)
- [x] First LB submission of `baseline_lgb` → record the CV vs LB gap (CV score 0.7139, LB 0.7203)
- [ ] Teammates: clone, `uv sync`, put the data in `data/`, reproduce the baseline number exactly

## Stage 1: Validation & metric — owner: Alice ✅ (closed 2026-10-26, see ADR-0002)
Do this before anyone tunes anything. The rest of the team relies on its CV scheme and score function. Full brief: [`docs/tasks/stage1_alice.md`](tasks/stage1_alice.md).
- [x] 1.1 Reproduce the baseline (OOF ll 0.24738 / AUC 0.90863). Alice: 0.24743 / 0.90861, see ADR-0001
- [x] 1.2 Metric probe: deduce the LB score formula → `score()` helper. `0.6 + 0.4·AUC − 1.0084·LogLoss`, higher is better, see ADR-0003
- [x] 1.3 Repeat-customer check: none found (exact + fuzzy). Stratified K-fold stays
- [x] 1.4 Adversarial validation: AUC 0.501, random split
- [x] 1.5 CV scheme: 5-fold seed 42. Gains > 0.001 score, confirm small ones on seeds 42/43/44
- [x] 1.6 First real LB submission (CV 0.714 vs LB 0.720). Tracking continues in DECISIONS.md

## Stage 2: EDA — owner: Joseph ✅ (`src/eda.py`, findings in ADR-0004)
- [x] Univariate AUC per raw column: max 0.573, so the signal is in combinations
- [x] Distributions: no negatives or NaNs, 2-decimal money. Counterparties > volume in 10–31% of rows (synthetic data, no signal)
- [x] Target vs balance trend, out/in ratio, inflow decline: strong (10%→25%, 24%→8.5%, 23%→9% across quintiles)
- [x] segment × earning_pattern: segment matters (0.13–0.19), earning_pattern doesn't
- [x] ID structure: none (AUC 0.508)

## Stage 3: Feature engineering — owner: Joseph ✅ v1 (ADR-0004)
- [x] Raw only vs engineered: 0.678 vs 0.714. Engineered features matter
- [x] **Recent (m1–3) vs older (m4–6) windows for every type × stat + balance + flows: +0.0155 → feat_v1**
- [x] Drop raw m-columns: same score, 167 instead of 341 features
- [x] Rejected (noise): month-over-month ratios, ticket size/lumpiness, activity/recency, composition, other window splits, ARPU/segment-relative
- [ ] Feature selection on feat_v1 (null importance / permutation): maybe later, low expected gain
- [ ] Retry rejected groups for linear/NN models (with Liza)

## Stage 4: Models — owner: Liza → done by Joseph ✅ (ADR-0005)
- [x] XGBoost 0.72913, CatBoost 0.73288, logistic 0.66180, MLP 0.68781 (seed 42, vs feat_v1 0.72995)
- [x] Optuna: LGBM (num_leaves 5) mean 0.73174, CatBoost (depth 4) mean 0.73302. Shallow trees win
- [x] Objective variants: skipped (xentropy = binary for 0/1 labels; focal hurts calibration)
- [x] Seed bagging: CatBoost bag5 **0.73348 (best)**. LGBM: no gain
- [x] lr 0.01: no gain, 3× slower

## Stage 5: Calibration — owner: Liza → done by Joseph ✅ (ADR-0006)
- [x] Reliability: GBMs already calibrated
- [x] Temperature/Platt/beta: ≤ +0.0001. Isotonic hurts. **No calibration for finals**
- [x] Blend-level calibration: a logistic stack on logits gives ≤ +0.0001 (Stage 6 ceiling is small)

## Stage 6: Ensembling (done by Joseph ✅, ADR-0007)
- [x] Simple average vs rank-average: plain mean of 6 models 0.72993 (worse). Rank average skipped (breaks calibration)
- [x] Weighted blend fitted on OOF (`src/blend.py`, logit space, nested): 0.73421 vs best single 0.73402
- [x] Stacking: LR meta-model on logits, ≤ +0.0001 (Stage 5)
- [x] OOF correlation: GBMs 0.99+, GAM 0.96 (weight 0), MLP 0.91 (too weak)
- [x] Extra (Joseph): feature set v2 (+avg, act, share), peer/rel features ❌, GAM diversity model, full-train refit (`--full`)

## Stage 7: Final selection & code review prep (done by Joseph ✅, ADR-0007)
- [x] 2 finals: (A) `m50_cat_aas_bag5` best single CatBoost (LB 0.73828), (B) `m54_blend` (LB 0.73877). Full refit rejected (LB 0.73813)
- [x] Clean repro script: `./reproduce.sh` (raw data → both finals, fixed seeds, `uv sync --frozen`, full run reproduced both finals byte-for-byte)
- [x] README section for the Zindi code review
- [x] Submitted all three and logged the LB
- [x] Superseded by Stage 8: tick m61 (`hGAgX3DF`) and m60 (`ZPhgfRij`) instead

## Stage 8: Exhaustive exploration (Joseph ✅, ADR-0008)
- [x] `src/explore.py` runner, 8 waves, every run logged in `docs/explore_results.csv`
- [x] Recipe chosen on seeds 43/44, judged on held-out seeds 45/46 (0.73670)
- [x] Finals: (A) `m61_blend6_5seed` LB 0.74047, (B) `m60_blend6` LB 0.74073
- [x] `./reproduce.sh` rebuilds both finals; full run matched byte-for-byte (about 2 h)
- [x] Superseded by Stages 9–10

## Stage 9: Zero-aware features, EBM distillation & 10-seed blend (Joseph ✅, ADR-0008)
- [x] `g_dgp` zero-aware contrasts, EBM teachers (`w_ebm_seg`, `v_sel30`) and EBM-taught PLR nets (`u_seg`, `u_plr64`)
- [x] `m64_blend9_5seed` (OOF 0.73854, LB 0.741806) and `m65_blend9_10seed` (OOF 0.73859, LB 0.741801)
- [x] Residual scans, 154k pair scan (selection leak caught via nesting), TabPFN/TabICL/TabM/TabR/RealMLP checks: no further ML signal

## Stage 10: Structural 7-factor probit (Joseph ✅, ADR-0009)
- [x] `src/structural.py`: own-fit 7-factor probit (`m66` OOF 0.74008, LB 0.744346; `m67` fixed integer weights OOF 0.74024)
- [x] Final selections: (A) `m69_probit7_snap15` (`BBT42gzf`, OOF 0.74048, Public 0.744516108, **Private 0.735737736, rank #6**) and (B) `m68_probit7_test15` (`YeQaFr6P`, OOF 0.74034, Public 0.744426360, no row order)

## Stage 11: First-principles ablation & Zindi code review (Joseph ✅)
- [x] `src/ablate.py`: ~370 single-step variants around `m69`; none beat `m69` across all 4 train snapshots with customer-bootstrap CI > 0
- [x] Standalone `code_review/` package (`solution.py`, `requirements.txt`, `README.md`), verified within `1e-15` of submitted file
- [x] Competition closed 2026-11-29: **Team JIGL finished #6 on the private leaderboard** ([leaderboard](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard), pending final review until 2026-12-20)

## Team & ownership
Joseph reviews every stage before it merges. Rule: nothing merges into `main` without a row in the DECISIONS.md experiment table that he can rerun.

| Person | Owns | Brief |
|---|---|---|
| Joseph | Stages 2–3: EDA & features (+ reviews every stage) | – |
| Alice | Stage 1 ✅ (done) | [stage1](tasks/stage1_alice.md) |
| Liza | Stages 4–5 (done by Joseph ✅) | [stage4_5](tasks/stage4_5_liza.md) |
| Germain | Stages 6–7 (done by Joseph ✅) | [ADR-0007](adr/0007-ensembling-and-finals.md) |
