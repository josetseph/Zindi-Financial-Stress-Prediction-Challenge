# ADR-0002: Validation & modelling rules

- **Status:** Accepted (CV scheme to be revisited in Stage 1, steps 1.3–1.5)
- **Date:** 2026-10-20
- **Author:** josetseph

## Context
The positive rate is 15%. We don't yet know whether the same customer appears in several rows. 60% of the score is logloss, which rewards honest (calibrated) probabilities. Stage 1 blocks all tuning, because everyone relies on its CV scheme and score function.

## Decision
- **CV:** `StratifiedKFold(5, shuffle=True, random_state=42)`, evaluated on OOF logloss first and AUC second.
- **No class weighting or resampling:** use raw model probabilities. Fix calibration after training (Stage 5) if needed.
- **Stage 1 owner:** Alice owns validation and the metric. Brief: [`docs/tasks/stage1_alice.md`](../tasks/stage1_alice.md).

## Consequences
- If customers repeat across rows, this CV is optimistic. Replace it with `StratifiedGroupKFold` and update this ADR.
- Step 1.5 decides between 5-fold, 10-fold and repeated K-fold.
- The others can explore Stages 2–3, but nobody tunes or compares models seriously until 1.3–1.5 are settled.
