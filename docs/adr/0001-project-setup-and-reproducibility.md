# ADR-0001: Project setup & reproducibility

- **Status:** Accepted
- **Date:** 2026-10-20 (Python pin added 2026-10-21)
- **Authors:** josetseph, Alice

## Context
Four people will run experiments. The top 10 must hand Zindi reproducible code within 48h.

`pyproject.toml` only says `requires-python = ">=3.12"`, so uv picked Python 3.14 on Alice's Mac. Reproducing the baseline on 3.12 gave **0.24743 / 0.90861**, where Joseph got 0.24738 / 0.90863. The result was identical over 2 runs, so it's deterministic on one machine but differs slightly between machines.

## Decision
- `uv` environment with a pinned `uv.lock`, and **Python 3.12 pinned** in `.python-version`.
- `src/features.py` holds features. `src/train.py` holds CV, OOF and the submission.
- Data lives in `data/` and outputs in `submissions/`. Both are gitignored.
- Everyone compares experiments against **their own** baseline number, run on their own machine.

## Consequences
- Reproducible for code review, and one entry point keeps experiments comparable.
- The ~0.00005 machine-to-machine gap is far below our 0.001 improvement threshold.
- Each teammate downloads the data from Zindi themselves (see README), then runs `git pull` and `uv sync` to get Python 3.12.
