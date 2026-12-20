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
| 2026-11-03 | josetseph | m41_xgb | XGBoost (Stage 4.1). Score 0.72913 | 0.23572 | 0.91708 | – | ❌ ADR-0005 |
| 2026-11-03 | josetseph | m42_cat | CatBoost depth 6 (4.2). Score 0.73288 | 0.23270 | 0.91885 | – | ✅ |
| 2026-11-03 | josetseph | m43_lr | Logistic regression (4.3). Score 0.66180 | 0.28423 | 0.87105 | – | ❌ |
| 2026-11-03 | josetseph | m44_mlp | MLP, 3-seed avg (4.4). Score 0.68781 | 0.26611 | 0.89039 | – | ❌ |
| 2026-11-03 | josetseph | m45_lgb_nl7/5/4 | Optuna-tuned LGBM, lr 0.02, leaves 7/5/4. 0.73188 / 0.73208 / 0.73159 | – | – | – | ✅ leaves 5 |
| 2026-11-03 | josetseph | m45_lgb_s42/43/44 | tuned LGBM now in train.py. 0.73218 / 0.73145 / 0.73158, mean **0.73174** | 0.23332 | 0.91865 | – | ✅ +0.0016 |
| 2026-11-03 | josetseph | m46_cat_s42/43/44 | tuned CatBoost depth 4. 0.73299 / 0.73287 / 0.73321, mean **0.73302** | 0.23263 | 0.91893 | – | ✅ +0.0029 |
| 2026-11-03 | josetseph | m48_lgb_bag5 | tuned LGBM, 5 seeds/fold. 0.73222 | 0.23328 | 0.91866 | – | ❌ no gain |
| 2026-11-03 | josetseph | **m48_cat_bag5** | tuned CatBoost, 5 seeds/fold. **0.73348** | 0.23227 | 0.91926 | 0.73717 | ✅ **best, new parent** (CV→LB +0.0037, smaller than usual +0.006) |
| 2026-11-03 | josetseph | m49_cat_lr01 | CatBoost lr 0.01. 0.73314 | 0.23253 | 0.91905 | – | ❌ noise, 3× slower |
| 2026-11-03 | josetseph | calibration (5.1–5.4) | temp/Platt/beta/isotonic, nested, on 4 runs: ≤ +0.0001, isotonic −0.0005 to −0.0009 | – | – | – | ❌ ADR-0006 |
| 2026-11-03 | josetseph | stack (5.5) | logistic stack on logits of cat/lgb/xgb/mlp/lr: 0.73368 vs cat alone 0.73362 | – | – | – | ❌ ≤ +0.0001 |
| 2026-11-04 | josetseph | abl_raw | m45 CatBoost + raw m1..m6 columns. 0.73288 (parent 0.73299) | 0.23270 | 0.91883 | – | ❌ |
| 2026-11-04 | josetseph | abl_w2ws | m45 CatBoost + win2, wsplit. 0.73235 | 0.23316 | 0.91865 | – | ❌ |
| 2026-11-04 | josetseph | abl_all | m45 CatBoost + all 9 groups. 0.73346 | 0.23225 | 0.91916 | – | ❌ superseded by abl_aas |
| 2026-11-04 | josetseph | abl_aas (s42/43/44) | m45 CatBoost + avg, act, share. 0.73375 / 0.73348 / 0.73419, mean **0.73381** vs 0.73302 (+0.0008, positive on all 3 seeds, under the 0.001 bar) | 0.23206 | 0.91940 | – | ⚠️ borderline, LB decides via m50 |
| 2026-11-04 | josetseph | GAM probe (scratch) | spline-GAM vs CatBoost on top-k features: top6 0.664 vs 0.664, top10 0.705 vs 0.715, top16 0.710 vs 0.728. Signal is additive on the top 6 only, then interactions + long tail | – | – | – | ℹ️ no simple generator formula |
| 2026-11-04 | josetseph | **m50_cat_aas_bag5** | tuned CatBoost bag5 on feature set v2 (+avg, act, share). **0.73402** (+0.0005 vs m48) | 0.23184 | 0.91951 | 0.73828038 | ✅ **Final A** (ADR-0007) |
| 2026-11-04 | josetseph | abl_aas_peer | m50 features + g_peer (vs segment/earning/region median & pct), seed 42. 0.73370 vs 0.73375 | 0.23206 | 0.91927 | – | ❌ |
| 2026-11-04 | josetseph | abl_aas_rel | m50 features + g_rel, seed 42. 0.73355 | 0.23221 | 0.91928 | – | ❌ |
| 2026-11-04 | josetseph | m51_gam | spline GAM (5 quantile knots, cubic) + L2 LR, C=0.001 (swept 3e-4/1e-3/3e-3/1e-2/3e-2: 0.70815/0.71447/0.71388/0.70947/0.70375). OOF corr w/ CatBoost 0.96 | 0.24662 | 0.90791 | – | ℹ️ diversity model, weight 0 |
| 2026-11-04 | josetseph | m52_lgb_aas_bag5 | tuned LGBM bag5 on feature set v2. 0.73257 | 0.23304 | 0.91891 | – | ℹ️ blend input |
| 2026-11-04 | josetseph | m53_cat_aas_bag5 (+_full) | = m50 rerun (OOF identical, max diff 0.0) + full-train refit, 1091 iters x 5 seeds | 0.23184 | 0.91951 | 0.738129991 (_full) | ❌ refit no better than m50 |
| 2026-11-04 | josetseph | m54_blend | logit-weighted blend m50 0.88 / m52 0.07 / m48_lgb 0.10, nested **0.73421**. Plain mean of 6 models 0.72993 | 0.23163 | 0.91946 | 0.738767175 | ✅ **Final B**, best LB |
| 2026-11-06 | josetseph | m60_blend6 | Stage 8 probe, seed-42 parts: logit-weighted CatBoost-ordered rsm0.5 0.22 / CatBoost-ordered allnew-top150 0.18 / NN RFE-20 0.14 / NN top30 plr32 0.23 / EBM RFE-30 0.17 / NN k32 0.10, nested **0.73676** (mean with seed 43 0.73642) | 0.22960 | 0.92073 | 0.740731377 | ✅ best LB, +0.00196 over m54; CV→LB +0.0040 |
| 2026-11-07 | josetseph | Stage 8 waves 1-8 | All runs, including failures, are in `docs/explore_results.csv`. Summary in ADR-0008. Best single: distilled net about 0.7357 over 5 seeds | – | – | – | see ADR-0008 |
| 2026-11-07 | josetseph | m61_blend6_5seed | CatBoost-ordered x2, FT-Transformer 2 layers, NN RFE-20 plr64, NN k32, EBM; weights per seed, logit-averaged over seeds 42-46. Held-out seeds 45/46 0.73670; averaged OOF **0.73727** | 0.22920 | 0.92098 | 0.740473271 | ⚠️ below m60 by 0.00026; predicted 0.7413 |
| 2026-11-09 | josetseph | m63_blend6_10fold_5seed | Same 6 models and blend as m61, every member retrained on 10 folds (`t9_` runs), seeds 42-46. Nested per-seed mean 0.73721 (m61 0.73672); averaged OOF **0.73766**. 10-fold CV runs higher by design, not comparable to 5-fold | 0.22890 | 0.92121 | 0.740361561 | ❌ below m61 by 0.00011 and m60 by 0.00037, within noise; test corr with m61 0.99995. Not a final |
| 2026-11-10 | josetseph | Stage 9 waves 10-15 | Zero-aware features (`dgp`), segment interactions, EBM family, nets taught by an EBM (`u_` runs). All runs in `docs/explore_results.csv`, summary in ADR-0008 | – | – | – | see ADR-0008 |
| 2026-11-10 | josetseph | m64_blend9_5seed | m61 recipe with the EBM swapped for `w_ebm_seg`, plus `v_sel30` (EBM on EBM-selected features) and EBM-taught nets `u_seg`, `u_plr64`, on zero-aware features; seeds 42-46. Held-out seeds 45/46 +0.00144/+0.00127 over m61's recipe; averaged OOF **0.73854** | 0.22823 | 0.92170 | 0.741805625 (`EzDP2nNP`, LL 0.225767, AUC 0.923674) | ✅ best LB |
| 2026-11-10 | josetseph | Stage 9 wave 16 (`r_` runs) | Stronger EBM teachers and combined student settings. Best single 0.73780 (`r_trans`), best addition to m64's blend +0.00008 on seed 42 | – | – | – | ❌ below the +0.001 bar |
| 2026-11-10 | josetseph | Stage 9 wave 17 (`q_` runs) | Hinge-library terms read off the EBM curves, as inputs to EBM, CatBoost and taught nets. Best single 0.73795 (`q_u_hs`), best addition to m64's blend +0.00024 on seed 42 | – | – | – | ❌ below the +0.001 bar |
| 2026-11-10 | josetseph | Stage 9 wave 18 (`p_g2`), TabR | Second-generation teaching stopped after fold 0 (no clear gain, ~13 h). TabR fold 0 0.73549, -0.00004 on m64's recipe | – | – | – | ❌ |
| 2026-11-11 | josetseph | "Simple idea" checks | Sibling-relative features (row vs its 6 same-profile rows, labels unused): LightGBM 0.73286 -> 0.73245. Residual scan of m64 OOF over 780 features and 3,900 category x feature pairs: worst miscalibration below a perfectly calibrated null (2.03 vs 1.95-2.42; 2.64 vs 2.29-2.82). Public-LB gap noise between two strong blends on 9k rows: sd 0.0005-0.0008, so #3-#9 are within noise of us; only #1 (+0.0026) is clearly ahead | – | – | – | ❌ no missing signal found |
| 2026-11-11 | josetseph | Multi-feature search | (1) LightGBM boosted from m64's OOF logit on 780 features: -0.00003 to -0.00009, stops within ~20 rounds. (2) Blind scan of 154k atom-pair ratios/differences: best 2.99 vs calibrated null 2.70-3.15; top-300 looked +0.0019 when selected on all rows, but -0.006 with selection nested inside folds (selection leak). (3) 228 consistency / counterparty / timing features boosted from m64: -0.00012 to -0.00015 | – | – | – | ❌ |
| 2026-11-12 | josetseph | m65_blend9_10seed | m64's recipe on 10 CV seeds (42-51). Averaged OOF 0.73859 vs 0.73854; new-seed nested mean in line with 42-46; test corr with m64 0.99998. Same model, steadier average, not new signal | 0.22819 | 0.92173 | 0.741800744 | ✅ final (equal to m64 within noise, steadier average) |
| 2026-11-12 | josetseph | m66_probit7 | Structural 7-factor probit, own code and fitted weights, factor ideas from the public September-edition 2nd-place write-up (ADR-0009). No snapshot index, no post-processing. OOF 0.74008 vs m65 0.73859 (Public LL 0.22386, AUC 0.92522) | – | – | 0.744345575 | ✅ final, public #3 |
| 2026-11-13 | josetseph | Structural lab + m67_probit7_fixed | 3-seed CV around m66 (0.74015): integer weights 5:3:3:2:4:2:1/20 with sd 0.35, both read off our own fit, +0.00011 (m67, OOF 0.74024; Public LL 0.22398, AUC 0.92514). Caps/z on train+test +0.0001 (not used, test features). Logit link -0.0007; caps at 98%/99.5% -0.014/-0.009; curvature terms, segment/earning/region/gender/smartphone interactions -0.0002 to -0.0015; income definitions without any one source -0.04 to -0.11; best extra factor of 250 (bank-transfer ratio) +0.00013, selection-inflated; residual LightGBM on 787 features -0.0002. Noise ceiling if the formula is exact: 0.7423 +- 0.0033 on train; we are at 0.7403 | – | – | 0.744189436 | ❌ -0.00016 vs m66 on public, within noise either way; m66 stays final |
| 2026-11-22 | josetseph | m68_probit7_test15 (`--m68`) | Leaders passed 0.7445. Team decision: treat the September write-up's test-side steps as allowed (assumes its author kept 2nd at code review; rules in docs/RULES.md are silent on them, no test labels used). m67 + sums in outflow/inflow (+0.00001) + caps/z over all 70k rows (+0.00009 CV) + one test-file intercept for a 15% mean (our test mean was 15.34%). OOF 0.74034 | – | – | 0.744426360 (YeQaFr6P) | ✅ **Final B** (no row order) |
| 2026-11-22 | josetseph | **m69_probit7_snap15** (`--m69`) | m68's steps but with snapshot index from row order: z-scores and a 15% intercept within each snapshot (test snapshot means were 15.15/15.37/15.51%). OOF 0.74048 (+0.00023 vs m67). Matches the September write-up's public score to 6 decimals. Simulation: 16-88 useless variants picked on public reach +0.0004 by luck and lose ~0.0001 on private, so the leaders' +0.00006 to +0.00022 is not chased. **Private LB: 0.735737736 (LL 0.230235301, AUC 0.919769472), rank #4** | 0.22670 | 0.92270 | 0.744516108 (BBT42gzf; Public LL 0.223711, AUC 0.925267) | ✅ **Final A (#4 Private)** |
| 2026-11-23 | josetseph | Stage 11 first-principles ablation of m69 (`src/ablate.py`, 5 parallel agents) | Every step of m69 varied one at a time (~370 variants); a variant counts only if it beats m69 on all 4 train snapshots with a customer-bootstrap 95% CI > 0 (CI half-width ~0.00013). Factors 1-3 (~150 variants) and 4-7 (56): any definitional change -0.0005 to -0.45; best near-miss +0.00004. 8th factor (27 pre-registered, OOF weight): all weights ~0, nested selection -0.00029. Cap: peak exactly at 0.99; scopes/methods/z variants 0 to -0.10. Prediction step: integer weights, Gaussian sd 0.35, top 15% per snapshot are each optimal; exact top-k posterior by Monte Carlo +0.000001. Diagnostics: no per-factor non-linearity, raw-column residual signal at chance (4 of 182 positive vs 4.0 expected), no customer effect; real score at 39th percentile of 500 generator simulations. Snapshot rule confirmed (exactly 1500 positives per i%4 group). | – | – | – | ❌ nothing counts; m69 is the generator up to label noise. Finals unchanged (m69 + m68) |

## Decisions
Decisions are recorded as ADRs (Architecture Decision Records), one file per topic, in [`docs/adr/`](adr/README.md). Copy [`adr/template.md`](adr/template.md) to add one, or update an existing ADR if the decision belongs to its topic.

| # | Title | Status | Date |
|---|---|---|---|
| [0009](adr/0009-structural-probit.md) | Structural 7-factor probit (Stage 10) | Accepted | 2026-11-12 |
| [0008](adr/0008-exploration-distillation-finals.md) | Exhaustive exploration, blend finals | Accepted | 2026-11-07 |
| [0007](adr/0007-ensembling-and-finals.md) | Feature set v2, ensembling, finals | Accepted | 2026-11-04 |
| [0006](adr/0006-calibration.md) | Calibration | Accepted | 2026-11-03 |
| [0005](adr/0005-model-choice.md) | Model choice | Accepted | 2026-11-03 |
| [0004](adr/0004-feature-set-v1.md) | Feature set v1 (recent-vs-older windows) | Accepted | 2026-10-26 |
| [0003](adr/0003-metric-probe-constant-submissions.md) | Metric probe with constant submissions | Accepted, done | 2026-10-21 |
| [0002](adr/0002-validation-and-modelling-rules.md) | Validation & modelling rules | Accepted (final) | 2026-10-26 |
| [0001](adr/0001-project-setup-and-reproducibility.md) | Project setup & reproducibility | Accepted | 2026-10-20 |
