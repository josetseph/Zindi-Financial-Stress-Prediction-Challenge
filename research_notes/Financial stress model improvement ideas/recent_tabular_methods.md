# Recent (2024-2026) Tabular ML Methods vs Tuned GBDT + Ensembles (binary, 10k-100k rows, 200-800 features)

Research date: 2026-11-12. Local context checked: the team's `extern.py` ran TabPFN as `ModelVersion.V2` on CPU with `n_estimators=4`, a row subsample and ~30 features. TabICL ran as **TabICLv2** (checkpoint `tabicl-classifier-v2-20260212`, package tabicl 2.2.0), scoring 0.74407 (AUC 0.92581) on seed 42 fold 0, against TabPFN v2's 0.73384. So TabICLv2 counts as tried. Every TabPFN generation after v2 (2.5, 2.6, 3, 3.5) is untested, and so is running any foundation model on GPU at full row count.

## 1. Newer tabular foundation models (2025-2026): license, limits, gains, 40k-row handling

### Takeaway
By late 2026, tabular foundation models (TFMs) lead TabArena's 10k-100k-row subset, ahead of tuned and ensembled CatBoost/LightGBM/XGBoost/RealMLP/TabM. The two most relevant untried options are **TabPFN-3 / 3.5** (strongest reported; weights are non-commercial and research-only) and **Mitra-v2** (Apache-2.0, open fine-tuning code; it natively caps at about 50 features, so it needs a feature-reduction wrapper for 200-800 features). LimiX-2 and Google's TabFM report strong numbers, but their weights are non-commercial. TabDPT and xRFM are open but rank lower.

### Cited Findings
**TabPFN-2.5 (Nov 2025)**
- Designed for up to 50,000 rows and 2,000 features. The limit is soft: the paper reports strong results up to 100k training rows. On TabArena it matches AutoGluon 1.4 "extreme" (4h tuned ensemble) in a single forward pass. "Real-TabPFN-2.5" is fine-tuned on real data and scores higher still. — [TabPFN-2.5 paper, arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- The Prior Labs docs list a 100k-row maximum for 2.5, against 10k for v2. The 2.5 weights are under a non-commercial "TABPFN-2.5 License v1.1". — [Prior Labs docs: Models](https://docs.priorlabs.ai/models)
- TabPFN v2 stays under a modified Apache license. The 2.5 weights are non-commercial. — [Wikipedia: TabPFN](https://en.wikipedia.org/wiki/TabPFN)

**TabPFN-3 (12 May 2026; report v3 dated 3 Nov 2026)**
- Scales to 1M training rows on a single H100 using a reduced KV cache and row-chunking. Up to 20x faster than TabPFN-2.5. Benchmarked on a cell-budget frontier: up to 1M rows x 200 features, 100k x 2,000, or 1k x 20,000. — [TabPFN-3 Technical Report, arXiv 2605.13986](https://arxiv.org/pdf/2605.13986)
- "On TabArena, a forward pass of TabPFN-3 outperforms all other models, including tuned and ensembled baselines, by a significant margin." It beats 8-hour-tuned GBDTs on datasets up to 1M rows x 200 features. Figure 1 is drawn on the **TabArena-Medium subset (10k-100k rows)**, which is the team's regime. The pairwise win-rate matrix on TabArena-Medium (15 datasets, 135 tasks) compares TabPFN-3 (default) against CatBoost/LightGBM/XGBoost/RealMLP/TabM, all tuned and ensembled, plus TabDPT, TabICLv2 and AutoGluon 1.5. — [TabPFN-3 report](https://arxiv.org/pdf/2605.13986)
- The API-only "TabPFN-3-Plus (Thinking)" mode beats all non-TabPFN models by more than 200 Elo on TabArena, and by 420 Elo on the largest subset. **It is not open-weights, so the team cannot use it.** — [TabPFN-3 report](https://arxiv.org/pdf/2605.13986)
- License: TABPFN-3.0 License v1.0 allows research, testing, evaluation and internal benchmarking. "The model, its derivatives, and its outputs cannot be used for commercial or production purposes", including "client deliverables". Commercial use requires an Enterprise License. License text: https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE — [TabPFN-3 report §5](https://arxiv.org/pdf/2605.13986)

**TabPFN-3.5 (14 Sep 2026)**
- Code is Apache 2.0; weights are under the TABPFN-3.5 License v1.0. The open checkpoints TabPFN-3.5 and TabPFN-3.5-Fast are "compatible with the open-source tabpfn package". Plus and Thinking are API-only. — [TabPFN-3.5 Technical Report, arXiv 2609.17895](https://arxiv.org/pdf/2609.17895)
- Self-reported ranks: #1 on TabArena, TALENT (300 datasets), BeyondArena and others. TabPFN-3.5 beats TabFM by 84 Elo using one-tenth of the time, and beats AutoGluon 1.6 extreme by 130 Elo in a fifth of the time. Win rate against the best non-TFM on TALENT: 91% (vs CatBoost). Thinking adds about 20 Elo over 3.5; Fast is about 40 Elo lower and 3x faster. — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- The report concedes that TFMs (per Purucker et al.'s BeyondArena) "fall behind tuned conventional models on grouped or temporal splits, on tables with many rows or many features, and on tables with text or high-cardinality features". 3.5 "substantially narrows" that gap. On BeyondArena's non-large subset (≤100k rows) it "matches the best" tuned GBDT/MLP. — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)

**Mitra-v2 (Amazon, 3 Sep 2026)**
- 77M parameters. Weights, inference code and **fine-tuning code are all Apache-2.0**. HF models: `autogluon/mitra-classifier-2`. Code: `autogluon/mitra-finetune`. — [Mitra-v2 Technical Report, arXiv 2609.04540](https://arxiv.org/pdf/2609.04540)
- TabArena Elo (51 datasets): Mitra-v2 1,775, statistically level with TabFM (1.6B parameters) and EXAONE Tabular, and "surpassing TabPFN-3 by a wide margin". The report also has a separate binary board (30 datasets, ROC-AUC). The only entry above Mitra-v2 on the Elo board is a 4-hour AutoGluon portfolio. — [Mitra-v2 report](https://arxiv.org/pdf/2609.04540)
- Caveat: this is the vendor's own harness. The TabPFN-3.5 report, from a competitor, claims #1 on TabArena. Elo values are pool-dependent and cannot be compared across reports. — [Mitra-v2 report](https://arxiv.org/pdf/2609.04540); [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- Wide and large tables: pretraining caps are 50 features and 160-5,120 support rows. A deployment wrapper reduces columns to a 256-feature budget, then fine-tunes and bags. The evaluated config is AutoGluon-style 8-fold bagging, with 50 fine-tuning steps (≤250 s per bag child) at lr 1e-5 (3e-6 on binary). Fine-tuning sees at most 16,384 rows, and binary prediction uses up to 16,384 **class-balanced** support rows. The authors say the binary cap was set by time budget, not chosen as an accuracy optimum. — [Mitra-v2 report §2.6, §3](https://arxiv.org/pdf/2609.04540)

**LimiX (Stable AI)**
- Versions: LimiX-16M (29 Aug 2025), LimiX-2M (10 Nov 2025), LimiX-2 (400M, 16 Sep 2026). LimiX-2 weights are under the "StableAI LimiX Non-Commercial License". The code license is Apache-2.0-derived. The README documents no fine-tuning, and the package (`LimiX-infer`) installs from the cloned repo. — [LimiX GitHub](https://github.com/limix-ldm-ai/LimiX)
- Self-reported Elo: TabArena LimiX-2 1935 vs TabPFN-3 1632. TALENT LimiX-2 1506 vs TabPFN-3 1363 vs CatBoost 1094. — [LimiX GitHub](https://github.com/limix-ldm-ai/LimiX). (This conflicts with Mitra-v2's and TabPFN-3.5's own #1 claims; every vendor uses its own pool.)

**Google TabFM 1.0 (30 Jun 2026)**
- Zero-shot; classification only up to 10 classes. Memory scales with the number of training rows because all rows are passed as context. Weights are under the TabFM Non-Commercial License v1.0; code is Apache 2.0. — [HF google/tabfm-1.0.0-pytorch](https://huggingface.co/google/tabfm-1.0.0-pytorch)
- 1.6B parameters, level with Mitra-v2 on TabArena. — [Mitra-v2 report](https://arxiv.org/pdf/2609.04540)

**Others**
- TabDPT: open weights and code, Apache-2.0. — [MDPI critical review of TFMs](https://www.mdpi.com/2504-4990/8/8/244). It appears in TabPFN-3's TabArena-Medium plots as one of the weaker TFMs. — [TabPFN-3 report](https://arxiv.org/pdf/2605.13986)
- Newer TFMs named by the TabPFN-3.5 report: EXAONE-Tabular (LG), TabDPT-Turbo, SAP-RPT-1. — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- xRFM (ICLR 2026): Recursive Feature Machines combined with a tree partition, MIT license, sklearn API, no pretrained weights (github.com/dmbeaglehole/xRFM). On the TALENT∩TabArena subset, binary error is 0.1485 vs TabPFN-v2 0.1487, i.e. about tied. It is strongest on regression. — [xRFM paper, arXiv 2508.10053](https://arxiv.org/html/2508.10053v2)
- A third-party aggregator quotes a Sep 2026 snapshot of Mitra-v2 at about 1775, TabDPT at about 1437, LimiX (default) at about 1346, and xRFM (tuned + ensembled) at about 1332. These are mixed harnesses and low-confidence. — [IFoA TFM catalog issue #209](https://github.com/IFoA-ADSWP/tabular-foundation-model/issues/209)

### Inferences
- **Highest-value untried test: TabPFN-3.5 (or 3) on GPU, full 40k rows, all features**, used as a new base model in the existing logit stack. The team's TabPFN run was v2 on CPU with a subsample and 30 features, which is roughly three generations and a regime behind. Cost is one GPU pass per fold: `pip install -U tabpfn`, then select the 3.5 checkpoint via `ModelVersion` / `create_default_for_version`. Accept the HF license gate first.
- **License risk:** TabPFN-2.5/3/3.5, LimiX-2 and TabFM weights forbid commercial or production use and "client deliverables". Whether a Zindi prize submission counts as commercial is a rules question for the team; I found no Zindi ruling. **Mitra-v2 (Apache-2.0)** and TabPFN v2 / TabICLv2 / TabDPT / xRFM are the license-clean options.
- **Mitra-v2 test:** `autogluon/mitra-finetune` with the defaults above. Use class-balanced 16k support rows, reduce features (for example to the top-256 by CatBoost importance), bag over the CV folds, and add the result as a stack member. AutoGluon is used only as a reference implementation; the package can be called directly.
- TFMs are weakest on many-feature and grouped/temporal data (BeyondArena). With 200-800 features, the team should test both the full feature set and a top-k feature-selected input.
- TabICLv2 already scoring 0.744 on one fold against the team's LB 0.7418 suggests TFMs fit this data. That makes stronger TFMs (TabPFN-3.5, Mitra-v2) more likely to add diversity to the stack.

### Gaps
- I could not load the live TabArena leaderboard (the HF Space would not render via fetch). All ranks above come from vendor reports, which disagree about who is #1.
- No independent head-to-head of TabPFN-3.5 vs Mitra-v2 vs LimiX-2 on binary 10k-100k-row, 200-800-feature data.
- KumoRFM: not researched in depth. It is a relational foundation model, mostly API/commercial, so out of scope. TabFlex and CARTE: no 2025-2026 evidence found of beating GBDT on medium binary data. CARTE targets string/entity tables.
- EXAONE-Tabular license and limits were not verified.
- No reliable source found on whether Zindi rules permit non-commercial-license weights.

## 2. Specialized neural / additive / LLM-feature methods (GRANDE, NAM family, ModernNCA, BiSHop, Trompt, T2G-Former, ExcelFormer, CAAFE, OCTree)

### Takeaway
None of these has strong independent evidence of beating tuned GBDT ensembles at this scale. **ModernNCA** has the best record among deep non-FM models (TALENT), and the 2026 boards are led by TFMs instead. LLM feature generation (OCTree, LLM-FE) shows gains of a few percent in papers, but results are noisy and depend on meaningful feature names.

### Cited Findings
- ModernNCA (ICLR 2025): ranked 1st on classification across 300 TALENT datasets. Against CatBoost: 114 wins and 81 ties. — [ModernNCA, arXiv 2407.03257](https://arxiv.org/html/2407.03257)
- The TALENT benchmark paper: "CatBoost achieves the best average rank in most classification and regression tasks". Among deep methods, ModernNCA does best at acceptable cost. — [TALENT, arXiv 2407.04057](https://arxiv.org/pdf/2407.04057)
- TALENT includes GRANDE (ICLR 2024), ExcelFormer (KDD 2024), Trompt (ICML 2023), BiSHop (ICML 2024) and T2G-Former. The toolkit has 35+ deep methods and a 300-dataset benchmark, so all of these can be run cheaply from one codebase. — [TALENT methods docs](https://lamda-talent.readthedocs.io/en/latest/methods.html); [TALENT GitHub](https://github.com/LAMDA-Tabular/TALENT)
- MultiTab lists XGBoost, FT-Transformer, T2G-Former and ModernNCA as its top individual algorithms. ModernNCA is strong under class imbalance. — [MultiTab, arXiv 2505.14312](https://arxiv.org/pdf/2505.14312)
- A third-party aggregator's TabArena table shows LightGBM/CatBoost/XGBoost with average rank about 9 and T2G-Former about 18.9 (metric unconfirmed). — [SOTA2 TabArena binary](https://www.sota2.com/research/sota/binary-classification-on-tabarena) (low confidence)
- OCTree (LLM + decision-tree reasoning): 5.0% average relative error reduction vs XGBoost on 19 Grinsztajn classification tasks with anonymized features. It beats CAAFE and OpenFE. CAAFE "exhibited high variance". — [OCTree, arXiv 2406.08527](https://arxiv.org/html/2406.08527v2)
- LLM-FE (2025): LLM-driven evolutionary feature search that outperforms prior FE methods, with GPT-3.5 and Llama-3.1-8B backbones. — [LLM-FE, arXiv 2503.14434](https://arxiv.org/html/2503.14434v2)

### Inferences
- The cheapest probe in this group is **ModernNCA via TALENT** (one config, a few seeds) as a stack-diversity member. It is retrieval-based like TabR, which the team already tried, so expect correlation. Low priority.
- GRANDE, NODE-GAM, NAM, GAMI-Net and SPLAM are additive or differentiable-tree models with no evidence of beating EBM/CatBoost. The team has already run EBM and GAMs, so skip them.
- OCTree/LLM-FE are worth one run only if feature names and semantics are meaningful. Gains in the papers are around 5% relative error on small datasets, measured against untuned or lightly tuned baselines.

### Gaps
- No per-model TALENT or TabArena numbers found for GRANDE, BiSHop, Trompt or ExcelFormer vs tuned CatBoost on medium binary data. The [TALENT results site](https://6sy666.github.io/TALENT-Results/) was not fetched.
- No independent benchmark found of LLM-FE methods against tuned GBDT ensembles.

## 3. Benchmarks (TabArena, TALENT, TabRepo, Closer Look, Grinsztajn): what tops medium binary classification

### Takeaway
TabArena (NeurIPS 2025 D&B, continuously maintained) is the reference benchmark. Its original finding was that tuned and ensembled GBDTs stay competitive and that cross-model ensembles set the state of the art. By 2026, TFMs (TabPFN-3/3.5, Mitra-v2, TabFM, LimiX-2, EXAONE) hold the top spots, including on the 10k-100k-row subset. TALENT likewise moved from "CatBoost best" (2024) to TFMs on top (2026).

### Cited Findings
- TabArena (v1 20 Jun 2025; NeurIPS 2025 D&B spotlight): "validation method and ensembling of hyperparameter configurations" strongly affect performance. GBDTs "remain competitive on practical datasets". Deep learning catches up with larger budgets and ensembling. Foundation models do best on smaller data. "Cross-model ensembles advance the state of the art", though some DL models are over-represented in ensembles because of validation overfitting. — [TabArena, arXiv 2506.16791](https://arxiv.org/abs/2506.16791)
- TabArena scoring: Elo uses ROC AUC for binary tasks; ranks are averaged per dataset. — [TabArena leaderboard website_texts.py](https://huggingface.co/spaces/TabArena/leaderboard/blob/main/website_texts.py)
- 2026 state: "every method in the current top ten is either a" TFM or [truncated in extraction]. TabPFN-3.5 claims #1 of 89 on TabArena and #1 of 37 on TALENT. — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- On TabArena-Medium (10k-100k rows), TabPFN-3 (default) leads the win-rate matrix against tuned and ensembled CatBoost/LightGBM/XGBoost/RealMLP/TabM/TabDPT. — [TabPFN-3 report, Fig. 1-3](https://arxiv.org/pdf/2605.13986)
- TabICLv2 (ICML 2026, arXiv 2602.11139) "substantially outperforms tuned CatBoost and XGBoost" and, untuned, beats RealTabPFN-2.5 (tuned + ensembled). — [TabICLv2](https://arxiv.org/html/2602.11139)
- "A Closer Look at Deep Learning Methods on Tabular Datasets" / TALENT (2024): CatBoost had the best average rank; ModernNCA was the best deep model. — [TALENT, arXiv 2407.04057](https://arxiv.org/pdf/2407.04057)
- Third-party aggregator, TabArena Binary v1, ROC AUC: blending/stacking entries (about 86.3) top the single best model (about 86.1). — [SOTA2 TabArena binary v1](https://www.sota2.com/research/sota/binary-classification-on-tabarena-binary-v1-test) (low confidence, unverified)

### Inferences
- On medium binary data, the realistic gain from adding a top TFM to a strong GBDT ensemble is in the stack, not as a replacement. The team's best single model is already about tied with TabICLv2.
- The aggregator gap between blended and best-single entries (about 0.2 AUC points) is the size of gain to expect from ensembling once base models are strong.

### Gaps
- TabRepo (2023/24 portfolio repository) was not separately researched. Its idea of zero-shot portfolios lives on inside TabArena and AutoGluon.
- Grinsztajn 2022 is pre-2024, and its "trees beat DL on medium data" conclusion is superseded on these boards by TFMs. I did not re-verify it.
- No official TabArena binary-only, 10k-100k-row leaderboard table could be retrieved.

## 4. Ensembling methods that add value on top of strong ensembles

### Takeaway
The evidence supports (a) post-hoc ensembling of many tuned configurations per model family, (b) greedy Caruana-style hill-climbing or weighted selection across diverse families, and (c) level-2 stacking. The team's logit-space stacking and seed averaging already cover most of this. The main untried lever is adding **new, decorrelated base models** (TFMs), not new combiners.

### Cited Findings
- TabArena: ensembling of hyperparameter configurations is crucial to reach a model's potential, and cross-model ensembles set the state of the art. There is a caution about validation overfitting inflating some DL members. — [TabArena, arXiv 2506.16791](https://arxiv.org/abs/2506.16791)
- Kaggle Grandmasters Playbook (NVIDIA, 2025): hill-climbing ensembles of XGBoost, CatBoost, NNs and linear models won first place in Predict Calorie Expenditure; stacking is listed as a core technique. — [NVIDIA: Kaggle Grandmasters Playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data)
- Chris Deotte won the April 2025 Playground by stacking 75 diverse level-1 models chosen from 500 experiments, using GPU cuML. — [NVIDIA: Winning with stacking using cuML](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/)
- Mitra-v2's best reported system is fine-tune plus 8-fold bagging, so bagging over CV folds is part of how TFMs get their reported numbers. — [Mitra-v2 report](https://arxiv.org/pdf/2609.04540)

### Inferences
- Cheap to test if not done: a **Caruana hill-climb with replacement** over the out-of-fold logits of all existing models (the team has many OOF arrays). Compare it against the current logit stack under nested CV to avoid optimistic selection. TabArena's validation-overfitting warning applies here.
- Rank averaging vs logit averaging: for a log-loss-plus-AUC metric (the team's score combines LL and AUC), rank averaging destroys calibration. So it should only be used for the AUC-side component, if at all.

### Gaps
- No 2024-2026 primary source found that quantifies rank averaging vs logit averaging, or level-2 GBDT vs linear stacking, on medium binary data.
- TabArena's portfolio-ensemble gains in numbers were not extracted, since only the abstract was read.

## 5. Fine-tuning TabPFN-family models on >10k rows

### Takeaway
Full fine-tuning helps TFMs on most i.i.d. tasks up to about 50k rows (TabPFNv2 study, 2025). Mitra-v2 ships an open Apache-2.0 fine-tune-and-bag recipe for 16k-row contexts. TabPFN-3/3.5 handle 40k rows in context directly, which lowers the need to fine-tune, though their license limits use.

### Cited Findings
- "On Finetuning Tabular Foundation Models" (Rubachev et al., Jun 2025): full fine-tuning is the most practical strategy for TabPFNv2. Tested on up to 50k rows, it helps on most tasks and reaches SOTA on i.i.d. benchmarks. On temporal-shift or rich-feature datasets it was less stable, and older methods still won. — [arXiv 2506.08982](https://arxiv.org/html/2506.08982v1)
- BETA / "TabPFN Unleashed" (ICML 2025): a lightweight encoder fine-tune plus ensembling, aimed at high-dimensional and larger datasets, evaluated on more than 200 classification benchmarks. — [arXiv 2502.02527](https://arxiv.org/html/2502.02527v1); [PMLR](https://proceedings.mlr.press/v267/liu25cn.html)
- Real-TabPFN-2.5 (continued pretraining on real data) beats default TabPFN-2.5 on TabArena. — [TabPFN-2.5 paper](https://arxiv.org/html/2511.08667v2)
- Mitra-v2 fine-tune recipe: 50 steps, lr 1e-5 (3e-6 binary), ≤16,384 fine-tune rows, class-balanced 16,384-row prediction support, 8-fold bagging, features reduced to 256. — [Mitra-v2 report](https://arxiv.org/pdf/2609.04540)
- TabPFN-3 and 3.5 run up to 1M rows in context on one H100 (chunking and KV cache), so 40k rows needs no subsampling. — [TabPFN-3 report](https://arxiv.org/pdf/2605.13986)

### Inferences
- For 40k rows with 200-800 features, in order of cost:
  1. TabPFN-3.5 in-context on full data (GPU, minutes per fold; license caveat).
  2. Mitra-v2 fine-tune + bag (Apache-2.0; about 250 s per bag child on GPU per the paper's budget).
  3. Full fine-tune of TabPFN v2 per Rubachev et al. (license-clean, but TabPFN v2 was the team's weakest outside model at 0.734).
- If the competition data has temporal or grouped structure, Rubachev's and BeyondArena's findings suggest fine-tuned TFMs may underperform GBDTs. Use the team's existing CV split to check.

### Gaps
- No published numbers found for fine-tuning TabPFN-3/3.5 specifically. The reports emphasise in-context use and the API "Thinking" mode.
- Whether the open `tabpfn` package exposes fine-tuning for v3/3.5 weights was not verified.
