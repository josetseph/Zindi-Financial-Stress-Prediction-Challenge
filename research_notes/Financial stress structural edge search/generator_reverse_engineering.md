# Reverse-engineering synthetic data generators and squeezing the last fraction of score

Source-quality note for the report writer: Kaggle discussion and write-up pages could not be fetched directly (they return only a page title to the fetch tool). Where a Kaggle URL is cited, the content comes from the search engine's extract of that page, not a full read. Items I know only from memory and could not source are listed under Gaps and marked "from memory, unverified". Medium and Towards Data Science pages returned HTTP 403.

Rule-risk labels used throughout:
- **[F+L]** uses only features and labels of the provided data.
- **[TEST-F]** also uses test-set features (no labels), for example fitting scalers or mixtures on train+test.
- **[ENTITY]** relies on linking rows of the same entity (ID or reconstructed ID).
- **[ARTEFACT]** relies on row order, ID values, duplicates, fake rows or similar by-products of how the file was built.
- **[LB]** relies on public leaderboard feedback.

## Key question 1: Case studies where the generator was recovered, and what residual structure was found

### Takeaway
In every well-documented case, once the main formula was recovered the remaining score came from one of three places: the irreducible label noise (nothing to gain, ranks decided by luck), a file-construction artefact (fake rows, recoverable ordering, entity identity), or public leaderboard probing. Only the first category is unambiguously inside "features and labels only", and there the documented gains after recovery are essentially zero.

### Cited Findings

**Instant Gratification (Kaggle, 2019): `make_classification` fully recovered. [F+L] plus [TEST-F]**
- The data were 512 sub-datasets, each from `make_classification` with `n_informative` drawn from 33 to 47, `n_redundant=0`, `n_repeated=0`, `n_clusters_per_class=3`, `flip_y=0.05`, `class_sep=1.0`, `hypercube=True`, `shift=0`, `scale=1`; a discrete "magic" feature separated the sub-datasets. — [Ceshine Lee, "Dealing with Synthetic Data"](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Informative features were identified because uninformative ones are unit-variance Gaussian noise; plotting per-feature standard deviations separates the two groups. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- `n_clusters_per_class=3` was read from histograms of per-target feature means, which show population means at -1, -0.33, 0.33 and 1. Grouping by target was necessary; without it the six clusters blur into a near-normal shape. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Fitting Gaussian mixtures and comparing log-likelihood or BIC also gave the right cluster count, but only when test rows were included; train alone gave about 85 samples per 40x40 covariance matrix, which was unstable. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- `flip_y` could not be measured directly. It was inferred from the roughly 2.5% of points still misclassified after everything else was recovered (5% of labels re-drawn, half of which land on the original class). — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- After recovery, top solutions fit a three-component GMM per class instead of QDA, used pseudo-labels on test to estimate means and covariances, and corrected some flipped labels with a hard threshold. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Final ranks were "determined by the randomness introduced by `flip_y` parameter". — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- The 1st-place write-up reports 0.9754 CV, 0.9744 public and 0.97598 private with GMM into 6 clusters applied twice, little tuning, and describes the result as partly luck. — [Kaggle 1st place write-up, via search extract](https://www.kaggle.com/c/instant-gratification/discussion/96549)
- A 10th-place solution used a 6-cluster GMM (3 per class) feeding a QDA stack; one thread repeated the GMM 10 times with different seeds and averaged. — [Kaggle discussion 96556, via search extract](https://www.kaggle.com/c/instant-gratification/discussion/96556)
- The 6th-place author assumed Gaussian clusters on hypercube vertices from the `make_classification` documentation and noted rank averaging sometimes beat probability averaging. — [Kaggle 6th place write-up, via search extract](https://www.kaggle.com/c/instant-gratification/discussion/96632)

**Santander Customer Transaction Prediction (Kaggle, 2019): fake test rows and value-count "magic". [ARTEFACT] + [TEST-F]**
- A test row was flagged synthetic when none of its 200 feature values was unique in the test set; this came from the public kernel "List of Fake Samples and Public/Private LB split" and gave roughly 100,000 real and 100,000 fake test rows. — [Analytics Vidhya write-up](https://medium.com/analytics-vidhya/santander-customer-transaction-prediction-an-end-to-end-machine-learning-project-2cb763172f8a); [CSDN summary](https://blog.csdn.net/yuandong_D/article/details/89392079)
- The 1st-place write-up states the key was the count of each value, especially whether a value is unique; it built 200 categorical "has one" features with 5 categories, and its best neural net (600 features, pseudo-labelling, augmentation) scored 0.92687 public / 0.92546 private. — [Kaggle "#1 Solution", via search extract](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/discussion/89003)
- A later paper that re-implemented the solution describes the feature as replacing values that are unique in train (plus test) with the feature mean. — [arXiv 2407.02112](https://arxiv.org/html/2407.02112v1)
- Conflict: a GitHub repo lists the winning private leaderboard score as 0.92573, whereas the write-up's single network is 0.92546; these are probably final blend versus single model, but I could not confirm. — [GitHub ml-santander-transactions](https://github.com/em-ech/ml-santander-transactions)
- A silver-medal team reported class-0 rows have mostly unique values and class-1 rows many duplicated values, and used frequency encoding. — [Pendulibrium write-up, via search extract](https://medium.com/pendulibrium/how-we-won-a-silver-medal-on-kaggle-b06cbe3dee8c)

**Don't Overfit II (Kaggle, 2019): linear generator inferred, coefficients probed from the leaderboard. [LB]**
- The winner submitted each of the 300 variables alone, recorded its public AUC, and set coefficient = 0.11·AUC_train + 0.89·AUC_public − 0.5. — [1st place write-up repost](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- He assumed target = thresholded linear combination plus small noise, then simulated 20,000 rows by 300 standard-normal columns, cut to about 90 positives in 250 rows, and tuned the simulation until its AUC plots matched the real ones; a 50-variable generator matched better than 300. — [same source](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- He used symbolic regression (Eureqa) on the simulated data to learn a shrinkage map from probed to true coefficients: penalized_cf = 0.032 + 1.385·cf − 9.515·cf³ − 0.065·plogis(85.977·cf). — [same source](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- Gains on private AUC: raw probed coefficients 0.853; plus train AUC blended in 0.856; hard cap leaving 19 variables 0.877; smooth shrinkage 0.886 (1st place; public 0.923). — [same source](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)

**Optiver Realized Volatility (Kaggle, 2021): shuffled time order recovered. [ARTEFACT]**
- The winner used the price tick size to reverse-engineer the order of the supposedly shuffled `time_id`s. — [91st-place write-up](https://chrisrichardmiles.github.io/chrisrichardmiles/projects/optiver/index_optiver.html)
- The 1st-place write-up credits nearest-neighbour aggregation features (for example, averages over 20 similar stocks in the 5 closest time-ids) with a boost from about 0.21 to 0.19 RMSPE; private score 0.19548. The author also wrote that he did not think future information could be used in a real Optiver setting. — [Kaggle 1st place "Nearest Neighbors", via search extract](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970)

**IEEE-CIS Fraud Detection (Kaggle, 2019): entity identity reconstructed. [ENTITY]**
- The client UID was built from card1, addr1 and D1 normalised by transaction day (D1 relates to when the card was first used). — [Korean summary of 1st place](https://eda-ai-lab.tistory.com/448)
- The winning team did not feed the UID to the model, because 68.2% of clients in the private set were unseen in train; they used group-aggregated features over the UID instead. — [same source](https://eda-ai-lab.tistory.com/448)
- A public feature-engineering kernel without UID had local AUC 0.924 / public LB 0.9485; the UID version reached 0.9377 / 0.9617. This compares two public kernels, not a clean ablation of the winning solution. — [same source](https://eda-ai-lab.tistory.com/448)

**Kaggle Playground Series (synthetic data from a generative model trained on a real dataset)**
- S5E10 (road accident risk), 1st place: genetic-programming features recovered a near-linear formula in curvature, lighting, weather and speed limit that almost reproduces the original target equation, but adding 11 GP features to individual models improved the ensemble by only about 0.00001. [F+L] — [Kaggle S5E10 1st place write-up, via search extract](https://www.kaggle.com/c/playground-series-s5e10/writeups/1st-place-i-think-it-was-genetic-programming)
- S6E3 (churn), 1st place: used Benford's-law deviations and rounding patterns as generator fingerprints and matched rows to nearest values in the original dataset. [ARTEFACT, and uses the original external dataset, which Playground rules allow] — [Kaggle S6E3 1st place write-up, via search extract](https://www.kaggle.com/c/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)
- S5E12 (diabetes): a participant observed the original dataset separates classes almost perfectly and the organisers appeared to have degraded it, so the challenge "devolves into reverse-engineering the generated artefacts". — [Kaggle S5E12 discussion, via search extract](https://www.kaggle.com/competitions/playground-series-s5e12/discussion/652262)

**Zindi's stated position on leaks**
- "Solutions must use publicly-available, open-source packages only"; "Always set the seed"; rerunning "should always place you at the same position on the leaderboard"; if code does not reproduce, Zindi may adjust rank to the reproduced score. — [Zindi rules announcement](https://zindi.world/blog/announcement-important-updates-to-zindis-rules-and-submission-guidelines)
- If a leak is found it "will be made public", and Zindi "reserves the right to update the train and test set, close or relaunch a challenge in response to a data leak"; suspected leaks should be emailed to Zindi. — [same source](https://zindi.world/blog/announcement-important-updates-to-zindis-rules-and-submission-guidelines)
- In individual challenges Zindi has ruled that "the top 10 winning solutions must NOT make use of this data leak", and in a 2026 notice that distance features computed from latitude/longitude would be a rule violation. — [Zindi discussion, via search extract](https://zindi.africa/competitions/uber-movement-sanral-cape-town-challenge/discussions/685); [Zindi discussion, via search extract](https://zindi.africa/competitions/geoai-aquaculture-pond-identification-challenge/discussions/33378)

### Inferences
- Legitimate versus leak, as the communities treated them: recovering the functional form and parameters from features and labels (Instant Gratification, S5E10) was never contested. Using test features to estimate distributions (GMM on train+test, pseudo-labels) was accepted on Kaggle. Fake-row detection, recovered time order and reconstructed entity IDs were accepted on Kaggle but are exactly what Zindi's leak language targets. Leaderboard probing won Don't Overfit II but would fail Zindi's reproducibility check.
- The closest analogue to our setting is Instant Gratification: generator recovered, CV at the simulated ceiling, and the leaderboard order among ceiling teams set by label noise. The documented response there was variance reduction and test-inclusive parameter estimation, not new signal.
- S5E10 is a direct warning: the recovered equation added about 1e-5 once strong models already captured it.

### Gaps
- From memory, unverified: in Instant Gratification many top teams had near-identical private scores around 0.975 and some deliberately randomised or diversified their two final picks; I could not retrieve a source quantifying seed sensitivity.
- From memory, unverified: Tabular Playground Feb 2022 (bacteria) where per-row GCD of values revealed hidden resolution groups and duplicated rows; TPS May 2022 where three-way feature interactions and a 10-character string feature were decoded; Playground S4E5 (flood) where the row-sum of features was the dominant recovered structure. Searches did not return the primary write-ups.
- No reliable source found for Microsoft Malware or LANL that is specific to generator recovery; LANL is documented only as a leaderboard-probing case ([Towards Data Science, "How to LB probe on Kaggle"](https://towardsdatascience.com/how-to-lb-probe-on-kaggle-c0aa21458bfe), not fetched).
- No Zindi synthetic-data challenge with a published generator-recovery write-up was found.
- How the Optiver time order was recovered in detail, and whether the host ruled on it, was not retrievable.

## Key question 2: Techniques to pin down exact generator details from data

### Takeaway
The only widely documented, general method is simulate-and-match: write the candidate generator, simulate, and compare summary statistics or score against the real data, changing one detail at a time. I found no competition write-up that specifically documents detecting a clip quantile, an epsilon in a ratio, or per-group z-scoring; those rows below are my own proposed tests, not sourced practice.

### Cited Findings
- Simulate the hypothesised generator and tune it until diagnostic plots match the real data; use the matched simulator to choose between structural hypotheses (50 versus 300 active variables). [F+L] — [Don't Overfit II 1st place](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- Use the matched simulator as a training ground for a correction function (there, a shrinkage map learned by symbolic regression on simulated data where the truth is known). [F+L] — [same source](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- Infer the noise level from the residual error after all deterministic structure is fitted (2.5% residual misclassification implies `flip_y=0.05`). [F+L] — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Condition on the target before looking at feature distributions; structure that is invisible in pooled histograms appears in per-class histograms. [F+L] — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Include test features when estimating distributional parameters if train alone is too small for stable estimates. [TEST-F] — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Constant generator parameters are easy to find; randomised ones are much harder. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)
- Digit-level fingerprints: Benford's-law deviations and rounding patterns identify how values were produced. [ARTEFACT] — [Kaggle S6E3 1st place, via search extract](https://www.kaggle.com/c/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)
- Unique-value counts compared between train and test reveal resampled rows. [ARTEFACT] — [CSDN summary of the Santander kernel](https://blog.csdn.net/yuandong_D/article/details/89392079)

### Inferences
Proposed tests for our generator (my reasoning, no source; all [F+L] unless marked):
- **Cap quantile and scope.** For each raw factor, build the capped-and-z-scored version under a grid of (quantile in 0.98 to 0.995) x (scope: global train, global train+test, per month, per month train+test) and compare the profile likelihood of the probit/top-15% model. Scope using test rows is [TEST-F]. A sharper check: the true cap produces a point mass at the maximum of the generator's variable; the count of rows tied at the cap in each month should be 1% of that month's rows if the cap is per month, and vary by month if global.
- **Per-group z-scoring.** If z-scoring is per month, the per-month mean of the true latent is exactly zero, so the per-month 85th-percentile threshold of the score is constant across months; if global, month-level mean shifts exist but are absorbed by the per-month top-15% rule, so the two are distinguishable only through the factor standard deviations (relative weights change by month). Test by fitting weights per month and checking whether the ratios are constant.
- **Epsilon in ratios.** Profile the likelihood over epsilon on a log grid (1e-9 to 1); rows with near-zero denominators carry all the information, so restrict the comparison to those rows.
- **Integer or rational weights.** Rescale fitted weights so the largest is 1 (or so they sum to 1) and check closeness to a grid of multiples of 0.05; compare the likelihood of the snapped weights with the free fit by likelihood ratio. If the snapped set is within noise, prefer it (fewer estimated parameters, lower variance).
- **Noise distribution and sd.** Compare probit, logit and t-links by out-of-fold log-loss; the calibration curve of P(label=1) against the deterministic score identifies the noise CDF directly. The sd is the inverse slope of that curve.
- **Noise independence across snapshots.** Compute out-of-fold residuals (label minus predicted probability), then the within-customer correlation of residuals across the 4 train months, against a permutation null that shuffles customers within month. This uses customer linkage, so [ENTITY], although it only diagnoses.
- **Top-15% mechanics.** Check that each train month has exactly 15% positives (floor or ceiling of 0.15·n tells the rounding rule) and whether ties at the threshold exist.
- **PRNG structure.** Recovering seeds would be [ARTEFACT] and is the kind of thing Zindi would treat as a leak; I would not pursue it beyond confirming it is not accidentally exploitable.

### Gaps
- No sourced write-up on detecting winsorisation quantile, epsilon constants, per-group standardisation, rational weights or PRNG state from competition data. This is a real absence in what I could retrieve, not a summary of known practice.

## Key question 3: Exploiting repeated entities legitimately

### Takeaway
Documented gains from linking rows of the same entity come from real or realistic data where the entity carries a persistent latent (fraud by client, volatility by time bucket). I found no documented case where independently re-noised labels of a synthetic entity carried exploitable signal; whether ours does is an empirical question that the residual-correlation test answers.

### Cited Findings
- IEEE-CIS: entity-level aggregates over a reconstructed client ID were the main driver; the ID itself was withheld from the model because 68.2% of private-set clients were unseen. [ENTITY] — [Korean summary of 1st place](https://eda-ai-lab.tistory.com/448)
- IEEE-CIS public kernels: local AUC 0.924 to 0.9377 and public LB 0.9485 to 0.9617 when UID aggregates were added (kernel-to-kernel comparison). — [same source](https://eda-ai-lab.tistory.com/448)
- Optiver: aggregating features over neighbouring time buckets and similar stocks moved RMSPE from about 0.21 to 0.19. [ARTEFACT] — [Kaggle 1st place, via search extract](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970)
- Instant Gratification: pseudo-labelling the test rows of the same sub-dataset improved parameter estimates; this is "sibling rows help estimate the generator", not "sibling labels predict my label". [TEST-F] — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)

### Inferences
- In our setting every test customer also appears in train (4 train months, 3 test months), unlike IEEE-CIS. If label noise has any customer-level component, a customer's train-month residuals predict their test-month labels, and the gain could be large. If the noise is independent per row, sibling labels are worthless and sibling features help only if the generator's factors were computed from something smoother than what we see.
- Three separable hypotheses to test, in order of cost: (a) residual correlation within customer (noise not independent); (b) customer-mean or lag/lead of each factor added to the probit improves out-of-fold likelihood (the generator's factor is a de-noised or trajectory-based version); (c) the generator's cap or z-score used customer-level statistics.
- Validation must hold out whole months, not random rows, and (a) must be validated by predicting a held-out month from the other three, to mirror the train-to-test structure.
- Rule risk: customer ID is a provided column, so using it is "provided data", but a model that keys on per-customer label history is the kind of thing an organiser may call a leak. If (a) is positive, the safe course is to ask Zindi before relying on it.

### Gaps
- No source found describing a synthetic competition with repeated entities and independent label noise, or any measured gain from sibling-row aggregation in that situation.

## Key question 4: Feature de-noising when published factor definitions only approximate the generator's variables

### Takeaway
I found no competition evidence that monotone transforms, GAMs or isotonic recalibration of recovered factors add score once the formula is known; the one quantified data point (S5E10) is a gain of about 1e-5. The documented method that did work for correcting imperfect estimates is learning the correction on a matched simulator.

### Cited Findings
- Recovered-formula features added about 0.00001 to an ensemble that already had strong models. — [Kaggle S5E10 1st place, via search extract](https://www.kaggle.com/c/playground-series-s5e10/writeups/1st-place-i-think-it-was-genetic-programming)
- A correction function learned on simulated data (where true coefficients are known) raised private AUC from 0.856 to 0.886; a simple hard threshold got 0.877. — [Don't Overfit II 1st place](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- In Instant Gratification, moving from the wrong latent structure (QDA, one Gaussian per class) to the right one (three per class) was the decisive step; after that the fit was "almost perfect". — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/)

### Inferences
- If our score equals the simulated noise ceiling, the factors are already close to the generator's variables and transforms cannot add much. The useful test is a specification test rather than a model search: fit the probit with each factor replaced by a spline (GAM) and compare out-of-fold log-loss under month-grouped CV. A flat result closes this line. All [F+L].
- If one factor shows curvature, the likely cause is a wrong cap or scope for that factor, which is better fixed at the definition than patched with a transform.
- A gradient-boosted model on the probit residual with the raw monthly aggregates as inputs is the cheapest check for a missing intermediate variable; expect zero.

### Gaps
- No sourced evidence for GAM, isotonic or learned monotone transforms improving a recovered generator formula in a competition.
- No source on the daily-versus-monthly aggregation mismatch specifically.

## Key question 5: Symbolic regression and equation discovery in competitions

### Takeaway
Documented use is thin: genetic programming in Playground S5E10 (formula nearly recovered, negligible gain) and Eureqa in Don't Overfit II (used on simulated data to learn a shrinkage map, not on the competition data to find the target formula). I found no documented PySR, AI Feynman or KAN win on a synthetic tabular competition.

### Cited Findings
- S5E10 winner titled the write-up "I think it was genetic programming"; GP features alone did not work well and 11 GP features improved the ensemble by about 0.00001. — [Kaggle S5E10 1st place, via search extract](https://www.kaggle.com/c/playground-series-s5e10/writeups/1st-place-i-think-it-was-genetic-programming)
- Don't Overfit II winner fitted the symbolic expression on simulated data with known truth, which avoids selection leak on the 250 real training rows; a simpler post-deadline expression, cf + cf/(−0.886 − 1189.09·cf²), gave the same result. — [Don't Overfit II 1st place](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- PySR guidance (from a mirror of its docs, via search extract): subsample large datasets to roughly 1,000 to 5,000 rows, and evolutionary symbolic regression "performs very poorly when the number of features is large"; even about 10 features may be too many. — [PySR examples doc mirror](https://huggingface.co/spaces/MilesCranmer/PySR/blob/a91fff0cac25315bcb50f81daff9fc93eb06bdf6/docs/examples.md?code=true)
- PySR's paper introduces EmpiricalBench for recovering known empirical equations from original and synthetic data. — [arXiv 2305.01582](https://arxiv.org/pdf/2305.01582)
- On randomly generated uncommon equations, PySR run for 400 iterations struggled on some. — [arXiv 2409.09359](https://arxiv.org/pdf/2409.09359)

### Inferences
- With seven factors and a binary top-15% label, symbolic regression on the label is poorly conditioned. The workable target is the out-of-fold probit residual or the calibrated logit, on a few thousand subsampled rows, inside a month-grouped outer fold so that the chosen expression is scored on a month it never saw. [F+L], open-source (PySR, gplearn).
- The Don't Overfit II pattern transfers directly: run the symbolic search on our own simulator with a deliberately perturbed generator (wrong cap, wrong scope) to learn what a mis-specification looks like, then look for that signature in the real residuals.

### Gaps
- No documented PySR, AI Feynman or KAN result in a tabular competition was found. The PySR tuning page returned empty content, so its advice on noise handling (the `denoise` option) is unverified here.
- From memory, unverified: gplearn-style formula features were popular in older Kaggle competitions (Porto Seguro, Santander Value); no source retrieved.

## Key question 6: What decides the private leaderboard at the noise ceiling, and final-submission selection

### Takeaway
At the ceiling the private order is set by which noise draws fall in the private split; the documented winning behaviour is to trust CV over the public leaderboard, reduce variance, and avoid picking finals from a single model family. No source gives a rule for "two similar versus two diverse" that is specific to the ceiling case.

### Cited Findings
- Instant Gratification: ranks among teams that recovered the generator were decided by `flip_y` randomness; the winner called the result partly luck. — [Ceshine Lee](https://blog.ceshine.net/post/kaggle-insta-grat/); [Kaggle 1st place, via search extract](https://www.kaggle.com/c/instant-gratification/discussion/96549)
- Instant Gratification: averaging repeated GMM fits over 10 seeds and rank-averaging were used to stabilise results. — [Kaggle discussions 96556 and 96632, via search extract](https://www.kaggle.com/c/instant-gratification/discussion/96556)
- Playground S6E2 1st place: the winning decision "came from trusting the CV–LB relation, not the leaderboard, and not the single highest CV in isolation"; the relation looked consistent only up to CV about 0.95578. — [Kaggle S6E2 1st place, via search extract](https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t)
- Recurring titles from Playground top finishers: "2nd place - Trust CV and diversity" (S5E5), "Rank 28 approach - diversity and CV prevail!" (S5E6), "1st place - A lot of features, a lot of models, and a little bit of luck" (S5E11). — [Kaggle S5E5](https://www.kaggle.com/c/playground-series-s5e5/discussion/582700); [Kaggle S5E6](https://www.kaggle.com/c/playground-series-s5e6/discussion/587391); [Kaggle S5E11](https://www.kaggle.com/competitions/playground-series-s5e11/writeups/1st-place-a-lot-of-features-a-lot-of-models-an)
- Don't Overfit II: the submission with the higher public score (0.930) scored lower on private (0.880) than the smoother one (public 0.923, private 0.886). — [Don't Overfit II 1st place](https://ai-insight-solutions-website.pages.dev/blog/dont-overfit-ii-my-first-place-solution)
- Selecting both finals from one model class risks both failing together. — [Kaggle Handbook shake-up article, via search extract](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e)
- Zindi requires that rerunning the code reproduces the leaderboard position and that seeds are set; the fetched rules page does not say how many final submissions are selected. — [Zindi rules announcement](https://zindi.world/blog/announcement-important-updates-to-zindis-rules-and-submission-guidelines)

### Inferences
- Our own leaderboard history already shows the pattern: m66 0.74435 and m67 0.74419 differ by 0.00016, which the commit log itself calls noise. Further public-leaderboard comparisons at this resolution are uninformative.
- The simulator gives the number the sources lack: simulate the generator many times with our recovered parameters, score candidate submissions on simulated public/private splits, and read off (i) the sd of private score for a fixed submission and (ii) the probability that candidate A beats candidate B on private. If no candidate beats the pure structural model with probability clearly above one half, further modelling is not worth submissions.
- At the ceiling, two finals that are nearly identical give one lottery ticket. A reasonable pair is the lowest-variance structural model (fixed or snapped weights, no fitted extras) and one variant that differs in the single most uncertain generator detail (for example cap scope), since if that detail matters it shifts the whole private score, not just noise.
- If the metric depends on a hard threshold (F1-type), the number of predicted positives per month is a free parameter worth tuning on the simulator; under label noise the F1-optimal positive rate generally differs from the true 15%. I could not confirm the competition metric from the task brief.

### Gaps
- No source quantifies the private-leaderboard variance among ceiling teams or tests "diverse versus similar" final picks empirically.
- Zindi's number of selectable final submissions for this challenge was not found in the fetched rules page.

### Ranked list of things to test (synthesis for the report writer; ranking is my judgement)

| # | Test | Origin | Documented gain there | Reliance | Expected for us |
|---|------|--------|-----------------------|----------|-----------------|
| 1 | Simulator-based private-variance and A-versus-B win-probability, used for final selection | Don't Overfit II simulate-and-match; Instant Gratification outcome | Decided 1st place in both (0.877 to 0.886; ceiling ties) | F+L | High value, no score gain but prevents a bad pick |
| 2 | Within-customer residual correlation across the 4 train months | IEEE-CIS entity aggregation (analogy) | 0.9485 to 0.9617 public LB there | ENTITY (provided ID) | Either zero or large; cheap; ask Zindi before exploiting |
| 3 | Cap quantile and z-score scope grid (global, per month, train+test) by profile likelihood | Instant Gratification parameter recovery; test-inclusive estimation | Decisive there (QDA to GMM) | F+L, TEST-F for the train+test variant | Small but real if scope is currently wrong |
| 4 | Snap weights to rational grid, likelihood-ratio against free fit | Don't Overfit II shrinkage | 0.856 to 0.886 there (much noisier setting) | F+L | Variance reduction only |
| 5 | Noise link test (probit versus logit versus t) and per-month positive count rule | Instant Gratification `flip_y` inference | Not quantified | F+L | Likely nil; matters if metric is threshold-based |
| 6 | Customer-mean, lag and lead of each factor added to the probit, month-grouped CV | Optiver neighbour aggregation (analogy) | 0.21 to 0.19 RMSPE there | ENTITY | Nil if factors are computed per snapshot |
| 7 | GAM / spline per factor as a specification test | none found | none found | F+L | Nil at ceiling; closes the question |
| 8 | PySR or gplearn on out-of-fold residual, nested month-grouped CV | Playground S5E10 | about 0.00001 | F+L | Nil |
| 9 | Digit, rounding, duplicate, row-order and ID fingerprints | Santander, Playground S6E3, Optiver | Large there | ARTEFACT | Diagnose only; do not use; report to Zindi if found |
