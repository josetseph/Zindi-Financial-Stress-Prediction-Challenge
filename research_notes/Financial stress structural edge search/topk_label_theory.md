# Statistics of top-k% noisy-latent labels and the 0.6 + 0.4*AUC - 1.0084*LogLoss metric

Conventions used throughout.

- Setting: n = 10,000 rows per month, k = 1,500 positives per month, L = S + e, e ~ N(0, sigma^2), sigma = 0.35, S = w'z with w = (5,3,3,2,4,2,1)/20.
- "Own derivation" marks algebra that is mine, not taken from a source. "Own simulation" marks numbers from a script I ran for these notes: `/private/tmp/claude-501/-Users-josetseph-Projects-Technical-personal-Zindi-Financial-Stress-Prediction-Challenge/723c7d53-2ad8-436c-a241-ba7f9281f137/scratchpad/topk_sim.py` (synthetic labels on the real train features, 150 replications) and `realtests.py` in the same folder (link tests on the real train labels). The scratchpad can be cleared; copy the scripts if they are to be kept.
- Simulation design: the 40,000 real train rows give Z (cap at 99%, z-score, as in `src/structural.py`). Each replication splits them at random into 4 train months, draws 3 test months of 10,000 with replacement, labels the top 1,500 of S + 0.35*N(0,1) in each month, and scores estimators on the pooled 30,000 test rows. Month-to-month drift is simulated by adding N(0, tau^2) to each month's S.
- **[NEEDS MONTH]** marks anything that requires knowing which month a row belongs to. The data has no month column, so these are flagged as possibly against the rules.
- Numbers computed from the real train features: sd(S) = 0.4415; population threshold t0 = 0.5502; density of L at the threshold f_L(t0) = 0.3528; Fisher information per row for the probit intercept I_cc = E[phi(eta)^2 / (p(1-p))] = 0.2299, with eta = (S - t)/sigma.

Summary of own simulation (differences against the oracle that knows the population threshold; score sd over replications is 0.0034, so every difference below is far smaller than one test-set draw):

| Estimator | dScore, tau = 0 | dScore, tau = 0.01 | dScore, tau = 0.03 |
|---|---|---|---|
| A. Oracle, global threshold | 0 (score 0.74197, LL 0.22564, AUC 0.92377) | 0 | 0 |
| B. Per-month transductive threshold **[NEEDS MONTH]** | +0.000058 | +0.000178 | +0.001202 |
| C. Pooled-test transductive threshold (no month needed) | +0.000017 | +0.000046 | +0.000273 |
| D. Fixed weights and sd, fitted intercept (m67-like) | -0.000001 | -0.000031 | -0.000206 |
| E. 8-parameter probit MLE (m66-like) | -0.000108 | -0.000133 | -0.000284 |
| F. E averaged over 100 posterior draws | -0.000109 | -0.000133 | -0.000286 |
| G. E with eta*0.98 / eta*1.02 | -0.000158 / -0.000199 | -0.000206 / -0.000202 | -0.000344 / -0.000366 |
| H. 8-parameter logit MLE (wrong link) | -0.000883 | -0.000920 | -0.001049 |
| I. D shrunk 2% toward 0.15 | -0.000616 | -0.000668 | -0.000753 |
| J. E clipped to [0.001, 0.999] | -0.000111 | -0.000138 | -0.000287 |

Standard errors of the differences: about 0.000002 to 0.00002 at tau = 0 and 0.01, and 0.00003 to 0.00008 at tau = 0.03.

## 1. Exact P(y=1 | S, all other S) under top-k selection: size of the finite-threshold and label-dependence corrections

### Takeaway
The exact conditional probability is Phi((S_i - t_m)/sigma) up to a correction of at most about 5e-5 in probability (a 0.02% inflation of the effective noise sd), where t_m solves sum_j Phi((S_j - t_m)/sigma) = k for that month. The corrections do not change the optimal prediction in any measurable way; the only material point is that the right threshold is the month's own t_m, not a global one.

### Cited Findings
- Bahadur's representation: for i.i.d. data with f(xi_p) > 0, the sample quantile equals xi_p + (p - F_n(xi_p))/f(xi_p) plus a remainder of smaller order than n^(-1/2) (almost surely O(n^(-3/4)) up to log factors) — [Ghosh, Annals of Mathematical Statistics](https://www.projecteuclid.org/euclid.aoms/1177693063); [Wu, arXiv math/0508313](https://arxiv.org/abs/math/0508313)
- Independent Bernoulli variables conditioned on their sum follow the "conditional Bernoulli" distribution CB(p, I); it can be sampled exactly at cost of order I*N, and it is the maximum-entropy design for given inclusion probabilities and fixed size — [Heng, Jacob, Ju, arXiv 2012.03103](https://arxiv.org/pdf/2012.03103); [Chen, Dempster, Liu 1994, catalogue record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi...........88ed56c31aaccae9cab14ef3e2ac7a83)
- The project's own evidence that the labels follow this formula: fitted weights about 5:3:3:2:4:2:1, fitted scale 2.858 = 1/0.35, simulated noise ceiling 0.7423 +- 0.0033 — `/Users/josetseph/Projects/Technical/personal/Zindi-Financial-Stress-Prediction-Challenge/docs/adr/0009-structural-probit.md`

### Inferences
- Own derivation, exact formula. y_i = 1 iff at most k-1 of the other n-1 latents exceed L_i. So P(y_i = 1 | S_1..S_n) = integral of (1/sigma) phi((l - S_i)/sigma) * P(N_{-i}(l) <= k-1) dl, where N_{-i}(l) = sum over j != i of 1{L_j > l} is Poisson-binomial with success probabilities Phi((S_j - l)/sigma).
- Own derivation, approximation. By the CLT, P(N_{-i}(l) <= k-1) is a smoothed step centred at t_m (where the expected count equals k) with width sd(T | S) = sqrt(mean_j p_j(1-p_j) / n) / f_L(t_m). Hence P(y_i = 1 | S) = E_T[Phi((S_i - T)/sigma)] ≈ Phi((S_i - t_m)/sqrt(sigma^2 + Var(T|S))).
- Own computation of magnitudes:
  - Marginal sd of the threshold (Bahadur formula sqrt(p(1-p)/n)/f): 0.0101 in S units, 0.029 in probit units.
  - Split of that variance: 0.0074 comes from the label noise given the month's S values, and 0.0069 comes from which S values happen to be in the month (0.0101^2 = 0.0074^2 + 0.0069^2).
  - Effective sd becomes sqrt(0.35^2 + 0.0074^2) = 0.35008. The largest change in any predicted probability is about 5.4e-5; the log-loss effect is second order in a 2e-4 scale change, of order 1e-9.
- Own simulation check: 3,000 noise draws for one fixed month; in 20 probability bins the largest gap between the Monte Carlo frequency and Phi((S - t_m)/sigma) was 4.6e-4, which is 1.7 Monte Carlo standard errors, so no detectable deviation.
- Own derivation, dependence between labels. Labels in a month are negatively correlated because the count is fixed; the pairwise correlation is about -sqrt(v_i v_j)/sum_l v_l with v = p(1-p), roughly -1e-4 per pair. This does not change the optimal prediction:
  - Log-loss is a sum of per-row terms, so its expectation is minimised row by row at the marginal P(y_i = 1 | S).
  - For AUC, the number of positive-negative pairs is a constant when counts are fixed, and P(y_i=1, y_j=0) - P(y_i=0, y_j=1) = p_i - p_j, so ranking by the marginal probability maximises expected AUC.
- Own simulation, a useful side effect of the fixed count. A fitted intercept is far more precise than Bernoulli theory says. Bernoulli theory predicts a log-loss cost of 1/(2n) = 1.25e-5 for estimating one intercept on 40,000 rows; the simulation gives 1e-6 (row D at tau = 0). With exactly 15% positives, the intercept MLE is pinned to the solution of mean Phi = 0.15 on the train rows.
- Own computation: the realised threshold given all S still moves by 0.021 probit units with the noise. That costs 0.5 * I_cc * 0.021^2 ≈ 5e-5 log-loss per row, which no feature-only method can recover. It is part of the noise ceiling.

### Gaps
- I found no paper that treats exactly this model (label = top-k of a Gaussian-noised latent within a group) and states the conditional probability; the formula above is my own derivation, checked only by simulation.
- I did not read the full text of Chen, Dempster and Liu (1994); the description of the conditional Bernoulli distribution comes from citing papers. That distribution conditions independent Bernoulli draws on their sum, which is related to but not the same as top-k of a latent.

## 2. Computing the threshold from the features of a new month (transductive step) versus a fitted global intercept

### Takeaway
Yes: the threshold for any set of rows that consists of whole months can be computed without labels by solving mean Phi((S_i - t)/sigma) = 0.15, and this is the exact first-order optimum. The gain is tiny when months share one S distribution (+0.00002 pooled, +0.00006 per month) and grows with the square of the month-to-month drift (per month: +0.0002 at a drift sd of 0.01, +0.0012 at 0.03). The project's own experiments (+0.0001 from within-snapshot z-scores) point to the small end.

### Cited Findings
- The project tested related variants: z-scores within snapshot gave +0.0001 OOF (0.74019 vs 0.74008) and were not used because they need row position; caps and z-statistics from test rows gave +0.0001; a per-month 15% rescale was also set aside for rules reasons — `/Users/josetseph/Projects/Technical/personal/Zindi-Financial-Stress-Prediction-Challenge/docs/adr/0009-structural-probit.md`
- When class priors differ between training and deployment, a classifier's posteriors are off and can be corrected without refitting; the EM procedure maximises the likelihood of the new, unlabelled data — [Saerens, Latinne, Decaestecker 2002](https://mlanthology.org/neco/2002/saerens2002neco-adjusting)

### Inferences
- Own derivation, the constraint is exact. Sum_i P(y_i = 1 | S) = k holds exactly for a month, so the exact marginals satisfy the proportion constraint, and within the family Phi((S_i - t)/sigma) the constraint identifies t_m up to the O(1/n) correction of section 1. For a pooled set of whole months the pooled constraint also holds exactly, but one pooled t is only right if the months share an S distribution.
- Own derivation, size of the gain. An intercept error of d probit units costs 0.5 * I_cc * d^2 in log-loss, with I_cc = 0.2299: d = 0.01 costs 1.1e-5, d = 0.05 costs 2.9e-4, d = 0.1 costs 1.1e-3. A pure location shift of a month's S by delta moves its threshold by delta, so a global intercept is wrong by delta/sigma probit units. For drift sd tau the expected cost is about 0.115 * (tau/0.35)^2: 9e-5 at tau = 0.01 and 8.4e-4 at tau = 0.03.
- Own derivation, the no-drift case. Even with identical month distributions, each month's sample of S values moves its threshold by sd 0.0069 (0.0198 probit units). Knowing the month's own threshold is worth 0.5 * 0.2299 * 0.0198^2 = 4.5e-5 log-loss; pooling three months removes one third of that, 1.5e-5.
- Own simulation agrees with those formulas: per-month threshold **[NEEDS MONTH]** improves log-loss by 4.8e-5 at tau = 0 (prediction 4.5e-5), pooled-test threshold by 1.6e-5 (prediction 1.5e-5). See rows B and C of the table.
- Own simulation: the per-month version also gains AUC under drift (+0.0006 at tau = 0.03), because pooled AUC compares rows across months and per-month thresholds align them. The pooled version never changes AUC, since it only shifts the intercept.
- Reading the project's result against the simulation: an observed gain near +0.0001 from per-snapshot standardisation matches a drift sd of roughly 0.01 in S units or less (simulation: B minus D is +0.00006 at tau = 0 and +0.00021 at tau = 0.01). So the realistic ceiling for a per-month threshold on this data is about +0.0001 to +0.0002, which is 3% to 6% of one standard deviation of test-set noise (0.0034).
- Legitimacy. The per-month threshold is **[NEEDS MONTH]**. The pooled-test threshold needs no month, but it uses test-row features to set a statistic, which the project has so far ruled out for itself ("no test rows used for statistics"). It is a standard transductive step statistically; whether the competition allows it is a rules question, not a statistical one.
- Risk: the pooled constraint assumes the test file is a whole number of months with exactly 15% positives each. If the test set was subsampled, the constraint is only approximate and the gain of +0.00002 to +0.00005 could turn into a loss.

### Gaps
- The true month-to-month drift in the real data is not known; the drift sd of about 0.01 is inferred from one OOF result of +0.0001, which is itself inside CV noise.
- I found no published treatment of "known quantile rule, recompute the threshold on unlabelled features"; the argument above is my own.

## 3. Literature: learning from label proportions, known bag priors, prior-shift EM, constrained calibration

### Takeaway
None of these literatures gives a provable log-loss gain beyond the intercept correction of section 2. Learning from label proportions solves a harder problem (no instance labels) that does not apply when 40,000 instance labels exist, and prior-shift methods correct a shift that is absent here because the class prior is 15% in every month.

### Cited Findings
- Learning from label proportions (LLP): examples come in bags and only the bag's average label is seen. Empirical proportional risk minimisation achieves fast rates in the realisable case but "EPRM and similar proportion matching learning rules can fail in the agnostic setting"; a debiased proportional square loss and EasyLLP reach optimistic rates in both settings — [Li, Chen et al., COLT 2024, arXiv 2406.00487](https://arxiv.org/abs/2406.00487)
- A 2025 paper extends optimal LLP guarantees to general losses, including log-loss under bounded-logit conditions, using a debiased low-variance estimator (from the search summary; full text not read) — [arXiv 2509.15145](https://arxiv.org/pdf/2509.15145)
- Scott and Zhang frame LLP through mutual contamination models as a general, theoretically grounded training criterion (from the search summary) — [NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/fcde14913c766cf307c75059e0e89af5-Paper.pdf)
- Proportion-SVM is an early large-margin LLP method that models the unknown instance labels explicitly — [Yu et al., ICML 2013](https://www.ee.columbia.edu/~dongliu/Papers/pSVM_ICML13.pdf)
- In deep LLP the usual loss is a bag-level cross-entropy between the known proportion and the mean predicted probability; sampling mini-bags from large bags perturbs the proportion and acts like label noise — [arXiv 2408.14130](https://arxiv.org/html/2408.14130v1)
- Saerens, Latinne and Decaestecker (Neural Computation 14(1), 21-41, 2002): posteriors trained under one set of class priors are rescaled to new priors without refitting; when the new priors are unknown an EM iteration estimates them and maximises the likelihood of the new data. The method is built for the case where the training set "does not reflect the true a priori probabilities" — [ML Anthology record](https://mlanthology.org/neco/2002/saerens2002neco-adjusting); [UCLouvain record](https://research.dial.uclouvain.be/entities/publication/ff0a9d02-c8d6-4e6a-8320-5665e5cb85ba)
- Alexandari, Kundaje and Shrikumar (ICML 2020): the same EM with bias-corrected calibration beats BBSL and RLLS for label-shift adaptation; the EM objective is concave so EM reaches a global maximum; plain temperature scaling is not enough because of systematic bias, and class-specific bias terms work better — [arXiv 1901.06852](https://arxiv.org/abs/1901.06852v5)

### Inferences
- LLP does not apply. Its guarantees are about learning a classifier when instance labels are missing. Here all 40,000 train rows have labels, and the 30,000 unlabelled rows carry only one extra fact per bag (the proportion is 0.15), which fixes one number, the intercept.
- Prior-shift correction is a no-op here (own derivation). The Saerens known-prior formula multiplies the odds by (new prior / old prior) ratios. Train and test both have a 15% prior, so the ratio is 1 and nothing changes. The Saerens EM would estimate a "new prior" different from 15% only through model miscalibration, and would then move predictions the wrong way.
- The shift that can exist here is covariate shift in S under a fixed prior and a quantile rule. Under that mechanism the within-class feature densities change, which violates the label-shift assumption behind Saerens-type methods. The correct adjustment is the threshold recomputation of section 2.
- The only provable gain from an exactly known bag proportion (own derivation) is the removal of intercept error: 0.5 * I_cc * d^2 per row, with d the intercept error in probit units that the constraint removes. Magnitudes are in section 2.
- Constrained calibration in the sense of "force mean prediction to 0.15 in the bag" is the same step again; within the probit family, shifting the intercept is the likelihood-consistent way to meet the constraint, and it is better than rescaling probabilities multiplicatively, which distorts the probit shape.

### Gaps
- I did not find a paper proving a log-loss bound for "instance labels plus exactly known bag proportion on unlabelled bags". The statement that the gain is limited to the intercept term is my own argument for this parametric model.
- The Saerens formulas were not retrievable from the PDF (binary fetch failure); the formulas referred to above are the standard ones and should be checked against the paper if quoted.
- I found no Kaggle or Zindi write-up, other than the September-edition write-up already cited in the project's ADR, where a thresholded synthetic latent was handled with a transductive threshold.

## 4. Parameter estimation efficiency: cost of 8 fitted parameters, value of constraints, shrinkage and the exact top-k likelihood

### Takeaway
Estimating the 7 weights costs about 0.00011 in score (log-loss +0.000089, AUC -0.000046); fixing the weights and the noise sd recovers all of it, which matches the project's observed +0.00011 for m67. The intercept is nearly free because the fixed count pins it, so an exact top-k likelihood has at most about 0.000001 left to gain.

### Cited Findings
- The project's fixed-weight variant (integer weights 5,3,3,2,4,2,1, sd 0.35, intercept fitted) improved OOF by +0.00011 over the free 8-parameter probit, the only variant that helped — `/Users/josetseph/Projects/Technical/personal/Zindi-Financial-Stress-Prediction-Challenge/docs/adr/0009-structural-probit.md`
- Under Kullback-Leibler loss, Bayesian and NML prediction strategies achieve the asymptotically optimal cumulative regret (k/2) log n + O(1) for a k-parameter model, while the ML plug-in strategy does not achieve it under misspecification — [Grünwald and Kotłowski, COLT 2010](https://www.learningtheory.org/colt2010/papers/069Kotlowski.pdf)
- Shrinkage methods improve calibration slopes on average, but they increase between-sample variability of the slope, and the estimated shrinkage is typically negatively correlated with the shrinkage actually needed — [Think before you shrink, arXiv 2301.09890](https://arxiv.org/pdf/2301.09890)

### Inferences
- Own derivation, standard asymptotics. The expected excess log-loss per test row of a correctly specified k-parameter MLE plug-in is k/(2n). A cumulative regret of (k/2) log n, as in the cited result, is the sum of per-step costs k/(2n). With n = 40,000: 7 weights cost 7/80,000 = 8.75e-5 and 8 parameters cost 1.0e-4.
- Own simulation confirms it: the 8-parameter probit loses 8.9e-5 log-loss and 4.6e-5 AUC against the oracle, 1.08e-4 in score (row E, tau = 0). The fixed-weight model loses 1e-6 (row D). So the entire estimation cost is in the weights, and it equals 3% of one sd of test noise.
- What constraints recover:
  - Weights known up to scale and sd known: 7 free parameters drop to 0, recovering the full 1.08e-4. This is m67.
  - Weights known up to scale, sd unknown: 1 slope parameter remains, costing about 1/(2n) = 1.25e-5.
  - Bayesian shrinkage of the weights toward the integer pattern: bounded above by the same 1.08e-4, and equal to it only if the integers are exactly right.
- Risk of the constraint (own computation on real labels). The free probit fit gives weight ratios 5.00 : 3.01 : 3.00 : 2.01 : 3.80 : 2.08 : 1.11 and scale 0.3499. The fifth, sixth and seventh are slightly off the integers 4, 2, 1. If the true weights are not exactly the integers, fixing them adds a bias cost that can exceed the 1.08e-4 saved. A likelihood-ratio test of the fixed-weight model against the free fit (7 degrees of freedom) is the direct check; I did not run it.
- Exact top-k likelihood versus independent Bernoulli (own argument). The exact likelihood differs from the Bernoulli one by conditioning on the count per month. For the slopes that conditioning changes the information by a relative O(1/n). For the intercept it is already implicit, as shown by the 1e-6 cost in row D. Upper bound on the gain: about 1e-6 in score. The exact likelihood is also **[NEEDS MONTH]**, since it conditions on each month's count.
- Month-specific intercepts in training **[NEEDS MONTH]** would matter only under drift: at tau = 0.03 the global-intercept fixed-weight model loses 2.0e-4 against the oracle (row D), which per-month intercepts would mostly recover.

### Gaps
- I could not retrieve a source that states the k/(2n) plug-in risk in one line; it is the standard result behind AIC and I give it as my own derivation, supported by the simulation.
- Standard errors of the fitted weight ratios on the real data were not computed, so I cannot say whether 3.80, 2.08 and 1.11 are distinguishable from 4, 2 and 1.

## 5. Is the truthful probability optimal for 0.6 + 0.4*AUC - 1.0084*LogLoss, or do clipping, temperature scaling or shrinkage help under parameter uncertainty?

### Takeaway
The truthful probability is the optimum of both parts of the metric, and at n = 40,000 parameter uncertainty is too small for any hedge to pay. In simulation every adjustment lost: a 2% temperature change costs 0.00005 to 0.00009, 2% shrinkage toward the base rate costs 0.0006, and clipping at 0.001 costs 0.000003.

### Cited Findings
- Log-loss is a strictly proper scoring rule: its expectation is minimised by reporting the true conditional probability — [TheoremPath, proper scoring rules](https://theorempath.com/topics/proper-scoring-rules)
- Many proper losses, log-loss included, penalise errors asymmetrically, so under uncertainty about the data-generating parameters the best forecast can be shifted away from the plug-in value — [Buchweitz, Romano, Tibshirani, arXiv 2505.00937](https://arxiv.org/html/2505.00937v1)
- Aitchison (1975) showed that maximum likelihood plug-in densities for Gamma and normal models are uniformly dominated under Kullback-Leibler loss by Bayesian predictive densities with flat priors — [George and Xu, book chapter](https://www.asc.ohio-state.edu/xu.214/Manuscripts/GeorgeXu_Book_2010.pdf)
- A predictive density with smaller asymptotic risk than a plug-in density exists unless the mean mixture curvature of the model manifold vanishes (citing Komaki 1996 and Hartigan 1998); differences between Bayesian predictive densities under different priors are of order N^-2 — [Komaki, arXiv 1503.07643](https://ar5iv.labs.arxiv.org/html/1503.07643)
- Komaki (1996), Biometrika 83(2), 299-313, is a second-order asymptotic theory: estimative (plug-in) distributions with efficient estimators can be improved by predictive distributions outside the model — [Scilit record](https://scilit.com/publications/36749b38ad9bb05c0b081a88182d32c2)
- The posterior predictive density does not always dominate the plug-in in finite samples, and Harris (1989) found cases where the estimative fit scores better than a vague-prior Bayesian predictive fit — [Annals of the Institute of Statistical Mathematics paper](https://www.ism.ac.jp/editsec/aism/pdf/045_3_0567.pdf)
- A calibration slope below 1 means predictions are too extreme (overfitting); Copas proposed multiplying predictions by an estimated shrinkage factor — [York working paper](https://www.york.ac.uk/media/economics/documents/herc/wp/11_25.pdf); [arXiv 2301.09890](https://arxiv.org/pdf/2301.09890)

### Inferences
- Own derivation. AUC depends only on the ordering, and ranking by the true probability maximises expected AUC (section 1). Log-loss is minimised at the true probability. One prediction optimises both, so there is no trade-off to exploit, and the weights 0.4 and 1.0084 do not matter for the optimum.
- Size of the overconfidence from estimation (own computation, using the van Houwelingen and le Cessie heuristic that the expected calibration slope is (chi2 - k)/chi2, quoted from memory and not re-verified by a fetch). The model chi-square on the real data is 2 * (16,908 - 9,070) ≈ 15,700, so the heuristic slope is 1 - 7/15,700 = 0.9996. The optimal shrinkage of the linear predictor is 0.04%, fifty times smaller than the 2% tested.
- Own simulation (rows G, I, J of the table): multiplying the linear predictor by 0.98 or 1.02 lowers the score by 5e-5 and 9e-5 relative to the unadjusted fit; shrinking probabilities 2% toward 0.15 lowers it by 6.2e-4; clipping to [0.001, 0.999] lowers it by 3e-6. Clipping can only hurt when the model is right, because the model's extreme probabilities are correct.
- Clipping is insurance against misspecification only. The largest single-row log-loss term is -log(p); the caps on the factors at the 99% quantile already bound the linear predictor, so no further clip is needed when the link is Gaussian (section 7 supports this).
- The second-order results cited above mean that any gain from a predictive (averaged) distribution over the plug-in is of smaller order than the k/(2n) = 1e-4 first-order term. I did not confirm from the full text that the plug-in versus predictive risk gap is exactly order N^-2; the simulation in section 6 shows it is below 1e-6 here.

### Gaps
- No source found that quantifies the plug-in versus posterior-averaged gap for probit or logistic regression in closed form.
- The (chi2 - k)/chi2 shrinkage heuristic is quoted from memory; the fetched sources discuss Copas shrinkage only qualitatively.

## 6. Averaging predictions over a posterior or bootstrap of the probit parameters

### Takeaway
No measurable gain. Averaging the 8-parameter probit over 100 draws from its asymptotic posterior changed the score by -0.000001 (standard error 0.000008 on each arm, paired difference effectively zero) at every drift level.

### Cited Findings
- Harris's (1989) bootstrap predictive distribution is bagging applied to the MLE plug-in distribution: it integrates the density over the estimated sampling distribution of the MLE, and closeness is measured by Kullback-Leibler distance — [Bernoulli paper citing Harris and Fushiki et al.](https://projecteuclid.org/download/pdf_1/euclid.bj/1126126768); [Annals of the Institute of Statistical Mathematics paper](https://www.ism.ac.jp/editsec/aism/pdf/045_3_0567.pdf)
- Predictive distributions improve on plug-in distributions at second order, and the improvement vanishes when the model's mean mixture curvature is zero — [Komaki, arXiv 1503.07643](https://ar5iv.labs.arxiv.org/html/1503.07643); [Komaki 1996 record](https://scilit.com/publications/36749b38ad9bb05c0b081a88182d32c2)

### Inferences
- Own derivation of the size. Averaging Phi(eta) over parameter uncertainty changes a prediction by about 0.5 * Phi''(eta) * Var(eta_hat). Var(eta_hat) is of order k/(n * I) ≈ 8/(40,000 * 0.23) ≈ 9e-4, so the probability change is at most about 1e-4, and the log-loss effect is the square of a relative change of that size, far below 1e-6.
- Own simulation: rows E and F of the table are equal to within 1e-6 at tau = 0, 0.01 and 0.03. Posterior averaging also cannot fix the dominant error under drift, which is a wrong intercept for the month, not parameter variance.
- Bagging helps unstable, high-variance learners. An 8-parameter probit on 40,000 rows is the opposite case; bootstrap averaging reproduces the asymptotic posterior average and inherits the same null result.
- Averaging across seeds or folds of the same probit is equally pointless for accuracy; it only removes fold-to-fold noise in the reported OOF number.

### Gaps
- I ran the Laplace-posterior average, not a nonparametric bootstrap. They agree to first order at this sample size, but the bootstrap was not run separately.

## 7. Testing the noise distribution (Gaussian vs logistic or other, heteroscedastic, shared across snapshots) and the cost of a wrong link

### Takeaway
On the 40,000 real labelled rows every test run for these notes fails to reject the homoscedastic Gaussian link, and heavy-tailed and logistic links fit clearly worse. A wrong link is the one error in this problem with a real price: logit instead of probit costs about 0.0009 in score. Noise shared across snapshots of the same customer could not be tested, because rows cannot be linked to customers.

### Cited Findings
- Pregibon (1980), "Goodness of Link Tests for Generalized Linear Models", JRSS C 29(1), 15-24, is the standard diagnostic: embed the assumed link in a parametric family and test the extra parameters; in practice a significant squared linear predictor in the auxiliary regression signals a wrong link — [RePEc record](https://ideas.repec.org/a/bla/jorssc/v29y1980i1p15-24.html); [MetricGate documentation (secondary source)](https://metricgate.com/docs/pregibon-goodness-of-link-test/)
- Koenker and Yoon argue that the closeness of probit and logit is wrongly extrapolated to mean all links are indistinguishable; their Gosset (Student t) link nests probit (large degrees of freedom) and cauchit (1 degree of freedom), and the Pregibon (Tukey lambda) family nests logit and approximately probit — [Koenker and Yoon, UC Irvine seminar paper](https://www.economics.uci.edu/files/docs/econoseminar/s07/Koenker.pdf)
- "Pregibit" is a family that nests logit and approximately nests probit, loglog, cloglog and Gosset models, with Lagrange multiplier tests for each special case — [IZA discussion paper 6359](https://docs.iza.org/dp6359.pdf)
- Davidson and MacKinnon (1984), "Convenient Specification Tests for Logit and Probit Models", Journal of Econometrics 25, 241-262: score (LM) tests for heteroscedasticity and omitted variables computed from an artificial regression, with the heteroscedasticity assumed to be a function of variables Z, usually taken from the regressors — [RePEc working paper record](https://ideas.repec.org/p/qed/wpaper/514.html); [SHAZAM notes](https://econometrics.com/intro/logit3.htm)
- LM variants (Hessian-based versus outer-product-based) can differ a lot in finite-sample power and size — [Ramalho and Ramalho](https://repositorio.ulisboa.pt/jspui/bitstream/10400.5/29312/1/EARAMALHO.%20JJSRAMALHO.2011..pdf); [Testing for heteroskedasticity in the tobit and probit models](https://ideas.repec.org/a/taf/japsta/v38y2011i4p735-744.html)
- Stukel's (1988) generalised logistic model is a two-parameter family adding shape flexibility in each tail beyond logit and probit (from the search summary) — [CEMAPRE working paper](https://cemapre.iseg.ulisboa.pt/archive/preprints/657.pdf)

### Inferences
- Own computation on the real train labels (n = 40,000, positive rate exactly 0.1500), using likelihood-ratio versions of the tests above, each against the 8-parameter probit (log-likelihood -9,070.05, log-loss 0.22675 in sample):

| Test | Statistic | p-value |
|---|---|---|
| Link test, add eta^2 (Pregibon style) | LR 1.80, 1 df | 0.18 |
| Add eta^2 and eta^3 (both tails) | LR 1.96, 2 df | 0.375 |
| Heteroscedasticity, add eta*z_j for all 7 factors (Davidson-MacKinnon form) | LR 9.64, 7 df | 0.21 |
| Squared factors (nonlinearity in S) | LR 3.93, 7 df | 0.79 |

- Own computation, link families on the real labels:
  - Logit: log-likelihood -9,096.0, which is 26 units worse than probit, or +0.00065 log-loss per row.
  - Student t link: -9,212.6 at 3 df, -9,127.4 at 5 df, -9,092.9 at 8 df, -9,075.7 at 15 df, -9,070.8 at 30 df, -9,069.8 at 100 df. The profile is flat from about 30 df upward and falls steeply below 15, so the tails are Gaussian as far as 40,000 rows can tell.
  - Fitted scale 1/sum(b) = 0.3499, against the assumed 0.35.
- Cost of a wrong link (own simulation, row H): fitting a logit when the truth is Gaussian costs 0.00088 in score (log-loss +0.00085, AUC -0.00006). The in-sample figure on real labels, +0.00065 log-loss, is the same order. This is 8 times the cost of estimating the weights and about a quarter of one sd of test noise.
- What these tests can and cannot see. With the count fixed per month, the residual of a global-intercept probit also contains the month threshold differences. Month drift would appear as mild extra dispersion in eta, pushing the eta^2 and t-link tests toward rejection. They do not reject, which is a second, indirect sign that drift is small (compare section 2).
- Heteroscedastic noise that depends on a variable outside the seven factors (for example segment or region) is not covered by the test above. The same LR test with eta times those dummies added is the direct check; I did not run it.
- Noise shared across repeated snapshots of the same customer. If e = u_customer + v with a persistent part u, a customer's train label would carry information about the same customer's test label, and the gain could be large compared with everything else in these notes. Testing it needs customer links, and the data gives none that I could find: every ID is unique (40,000 of 40,000), and no row's months 2-6 history (balance, received value, withdrawal value) equals another row's months 1-5 history at lags 1, 2 or 3 across all 70,000 train and test rows. So either customers do not repeat across snapshots, or the snapshots do not overlap in a way that can be matched exactly.
- If links were found by fuzzy matching, the test would be a probit with the same customer's other-snapshot label as an added regressor (a z-test on its coefficient), or the tetrachoric correlation of probit residuals within linked pairs. Any such linking reconstructs snapshot membership and is **[NEEDS MONTH]** in spirit; it should be cleared against the rules before use.

### Gaps
- The Koenker-Yoon slides could not be parsed, so I have no quoted figure for the sample size at which probit and logit become distinguishable; the 26 log-likelihood units at n = 40,000 above is my own computation on this data.
- I did not run Stukel's two-parameter test or an asymmetric link (cloglog, loglog); my attempt at cloglog was coded wrongly and is discarded. The eta^2 and eta^3 test covers asymmetry and tail weight only approximately.
- Power was not computed: I cannot state the smallest heteroscedasticity or tail departure that these tests would detect at n = 40,000.
- Fuzzy customer linking (rounded or partially overlapping histories, static attributes) was not attempted; only exact history matches were checked.
