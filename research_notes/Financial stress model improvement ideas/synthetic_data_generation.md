# How synthetic fintech/mobile-money competition data is generated, and what that means for modelling

Context: the Zindi "AI4EAC Liquidity Stress Early Warning Challenge" (Credable as data partner). The data is 40k train / 30k test rows. Each exact profile appears 7 times (4 in train, 3 in test), labels within a profile look close to independent, and the monthly values do not line up across a profile's rows. EBM beats GBDTs.

## Q1. Which generators produce "the same profile repeated N times, with independent monthly draws"?

### Takeaway
No public generator I found produces exactly "profile × 7 with independent behaviour and labels" by default. The pattern fits best a hierarchical, two-stage design: first a profile (context) table, then K independent behaviour-and-label draws per profile. That is how SDV's sequential/hierarchical models and agent-based simulators (PaySim, MoMTSim) are built, and it is the natural shape of an LLM- or hand-written Python simulator. Deep single-table generators (CTGAN/TVAE/GReaT) do not produce exact 7-fold repeats of multi-column profiles that include continuous fields like arpu.

### Cited Findings
- **Competition facts.** The organisers do not say whether the data is real or synthetic, or how it was made. They describe it only as "six months of mobile money transaction history" in which "each row represents a customer's recent activity at a specific date". The target is binary stress in the 30 days after the observation date, and the stress definition is never given. — [Zindi data page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge/data); [Zindi overview](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- **Competition rules.** "You may use only the datasets provided for this challenge." AutoML tools are not allowed. Pretrained models are allowed only if openly available. The data is under CC-BY-SA 4.0. — [Zindi overview](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- **Competition metrics.** The leaderboard reports LogLoss and AUC. The benchmark scored about 0.588 LogLoss and 0.759 AUC. The public LB uses about 20% of the test set. The prize pool is $7,500. — [Zindi overview, via search snippet](https://zindi.africa/competitions/liquidity-stress-early-warning-challenge)
- **SDV PARSynthesizer.** It separates `context_columns`, which "do not vary inside of a sequence", from per-step columns, and generates brand-new entities, each with its own sequence. — [SDV PARSynthesizer docs](https://docs.sdv.dev/sdv/sequential-data/modeling/parsynthesizer)
- **Sequential SDV paper.** Its two-step method fits a Gaussian copula to the static context table, then fits CPAR to each entity's sequence. This is a profile-then-behaviour hierarchy. — [Sequential Models in the SDV (arXiv 2207.14406)](https://arxiv.org/pdf/2207.14406)
- **PaySim.** An agent-based mobile-money simulator calibrated on aggregated logs from a real African mobile-money service. Simulated client agents transact, and fraudulent behaviour is injected on top. — [EMSS 2016 PaySim paper](https://msc-les.org/proceedings/emss/emss2016/emss2016_249.html); [IJSPM 2018](https://www.inderscience.com/offer.php?id=93756)
- **MoMTSim (Makerere University, 2025).** A multi-agent simulator for Sub-Saharan mobile money. Agents are clients, banks, merchants, mobile-money agents and fraudsters. Transaction types are deposit, withdrawal, transfer, payment and debit. **Client profiles are loaded from input CSV files.** Initial balances come from distributions in an input CSV. One step equals one hour, and a run is 720 steps (about one month). The authors say the behaviour rules and probabilities come from a large real transaction dataset. — [Data in Brief 2025, PMC12036017](https://pmc.ncbi.nlm.nih.gov/articles/PMC12036017/); [Scenario-based synthetic dataset generation (UNCST)](https://nru.uncst.go.ug/handle/123456789/9033)
- **GReaT.** An LLM-based tabular synthesiser, reportedly used to make synthetic datasets for several Kaggle competitions. — [be_great GitHub](https://github.com/tabularis-ai/be_great)
- **Playground generation.** Kaggle Playground data was historically generated with CTGAN-type deep generators trained on a smaller original dataset. — [search summary of Kaggle Book / Packt chapter](https://subscription.packtpub.com/book/data/9781801817479/9/ch09lvl1sec47/the-tabular-playground-series)
- **Duplicates in Playground data.** Because Playground data is synthesised from a much smaller original, each column's count of unique values stays close to the original's, and near-duplicate rows are common. — [Kaggle S3E15 discussion](https://www.kaggle.com/competitions/playground-series-s3e15/discussion/412509)

### Inferences
- An exact 7-fold repeat of the whole profile tuple, including continuous arpu and x_90_d_activity_rate, split exactly 4/3 between train and test, is very unlikely to come from a GAN/VAE/copula sampling rows independently. Those samplers almost never repeat continuous values exactly. The repeat is a deliberate design choice.
- The likeliest recipe is: (1) build or sample N≈10k profiles, possibly from real Credable customers or from a copula/LLM-written sampler; (2) for each profile, run 7 independent "scenarios" or "observation dates" that draw m1..m6 behaviour and a label; (3) split each profile's rows 4/3 into train/test. This matches "profile table crossed with sampled scenarios" and the context/sequence split in SDV and MoMTSim.
- Labels within a profile are near-independent, so the label is driven mostly by **row-level** behaviour draws, or by a hidden per-row scenario such as a "shock" in months 4–6, rather than by the profile. Your two strongest signals both fit this: months 1–3 vs 4–6 contrasts matter, and additive models win. A plausible simulator recipe is "with probability p(profile), apply a stress scenario that lowers inflows or raises outflows in recent months, and label stressed rows positive with noise."
- Since "rows represent activity at a specific date", the 7 copies may be 7 observation dates for the same synthetic customer. The monthly values don't line up across copies (row A's m2 is not row B's m3), so either the windows were redrawn for each observation or the copies are independent scenarios rather than real rolling windows.

### Gaps
- The organisers do not disclose the generator. The data dictionary and webinar slide deck may hint at it, but I could not read them through the web page.
- I found no public write-up that describes a "profile × K independent draws" generator by name, or Credable's generation process.

## Q2. Which Kaggle Playground Series tricks consistently win, and which work without external data?

### Takeaway
Winning Playground solutions (2024–2026) rely on four things. (a) Treat numerics as categoricals by rounding or binning, then target- or count-encode them. (b) Use digit features. (c) Use pairwise feature combinations with out-of-fold target encoding and count encoding. (d) Build large, diverse ensembles chosen by hill-climbing or stacking. Using the original dataset is also a major winner, but it is banned here. Everything except (d)'s reliance on original data works without external data. The biggest gains came when the generator had copied or quantised values from a small source, which may not apply here.

### Cited Findings
- **S5E11 (Loan Payback), 1st place.** Combined pairs of base features with target and count encoding. Also used digits of numerical features and combinations of those digits, again target- or count-encoded. A categorical version of credit_score is described as only a slight CV improvement. — [S5E11 1st place writeup](https://www.kaggle.com/competitions/playground-series-s5e11/writeups/1st-place-a-lot-of-features-a-lot-of-models-an) (page body not renderable; details from search snippet)
- **S5E11, 6th place.** Treated all features as categoricals for model diversity. Rounded loan amount to the nearest 10 and income to the nearest 100 to bring very high-cardinality columns (>100k levels) down to a manageable size. — [S5E11 #6 writeup](https://www.kaggle.com/c/playground-series-s5e11/writeups/6-solution-ensembling-was-the-key)
- **S5E8 (bank), 11th place.** A plain numeric-to-categorical conversion lifted a simple CatBoost from 0.965 to 0.972 AUC. — [S5E8 11th place writeup](https://www.kaggle.com/competitions/playground-series-s5e8/writeups/11th-place-solution-autogluon-with-two-feature-set)
- **S6E2, 1st place.** Discretised numerics with quantile binning, equal-width binning and simple rounding, converted all base features to strings, and treated them as categoricals. Model selection relied on diversity and trusting the CV–LB relation. — [S6E2 1st place](https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t)
- **S6E3, 1st place.** Built 48 numeric × categorical pair features with cuML TargetEncoder. Frequency-encoded a high-cardinality column, on the reasoning that how often an original value recurs among synthetic rows shows how representative it is. Added count-ratio and drift features between synthetic and original frequencies (the ratios need the original data). — [S6E3 1st place](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)
- **Chris Deotte, Feb 2025 1st place (NVIDIA blog).** Systematic `groupby(COL1)[COL2].agg(...)` features with mean, std, count, min, max, nunique and skew. Target encoding used nested CV. Also: within-group histogram-bin counts, within-group quantiles (5, 10, 40, 45, 55, 60, 90, 95), rounding a numeric column at several precisions ("binning with rounding"), digit extraction, a combined NaN-pattern column, all 28 pairwise categorical combinations, and ratio features such as count/nunique and std/count. The original dataset was used as a "MSRP" lookup via a per-value mean, which is not allowed here. More than 10,000 features were generated and screened on GPU. — [NVIDIA Grandmaster Pro Tip](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas/)
- **Adding the original data.** A review of a top public notebook for S6E4 (irrigation) found that appending the original dataset was the largest single difference. — search snippet (blog unnamed in results; treat as weak)
- **TPS Aug 2022.** A thread argued the target was largely noise because a simulated dataset matched the real one. Commenters disagreed. — [Kaggle TPS Aug 2022 discussion](https://www.kaggle.com/competitions/tabular-playground-series-aug-2022/discussion/346023)

### Inferences
- **Usable here without external data:**
  - Rounding or binning numerics to categoricals, then out-of-fold target encoding (TE) or count encoding.
  - Digit and last-digit features.
  - Pairwise TE, for example segment × region, or earning_pattern × a binned flow ratio.
  - Group-by aggregations keyed on the **profile ID**: the exact profile tuple, computed over all 7 rows, including test features without labels.
  - Histogram, quantile and NaN- or zero-pattern columns.
  - Diverse ensembles with hill-climbing.
- **Not usable:** original-data lookups, appending the original data, and synthetic-vs-original frequency ratios.
- **Why profile-level target encoding is a weak lever here.** Labels are near-independent within a profile, so a profile-level TE from the 4 train copies carries at most a weak p(profile) signal. Measure it with out-of-fold TE that holds out whole profiles, but don't expect much.
- **Grouped deviation features look more promising.** Use **group-by-profile aggregations of the behaviour features** (mean, std and quantiles over the 7 rows) and **row-minus-profile-mean deviations**. If the generator draws each row's behaviour as profile baseline + scenario shock, then the 7-row mean estimates the baseline, and the deviation isolates the shock that probably drives the label. This is the "groupby(COL1)[COL2]" pattern with COL1 = profile.
- **Check the rules on test rows.** Using unlabeled test rows in these unsupervised aggregations is transductive. It is standard on Kaggle, but confirm against Zindi's rules before relying on it.
- **Why EBM winning fits.** It matches the Playground finding that categorical/TE views add diversity. It also fits a simulator that sums per-feature effects inside a latent score. Binned/categorical views of the key ratios fed to a GBDT or a logistic model could close the gap between them.

### Gaps
- Kaggle write-up bodies would not render via fetch. The S5E11, S6E2 and S6E3 details come from search-result snippets, so the exact reported gains are partly unverified.
- I found no Playground write-up on data with the "profile repeated K times" structure, so how well the tricks transfer is inference.

## Q3. What artifacts do generators leave that models can use legitimately?

### Takeaway
How a generator works determines its artifacts. Deep generators such as CTGAN encode continuous columns with Gaussian-mixture "modes" and decode them back, which gives multimodal marginals and values that rarely repeat exactly unless post-processed. Rule- or simulator-based data, which is what this dataset likely is, leaves different artifacts:
- exact repeats driven by the design (here, the profile ×7);
- structural zeros from Bernoulli "is active" gates;
- quantised amounts;
- deterministic relations between columns, for example total_value ≈ volume × typical amount, or highest_amount ≤ total_value.

Count and frequency encodings and consistency checks pick these up.

### Cited Findings
- **CTGAN encoding.** CTGAN uses mode-specific normalisation: a variational Gaussian mixture is fitted per continuous column, each value is assigned a mode and normalised within it, and generated values are inverse-transformed after sampling. — [CTGAN paper, arXiv 1907.00503](https://export.arxiv.org/pdf/1907.00503)
- **Playground uniqueness.** Synthetic Playground columns keep roughly the original's count of unique values, and near-duplicates are frequent. This is what makes value-frequency and count features informative there. — [Kaggle S3E15 discussion](https://www.kaggle.com/competitions/playground-series-s3e15/discussion/412509)
- **Representativeness via frequency.** S6E3's winner used frequency encoding because value recurrence reflects how "representative" a row is. — [S6E3 1st place](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)
- **LLM memorisation.** LLM-based tabular generators can memorise and reproduce digit strings from their training data. — [PoPETs 2026 paper on string memorisation in LLM tabular generation](https://crysp.petsymposium.org/popets/2026/popets-2026-0088.pdf)
- **MoMTSim mechanics.** Behaviour is driven by probability distributions, a transfer limit parameter and overdraft thresholds. These are hard caps and thresholds that leave visible edges in the data. — [PMC12036017](https://pmc.ncbi.nlm.nih.gov/articles/PMC12036017/)

### Inferences
- **Artifacts to check (cheap and legitimate):**
  - Exact-value frequency of each monthly amount across train+test. Common round values like 500, 1000 or 5000 suggest template amounts, and a "round-amount share" per row can be a behavioural feature.
  - The share of rows where `highest_amount × volume ≈ total_value`, or where `volume = 1 ⇒ highest = total`. Violations or exact equalities reveal the sampling formula.
  - Zero co-occurrence patterns across the 7 transaction types × 6 months, encoded as a categorical bitmask or a count-encoded pattern ID (Deotte's "NaN-pattern column" idea applied to zeros).
  - Hard caps, such as values piling up at a maximum, which point to clipping.
  - Decimal precision and last digits of daily_avg_bal and arpu.
  - Within-profile variance of each feature, to tell which columns are profile-level and which are redrawn per row.
- **Inactive rows and stress.** If the zeros come from a Bernoulli activity gate whose probability depends on a hidden stress state, then zero-pattern features are a direct proxy for the hidden state. That would explain why zero-aware features matter.
- **Adversarial validation is not for detecting synthetic data here.** With no real data to compare against, use train-vs-test adversarial validation only to confirm the 4/3 split is random by profile.

### Gaps
- I found no source that documents artifacts of LLM-written or hand-written simulators systematically (e.g., numpy `lognormal` + `round`). The artifact list above is inference, to be checked on the actual data.
- I found no source that documents a detection method based on precision or rounding for CTGAN output.

## Q4. Typical label-generation recipes in synthetic credit/stress datasets

### Takeaway
The standard recipe is a latent risk score: a weighted, often non-linear, sum of a few driver features plus noise, passed through a sigmoid and sampled as Bernoulli, or cut at a threshold chosen to hit a target positive rate (about 15% here). Many features are deliberately pure noise. In mobile-money stress simulators the drivers are naturally ratios: outflow/inflow, a fall in balance, and the change from earlier months (m1–3) to recent months (m4–6). Logistic noise caps achievable AUC, so a ceiling well below 1 is expected.

### Cited Findings
- **Kennedy et al. (Edinburgh).** Build a non-linear credit score from applicant characteristics, then threshold it to hit a target default count. Classification difficulty is controlled by zero-mean Gaussian noise with an adjustable SD added to the score. — [Kennedy, "A Framework for Generating Data"](https://cer.business-school.ed.ac.uk/wp-content/uploads/sites/55/2017/03/Kennedy-Paper-A-Framework-for-Generating-Data.pdf)
- **Neural Learning of Online Consumer Credit Risk (arXiv 1906.01923), synthetic appendix.** Default labels come from a sigmoid/indicator function of only 5 features. The other 100 features are noise, and the features have time-series dependence. — [arXiv 1906.01923](https://arxiv.org/pdf/1906.01923)
- **Scorecards.** These are logistic models of probability of default, so a logistic link is the natural choice for realistic simulated labels. — [MDPI Mathematics 11(2):492](https://mdpi.com/2227-7390/11/2/492)
- **Label flips.** I found no explicit source for adding noise by flipping labels. The sources add noise to the latent score before thresholding instead. — (absence noted in search results above)

### Inferences
- **Why 60 hinge terms in a logistic fall short of EBM.** The likely reasons, given the latent-score recipe:
  1. The latent score contains **interactions or regime switches**, for example a different formula per segment or earning_pattern, or a scenario-mixture label. EBM picks these up through its pairwise terms and fine-grained shape functions.
  2. The drivers are ratios or differences of raw columns (recent/earlier, outflow/inflow, balance trend) that hinges on raw columns approximate poorly.
  3. A zero/activity gate interacts with amounts.
- **Experiments that follow:**
  - Fit EBM with interactions limited to segment × feature and earning_pattern × feature.
  - Fit separate small models per segment or earning_pattern, to test the regime hypothesis.
  - Build explicit ratio features: Σ outflows (paybill, merchantpay, mm_send, withdraw) / Σ inflows (received, deposit, transfer_from_bank), separately for m1–3 and m4–6, plus their difference. Also balance-to-outflow coverage (daily_avg_bal / mean monthly outflow).
- **Estimating the ceiling.** If the label is Bernoulli(sigmoid(score)), the attainable AUC ceiling can be estimated with the 7-copy structure:
  - Labels within a profile are near-independent, and the row-level draws are what matter.
  - Inspect how fast CV gains are flattening. An LB around 0.742 (your metric) may already be close to the noise ceiling.
  - **No source gives this ceiling**; it is a hypothesis to test, for example by simulating a logistic label from the EBM's own score and comparing AUC.
- **Weekly earners.** A simulator that writes "earning_pattern = Weekly/Irregular" will probably create that column's behaviour with different inflow regularity, for example Irregular → high month-to-month CV of `received`/`deposit`. The coefficient of variation across months for inflow columns, interacted with earning_pattern, is a natural "simulator-aware" feature.

### Gaps
- I found no public description of how Credable or Zindi defined or generated `liquidity_stress_next_30d`.
- I found no source quantifying achievable AUC under typical synthetic-label noise settings.
