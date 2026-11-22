# Public traces of the Zindi Financial Stress Prediction Challenge: editions, data generator, and top solutions

Research date: 2026-11-15. Sources are GitHub (API, code search, cloned repos), Zindi public pages, and web search. Items marked **[verified locally]** were checked by me by hashing or reading files, not just read off a page. Items under "Inferences" are my reasoning, not sourced facts.

Headline findings beyond what we already knew:

1. **Every edition uses the same byte-identical Train.csv and Test.csv**, from the March 2026 AI4EAC hackathon through to our local copy. Nothing in the generator changed, because the data was never regenerated.
2. **The 2nd-place structural model scored 0.744516 public but only 0.735738 private.** The 0.7445 level is a public-split artefact; the private board is about 0.009 lower for the same file.
3. **The LightGBM residual on top of the structural model was worth about +0.00001 on private.** The author's best private score (0.735802) came from removing features, not adding them.
4. **The 2nd-place author explicitly tested and rejected** customer effects across months, profile effects, curvature, logistic/t/skewed noise, and alternative caps. No 8th factor or interaction term is mentioned as tested.
5. **No generator code is public.** The likely data provider is Credable (a speaker from Credable presented "the Challenge data" at the launch webinar); no Credable repo with a generator was found.
6. **No host or Zindi staff statement on test-feature use, row order, or pseudo-labelling could be read.** Monthly-edition pages return 404 without login.

---

## Are there other public repos, notebooks, posts, or threads about this challenge or any edition?

### Takeaway
There are roughly 50 public GitHub repos on this dataset, but only one (AbderrahmaneTB) describes the structural label model. The rest are GBDT ensembles; the useful ones are the March hackathon winner, a July "plateau" log with a detailed dead-ends list, and two August repos that independently confirm the 10,000-customer / 15.0000%-per-snapshot structure. No Medium, LinkedIn, Kaggle, YouTube or Hugging Face write-up was found.

### Cited Findings

**Top finishers and notable write-ups**

- AbderrahmaneTB (Zindi user Abdo_VDL), September edition, 2nd on private: structural probit + LightGBM residual. Single commit 2026-11-09, no issues, no forks, 1 star. — [repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)
- Mouhamadmm466, **1st place in the original AI4EAC Liquidity Stress Early Warning Challenge** ("I won the first place ($3k + ticket to the award ceremony)"). Method: 926 engineered features, CatBoost (weight 0.909) + HistGradientBoosting (0.091), isotonic calibration, 5-fold stratified CV. Local validation log loss 0.2335, AUC 0.9180. No structural insight. The repo ships the competition Train.csv and Test.csv. — [repo](https://github.com/Mouhamadmm466/FinancialStress_Solution_Zindi)
- taiki34, **12th of about 270** in the AI4EAC hackathon: CatBoost/XGBoost/LightGBM/stacking, OOF AUC 0.922525; notes that a +0.000093 OOF gain "did not transfer to the hidden test data". — [repo](https://github.com/taiki34/financial-stress-prediction-study)
- Chrisolande/final_submission (last commit 2026-09-30): 14-stream stack (CatBoost/XGB/LightGBM, TabPFN, TabMLP, distillation), logit L2 meta-stacker + beta calibration, clip to [0.0020, 0.9995]. 10-fold CV 0.73654 (LL 0.22982, AUC 0.92072), public 0.73737. The private column says only "Champion" with no number. Written "Compliant with the Zindi Solution Documentation Guidelines", which suggests it was prepared for a code review, but no rank is stated. — [documentation.md](https://github.com/Chrisolande/final_submission/blob/HEAD/documentation.md)
- Anik-Chowdhury, **August edition, "Top 25"**: leaderboard LL 0.230760, AUC 0.920156 (which implies a score of about 0.7354 by the metric formula; my arithmetic). Six-model CatBoost/LightGBM blend, 5-fold StratifiedGroupKFold over 10,000 customers. — [repo](https://github.com/Anik-Chowdhury/ZIndi-Beginner-Track-Financial-Stress-Prediction-Challenge-August-Edition-)
- khalwaniev, **August 2026 edition**, public 0.721714257. Found that `arpu + x_90_d_activity_rate` alone reconstructs all 10,000 groups with 4 Train + 3 Test rows each. — [repo](https://github.com/khalwaniev/financial-stress-prediction)
- asClement (last commit 2026-10-06): best own score 0.66923; states the competition's winning score was 0.733 ("score gagnant de la compétition (0.733)"). Edition not stated. — [repo](https://github.com/asClement/financial-stress-prediction)
- Sharruk (team of three, repo active 2026-07-22 to 2026-09-24): records a public leaderboard snapshot with **Rank 1 = 0.7394 (AUC 0.9224, LL 0.2277)**; own rank 59 at 0.7193. Edition not stated. — [explain.txt](https://github.com/Sharruk/financial-stress-prediction/blob/HEAD/explain.txt)
- abcreativeakshay, October edition (slug date 2026-10-09): LightGBM + isotonic, public 0.6996. — [repo](https://github.com/abcreativeakshay/financial-stress-prediction-challenge-2026-10-09)

**The Dan-geeks "deep research upload package" (July 2026)** — the most detailed public experiment log outside the 2nd-place repo. — [repo](https://github.com/Dan-geeks/deep-reseach)

- Public record 0.737744934 (LL 0.228823642, AUC 0.921228661) from a clean GBDT stack; earlier clean v4 stack 0.737517 (LL 0.229057, AUC 0.921248). — [02_results_log.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/02_results_log.md)
- They derived the same metric formula, `LB = 0.6 × (1 − LogLoss/0.595) + 0.4 × ROC_AUC`, by fitting published component rows "to <1e-9". — [01_competition_and_data.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/01_competition_and_data.md)
- "Labels are iid across a customer's snapshot rows": leave-one-out customer-label-mean AUC 0.5085; customer-mean variance 0.03275 vs 0.03188 pure binomial; ICC about 0.01. — [02_results_log.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/02_results_log.md)
- Adversarial train-vs-test AUC 0.499. — [01_competition_and_data.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/01_competition_and_data.md)
- Dead ends, each with numbers — [03_dead_ends.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/03_dead_ends.md):
  - Soft-label pseudo-labelling: OOF looked like +0.005 (leak), leaderboard 0.735032 vs 0.737517 clean. "No pseudo-label submission has ever beaten a clean one."
  - Per-slot (per-snapshot) logit calibration on a GBDT stack: +2e-5 OOF, leaderboard 0.736703 (worse).
  - Isotonic calibration: costs about 0.0008 AUC through ties.
  - 261 rank-trajectory features: −0.000058. tsfresh block (716 features): +0.00002, null. Two-state HMM regime features: −0.000448.
  - MLP, GRU, TabICLv2, TabM, RealMLP: all about zero blend weight.
  - High-value-customer segment specialist: +0.000268 OOF, −0.000148 on leaderboard.
  - Public-leaderboard noise estimated at ±0.0003; selection-free OOF gains transferred at about 0.7×, selected gains inverted four times out of four.
  - Entropy audit: OOF log loss 0.230722 = 0.229999 mean predictive entropy + 0.000724 calibration slack, so for a GBDT stack all remaining headroom is new signal, not calibration.

**Other repos (no structural insight; listed for completeness)**

- Hackathon-era (March 2026): [YusuphSalimu](https://github.com/YusuphSalimu/Zindi-Liquidity-Stress-Challenge), [Obila34](https://github.com/Obila34/Liquidity-Stress-Early-Warning-), [Yen-hub](https://github.com/Yen-hub/AI4EAC-Liquidity-Stress-Early-Warning-Challenge), [onyansi254](https://github.com/onyansi254/AI4EAC-Liquidity-Stress-Early-Warning-Challenge-BEGINNER), [serahnjogu-new](https://github.com/serahnjogu-new/AI4EAC-Liquidity-Stress-Early-Warning-Challenge), [Prisca-Nova](https://github.com/Prisca-Nova/AI4EAC-hackathon), [theerealhenry](https://github.com/theerealhenry/Liquidity-Stress-Early-Warning-Prediction-System).
- Monthly editions (July to November 2026): [RockieRaheem](https://github.com/RockieRaheem/Financial-Stress-Prediction-Challenge) (about 60 screening scripts including blend-geometry and probit-space scripts, README has no scores), [HeroVoltsy](https://github.com/HeroVoltsy/FinancialStressPrediction), [Rudolf-Staline](https://github.com/Rudolf-Staline/financial-stress-prediction), [esalimbacyberhub-lgtm](https://github.com/esalimbacyberhub-lgtm/liquidity-stress-prediction) (public 0.7090 at v11), [frenky869](https://github.com/frenky869/Financial-stress-prediction), [Ilumiles](https://github.com/Ilumiles/Financial-Stress-Prediction-Challenge---Zindi), [PraiseTechzw](https://github.com/PraiseTechzw/Financial-Stress-Prediction-Challeng), [Udeani4](https://github.com/Udeani4/Financial_Stress_Prediction), [EddieChihwai](https://github.com/EddieChihwai/financial-stress-early-warning-system), [andrewbyar](https://github.com/andrewbyar/Financial-Stress-Prediction-Mobile-Money-), [Chrisolande/liquidity](https://github.com/Chrisolande/liquidity).
- Host starter notebook (logistic regression baseline, one-hot encoding, no hints about data generation) is mirrored in several repos, e.g. [PraiseTechzw/StarterNotebook.ipynb](https://github.com/PraiseTechzw/Financial-Stress-Prediction-Challeng/blob/HEAD/StarterNotebook.ipynb). **[verified locally]** against `notebooks/StarterNotebook.ipynb`.

**GitHub code search**

- The only code on GitHub that combines `liquidity_stress_next_30d` with `probit` is the AbderrahmaneTB repo; the only other hits for the target name with `ndtr` are two RockieRaheem blend scripts. — [code search: probit](https://github.com/search?q=probit+liquidity_stress_next_30d&type=code), [code search: ndtr](https://github.com/search?q=liquidity_stress_next_30d+ndtr&type=code)

### Inferences
- The public top score moved from about 0.7377 (July, GBDT stacks) to 0.7394 (August or September) to 0.7446 (September, structural). That jump of about 0.005 to 0.007 is the size of the structural insight; everything GBDT-based sits at or below about 0.7395 public.
- The 1st-place solution of the March hackathon and every GBDT repo found are strictly weaker than the structural model, so they hold nothing we need to copy. Their value is as negative results.
- Dan-geeks's iid-labels finding (ICC about 0.01) and Anik-Chowdhury's ICC of 0.00915 are independent of, and agree with, the 2nd-place author's "no customer effect across months". Three separate analyses now say a shared customer noise component is absent or negligible.

### Gaps
- No write-up from the September 1st or 3rd place, or from any October winner, was found. A search for a 1st-place repo by name returned nothing.
- No Medium, LinkedIn, Kaggle notebook/dataset, YouTube, or Hugging Face trace was found via web search. LinkedIn is poorly indexed, so posts may exist.
- Chrisolande's "Champion" label and asClement's "0.733 winning score" cannot be tied to a specific edition or leaderboard (public vs private).
- I did not open the code of RockieRaheem's 60 scripts or the Chrisolande `lawsof (1).ipynb` notebook; both matched a search for the target name with "0.35" and might contain something relevant.

---

## What exactly does the AbderrahmaneTB repo say (definitions, order of operations, how parameters were found, what failed)?

### Takeaway
The repo confirms what we reimplemented and adds exact implementation details, a list of rejected alternatives with measured deltas, and the private-leaderboard numbers. The single most important new fact is that the LightGBM residual added almost nothing on private and the best private score came from a variant with fewer features.

### Cited Findings

All from [README.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/README.md), [docs/DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md), [final_model_mz.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/final_model_mz.py), [best_model_r1mzf.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/best_model_r1mzf.py) and [data_insights.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/data_insights.py). **[verified locally]** by cloning and reading every file. The repo also contains the two selected submission CSVs and a PDF of the documentation.

**Scores**

| Submission | Validation (leave-one-month-out) | Public | Private |
|---|---|---|---|
| Structural alone, sigma fixed 0.35 ("MZF") | 0.7404748 (LL 0.226702, AUC 0.922704) | 0.744516108 | 0.735738 |
| Structural, slope fitted by probit MLE ("MZ") | not given | 0.744505364 | not given |
| Structural, average of three scalings ("AVG") | not given | 0.744481546 | not given |
| Final: structural + LightGBM residual | 0.7405629 (LL 0.226641, AUC 0.922772) | 0.744624874 | 0.735747898 (rank 2) |
| Same with twice the trees | 0.7405652 | 0.744641337 | 0.735721276 |
| Without the profile columns | −0.000005 vs reference | 0.744617 | 0.735762 |
| z-scores instead of ranks for LightGBM inputs | −0.000007 | 0.744581 | 0.735741 |
| Without the four month-5 deposit columns | −0.000072 (vs twice-trees) | 0.744678 | **0.735802** |

**Order of operations (structural model)**

1. Concatenate Train (minus target) and Test into 70,000 rows.
2. Snapshot index from row order: customers identified by the 8 profile columns via `groupby(PROFILE, sort=False).ngroup()`; asserted to be contiguous blocks of 4 in Train and 3 in Test; snapshot = position within the customer, 0–3 for Train and 4–6 for Test. Asserted that each training snapshot has exactly 1,500 positives.
3. Factors, with M1 the most recent month, recent = M1–M3, older = M4–M6:
   - F0 = max(1 − (mean(bal recent) + 1) / (mean(bal older) + 1), 0), using `daily_avg_bal`.
   - F1 = same formula on income = `received_total_value` + `deposit_total_value` + `transfer_from_bank_total_value`.
   - F2 = (mean(withdraw recent) + 1) / (mean(withdraw older) + 1), using `withdraw_total_value`.
   - F3 = same on spend = `paybill_total_value` + `merchantpay_total_value`.
   - F4 = (**sum** of recent outflow + 1) / (**sum** of recent income + 1), with outflow = withdraw + spend + `mm_send_total_value`. Note F4 uses sums where F0–F3 use means.
   - F5 = `bal.std(axis=1)` over the six monthly balances, i.e. numpy population standard deviation (ddof = 0), on raw balances.
   - F6 = 1 − `x_90_d_activity_rate`.
   - The only epsilon is the "+1" in the ratios. F0 and F1 are floored at zero; F2–F4 are not.
4. Cap: `np.minimum(R, np.quantile(R, 0.99, axis=0))` — upper cap only, numpy default linear-interpolation quantile, computed over **all 70,000 rows**.
5. z-score each capped factor **within its snapshot** (test snapshots included), using numpy `.std(0)`, i.e. ddof = 0.
6. S = Z @ [5, 3, 3, 2, 4, 2, 1] / 20.
7. P = Φ(c_snapshot + S / 0.35), with c solved by `brentq` (bounds −10 to 10, xtol 1e-14) so the snapshot's mean P is exactly 0.15. This is done in probit space on the linear index, not by rescaling probabilities.
8. Clip to [1e-15, 1 − 1e-15]; write with `%.17g`.

**How the weights and sigma were found**

- "Freely fitted weights come out at 5:3:3:2:4:2:1 (within 1.3 standard errors)."
- "I got the weights and the 0.35 from probit fits on the training months." The probit fit uses one intercept per month and a common slope; its starting values are intercept −1.56 and slope 2.87.
- The fixed slope 1/0.35 = 2.857 scored higher on public (0.744516) than the fitted slope (0.744505).

**What the author says was tested and rejected**

- "the probit link fits best (logit, t and skewed links are worse)".
- "there is no curvature, no profile effect, no customer effect across months".
- "caps at 98.9% or 99.1% fit clearly worse".
- "z-scoring within the month beats z-scoring over all rows (likelihood ratio 5.3)".
- The noise is described as "independently for every row".
- Measured effect on the validation score of each change to the structural model:

| Change | Effect |
|---|---|
| caps computed on training rows only | −0.000073 |
| caps computed per snapshot | −0.000318 |
| caps at 98.9% / 99.1% | −0.000222 / −0.000297 |
| noise sd 0.33 / 0.37 | −0.000390 / −0.000275 |
| logistic noise (same sd) | −0.000703 |
| Student-t noise, 5 df (same sd) | −0.001543 |

**LightGBM residual**

- `init_score = logit(P0)`; 201 features = 177 numeric columns under sign(x)·log(1+|x|), 17 one-hot columns, 7 capped factors; each replaced by its percentile rank within its snapshot.
- Base parameters: learning_rate 0.02, num_leaves 7, max_depth 3, min_data_in_leaf 300, lambda_l2 50, feature_fraction 0.7, bagging_fraction 0.8, bagging_freq 1. Five variants × 50 seeds. Tree counts from early stopping (patience 60, max 600): medians 26, 25, 18, 55, 14.
- Final step: add the averaged raw correction to logit(P0), convert to probit index, re-solve each test snapshot's intercept to a 15% mean.
- Validation gain over structural: +0.000088; paired customer bootstrap (5,000 resamples) positive in 93%; positive in all four held-out months.
- "The LightGBM corrections mostly follow a few count columns from single months, mainly m5_deposit_agents and the merchant payment columns of months 2 and 3."
- "The month-5 deposit pattern is strong in all training months, but it did not hold in the test months: removing those columns was better on both leaderboards."

**Other data facts stated**

- Largest Kolmogorov–Smirnov distance between train and test over all numeric columns: 0.011.
- Single-factor AUC: balance drop, income drop and outflow/income each about 0.72; the other four 0.51 to 0.58.
- Shapes asserted: Train 40,000 × 184, Test 30,000 × 183; test IDs in sample-submission order.

**Test-data use, as declared in the documentation sent for Zindi code review**

- "No test labels are used. Some steps use the test features": the 99% caps over all 70,000 rows, z-scores and ranks inside each test snapshot, and calibration of each test month to a 15% mean. "I used the public leaderboard only to compare finished submissions."

### Inferences
- **Our 0.000170 public gap (0.744346 vs 0.744516) is the same size as the author's measured penalties for small implementation choices.** Things to diff, in order of likely impact: caps over all 70,000 rows rather than train-only or per-snapshot (−0.00007 to −0.00032); upper-cap only at exactly 0.99 with linear interpolation; ddof = 0 in both F5 and the z-scores; F4 built from sums not means; z-scoring test snapshots separately using the row-order snapshot index; solving the intercept in probit space rather than multiplying probabilities to reach a 0.15 mean. Our brief describes "a per-month rescale of predictions to mean 0.15"; if that is a multiplicative rescale of probabilities, it differs from the author's intercept solve and would distort the tails.
- The author's two selected submission files are public in the repo. Because Test.csv is identical across editions (see the editions section), a row-by-row comparison of our predictions against `submissions/v14_all_MZF_s50_avg5_mrank.csv` would locate any implementation difference directly. Using that file as a diagnostic is different from submitting or blending it, which the rules on using only your own work would likely prohibit.
- The evidence for per-month over global z-scoring is weak (likelihood ratio 5.3), and the "AVG" hedge across scalings scored lower on public. The scaling step is the least certain part of the reconstruction.
- The residual signal the LightGBM found (m5_deposit_agents, merchant-payment columns in months 2 and 3) did not hold on test. That is consistent with the structural model being complete and the residual being noise fitted across four training months, rather than a missing 8th factor.
- **Not reported as tested**: an 8th factor; interaction terms between factors (only "no curvature" is stated); alternative window definitions (e.g. M1–M2 vs M3–M6, or different recent/older splits); different epsilon constants; lower caps or winsorising both tails; heteroscedastic noise; a different positive rate per test month. Absence from the write-up does not prove they were untried.

### Gaps
- The freely fitted weight estimates and their standard errors are not published, only the statement that they are within 1.3 SE of the integer weights.
- How the seven factors were discovered in the first place is not explained (no search procedure, no list of candidate factors that were rejected).
- The repo has one squashed commit, so there is no history of earlier attempts.
- Private scores for the fitted-sigma and AVG structural variants are not given.

---

## Is the data generator public anywhere, and who is the host or sponsor?

### Takeaway
No generator code, paper, or synthetic-data library was found. The dataset first appeared in the AI4EAC Finance track on Zindi, and the launch webinar had a Credable speaker presenting "the Challenge data", which points to Credable as the data source. Nothing public says the data is synthetic, although its structure makes that certain.

### Cited Findings
- The dataset first appears in the "AI4EAC Liquidity Stress Early Warning Challenge [BEGINNER]" on Zindi, part of the AI4EAC programme for university students in the East African Community (Burundi, DR Congo, Kenya, Rwanda, Somalia, Uganda, South Sudan, Tanzania). — [Zindi competition page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- The data page says only "The dataset contains mobile money records over the previous six months" and "Each row represents a customer's recent activity at a specific date". It names no provider and does not say whether the data is real or synthetic. Files listed include `liquidity_stress_starter_notebook.ipynb` and "AI4EAC Finance Challenge Info.pdf (2.7 MB): slides from the introductory webinar". — [Zindi data page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge/data)
- The launch webinar "Welcome to the Finance Challenge" agenda: "18:15–18:45 About Credable and the Challenge data: Aly Juma (Credable)", alongside Paul Kennedy and Joel Lontsi of Zindi ("Challenge Design and Preparation"). The page describes Credable as a financial infrastructure platform delivering credit and savings through mobile wallets. — [Luma event page](https://luma.com/9ehyje5s)
- The AI4EAC finance stream page names course partners (HP, IBM SkillsBuild, Huawei, Zindi, Atingi/GIZ) but no data provider. — [AI4EAC finance stream](https://zindi.world/ai4eac/streams/finance)
- The Zindi page states the data licence as CC-BY SA 4.0. — [Zindi competition page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- GitHub repository searches for "credable mobile money synthetic" and "synthetic mobile money liquidity stress generator" returned no relevant repositories. Several GitHub organisations named Credable exist (CredableTech, CredableGroup, credable-dev and others) but most appear to belong to an unrelated Indian supply-chain-finance company. — [GitHub search](https://github.com/search?q=credable+mobile+money+synthetic&type=repositories)
- GitHub code search for the column name `x_90_d_activity_rate` together with "generator" returns only the AbderrahmaneTB repo and our own repo. — [GitHub code search](https://github.com/search?q=x_90_d_activity_rate+generator&type=code)

### Inferences
- The data is synthetic beyond reasonable doubt: exactly 10,000 customers with exactly 4 + 3 rows, exactly 1,500 positives per training snapshot, integer weights 5:3:3:2:4:2:1 summing to 20, and a round noise sd of 0.35. Either Zindi's challenge-design team (Joel Lontsi presented "Challenge Design and Preparation") or Credable wrote the generator.
- The column naming (`arpu`, `x_90_d_activity_rate`, `MVC`/`HVC` segments, "Central Zone" regions, paybill/merchantpay) looks like a telco mobile-money schema, consistent with Credable's business. The `x_` prefix is what R's `janitor::clean_names` or similar produces for a name starting with a digit ("90_d_activity_rate"), which suggests the generator or its template went through such a cleaning step. This is a weak clue, not evidence.
- The webinar slide PDF on the Zindi data page is the most likely place for any host statement about how stress was defined. It is behind the competition's data download.

### Gaps
- I could not read "AI4EAC Finance Challenge Info.pdf"; it requires a Zindi login and competition enrolment. Worth downloading by hand.
- No recording of the webinar was found.
- I did not inspect each Credable-named GitHub organisation individually.
- No paper or blog post from Zindi or Credable describing the dataset was found.

---

## How many editions exist, did the generator change, and what were the top scores?

### Takeaway
There is one dataset and at least six competitions run on it: the March 2026 AI4EAC hackathon, then monthly "Beginner Track" editions for July, August, September, October and November 2026. The Train and Test files are byte-identical across every edition I could check, so the generator did not change and the test labels are almost certainly the same each month.

### Cited Findings

**Editions**

| Edition | Evidence | Top scores found |
|---|---|---|
| AI4EAC Liquidity Stress Early Warning Challenge, 28–29 March 2026. 281 joined, 113 active. Prizes $3,000 / $2,000 / $1,000 plus others, $7,500 total. | [Zindi page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge) | 1st: Mouhamadmm466 ([repo](https://github.com/Mouhamadmm466/FinancialStress_Solution_Zindi)), score not stated. 12th of about 270: taiki34 ([repo](https://github.com/taiki34/financial-stress-prediction-study)). |
| July 2026 "Starter Track" | "ML - Financial Stress Prediction Challenge - July Starter Track" ([Ilumiles repo](https://github.com/Ilumiles/Financial-Stress-Prediction-Challenge---Zindi)); prizes listed as $150 / $100 / $50 ([frenky869 repo](https://github.com/frenky869/Financial-stress-prediction)) | Dan-geeks public record 0.737744934 as of 2026-07-15 ([log](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/02_results_log.md)); their rank is not stated. |
| August 2026 | "Beginner Track Financial Stress Prediction Challenge (August Edition)" ([Anik-Chowdhury repo](https://github.com/Anik-Chowdhury/ZIndi-Beginner-Track-Financial-Stress-Prediction-Challenge-August-Edition-)); "Zindi Financial Stress Prediction Challenge (August 2026)" ([khalwaniev repo](https://github.com/khalwaniev/financial-stress-prediction)) | Top 25: LL 0.230760, AUC 0.920156 (Anik-Chowdhury). |
| September 2026, slug `financial-stress-prediction-challenge-2026-09-01` | [AbderrahmaneTB README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/README.md) | 2nd private: 0.735747898 (public 0.744624874). |
| October 2026, slug `financial-stress-prediction-challenge-2026-10-09` | [abcreativeakshay repo](https://github.com/abcreativeakshay/financial-stress-prediction-challenge-2026-10-09) | None found. |
| November 2026 (current, closes 2026-11-29) | Our own participation | Our 0.744346 public. |

- Undated leaderboard observations: public Rank 1 = 0.7394 (AUC 0.9224, LL 0.2277) seen by a team active between 22 July and 24 September ([Sharruk explain.txt](https://github.com/Sharruk/financial-stress-prediction/blob/HEAD/explain.txt)); "winning score 0.733" seen by a participant whose repo was last committed 6 October ([asClement README](https://github.com/asClement/financial-stress-prediction)).

**The data is the same in every edition [verified locally]**

- Our local `data/Train.csv` and `data/Test.csv` have SHA-256 `d7b5f10e…f185` and `d77a87cd…00a6`. The files in the March hackathon winner's repo (committed 2026-03-29) have the same SHA-256 hashes. — [Mouhamadmm466 repo data folder](https://github.com/Mouhamadmm466/FinancialStress_Solution_Zindi/tree/HEAD/my_solution_v3/data)
- The git blob hashes of our local files (Train `505d2118…`, Test `263c328c…`, sizes 36,613,471 and 27,406,110 bytes) match the Train.csv and Test.csv committed in repos pushed in March ([Obila34](https://github.com/Obila34/Liquidity-Stress-Early-Warning-), [Yen-hub](https://github.com/Yen-hub/AI4EAC-Liquidity-Stress-Early-Warning-Challenge)), July ([PraiseTechzw](https://github.com/PraiseTechzw/Financial-Stress-Prediction-Challeng)), August ([HeroVoltsy](https://github.com/HeroVoltsy/FinancialStressPrediction)), September ([Sharruk](https://github.com/Sharruk/financial-stress-prediction), [BodeMurairi2](https://github.com/BodeMurairi2/financial_prediction_challenge), [RockieRaheem](https://github.com/RockieRaheem/Financial-Stress-Prediction-Challenge)) and October ([asClement](https://github.com/asClement/financial-stress-prediction)).
- One repo from the October edition has differently sized CSVs ([Udeani4](https://github.com/Udeani4/Financial_Stress_Prediction)); I downloaded its Train.csv and it has the same 40,000 IDs, identical values and identical targets, with only integer-vs-float formatting differences.
- The September 2nd-place code asserts the same shapes (40,000 × 184 and 30,000 × 183) and 1,500 positives per snapshot. — [best_model_r1mzf.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/best_model_r1mzf.py)

**Leaderboard split**

- The hackathon page is internally inconsistent: the rules summary says the public leaderboard is "approximately 30% of the test dataset" and the full rules say "approximately 20%". — [Zindi page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)

### Inferences
- **Because the test file is identical, the test labels and very probably the public/private split are the same every month.** The same structural model scoring about 0.7445 public in September (AbderrahmaneTB) and November (ours) supports this. The practical consequence: the September private result for the structural model (0.735738) is a direct preview of our private score.
- Public is systematically kinder than private on this test set. For the structural model: validation 0.74047, public 0.74452, private 0.73574. Dan-geeks saw the same direction for GBDTs ("LB runs ~+0.0028 kinder" than honest OOF). Under a 20/80 split, the implied whole-test score of the structural model is 0.2 × 0.744516 + 0.8 × 0.735738 = 0.73749, about 0.003 below its training-month validation score. With roughly 30,000 rows the sampling error on this metric is of the order of 0.002, so this is about 1.5 standard errors: compatible with noise, but also compatible with the three test months being very slightly different from the training months.
- **Private ranks will be decided by differences of about 0.00001 to 0.00006.** The September spread between the structural model alone (0.735738), the final (0.735748), and the best variant (0.735802) is smaller than public-leaderboard noise (±0.0003 by Dan-geeks's estimate). Public-leaderboard feedback cannot resolve improvements of this size.
- With the same test labels reused monthly, anyone who competed in earlier editions has accumulated far more public-leaderboard feedback on the same 6,000 to 9,000 public rows than a single edition's 100-submission cap would allow. This raises the public-overfitting risk at the top of the board, which favours trusting leave-one-month-out validation over the public score.
- The September 1st place scored above 0.735748 on private. Since AbderrahmaneTB's own unselected variant reached 0.735802, 1st place may simply be the same structural model with a marginally luckier residual or none at all. This is speculation.

### Gaps
- No monthly-edition leaderboard could be read. The September and October competition URLs return 404 to an anonymous fetch (probably login-gated or unlisted once closed), so 1st and 3rd place scores for each edition are unknown.
- The hackathon leaderboard page rendered as "No submissions yet" to the fetcher, so the March scores are also unknown.
- I could not confirm whether a June edition or any edition before July exists, nor the exact slugs for July, August and November.
- Whether Zindi keeps the same public/private row split across editions is inferred, not confirmed.

---

## What has the host or Zindi staff said about what is allowed?

### Takeaway
I found no readable discussion thread or staff statement for any edition. The only sources are the written rules on the hackathon page and the fact that the September 2nd-place author openly declared his use of test features and row order in the documentation he submitted for code review.

### Cited Findings
- Rules on the hackathon page — [Zindi page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge):
  - "do not set thresholds (or round your probabilities) to improve your place on the leaderboard."
  - "You may use only the datasets provided for this challenge."
  - Open-source tools only; AutoML not permitted; pretrained models allowed if openly available to everyone.
  - Zindi may disqualify for "the use of data leaks or any other practices that we deem to compromise the inherent value of your solution."
  - 50 submissions per day, 100 in total; seeds must be set; top 10 undergo code review.
  - Pseudo-labelling, use of test features, row order and post-processing are not addressed.
- The September 2nd-place documentation, described by its author as "the full documentation I sent for the Zindi code review", states plainly that the snapshot index comes from row order, that 99% caps are computed over all 70,000 rows, that z-scores and ranks are computed inside each test snapshot, and that each test month is calibrated to a 15% mean. — [DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)
- The same author's README states the solution "finished 2nd on the private leaderboard" and notes "Under the challenge rules, the copyright of prize-winning solution code is assigned to Zindi." — [README.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/README.md)
- Dan-geeks reports that pseudo-label submissions never beat clean ones on the leaderboard and treated the pseudo-label lineage as unusable for a reproducible submission. This is a participant's judgement, not a host ruling. — [03_dead_ends.md](https://github.com/Dan-geeks/deep-reseach/blob/HEAD/03_dead_ends.md)

### Inferences
- The 2nd-place repo was published on 2026-11-09, more than a month after the September edition closed, and calls itself the 2nd-place solution. That suggests the approach (row-order snapshot index, test-feature scaling, per-month 15% calibration) survived Zindi's code review. I could not confirm this from Zindi itself.
- The rule against thresholding or rounding does not cover a monotone per-month intercept shift, which changes no ranks within a month.
- The "data leaks" clause is the one real risk. Deriving the snapshot month from row order is exploiting file structure. The 2nd-place author framed it as grouping only ("I use this index only to group rows. No feature mixes different snapshots of a customer"). Using the same framing in our own documentation would be prudent.

### Gaps
- Discussion tabs could not be read for any edition: monthly editions return 404 anonymously, and the hackathon discussion tab did not render. A logged-in manual check of the discussions for the September, October and November editions is the only way to find staff rulings.
- Our repo already references `zindi.world/rules` and a Zindi blog post, "Important updates to Zindi's rules and submission guidelines". I did not fetch either in this pass; they may address test-data use and pseudo-labelling generally.
- No statement was found on whether prize eligibility in the monthly Beginner Track is restricted (the hackathon was restricted to EAC university students).
