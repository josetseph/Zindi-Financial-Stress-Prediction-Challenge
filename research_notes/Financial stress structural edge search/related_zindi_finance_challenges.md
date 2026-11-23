# Related Zindi finance challenges: winning solutions and data-generation patterns

Research date: 2026-11-15. Sources are public web pages plus three checks on the team's own `data/` files, marked LOCAL CHECK. This file adds to `research_notes/Financial stress model improvement ideas/zindi_competition_intel.md` (2026-11-12) and does not repeat its detail on the September 2nd-place structural probit.

Rule flags used below: **[LEAK/LINK]** means the trick depends on a leak or on linking the same customer across rows or files, which the team's rules exclude.

## Q1. Which Zindi challenges are closest (host, data type, metric, top solutions)?

### Takeaway
The closest challenge is not a different one: it is the **AI4EAC Liquidity Stress Early Warning Challenge** (28-29 March 2026), which has the same task, the same 60/40 LogLoss/AUC metric and data files of the same size as the team's. Its data was presented by **Credable**. No other Zindi finance challenge I could open has a comparable structure or a published top solution with transferable detail.

### Cited Findings
- **AI4EAC Liquidity Stress Early Warning Challenge [BEGINNER]**: task is the "likelihood that a customer will experience liquidity stress within 30 days following the observation date", "using six months of their mobile money transaction history". Metric: Log Loss (60%) and ROC-AUC (40%), "the final leaderboard score is the weighted average of the two metrics". Start 28 Mar 2026, close 29 Mar 2026. Data licence CC-BY SA 4.0. The page does not say whether the data is real or synthetic, or who supplied it. — [Zindi challenge page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- Its submission format has two target columns, `ID, TargetLogLoss, Target RAUC`, with the rule "For each row the submission file, the probability in the target columns should be identical." — [Zindi challenge page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- Its data page lists Train.csv 34.9 MB, Test.csv 26.1 MB, data_dictionary.csv 31.6 KB, a starter notebook and "AI4EAC Finance Challenge Info.pdf" (webinar slides). It says "Each row represents a customer's recent activity at a specific date." — [Zindi data page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge/data)
- **LOCAL CHECK:** the team's files are Train.csv 36,613,471 bytes (34.9 MiB), Test.csv 27,406,110 bytes (26.1 MiB) and data_dictionary.csv 32,369 bytes (31.6 KiB). These match the AI4EAC sizes to the displayed precision. The team's SampleSubmission has a single `Target` column, not two.
- The AI4EAC finance stream lists an "AI Finance Challenge (final)" hosted on Zindi on 28-29 March, an "AI4EAC Finance Practice Challenge" and the Liquidity Stress challenge. Course providers named are HP, IBM SkillsBuild, Huawei, Zindi and Atingi (GIZ). No data provider is named. — [AI4EAC finance stream](https://zindi.world/ai4eac/streams/finance)
- The "Welcome to the Finance Challenge" webinar was run by Zindi with Credable. Aly Juma (Credable) presented "About Credable and the Challenge data". Credable describes itself as "a financial infrastructure and services platform" delivering credit and savings products through digital channels. — [Luma event page](https://luma.com/9ehyje5s)
- **data.org Financial Health Prediction Challenge**: three-class Financial Health Index (Low/Medium/High) from SME survey data. Winners announced 8 Apr 2026: 1st mohboc, 2nd padmashri_5, 3rd exclusifayodeji. The thread has no solution links and no replies. — [Zindi winners thread](https://zindi.world/competitions/dataorg-financial-health-prediction-challenge/discussions/31765)
- Non-winning data.org write-ups: one participant used Cleanlab to detect label noise ([discussion 31248](https://zindi.africa/competitions/dataorg-financial-health-prediction-challenge/discussions/31248)); a top-25 public LB participant (J0NNY) used Nelder-Mead on OOF predictions to find class multipliers for macro-F1 and multi-seed blending ([discussion 31190](https://zindi.africa/competitions/dataorg-financial-health-prediction-challenge/discussions/31190)). Both are from search snippets; I did not open the threads.
- **African Credit Scoring Challenge**: winners announced 3 Feb 2025 were justIamoveroverfited (1st), bentley (2nd) and the_specialist (3rd). A top-3 notebook is on Kaggle and describes feature engineering and winsorisation. — [discussion 24848](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24848), [Kaggle notebook](https://www.kaggle.com/code/tobby18/african-credit-scoring-challenge-zindi-final) (search snippets; the Zindi thread pages returned no text when fetched)
- **DigiCow Farmer Training Adoption Challenge** (not finance, but the only other Zindi challenge I found with a LogLoss + AUC composite): Log Loss 75% and AUC 25% across three targets. Winners were P_B, biya and CN-Boost; no top-3 code is linked. A 9th-place repo exists. — [discussion 30722](https://zindi.world/competitions/digicow-farmer-training-adoption-challenge/discussions/30722), [9th-place repo](https://github.com/AgbajeAyomipo/DigiCow-Farmer-Training-Adoption-Challenge-9th-place-solution)

### Inferences
- The monthly "Financial Stress Prediction Challenge" beginner editions very likely reuse the AI4EAC March 2026 dataset. Evidence: identical task wording, identical 60/40 metric, matching file sizes. I did not download the AI4EAC files, so this is not a byte-level confirmation.
- Credable is the most likely source of the data or of the design brief for it. The webinar agenda is the only evidence; no page states it outright.
- None of the other challenges resembles this one structurally. The data.org and Tanzania/UmojaHack challenges are survey classification, and African Credit Scoring is real loan-level data.

### Gaps
- The team's own competition URL (`zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09`) returned a 404 to an unauthenticated fetch, so I could not read its host line or rules directly.
- I did not open the AI4EAC leaderboard or the "AI4EAC Finance Challenge Info.pdf" slide deck (it needs a login). The deck is the most likely place for a description of how the target was defined. A team member who has joined that challenge could read it; whether using it fits "only provided data" rules is a question for Zindi, since it is not part of this edition's files.
- I did not research these challenges in this pass, so I have no sourced host/metric/solution facts for them: Financial Inclusion in Africa, SuperLender/DSN loan default, Nedbank, Standard Bank, Absa, Xente fraud detection, Airtel/Safaricom/M-Pesa challenges, Expresso churn, Zimnat insurance. The earlier notes cover Xente Credit Scoring and the Tanzania mobile-money challenge from snippets only.
- I found no 1st-place write-up for data.org Financial Health, African Credit Scoring or DigiCow.

## Q2. Composite AUC + log-loss metrics: what did winners do for the metric?

### Takeaway
I found no winner write-up that describes metric-specific tactics for a LogLoss + AUC composite. What I did find is how Zindi builds these metrics: log loss is normalised as `1 - LL / constant`, and multi-metric challenges normally score each metric from its own submission column.

### Cited Findings
- Zindi multi-metric evaluation: "Your submission file will now include specific columns for each error metric." "Each column is scored with the relevant metric, and your final score is a weighted average of all of them." "All metric scores are normalised before being shown on the leaderboard." For regression metrics Zindi "sets the x_max value to the metric score of the starter notebook on the leaderboard". — [Zindi blog: Introducing Multi-Metric Evaluation](https://zindi.world/blog/introducing-multi-metric-evaluation-or-one-metric-to-rule-them-all)
- DigiCow: a participant posted a scoring function with `SCALING = 0.56926` and `target_07_logloss_norm = 1 - (target_07_logloss / SCALING)`. Per-target weights were 0.65 LL + 0.15 AUC for the 7-day target and 0.05 + 0.05 for each of the 90-day and 120-day targets. This is participant code, not official. — [DigiCow discussion 30722](https://zindi.world/competitions/digicow-farmer-training-adoption-challenge/discussions/30722)
- The September 2nd-place write-up for the team's data gives the metric as `0.6*(1 - logloss/0.595) + 0.4*AUC`. — [AbderrahmaneTB repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)
- The AI4EAC edition required the LogLoss and AUC columns to be identical. — [Zindi challenge page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- The DigiCow 9th-place solution used a VotingClassifier with 10-fold StratifiedKFold and the mean of fold predictions. Its README describes no calibration, clipping or separate handling of the two metrics. — [9th-place repo](https://github.com/AgbajeAyomipo/DigiCow-Farmer-Training-Adoption-Challenge-9th-place-solution)
- On the team's data, lower-ranked repos tried isotonic and beta calibration with public scores of 0.70-0.72, while the 2nd place used a per-month intercept so each month's mean prediction is exactly 0.15. — see `zindi_competition_intel.md` Q2 and the [2nd-place repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)

### Inferences
- The constant 0.595 in the team's metric is probably the starter notebook's log loss, by analogy with Zindi's stated x_max rule and DigiCow's 0.56926. It has no effect on optimisation.
- The "different predictions per metric column" trick (ranks for the AUC column, calibrated probabilities for the LogLoss column) is not available here. The team's edition has one `Target` column, and the two-column AI4EAC edition banned differing values.
- With one column, AUC is unchanged by any monotone transform, so calibration can be tuned for log loss alone. The team already does this. I found nothing from other challenges that goes beyond it.

### Gaps
- No source describes rank-averaging versus probability-averaging, logit-space blending or clipping choices by a winner of a LogLoss + AUC challenge on Zindi.
- I did not find the top-3 DigiCow solutions.

## Q3. Synthetic-data challenges on Zindi: did winners reverse-engineer a formula, and was it accepted?

### Takeaway
The only documented case I found is the team's own dataset: the September edition's 2nd place fitted a structural 7-factor probit that mirrors the generator, and it was placed. I found no other Zindi challenge where a write-up describes reverse-engineering a hand-written scoring formula, and no host document describing a generator.

### Cited Findings
- September edition, 2nd place: structural probit with fixed factor weights, per-snapshot z-scores, top 15% per snapshot, noise sigma 0.35; the repo is titled as a 2nd-place solution and notes that "Under Zindi's rules, copyright in prize-winning code is assigned to Zindi". — [AbderrahmaneTB repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)
- Zindi's rules allow disqualification for "the use of data leaks or any other practices that we deem to compromise the inherent value of your solution". — [AI4EAC challenge page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- In the TAHMO solar radiation challenge (winners announced 7 July 2026), Zindi's review had three stages: "confirming that the submitted code reproduced the submitted predictions", a similarity analysis across finalists and downloaded public submissions, and a pipeline review of modelling approach, cross-validation and external data use. — [TAHMO discussion 33757](https://zindi.world/competitions/tahmo-incoming-solar-radiation-prediction-challenge/discussions/33757)
- A web search for Zindi synthetic-data challenges with reverse-engineered formulas returned nothing relevant beyond the above. — search, 2026-11-15

### Inferences
- A model whose form matches the generator, fitted on the provided training data, appears acceptable to Zindi: the September 2nd place was not removed. This is one data point from a beginner-track edition, not a stated policy.
- The TAHMO review included a similarity analysis against public submissions. A solution that copies the public September repo's code or constants closely could be flagged by such a check. Deriving and fitting the factors in the team's own code, with the derivation documented, is the safer position.

### Gaps
- No public statement from Zindi or Credable describes the generator, its factor weights or the top-k% labelling.
- I could not confirm that the September 2nd place received a prize after code review, only that the author presents it as the 2nd-place solution.
- I found no generator write-up from the same host for any other challenge.

## Q4. Who hosts the challenge, what else have they published, and is there a label pattern such as future-month leakage?

### Takeaway
The data traces to the AI4EAC Innovation Challenge finance stream (Zindi with Credable presenting the data). I found no GitHub, paper or documentation from the host on the synthetic data. Local checks show adjacent snapshots of the same customer are independent re-draws, not a rolling window, and neighbouring snapshots carry almost no information about a row's label. The "next snapshot leaks into the label" hypothesis is not supported.

### Cited Findings
- Host and data presenter: see Q1 (AI4EAC, Zindi, Credable). — [AI4EAC finance stream](https://zindi.world/ai4eac/streams/finance); [Luma event page](https://luma.com/9ehyje5s)
- Earlier notes: 10,000 customers identified by 8 constant profile columns; 4 contiguous Train rows (snapshots 0-3) and 3 Test rows (snapshots 4-6) per customer; exactly 1,500 positives per train snapshot. The 2nd-place author found "no curvature, no profile effect, no customer effect across months". — [DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)
- **LOCAL CHECK 1 (snapshot counts):** grouping Train by the 8 profile columns and numbering rows in file order gives 10,000 rows and exactly 1,500 positives at each of positions 0-3.
- **LOCAL CHECK 2 (no rolling window):** for consecutive train snapshots of one customer, the next snapshot's `m2_daily_avg_bal` never equals the current snapshot's `m1_daily_avg_bal` (exact-match fraction 0.0000). Their correlation is 0.675, the same as the within-snapshot m1/m2 correlation of 0.682. For withdraw and received totals the cross-snapshot correlations are 0.536 and 0.541 against 0.510 and 0.532 within a snapshot (exact matches of 13-18% are most likely shared zeros; not checked).
- **LOCAL CHECK 3 (no future-feature signal) [LEAK/LINK]:** the same-snapshot AUCs of balance drop, income drop and outflow/income are 0.728, 0.722 and 0.720. The *next* snapshot's versions of those factors score 0.500, 0.497 and 0.524 against the current label. The *previous* snapshot's versions score 0.501, 0.503 and 0.518 against the next label. Label-to-next-label AUC is 0.505. Raw next-snapshot columns range from 0.476 to 0.510.

### Inferences
- Each snapshot is a fresh six-month draw around a stable customer profile. Month columns do not chain across snapshots, so "next_30d" cannot be read from the following snapshot's m1 columns.
- The only cross-snapshot signal is the outflow/income ratio at about 0.52 AUC in both directions. Being symmetric, it reflects a persistent customer trait, not future leakage. I did not test whether it adds anything once the row's own factors are in the model; the 2nd-place author reports no customer effect. Using it would require linking a customer's rows across Train and Test, which the team's rules exclude. **[LEAK/LINK]**
- The checks used Train only (snapshots 0-3). Test rows were not linked or used.

### Gaps
- No public repository, paper or data card from Credable or AI4EAC describing the simulator was found.
- I could not read the AI4EAC webinar deck, which may define "liquidity stress".

## Q5. End-game tactics from Zindi winners: final-submission choice, CV vs LB, review pitfalls

### Takeaway
I found no winner interview on end-game tactics. Zindi's own posts give concrete review facts: teams lose rank mainly for not submitting code or for code that does not reproduce the submitted predictions, and Zindi has started weighing leaderboard probing in final rankings.

### Cited Findings
- data.org Financial Health: "After a rigorous code review and reproducibility audit", "scores and rankings were adjusted where: code was not submitted for review, or submitted solutions could not be successfully reproduced from the provided materials". — [winners thread](https://zindi.world/competitions/dataorg-financial-health-prediction-challenge/discussions/31765)
- TAHMO: "Leaderboard probing was also taken into account during the review." "Several submissions derived a meaningful proportion of their public score from repeated leaderboard feedback" and "this was considered when assessing solution quality and determining the final rankings." "A few participants who finished in the top 20 did not submit their code for review" and were disqualified from prizes. — [TAHMO discussion 33757](https://zindi.world/competitions/tahmo-incoming-solar-radiation-prediction-challenge/discussions/33757)
- In the same thread a commenter alleged that the first-place finisher probed the leaderboard and remained in place. This is an unverified allegation; Zindi's reply is not in the page I read. — [TAHMO discussion 33757](https://zindi.world/competitions/tahmo-incoming-solar-radiation-prediction-challenge/discussions/33757)
- Final selection: participants choose 2 submissions for the private leaderboard; if none are chosen, the 2 best public submissions are used. Zindi suggests adding a comment to each submission. A January 2025 thread reports a participant whose selection window showed a different submission than expected. — [Zindi: What to know to get started](https://www.zindi.africa/blog/what-to-know-to-get-started-with-zindi-challenges); [African Credit Scoring discussion 24419](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24419) (search snippets)
- The AI4EAC page states three different code-submission deadlines (12 hours in Rules, 48 hours in Full Rules, 24 hours under Monitoring) and two different public-LB shares (about 30% and about 20%). It also says "Always set the seed" and that custom packages in submission notebooks are not accepted. — [AI4EAC challenge page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- Zindi "reserves the right to disqualify a winning submission on the grounds of usability or value". — [Zindi rules](https://www.zindi.africa/rules) (search snippet)

### Inferences
- The team's metric-probe submissions (constant 0.5, 0.15 and 0.10 files recorded in `docs/KNOWLEDGE.md`) are a mild form of leaderboard feedback. They recovered the metric formula and base rate, not per-row labels. Given the TAHMO statement, it is prudent to document them plainly and to make sure neither final submission depends on LB-derived constants. This is my reading; Zindi has not published a threshold for what counts as probing.
- Since deadlines are stated inconsistently, plan for the shortest (12 hours) and have `reproduce.sh` regenerate both selected files byte-for-byte before the close.
- Select the two finals manually and re-check the selection after the close-time window, given the reported selection confusion.

### Gaps
- No "meet the winners" interview or top-ranked user post on final-submission strategy, CV-vs-LB trust or team blending was retrieved in this pass.
- I did not find a case where a team was removed specifically for a formula-based or post-processing solution in a finance challenge. The earlier notes record only a general Zindi warning in the African Credit Scoring threads, from snippets.
