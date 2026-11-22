# Zindi rules and enforcement precedents: train+test statistics, row-order period index, per-period base-rate post-processing

Research date: 2026-11-15. The three techniques under review:
- **(a)** feature caps and normalisation statistics computed on train+test features together (no test labels);
- **(b)** a time-period index derived from file row order (no date column), used to scale features within a period;
- **(c)** post-processing so each period's mean prediction equals the known 15% base rate.

Reading notes that apply to the whole file:
- Zindi pages were read through a fetch tool that returns quotes in fragments of at most 125 characters. Where a quote below is longer, it was **reassembled from consecutive fragments** and should be checked against the live page before being relied on word for word.
- `zindi.africa` now 301-redirects to `zindi.world`. Links use whichever host resolved.
- "Search snippet" means the claim comes from a search-result summary and the page itself was not opened or did not render.

## Q1. What do Zindi's general rules and typical challenge rules say about leaks, "practices that compromise the competition", test data, pseudo-labelling, hand-labelling and post-processing?

### Takeaway
Zindi's rules do not mention test-set statistics, row order, pseudo-labelling or hand-labelling at all. The operative text is a broad discretionary clause: Zindi may disqualify a winning submission "on the grounds of usability or value", which "includes but is not limited to the use of data leaks", plus a "spirit of the competition" clause. The only explicit post-processing rule bans thresholding or rounding probabilities.

### Cited Findings
- **Leak / usability clause (general rules, reassembled):** "To this end, we reserve the right to disqualify your winning submission on the grounds of usability or value. This includes but is not limited to the use of data leaks or any other practices that we deem to compromise the inherent value of your solution." — [Zindi rules](https://zindi.world/rules)
- **Spirit clause (reassembled):** "Zindi reserves the right to disqualify you and/or your submissions from any competition if we believe that you violated the rules or violated the spirit of the competition or the platform in any other way. The disqualifications are irrespective of your position on the leaderboard and completely at the discretion of Zindi." — [Zindi rules](https://zindi.world/rules)
- **General removal power (reassembled):** "You acknowledge and agree that Zindi may, without any obligation to do so, remove or disqualify an individual, team, or account if Zindi believes that such individual, team, or account is in violation of these rules." — [Zindi rules](https://zindi.world/rules)
- **Post-processing: the only explicit rule (reassembled):** "If the error metric requires probabilities to be submitted, do not set thresholds (or round your probabilities) to improve your place on the leaderboard. In order to ensure that the client receives the best solution Zindi will need the raw probabilities." — [Zindi rules](https://zindi.world/rules)
- **Test data:** The general rules page contains no rule on using test features. The only test-data sentences are "The public leaderboard includes some percentage of the test dataset." and "Your submitted code must run on the original train, test, and other datasets provided." — [Zindi rules](https://zindi.world/rules)
- **Pseudo-labelling and hand-labelling:** not mentioned anywhere on the general rules page. — [Zindi rules](https://zindi.world/rules)
- **External data (reassembled):** "Unless stated, no external data sets are allowed in Zindi competitions." and "If external data is allowed, you may only use data that is freely available to everyone." — [Zindi rules](https://zindi.world/rules)
- **Leak handling policy (3 March 2020 announcement):** "If a leak is found, the leak will be made public." and "Zindi reserves the right to update the train and test set, close or relaunch a challenge in response to a data leak." — [Zindi announcement, 3 Mar 2020](https://zindi.world/blog/announcement-important-updates-to-zindis-rules-and-submission-guidelines)
- **Typical challenge rules (closest sibling challenge, AI4EAC Liquidity Stress Early Warning, same task wording):**
  - "You may use only the datasets provided for this challenge."
  - "Automated machine learning tools such as automl are not permitted."
  - "You may use pretrained models as long as they are openly available to everyone."
  - "The solution must use publicly-available, open-source packages only."
  - Same leak/usability clause ("on the grounds of usability or value" ... "This includes but is not limited to the use of data leaks or any other practices") and the same "do not set thresholds (or round your probabilities) to improve your place on the leaderboard."
  - The page does not address test-data handling, pseudo-labelling, hand-labelling or other post-processing.
  — [Zindi: liquidity-stress-early-warning-challenge](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- **A stricter per-challenge variant exists:** in the Barbados Lands and Surveys challenge a Zindi staff member said solutions must use the training set provided, "i.e. no manual corrections" (search snippet; thread not opened). — [discussion 29005](https://zindi.africa/competitions/barbados-lands-and-surveys-plot-automation-challenge/discussions/29005)

### Inferences
- None of the three techniques is named in the rules. All three are judged, if at all, under the discretionary "data leaks or any other practices that we deem to compromise the inherent value of your solution" clause. The practical test is therefore "is the solution still useful to the client?", not a written list.
- (c) is not thresholding or rounding. A per-period intercept shift keeps raw, continuous probabilities, so it does not breach the explicit post-processing rule as written. It could still be read as "post-processing to improve leaderboard place" under the usability clause.
- (a) uses only files Zindi supplies ("You may use only the datasets provided") and no rule forbids reading Test.csv features. "Your submitted code must run on the original train, test, and other datasets provided" implicitly assumes code reads the test file.
- (b) is the most exposed. Exploiting file order is the textbook form of what Zindi threads call a "data leak" (see Q2). The counter-argument is that here row order recovers a legitimate feature the organisers describe in words ("each row represents a customer's recent activity at a specific date") rather than the target.

### Gaps
- **The current edition's page could not be read.** `https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09` returns "Page not found" to an unauthenticated fetch. The repo README says to log in to open it, so it likely needs a login. Its Rules tab, data description and discussion board are unverified. The team should read that Rules tab directly; a per-challenge sentence could override everything here.
- The exact verbatim wording of long sentences should be re-checked on the live page (see reading notes).

## Q2. Documented cases of Zindi disqualifying or keeping winners over leaks, test-set statistics, row/ID order, duplicate rows or prediction post-processing

### Takeaway
Zindi's pattern for target-revealing leaks (ID order, row order, test rows present in supplied data) is consistent: it does not reward them, it either patches the data or disqualifies leak-based submissions at code review, and at least once it re-ran solutions without the leaky features and re-ranked. I found no case of anyone being disqualified for target-free test statistics, and no ruling at all on per-group base-rate calibration.

### Cited Findings
- **2020, ICLR Workshop Challenge #1 (CGIAR crop disease) — re-run without leak, re-rank.** Zindi "Platform" account, "Final Leaderboard", 16 Apr 2020: "Thank you for alerting us to the data leaks." "some users used the restricted features, so we have re-run their solutions without these features" "to give them the new score." "We have shuffled users to the appropriate position" and "have matched the score we generated from code review to the closest score users have submitted." The thread does not say what the leak was. — [discussion 1097](https://zindi.world/competitions/iclr-workshop-challenge-1-cgiar-computer-vision-for-crop-disease/discussions/1097)
- **Sep 2024, Microsoft Learn Location Mention Recognition — test rows present in supplied data.** Participant Koleshjr reported "2384 test data are in the gold timebased data and only 558 are not present", lifting his score to near-perfect. — [discussion 22497](https://zindi.world/discussions/22497)
  - Zindi staff account ruling, 24 Sep 2024: "We are not resetting the leaderboard" because "there is nothing preventing anyone from making the same flawed submissions after the reset"; "all submissions using disallowed data will be disqualified during code review."; "We invite everyone who made submissions using the data leak" to "request that we remove those specific submissions from the leaderboard". — [discussion 22571](https://zindi.world/discussions/22571)
  - Participants in the same episode drew the line this way (participant opinion, not Zindi): general post-processing is acceptable, leak-oriented post-processing is not, and "the codes will be checked." — [discussion 22497](https://zindi.world/discussions/22497)
- **Nov 2024, GeoAI Agricultural Plastic Cover Mapping (ITU) — sequential test IDs.** Participant da_ (5 Nov 2024): the test ID is sequential and unshuffled, so "you can estimate exactly which samples are class 1 or 2", giving a perfect score. No Zindi reply appears in the thread. A participant quotes staff member Amy_Bray second-hand: "The objective is to contribute to this field instead of exploiting the leaks." On 12 Nov 2024 Koleshjr noted "some people still submitted the submissions with data leakage". No outcome recorded in the thread. — [discussion 23270](https://zindi.world/competitions/geoai-challenge-for-agricultural-plastic-cover-mapping-with-satellite-imagery/discussions/23270)
- **Feb 2025, Inundata: Mapping Floods in South Africa — event structure / ordering leak plus probability normalisation.** Participant "snow" described a leak tied to event structure (one flood day per 730-day event; test ordering reversed relative to train) and said most of the gain came from "normalizing probabilities for flood locations", which snow considered legitimate. No Zindi ruling appears. Snow wrote "I'm not selecting any leak submissions". — [discussion 25014](https://zindi.world/competitions/inundata-mapping-floods-in-south-africa/discussions/25014)
- **Jun 2026, GeoAI Aquaculture Pond Identification (FAO/ITU) — row order sorted by target.** Participant BigZ (9 Jun 2026): Train.csv is sorted by target and the row order was kept in the split, so ranking test rows by index gives a perfect ROC-AUC, "which explains the perfect 1.0 score currently visible." — [discussion 33378](https://zindi.world/competitions/geoai-aquaculture-pond-identification-challenge/discussions/33378)
  - Zindi staff (meganomaly, labelled Zindi Staff, 23 Jun 2026): "You are right to expect timely communication from us when a potential data leakage issue is raised." "We have been investigating the issue and have been waiting on additional data to determine the right corrective action." "We are currently working through the update and expect to make changes to the challenge within the next 2 days." — [discussion 33563](https://zindi.world/competitions/geoai-aquaculture-pond-identification-challenge/discussions/33563)
- **Dec 2022, Cain's Jawbone — hard-coded / leaderboard-probed answers.** Participant NikitaChurkin asked Zindi to clarify, citing the "usability or value" rule. No Zindi reply was visible in the first 100,000 characters of the thread (the final ~7,000 were not read). — [discussion 14723](https://zindi.world/competitions/cains-jawbone-murder-mystery/discussions/14723)
- **Mar 2025, CGIAR Root Volume Estimation — usability review extends beyond the top 10.** Organiser AJoel: "this is not a bug. I sent an email to everyone at position 11-30 on the leaderboard.", the review is to "get a better idea of the approaches taken and also to review for usability." Participants read this as top-10 solutions being disqualified on usability; AJoel said the process was "still in the code review process." — [discussion 25627](https://zindi.world/competitions/cgiar-root-volume-estimation-challenge/discussions/25627)
- **Search-snippet-only cases (pages not opened or did not render):**
  - 2020 Malawi flood challenge: a team was disqualified after code review and objected to the explanation. — [discussion 1769](https://zindi.africa/competitions/2030-vision-flood-prediction-in-malawi/discussions/1769)
  - 2024 CGIAR challenge: four users disqualified and suspended because scores could not be replicated or solutions were not useful to the client. — [discussion 19796](https://zindi.africa/competitions/cgiar-eyes-on-the-ground-challenge/discussions/19796) or [discussion 20088](https://zindi.africa/competitions/cgiar-crop-damage-classification-challenge/discussions/20088) (the snippet did not say which; both pages rendered empty when fetched)
  - African Credit Scoring Challenge: a Zindi warning tying the usability clause to post-processing "leaderboard hacking" was reported in the team's earlier notes from a search snippet. I could not confirm it: discussion 24482 is a participant notebook with no staff statement, and discussion 24509 rendered empty. — [24482](https://zindi.world/competitions/african-credit-scoring-challenge/discussions/24482); [24509](https://zindi.world/competitions/african-credit-scoring-challenge/discussions/24509)
  - Duplicate rows: a forum user claimed one challenge's scorer computed F1 over all submitted rows "allowing for duplicates". This is a participant claim with no Zindi finding (search snippet; source thread not identified).

### Inferences
- Every enforcement case found involves a leak that **reveals the target or the test labels** (test rows in supplied data, ID or row order sorted by class, hard-coded answers). In those cases Zindi's line is clear: disqualify at code review, patch the data, or re-score without the leaky feature.
- Technique (b) differs in kind: row order here recovers the snapshot/month, not the label. The 15% rate is identical in every period, so the period index alone has no predictive power for the target. That makes it closer to "reconstructing a withheld date column" than to the GeoAI row-order leaks. This distinction is my reasoning; Zindi has not stated it.
- The ICLR 2020 precedent shows the likely worst case short of disqualification: Zindi re-runs the code **without** the contested step and places the team at the resulting score. The team should therefore know what its score is with (b) and (c) removed.
- The Root Volume case shows "usability" review is real and can demote high-scoring solutions for reasons unrelated to leaks.

### Gaps
- No documented Zindi case, for or against, on target-free train+test statistics (a) or per-group base-rate calibration (c).
- Final outcomes for the GeoAI plastic cover (2024) and Inundata (2025) leaks were not found.
- No LinkedIn or X posts by Zindi staff or participants on these topics were surfaced by search.
- Several Zindi discussion pages rendered as an empty shell to the fetch tool (19796, 20088, 24509). They may need a login or client-side rendering.

## Q3. Has Zindi staff answered whether fitting scalers/encoders on train+test, target-free test features or pseudo-labelling is allowed?

### Takeaway
I found no Zindi staff ruling on fitting scalers or encoders on train+test, or on target-free test features. The only on-point exchange is from a "Zindi Ambassador" (a community role, not confirmed staff) who said test data and pseudo-labelling are within the rules.

### Cited Findings
- **Dec 2021, Gender-Based Violence Tweet Classification.** Asked "is it permissible to use test data in the training process", user "Professor" (labelled Zindi Ambassador) replied: "Lol, you are open to use all provided data as you deem fit."; "Pseudo labeling is a technique widely used in data science competitions," and "it's in no way considered as cheating"; "It's not against the rules of the competition." The same user's first reply was "you can only use datasets provided, excluding meta data, as well as open source pretrained models." — [discussion 9169](https://zindi.world/competitions/gender-based-violence-tweet-classification-challenge/discussions/9169)
- **GIZ NLP Agricultural Keyword Spotter.** Zindi staff answered a pseudo-label question with "Yes you may", but the question was about mapping extracted audio words to pseudo labels for training, not test-set pseudo-labelling (search snippet; thread not opened). — [discussion 4366](https://zindi.africa/competitions/giz-nlp-agricultural-keyword-spotter/discussions/4366)
- **Barbados plot challenge.** Staff said solutions must use the training set provided, "i.e. no manual corrections" — a hand-labelling restriction (search snippet). — [discussion 29005](https://zindi.africa/competitions/barbados-lands-and-surveys-plot-automation-challenge/discussions/29005)
- A targeted search for a Zindi thread on fitting a scaler or normalisation on train+test returned nothing relevant. — search performed 2026-11-15, no source to cite

### Inferences
- Zindi's community norm appears to be Kaggle-like (provided data, including unlabelled test features, is usable). This rests on an ambassador's statement and the absence of any contrary rule, so it is weak evidence.
- Because no staff ruling exists, the only way to get certainty on (a), (b) and (c) is to ask in the current edition's discussion board or email Zindi (the search summary gave zindi@zindi.africa; I did not verify that address on a Zindi page).

### Gaps
- No staff answer found on scalers/encoders fitted on train+test.
- Whether "Zindi Ambassador" statements bind Zindi is unknown.

## Q4. How does Zindi's code review work in practice for the top 10?

### Takeaway
Top-10 private-leaderboard teams are emailed for code at close and have a short window (stated variously as 12, 24 or 48 hours) to submit. Review checks that the code runs on the original files, reproduces the leaderboard score with fixed seeds, uses only allowed data and tools, and is "usable"; failing to reproduce moves you to the reproduced score, and code that does not run drops you out.

### Cited Findings
- **Who is reviewed (reassembled):** "If you are in the top 10 of the private leaderboard at the time the leaderboard closes, Zindi will email you to request your code." "We will review the top 10 solutions of every competition when the competition ends." "Zindi reserves the right to review the solution of any participant in the top 20 of a competition, and make decisions on final placements on this basis." "We reserve the right to request code from any user at any time during a challenge." "Zindi reserves the right not to explain our reasons for requesting code." — [Zindi rules](https://zindi.world/rules)
- **Deadlines (reassembled):** "On receipt of email, you will have 48 hours to respond and submit your code following the submission guidelines detailed below." "Failure to respond will result in disqualification from the challenge." For on-demand requests: "You will have 24 hours to submit your code following the rules for code review (see above)." "If you do not submit your code within 24 hours you will be disqualified from winning any competitions or Zindi points for the next six months." — [Zindi rules](https://zindi.world/rules)
- **Deadlines are inconsistent per challenge:** the sibling Liquidity Stress challenge page gives 12 hours in its summary, 48 hours in the full rules and 24 hours in the monitoring section. — [Zindi: liquidity-stress-early-warning-challenge](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- **Reproducibility (reassembled):** "If your submitted code does not reproduce your score on the leaderboard, we reserve the right to adjust your rank to the score generated by the code you submitted." "If your code does not run you will be dropped from the top 20." (the Liquidity Stress page says "dropped from the top 10") "Your submitted code must run on the original train, test, and other datasets provided." — [Zindi rules](https://zindi.world/rules); [Liquidity Stress page](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- **Seeds / tolerance (reassembled):** "Always set the seed. Rerunning your model should always place you at the same position on the leaderboard." "When running your solution, if randomness shifts you down the leaderboard we reserve the right to adjust your rank to the closest score that your submission reproduces." No numeric tolerance is published. — [Zindi rules](https://zindi.world/rules)
- **Penalties (reassembled):** first offence, "No prizes for 6 months and 2000 points will be removed from your profile (probation period)."; "Second offence: Banned from the platform."; "Teams with individuals who are caught cheating will not be eligible to win prizes or points in the competition in which the cheating occurred, regardless of the individuals' knowledge of or participation in the offence." — [Zindi rules](https://zindi.world/rules)
- **Reviewer independence:** "Individuals may not participate in a specific challenge if they have helped design the challenge", "source and prepare the data, or if they are/will be involved in code review." — [Zindi rules](https://zindi.world/rules)
- **Usability review in practice:** in Mar 2025 an organiser emailed ranks 11-30 for code to "review for usability" while the top-10 review was still open. — [discussion 25627](https://zindi.world/competitions/cgiar-root-volume-estimation-challenge/discussions/25627)
- **Re-score in practice:** in 2020 Zindi re-ran solutions without restricted features and "matched the score we generated from code review to the closest score users have submitted." — [discussion 1097](https://zindi.world/competitions/iclr-workshop-challenge-1-cgiar-computer-vision-for-crop-disease/discussions/1097)
- **Results adjusted after review (2026):** on the data.org Financial Health Prediction Challenge, winners were announced 8 April 2026 and scores and ranks were adjusted for entries where code was not submitted or solutions could not be reproduced (search snippet). — [discussion 31765](https://www.zindi.africa/competitions/dataorg-financial-health-prediction-challenge/discussions/31765)
- **What a reviewed submission looked like for this dataset:** the September 2nd-place author's code-review document lists fixed LightGBM seeds, `deterministic=True, force_row_wise=True`, the OS and Python version, a clean-folder rerun check, and the caveat "On a different operating system LightGBM can differ in the last decimals." — [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)

### Inferences
- The realistic risks at review, in order: (1) code fails to run or reproduce, (2) disallowed data or tools, (3) a usability judgement. Leak judgements are made case by case under (3).
- Because no tolerance is published and rank is "the closest score that your submission reproduces", a deterministic pipeline matters more than usual. The structural probit part is deterministic by construction.
- The team should prepare a written explanation of (a), (b) and (c) in advance, stating that no test labels are used and showing the score without each step.

### Gaps
- No published numeric reproducibility tolerance.
- How long review takes from close to final leaderboard is not stated in the rules; the one data point (data.org challenge) was a search snippet only.

## Q5. How do Kaggle and DrivenData treat the same three practices?

### Takeaway
DrivenData is the strict one: its default rule requires each test sample to be processed independently, so all three techniques would be banned there unless a challenge says otherwise. Kaggle's position could not be sourced from Kaggle itself in this session.

### Cited Findings
- **DrivenData, test data (staff jayqi, 15 Feb 2024, Kelp Wanted):** "Training on the test set is **not** allowed in any form." "This includes but is not limited to: unsupervised parameter fitting (like PCA), self-supervised learning, manual annotations, pseudo-labeling." The quoted rule requires participants to "process each test data sample independently without the use of information from other cases in the test set." — [DrivenData community thread 10314](https://community.drivendata.org/t/are-self-supervised-or-pseudo-label-on-test-data-allowed/10314)
- **DrivenData, post-processing (staff jayqi, 25 Mar 2022, Mars Spectrometry, a log-loss metric):** "post-processing is allowed but must be compliant with the rule about processing test set observations independently." "You should not use a calibration function that is fitted on the test data." — [DrivenData community thread 7559](https://community.drivendata.org/t/post-processing/7559)
- **DrivenData exceptions exist:** in one older competition a moderator said the sponsor confirmed pseudo-labelling was acceptable (search snippet). — [DrivenData community thread 5412](https://community.drivendata.org/t/pseudo-labeling/5412)
- **AIcrowd (extra comparison):** a forum thread says top teams' code would be manually validated and teams found using the leak disqualified (search snippet). — [AIcrowd thread](https://discourse.aicrowd.com/t/but-what-about-the-data-leak/3537)
- **Kaggle:** row-ID leaks are a recognised phenomenon on Kaggle (2016 write-up, "Leaks do not need to be complex to be a leak", search snippet). — [Laurae, Medium](https://medium.com/@Laurae2/row-ids-leaking-detect-it-using-nearest-neighbors-330416a69ff3)

### Inferences
- Under DrivenData's default rule, (a) is "unsupervised parameter fitting" on test data, (b)'s within-period scaling uses information from other test cases, and (c) is "a calibration function that is fitted on the test data". All three would be non-compliant there.
- Zindi has no equivalent "process each test sample independently" rule in its general rules or in the sibling challenge's rules (Q1). That absence is the main reason the three techniques are arguable on Zindi.
- UNSOURCED recollection, not verified in this session: Kaggle generally leaves this to each competition's rules, and in its classic CSV-submission competitions has tolerated train+test feature statistics, pseudo-labelling and even leak use unless the host said otherwise; its code competitions with hidden test sets limit this mechanically. Treat as background only.

### Gaps
- No Kaggle rule text or Kaggle host/staff ruling was retrieved. Two targeted searches returned no kaggle.com thread.

## Q6. Any public sign that winners of a Zindi "Financial Stress Prediction Challenge" edition passed review while using row-order month indices or a per-month rescale?

### Takeaway
Yes, with one caveat. The September-edition 2nd-place solution publicly documents all three techniques, says its documentation was sent for the Zindi code review, and presents itself as the 2nd-place private-leaderboard finish. That is the author's own account; I found no Zindi statement confirming the review outcome.

### Cited Findings
- **Technique (b), row-order index:** the repo's pipeline diagram reads "snapshot index from row order". The documentation states "Each customer has 4 consecutive rows in Train and 3 in Test." "The position of a row inside its customer is its snapshot: 0 to 3 for training and 4 to 6 for test." — [repo README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place); [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)
- **Technique (a), train+test statistics:** "the 99% caps are computed on all 70,000 rows;" "the z-scores and ranks are computed inside each snapshot, the test snapshots too;". The robustness table shows the train-only alternative costs little: "caps computed on training rows only" -0.000073, "caps computed per snapshot" -0.000318 (validation score deltas). — [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)
- **Technique (c), per-month 15% calibration:** "Each test month is calibrated so that its average prediction is 15%, the stress rate of every training month." "the intercept of each test month is solved again so that the mean prediction is exactly 15%." — [repo README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place); [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)
- **How the author framed compliance to reviewers:** "No test labels are used." "The weights, the noise level and the tree counts are fitted on training labels only." "I used the public leaderboard only to compare finished submissions." "In a real deployment this is the same as scoring one monthly batch of customers." "Only the competition files Train.csv, Test.csv and SampleSubmission.csv; no external data". — [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)
- **Review status signals:** the README says the solution "finished **2nd on the private leaderboard**" (user Abdo_VDL), that the docs folder holds "the full documentation I sent for the Zindi code review (Markdown and PDF)", and "Under the challenge rules, the copyright of prize-winning solution code is assigned to Zindi." Selected submission: public 0.744624874, private 0.735747898 (rank 2). — [repo README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place); [DOCUMENTATION.md](https://raw.githubusercontent.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/main/docs/DOCUMENTATION.md)
- **No Zindi confirmation found:** the repo shows no Zindi verification or prize confirmation, and the document "contains no Zindi code review or rules-compliance statement" from Zindi. — [repo README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)
- **Another edition found the same structure without exploiting order as a month index:** the August-edition repo reconstructs "10,000 profile groups with 4 Train + 3 Test rows each" and uses group-disjoint folds; public 0.7217. — [khalwaniev repo](https://github.com/khalwaniev/financial-stress-prediction)

### Inferences
- The strongest available precedent is favourable: a solution using (a), (b) and (c) together was submitted to Zindi's code review for the same dataset and its author publicly describes it as the 2nd-place finish, with a remark that prize-winning code copyright passes to Zindi. If it had been removed at review, calling the repo "2nd-place" would be odd, but the repo cannot prove the rank was final after review.
- The "one monthly batch of customers" deployment argument is the usability defence for (a), (b) and (c): a lender scoring a monthly batch can compute within-batch statistics and calibrate to a known base rate. This is the framing most likely to satisfy the "inherent value of your solution" test.
- (a) is cheap to drop. Train-only caps cost about 0.00007 on validation by the author's own table, so a conservative team could remove the least defensible part of (a) (global caps over test rows) at negligible cost. The within-snapshot z-scores on test snapshots cannot be dropped without abandoning the approach.
- This is a Beginner Track challenge with repeated monthly editions on the same data. A publicly posted prior-edition solution being reused raises a separate question (code sharing, originality) that these notes did not resolve.

### Gaps
- No Zindi-side confirmation (final leaderboard, winners post, staff reply) that the September 2nd place survived code review. The Zindi competition pages for these editions were not readable without login.
- No 1st- or 3rd-place write-up for any edition was found, so it is unknown whether other winners used the same techniques.
- No discussion-board thread for any edition of this challenge was indexed, so I could not check whether a participant asked Zindi about the row-order index or the 15% calibration.
- The repo shows one commit with no visible date, so whether it was published before or after review completed is unknown.
