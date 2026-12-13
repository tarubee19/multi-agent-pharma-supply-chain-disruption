# Does Collaborative Multi-Agent Coordination Improve Early Prediction of Pharmaceutical Supply-Chain Disruptions Under Partial Observability? A Controlled Synthetic Evaluation

**Status: draft written from executed experiments only. Synthetic data; single learner family; no LLM component; literature review incomplete (see Limitations).**

## Abstract
We ask whether decomposing supplier-disruption forecasting into coordinated specialist agents helps beyond what training for missing information already provides. On the PharmaNet-Disrupt v2 synthetic benchmark (2,000 training networks; horizons 7/14/30/60 days; an untouched 400-network holdout) we compare, with identical information, a centralised LightGBM (clean-trained A and failure-trained A_aug), a clean-trained and a failure-trained single all-information agent (E, E_aug), late fusion (C1, F) and a coordinated architecture of six learned specialists, a feature-emitting Coordinator and a fitted meta-model (D). Five training seeds are evaluated at 100/75/50/25% feed availability with paired network-cluster and seed-aware bootstrap and Holm correction. Under complete information no agent architecture beats the centralised model. When feeds fail, D beats the clean-trained centralised model and the clean-trained single agent by 0.001–0.006 log loss (5/5 seeds), but so does every model trained under the same failures: against the matched failure-trained comparators (A_aug, E_aug), all 32 contrasts (4 availabilities × 4 horizons × 2 comparators) are non-significant after Holm correction, 31 of 32 are statistically equivalent within 0.5% of log loss, and the largest difference is 0.00035. Architecture-level properties (provenance accuracy, deletion faithfulness, failure isolation) are statistically indistinguishable or mixed, with a possible, unreplicated benefit of D under silent corruption of some feeds. The coordinator features do give a small, consistent gain over learned late fusion without them (0.0003–0.0004 log loss). We conclude that, in this synthetic benchmark, the benefit attributed to multi-agent collaboration is explained by training for missing information, and that agent decomposition is best justified by auditability and organisational constraints rather than predictive accuracy.

## 1 Introduction
Early warning of pharmaceutical shortages requires combining weak, delayed and partly contradictory signals held by different parties. Agentic systems for supply chains have been proposed for consensus-seeking in inventory management [jannelli2024agentic], disruption monitoring from news [almahri2026automating], and early-warning localisation from minimally shared information [hao2026detecting]. (We could read these works only through search snippets; we make no claim about their details, and the third reference remains unverified; see §8.) Our question is narrower and controlled: *does coordination among specialists improve calibrated forecasts of future disruption onsets over centralised ML and over simpler agent designs, and under which information conditions?* We do not claim novelty of multi-agent supply-chain work; the contribution is a paired, equal-information evaluation including negative results.

## 2 Benchmark and task
PharmaNet-Disrupt v2 (regenerated; 257/257 content hashes match the recorded manifest) simulates supply networks with hidden supplier health, timestamped signals and alerts (event, publication, ingestion and observation times), delayed and duplicated reports, rumours and cancelled forecasts. The task is P(new disruption onset at node i in (t, t+H] | information observed by t) for H ∈ {7,14,30,60}; nodes already disrupted at t are excluded. Splits: train (2,000 networks), validation (400), test (400), four OOD splits (severe, network, noise, signal), and a new `holdout_iid` (400 networks, fresh seeds, no seed overlap) evaluated once after the design was frozen. Test and OOD splits had been used for reporting in earlier project phases, never for tuning here. Leakage audit: DATA_LEAKAGE_AUDIT.md (deleting all records observed after day 300 leaves earlier features unchanged; hidden columns absent from features).

## 3 Architectures (equal information)
All methods use the same 150 as-of features. Six specialists (weather 6, logistics 17, operations 80, regulatory 13, financial 22, network 12 columns; disjoint and complete) each see only their columns. **A** centralised LightGBM; **A_aug** the same model trained with random specialist-column dropout; **B** each specialist alone; **C1** mean-logit fusion, **C2** logistic stacker, **C3** GBM stacker over specialist outputs; **D** (proposed) specialists produce basic and deep findings (probability, staleness, missing share, evidence count); the Coordinator emits coordination features (corroboration count, logit spread, five rule-based contradictions, staleness, missingness, follow-up queries up to a budget b, availability masks) but never a probability; a fitted GBM meta-model produces the probability; **E** a single agent over all columns with basic/deep views plus global coordination features and the same meta-model family. Specialists and the single agent are fitted with 3-fold network-grouped cross-fitting; meta-models are fitted on out-of-fold findings (with availability augmentation q ∈ {0, .2, .4} for D and A_aug). Validation selects the follow-up budget and calibration (Platt only if it beats raw in CV; raw was kept everywhere) and fixes alert thresholds. An LLM coordinator (F) was not run.

## 4 Statistics
Paired network-cluster bootstrap (B=1000 exact for log loss/Brier; B=100–200 for AUROC/AUPRC), 95% percentile intervals, Holm correction within horizon for the test-split family. Primary metric: log loss.

## 5 Results
**E1 — conventional baselines (test).** Logistic regression reproduces Phase 3 (AUROC .730/.710/.691/.678); LightGBM is best or tied on log loss (.0369/.0664/.1236/.2111); RF, GRU and an untuned XGBoost are no better (XGBoost overfits at H=7).

**E2 — single specialists** are far weaker than the pooled model (AUROC .51–.65 vs .68–.74; weather ≈ chance at long horizons).

**E3–E5 — full information.** Test log loss at H=7/14/30/60: A .0369/.0664/.1236/.2111; E .0370/.0666/.1237/.2113; D .0370/.0666/.1239/.2115; C3 .0371/.0669/.1243/.2119; C2 .0376/.0677/.1256/.2140; C1 .0388/.0693/.1275/.2164. D−A is +0.0001…+0.0004 on test (CI excludes 0 only at H=30, uncorrected; Holm p=.11) and −0.0001…+0.0001 on the holdout (all CIs include 0). D improves on the GBM stacker C3 by 0.0001–0.0005 (Holm p≈.02 at H=14, 30, 60 on test), and D≈E. Thus coordination features help a little *relative to a stacker that lacks them*, but not relative to a centralised model.

**E10/E11 — follow-up and ablations.** Validation log loss decreased monotonically with the follow-up budget; the selected budget was the maximum (6) at every horizon, so bounded communication always cost accuracy (b=0: H=60 AUPRC .147 vs .188). Removing corroboration, contradiction, staleness or missingness features changed test log loss by ≤0.0002.

**E7 — unavailable specialists (Figure 1).** With a fraction q of specialists down per network, clean-trained A and E degrade fastest. D and A_aug are nearly identical: test, q=.25: D−A_aug within ±0.0001 (CIs include 0) at all horizons; q=.5: −0.0004 (H=30), −0.0005 (H=60). Holdout, q=.5: D−A = −0.0020/−0.0033/−0.0036/−0.0073; D−A_aug = −0.0001/−0.0002/−0.0004/−0.0008 (CIs exclude 0 but are tiny).

**E8 — noise, delay, contradictions.** Record dropping, 10–20-day delays and decoy alerts (up to 300% of real leading-alert volume copied to wrong nodes; contradiction flags rose from 6.8% to 11.8%) degraded all architectures almost identically (e.g. H=30 log loss A .1237→.1245, D .1239→.1250).

**E9 — OOD.** Architectures do not differ on any OOD split (H=30 test_ood_severe: A .1993, D .2000, E .1997). Calibration shifts are shared: on severe shifts every model under-predicts (intercept +0.48), and on noisy data slopes fall to .89–.92.

**E12 — early warning (5% alert budget fixed on validation).** About 45% of onsets are warned within 60 days (test: A .452, D .454, E .460; holdout: .445/.439/.460), median lead ≈30 days, ≈0.17–0.18 false alerts per supplier-month; about half of onsets are missed by design of the benchmark. By disruption type, pooled AUROC (H=30) is high for discontinuation (.94) and ≈.81–.83 for regulatory, logistics and quality events but ≈.58 for natural disasters and below .5 for API shortages. The sub-0.5 pooled values are a base-rate/tier-mix artefact: API-tier-matched AUROC is 0.60–0.62 (validation; Section 5.1), not inverse skill, with no architecture differing materially.

### 5.1 Multi-seed validation and the missing-information study (test split, 5 training seeds)
Five independent training seeds (splits, hyperparameters, calibration and the holdout fixed) were evaluated under random persistent failures (0/25/50/75% of specialist-networks unavailable), transient row-level failures and structured failures (weather+logistics, regulatory+financial, operations+network down). Seed SD and network-cluster CIs are reported separately (`results/multiseed/`).

*Demonstrated.* Training for missing information matters: at 50–75% failures the coordinated system (D) beats a clean-trained centralised model by 0.0014–0.0051 log loss in 5/5 seeds (CIs exclude 0; d_z 0.3–0.5), and a clean-trained single all-information agent is equally affected.
*Statistically indistinguishable.* D vs a failure-trained centralised model (≤0.0004 log loss, CIs mostly include 0); D vs missingness-aware learned fusion at 75% failure; D vs a failure-trained single agent (5.2).
*Negative.* Under complete information D is not better than the centralised model (+0.00003…+0.00037 log loss, i.e. marginally worse); a failure-trained centralised model is better than D when weather+logistics are unavailable (≤0.00035).
*Hypothesis only.* Coordination may help for failure patterns, heterogeneity, or provenance needs not represented in this benchmark; untested.
*Limitations.* Five seeds (ten judged not worthwhile, 5.3); failure augmentation covers only persistent q∈{0,.2,.4}; synthetic data only.
Our contribution is therefore a characterisation of the *conditions* under which agent decomposition helps (it does so only relative to models not trained for missingness) rather than evidence of multi-agent superiority.

### 5.2 Matched-training comparison: does decomposition help beyond failure-aware training?
The single all-information agent was re-trained with exactly the failure augmentation used for D and for the centralised model (E_aug: same availability matrices, folds, meta family). All variants use the same splits, scenarios and validation-only calibration; availability 100/75/50/25% is random persistent per-network feed loss with q = 0/.25/.5/.75. Table 1 gives H=30 (all horizons in Appendix A and `results/final/`).

**Table 1 — test log loss at H=30, mean ± SD over 5 seeds (lower is better).**

| Availability | A | A_aug | F | D | E | E_aug |
|---|---|---|---|---|---|---|
| 100% | **0.1236**±.0000 | 0.1237±.0000 | 0.1244±.0001 | 0.1239±.0001 | 0.1237±.0001 | 0.1238±.0000 |
| 75% | 0.1268±.0002 | **0.1257**±.0002 | 0.1261±.0002 | **0.1257**±.0003 | 0.1270±.0002 | **0.1257**±.0002 |
| 50% | 0.1302±.0006 | 0.1279±.0003 | 0.1281±.0004 | **0.1278**±.0004 | 0.1308±.0007 | 0.1279±.0004 |
| 25% | 0.1343±.0005 | 0.1309±.0002 | 0.1309±.0002 | **0.1306**±.0002 | 0.1357±.0008 | 0.1309±.0003 |

*Primary family (Holm over 32 contrasts, two-way seed × network bootstrap).* D − A_aug and D − E_aug: **no contrast is significant after correction** (smallest Holm p = 0.78); 31/32 lie inside an equivalence margin of ±0.5% of log loss (the exception, 100% availability H=7 vs A_aug, is inconclusive). Largest |difference| 0.00035 (A_aug) and 0.00033 (E_aug). At 100% availability D is non-significantly worse (+0.00015…+0.00028 at H=30–60); at 25% availability it is non-significantly better (−0.00025…−0.00035). The margin was chosen by us (exploratory) and CIs are wide relative to it at some cells.
*Reference contrasts (uncorrected).* Failure-aware training is what matters: A_aug−A = −0.0023 and −0.0035, E_aug−E = −0.0029 and −0.0049 at 50% and 25% availability (H=30; 5/5 seeds, CIs exclude 0), and A_aug and E_aug are indistinguishable (|Δ| ≤ 0.0002). D beats the clean-trained A and E by similar margins (−0.0025/−0.0037 and −0.0030/−0.0051) — these are the comparisons that would be misleading if read alone. D beats late fusion F (no coordinator) by 0.0003–0.0004 (5/5 seeds, CIs exclude 0 at 100% and 50%): the coordinator features recover what decomposition otherwise loses, but the monolithic models match D without decomposing.

**Architecture properties, separated from forecasting accuracy** (test, 5 seeds; `results/final/p*_5seeds.csv`; all analysis-only).
| Property | Result | Status |
|---|---|---|
| Predictive performance | D ≈ A_aug ≈ E_aug (above) | statistically indistinguishable (equivalent within 0.5%) |
| Evidence provenance | Credited feed agrees with an author-defined event-type→feed reference in 78.0% (A) / 78.1% (A_aug) / 78.2% (D) of rows alerted by all three; paired D−A_aug +0.001 (seed SD 0.007), D−A +0.002 (0.013) with the identical occlusion definition | indistinguishable |
| Deletion faithfulness | Removing the credited feed lowers the logit by 1.6–1.9 more than removing a random feed for all three (top > random in 99%) | all faithful; none better |
| Corroboration | 74% of D's alerts are supported by ≥ 2 feeds, yet precision falls with corroboration (0.112 for ≥ 2, 0.165 for 1 feed, 0.298 for none) | descriptive only, not a reliability signal here |
| Flagged single-feed outage | Mean log-loss increase 0.0012 (D) vs 0.0013 (A_aug, E_aug) at H=30 | indistinguishable |
| Silent corruption of one feed | Increase in log loss (H=30, raw probabilities): D smaller than A_aug on operations (−0.0006), regulatory (−0.0005), financial (−0.0014; 5/5 seeds), larger on weather (+0.0002), logistics (+0.0003), network (+0.0002); vs E_aug smaller on regulatory and financial (5/5 seeds), mixed elsewhere | mixed, small; one corruption draw and fixed networks, so not tested for network or corruption-draw uncertainty — hypothesis only |
| Operational failure isolation | D has per-feed fault attribution and an availability interface without retraining; not measured as an outcome advantage | engineering property, not demonstrated |

*Definitions.* An initial analysis used native attributions (D: specialist-logit lift; centralised: grouped TreeSHAP) on each architecture's own alert set; these are **not equivalent** (different quantities and different rows). We therefore report the common-row, common-definition (occlusion: the feed whose removal lowers the model's own score most) comparison above. Native-definition agreement was also indistinguishable (D 78.7%, A 79.2%, A_aug 79.0% on common rows). The event-type→feed reference map is an author assumption.

![Figure 3](figures/architecture.png)

### 5.3 How many seeds?
Across 400 paired contrasts, seed variance accounts for a median 16% of total variance at five seeds; ten seeds would narrow CIs by a median 4% and change the "CI excludes 0" status of 9 borderline contrasts (none of the headline contrasts except one fusion comparison at 75% failures, H=14). Cost is ≈45–50 min per additional seed. Network sampling (400 test networks) dominates, so ten seeds are not worthwhile.

## 6 Discussion
Why no coordination gain with complete information? (Hypotheses, not tested here:) the 150 features are already a complete summary for a flexible learner; the specialists' logits are deterministic functions of the same columns, so the Coordinator's corroboration and spread features can be re-derived by a stacker; the rule-based contradictions fire on 7–12% of rows and the generator's decoys carry little forecast-relevant structure. Why did D look good under failures? Because it was trained with failures; once the centralised model or the single all-information agent gets the same augmentation the gap closes to ≤0.0003 log loss (5.2), which isolates training distribution as the active ingredient. A deployment implication: where data owners may not share, train for missingness; the decomposition mainly offers organisational (privacy, data-ownership) rather than predictive benefits, which this study did not measure.

## 7 Limitations
1. *Synthetic benchmark.* Hazards are expert-set; the generator and the features it exposes may favour or penalise decomposition in ways real data would not (API-tier nodes, for instance, have no operational signals by design). No real hospital or manufacturer data; findings are not evidence about real pharmaceutical supply chains.
2. *One learner family and untuned hyper-parameters* (LightGBM for all methods, shared settings); other learners, tuned specialists or end-to-end learned agents may change the gap.
3. *Failure model.* Training augmentation is persistent per-network failure with q ∈ {0, .2, .4}; q = .75, row-level and structured failures are shifted conditions for every failure-trained model. Corruption/delay/decoy experiments used one corruption draw per feed.
4. *Seeds and sample.* Five training seeds (ten judged not worthwhile; network sampling over 400 test networks dominates uncertainty); the equivalence margin (0.5%) is our choice; property analyses P1–P3 are single-horizon (H=30).
5. *Reference map for provenance* is an author assumption; corroboration was measured only for D.
6. *Splits.* The test and OOD splits were used repeatedly for analysis (design choices were made on validation only); the final holdout was evaluated once with the design frozen and not reused in Phase 2–3.
7. *Not run.* E6 (LLM coordinator; no demonstrated headroom — RESEARCH_DECISIONS D17/D21), E13 (operational simulation), extra agents, latency/cost measurements.
8. *Literature.* Original-source verification incomplete (hosts blocked); novelty not established.
9. *API-shortage prediction* is weak (tier-matched AUROC 0.60–0.62, validation) and is a benchmark-observability limit rather than a model failure.

## 8 Related work (incomplete)
The literature review (docs/literature_review.md, paper/references.bib) is evidence-tiered, but original-source verification (DOI, publication status, methods, datasets) could not be completed because arXiv, DOI and Crossref hosts were unreachable from our environment. Closest precedents are federated/collective supply-chain risk prediction (Zheng, Kong and Brintrup, 2023, DOI 10.1080/00207543.2022.2164628) and multi-agent shortage simulation; novelty of our question is therefore *not established* and no novelty claim is made. The contribution is a controlled negative/conditional result: decomposition helps only relative to models not trained for missingness.

## 9 Reproducibility
Commands, seeds (learner seed 0; availability seeds 1000–1002), dataset hashes and the leakage audit are in `research/pharma_mas_forecasting/` (IMPLEMENTATION_STATUS.md, EXPERIMENT_LOG.md, data/reports/dataset_verification.json). Raw per-row predictions are regenerated locally by the scripts (not committed due to size).

![Figure 1](figures/e7_availability.png)
![Figure 2](figures/clean_comparison.png)

## Appendix A — consolidated results (all architectures, horizons and availability levels)
Test split, mean ± SD over 5 training seeds of log loss (lower is better). Bold = within 0.00005 of the cell minimum.

| Avail. | H | A | A_aug | C1 | F | D | E | E_aug |
|---|---|---|---|---|---|---|---|---|
| 100% | 7 | 0.0369 ±0.0000 | **0.0369** ±0.0000 | 0.0388 ±0.0000 | 0.0370 ±0.0000 | 0.0370 ±0.0000 | 0.0370 ±0.0000 | 0.0370 ±0.0000 |
| 100% | 14 | **0.0664** ±0.0000 | **0.0664** ±0.0000 | 0.0692 ±0.0000 | 0.0668 ±0.0001 | 0.0666 ±0.0000 | 0.0665 ±0.0000 | 0.0665 ±0.0000 |
| 100% | 30 | **0.1236** ±0.0000 | 0.1237 ±0.0000 | 0.1275 ±0.0000 | 0.1244 ±0.0001 | 0.1239 ±0.0001 | 0.1237 ±0.0001 | 0.1238 ±0.0000 |
| 100% | 60 | **0.2111** ±0.0001 | 0.2112 ±0.0001 | 0.2164 ±0.0000 | 0.2119 ±0.0001 | 0.2115 ±0.0001 | 0.2112 ±0.0001 | 0.2113 ±0.0001 |
| 75% | 7 | 0.0386 ±0.0001 | **0.0380** ±0.0001 | 0.0393 ±0.0001 | 0.0381 ±0.0001 | 0.0380 ±0.0001 | 0.0387 ±0.0001 | 0.0381 ±0.0001 |
| 75% | 14 | 0.0688 ±0.0002 | **0.0680** ±0.0002 | 0.0698 ±0.0001 | 0.0682 ±0.0002 | **0.0680** ±0.0002 | 0.0689 ±0.0002 | **0.0680** ±0.0002 |
| 75% | 30 | 0.1268 ±0.0002 | **0.1257** ±0.0002 | 0.1281 ±0.0002 | 0.1261 ±0.0002 | **0.1257** ±0.0003 | 0.1270 ±0.0002 | **0.1257** ±0.0002 |
| 75% | 60 | 0.2159 ±0.0003 | **0.2139** ±0.0003 | 0.2172 ±0.0003 | 0.2143 ±0.0003 | **0.2139** ±0.0003 | 0.2161 ±0.0004 | 0.2140 ±0.0003 |
| 50% | 7 | 0.0405 ±0.0003 | **0.0391** ±0.0002 | 0.0406 ±0.0002 | 0.0392 ±0.0002 | **0.0391** ±0.0002 | 0.0405 ±0.0004 | 0.0392 ±0.0002 |
| 50% | 14 | 0.0715 ±0.0005 | 0.0696 ±0.0002 | 0.0711 ±0.0002 | 0.0697 ±0.0002 | **0.0695** ±0.0002 | 0.0716 ±0.0006 | 0.0696 ±0.0002 |
| 50% | 30 | 0.1302 ±0.0006 | 0.1279 ±0.0003 | 0.1294 ±0.0004 | 0.1281 ±0.0004 | **0.1278** ±0.0004 | 0.1308 ±0.0007 | 0.1279 ±0.0004 |
| 50% | 60 | 0.2209 ±0.0011 | 0.2171 ±0.0006 | 0.2189 ±0.0005 | 0.2173 ±0.0005 | **0.2169** ±0.0006 | 0.2213 ±0.0012 | 0.2172 ±0.0005 |
| 25% | 7 | 0.0424 ±0.0003 | **0.0403** ±0.0001 | 0.0428 ±0.0003 | **0.0403** ±0.0001 | **0.0403** ±0.0001 | 0.0424 ±0.0005 | 0.0404 ±0.0001 |
| 25% | 14 | 0.0745 ±0.0006 | 0.0715 ±0.0001 | 0.0734 ±0.0003 | 0.0715 ±0.0001 | **0.0714** ±0.0001 | 0.0748 ±0.0005 | 0.0715 ±0.0001 |
| 25% | 30 | 0.1343 ±0.0005 | 0.1309 ±0.0002 | 0.1322 ±0.0005 | 0.1309 ±0.0002 | **0.1306** ±0.0002 | 0.1357 ±0.0008 | 0.1309 ±0.0003 |
| 25% | 60 | 0.2265 ±0.0009 | 0.2217 ±0.0005 | 0.2229 ±0.0008 | 0.2217 ±0.0004 | **0.2214** ±0.0005 | 0.2279 ±0.0006 | 0.2217 ±0.0006 |

A = clean-trained centralised, A_aug = failure-trained centralised, C1 = mean-logit fusion, F = missingness-aware learned fusion, D = coordinated, E = clean-trained single agent, E_aug = failure-trained single agent. AUROC/AUPRC/Brier and all paired contrasts: `results/final/consolidated_results.csv`, `paired_contrasts.csv`.
