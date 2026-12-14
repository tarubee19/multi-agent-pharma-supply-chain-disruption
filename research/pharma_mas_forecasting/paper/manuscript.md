# Does Collaborative Multi-Agent Coordination Improve Early Prediction of Pharmaceutical Supply-Chain Disruptions Under Partial Observability? A Controlled Synthetic Evaluation

**Status: draft written from executed experiments only. Synthetic data; single learner family; no LLM component; literature review incomplete (see Limitations).**

## Abstract
We ask when decomposing pharmaceutical supplier-disruption forecasting into coordinated specialist agents provides predictive value over failure-aware centralised learning under partial observability. With identical information we compare centralised LightGBM (clean A, failure-trained A_aug), clean and failure-trained single all-information agents (E, E_aug), late fusion (C1, F) and a coordinated design of six specialists, a feature-emitting Coordinator and a fitted meta-model (D), on two independently implemented synthetic generators (PharmaNet-Disrupt v2, "G1"; a structurally different second generator, "G2"), at 100/75/50/25% feed availability and horizons 7/14/30/60 days, with network- and seed-level uncertainty, Holm correction and bootstrap TOST equivalence tests against a margin fixed from validation data. Results: (i) Against clean-trained comparators D wins by 0.001-0.006 log loss when feeds fail (G1) and 0.009 (G2), but every failure-trained model wins by the same amount. (ii) Against matched failure-trained comparators, G1 (5 seeds): 0/32 primary contrasts significant, 32/32 equivalent at the prespecified margin; G2 retrained (3 seeds): 0 superior, 28/32 equivalent, 4/32 "D slightly worse", all below the margin. (iii) A second model family (GRU, one seed, untuned) cannot answer the question: its failure-trained centralised baselines are under-optimised under the fixed budget, so D's apparent advantage there is confounded. (iv) Operational properties (provenance, faithfulness, isolation) are indistinguishable; under silent corruption of some feeds D loses slightly less in pooled damage (about 0.0003 log loss, far below the margin; better for four feeds, about equal for network, worse for weather). (v) Per disruption type, sensitivity differences are of mixed sign and not consistent between generators. Frozen G1 models do not transfer to G2 (AUROC about 0.52-0.56), which we report as distribution shift, not as an architectural result. We conclude that in these synthetic settings the predictive benefit attributed to multi-agent collaboration is explained by training for missing information; decomposition is better justified by auditability and organisational constraints than by accuracy. Synthetic data only; no real-world or hospital claims; literature verification incomplete, no novelty claim.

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

### 5.4 Equivalence testing and the practical margin
**Margin (D26, frozen before the final analysis; `results/final/margin.json`).** delta_H is the log-loss change that corresponds to 1 percentage point of sensitivity at a 5% alert rate, estimated on G1 *validation* data from the exchange rate between A and A_aug at availability 75/50/25% over 5 seeds: H7 0.00064, H14 0.00135, H30 0.00179, H60 0.00316. Operational justification: the margin says "a log-loss difference smaller than what one extra point of sensitivity at a fixed alert budget would buy is not worth an architecture change". It is specific to this benchmark, alert rate and metric, is not universally valid, and was written after test contrasts from Phase 3 had been seen (disclosed). Sensitivity analyses at half the margin and at 0.5% of log loss are in `results/final/paired_contrasts.csv`. Verdict vocabulary: *superior/inferior* (Holm-corrected two-sided test excludes 0), *equivalent* (bootstrap TOST, both one-sided p < .05 within +-delta), *non-inferior only*, *inconclusive*; a significant difference smaller than delta is flagged "practically negligible".

G1, 5 seeds, primary family (D vs A_aug and D vs E_aug, 4 availabilities x 4 horizons, Holm over 32): 0 significant, 32/32 equivalent at delta, 32/32 at half delta, 31-32/32 at 0.5% of log loss; maximum |difference| 0.00035.

### 5.5 Silent-corruption replication (5 seeds, 2 draws per seed)
Six feeds x five corruptions (shuffle 50%/100%, noise 1sd/2sd, stuck at validation median), H = 30 and 60, 40% network subsamples, raw probabilities. Damage = log-loss increase relative to uncorrupted. D damage minus A_aug damage, pooled over feeds: -0.00034 (network CI [-0.00039, -0.00029]); versus E_aug -0.00017; H60 -0.00034/-0.00013. By feed (H30, vs A_aug/E_aug): financial -0.00067/-0.00049, logistics -0.00069/-0.00032, operations -0.00052/-0.00021, regulatory -0.00035/-0.00024, network about 0, weather +0.00021/+0.00021 (D worse). All "D better" cells are well below delta (practically negligible). The network CI excludes seed variance; seed SD is reported alongside. The earlier single-draw result partly replicates in sign but the logistics effect flipped, so we treat corruption robustness as a small, feed-dependent effect, not a property of decomposition per se.

### 5.6 Second generator (G2)
G2 is a separate implementation (preferential-attachment sourcing graphs of 5-14 nodes, graph-dependent hazards, precursor-scheduled events with lognormal lead and silent events, OU latent factors, regional shocks, heavy-tailed noise, node-specific reporting cadence, API nodes with partial operations signals) emitting the same 150-column schema. Base hazards were set once for about 5% onset at H=30 without reference to any architecture. Splits: 1000 train, 200 validation, 400 test networks.

*Frozen G1 -> G2 transfer* (G1 bundles and calibrators, G2 test, 5 seeds): AUROC about 0.52-0.56 (about 0.70 in-distribution) and log loss worse than the constant base rate (H30 about 0.22 vs 0.1957). Differences among architectures are dominated by calibration drift. This is a distribution-shift result and says nothing about architecture; it is not used in the comparison.

*Retrained within G2* (same protocol, budgets and metrics, 3 seeds, test only for reporting): H30 log loss at 100/75/50/25%: A .1763/.1840/.1932/.2044; A_aug .1765/.1802/.1844/.1894; E_aug .1763/.1801/.1844/.1894; D .1770/.1804/.1843/.1892; F .1774/.1806/.1844/.1891. Primary family: D vs A_aug 15 equivalent + 1 "worse, practically negligible"; D vs E_aug 13 equivalent + 3 such (all at H and availability combinations in `results/final/g2_retrain_contrasts.csv`); none superior. D is slightly worse than A_aug/E_aug with all feeds up (+0.0005 to +0.0007 at H30, CI excludes 0, below delta) and equivalent when feeds fail. Failure-aware training gains are larger than in G1 (A_aug - A = -0.0088 at 50%). D - F = -0.0004 at 100%, about 0 at 50%. The G1 conclusion therefore reproduces on G2.

### 5.7 Second model family (GRU, one seed)
GRU over four biweekly snapshots, fixed untuned hyperparameters (hidden 48, lr 2e-3, 6 epochs on random 50% rows each), same GBM meta family, protocol and margin; G1 splits; seed 0 only (no seed-level uncertainty). H30 log loss at 100/75/50/25%: A .1257/.1283/.1317/.1386; A_aug .1304/.1319/.1334/.1344; E .1242/.1266/.1289/.1321; E_aug .1267/.1284/.1300/.1330; D .1243/.1263/.1280/.1307. D is formally "superior" to A_aug and E_aug in 32/32 contrasts, but this is not evidence for decomposition: failure-trained centralised GRUs are worse than their clean versions at full availability (A_aug - A +0.0047, E_aug - E +0.0025), i.e. under the fixed epoch budget the 3x augmented training set leaves these baselines under-optimised. Against the clean E, D is equivalent at 100% (+0.00007) and better by 0.0010 at 50% and 0.0014 at 25%, below delta(H30). The fair test (validation-selected training budget for A_aug/E_aug) was not run. Inconclusive for the architectural question; informative about sensitivity to training budget. Cost: GBM about 45-50 min per seed; GRU agents about 190 s, central GRUs about 30 s, meta stages hours under CPU contention; the GRU has far more parameters than the per-feed-group LightGBMs and no tuning was done for either family.

### 5.8 Disruption type (exploratory)
Sensitivity at 5% alert rate, H30, D minus A_aug/E_aug, network bootstrap, uncorrected. G1 (3 seeds): D higher for discontinuation at 50% availability (+4.6 pp vs A_aug) and lower for regulatory/quality at 100% (-1.3 to -1.9 pp). G2 (3 seeds): D higher for natural disasters (+1.8 to +3.2 pp), API shortage at 50% (+1.0 pp), lower for quality (-1.5 to -1.7 pp at 100%) and regulatory (-1.1 pp). Signs are mixed and only quality/regulatory-at-100% (D lower) is consistent across generators. No type-specific superiority claim is supported.

### 5.9 Summary of evidence by category
| Question | G1 (GBM, 5 seeds) | G2 (GBM, 3 seeds) | GRU (1 seed) |
|---|---|---|---|
| D vs A_aug/E_aug, statistical significance (Holm) | 0/32 | 0 superior; 4/32 D worse | D "superior" 32/32 (confounded) |
| Formal equivalence at frozen margin | 32/32 | 28/32 | n/a (not equivalent; baseline under-optimised) |
| Practically meaningful difference | none | none | not interpretable |
| Failure-aware training vs clean (50%, H30) | -0.0023 to -0.0035 | -0.0088 | wrong sign at 100%, small at 50% |
| D vs F (coordinator features) | -0.0003 to -0.0004 | -0.0004 at 100%, about 0 at 50% | -0.0002 |
| Inconclusive | -- | -- | architectural question |

## 6 Discussion
Why no coordination gain with complete information? (Hypotheses, not tested here:) the 150 features are already a complete summary for a flexible learner; the specialists' logits are deterministic functions of the same columns, so the Coordinator's corroboration and spread features can be re-derived by a stacker; the rule-based contradictions fire on 7–12% of rows and the generator's decoys carry little forecast-relevant structure. Why did D look good under failures? Because it was trained with failures; once the centralised model or the single all-information agent gets the same augmentation the gap closes to ≤0.0003 log loss (5.2), which isolates training distribution as the active ingredient. A deployment implication: where data owners may not share, train for missingness; the decomposition mainly offers organisational (privacy, data-ownership) rather than predictive benefits, which this study did not measure.

## 7 Limitations
0. *Generalisation.* Two synthetic generators written by the same authors share the 150-column schema and the specialist partition; agreement between them is weaker evidence than agreement with real data. Frozen G1 models do not transfer to G2.
1. *Synthetic benchmark.* Hazards are expert-set; the generator and the features it exposes may favour or penalise decomposition in ways real data would not (API-tier nodes, for instance, have no operational signals by design). No real hospital or manufacturer data; findings are not evidence about real pharmaceutical supply chains.
2. *Model families.* LightGBM with shared untuned settings for the main comparison; the one-seed GRU comparison is confounded by under-optimised failure-trained centralised baselines (no validation-selected budget). Tuned or end-to-end learned agents may change the gap.
3. *Failure model.* Training augmentation is persistent per-network failure with q ∈ {0, .2, .4}; q = .75, row-level and structured failures are shifted conditions for every failure-trained model. Corruption replication used 2 draws per seed, 40% network subsamples and H30/60 only.
4. *Seeds and sample.* Five G1 seeds, three G2 seeds, one GRU seed; the equivalence margin is derived from G1 validation, is specific to this benchmark, alert rate and metric, and was fixed after Phase 3 test contrasts had been seen; property analyses P1–P3 are single-horizon (H=30).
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
