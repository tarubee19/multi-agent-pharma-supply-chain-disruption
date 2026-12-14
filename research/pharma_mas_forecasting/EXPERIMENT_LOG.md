# Experiment log

## E1 — centralised ML baselines (run 2026-12-13, `experiments/baselines/e1_centralised.py`)
Train 2000 networks (biweekly rows), calibration chosen on val (raw kept for every model/horizon), reported on `test` (400 networks), model seed 0.
Output: `results/baselines/e1_metrics.csv` (all splits incl. OOD; per-row predictions kept locally in `data/cache/e1_preds.joblib`, not committed).

Test log loss / AUROC (H=7,14,30,60):
| model | log loss | AUROC |
|---|---|---|
| LightGBM | .0369 .0664 .1236 .2111 | .737 .715 .698 .684 |
| Logistic | .0371 .0669 .1243 .2120 | .730 .710 .691 .678 |
| Random forest | .0376 .0675 .1253 .2139 | .722 .706 .693 .679 |
| XGBoost (untuned) | .0392 .0684 .1239 .2113 | .692 .695 .695 .683 |
| GRU (4 biweekly snapshots) | .0378 .0680 .1263 .2154 | .719 .702 .683 .668 |

Reading: logistic AUROC matches the published Phase 3 numbers (0.731/0.711/0.691/0.678), so the pipeline is reproduced. LightGBM is
the strongest centralised model on log loss at all horizons; the GRU adds nothing over snapshot features. XGBoost was not tuned and
overfits badly at H=7 (AUPRC 0.034): treat it as a weak baseline, not as evidence about XGBoost. No paired CIs yet for E1.
Caveat: `test` was used in earlier phases for other models; no choice here was made on it.

## E2–E5, E10, E11 (clean data, all specialists available) — `e2_e5_evaluate.py`, `results/architectures/arch_metrics.csv`
Test log loss (H=7/14/30/60): A .0369/.0664/.1236/.2111; E (single agent) .0370/.0666/.1237/.2113; D (coordinated, b*=6 at every horizon)
.0370/.0666/.1239/.2115; C3 GBM stacker .0371/.0669/.1243/.2119; C2 logistic stacker .0376/.0677/.1256/.2140; C1 mean-logit .0388/.0693/.1275/.2164.
Single specialists (B) are all much worse than A (AUROC 0.51–0.65 vs 0.68–0.74); weather alone is near chance at long horizons.
**Reading:** with full information, no agent architecture beats the centralised model. D ≈ E ≈ A; D is ahead of plain late fusion only by 0.0001–0.0004.
Follow-up budget: validation log loss improved monotonically with budget; selected b*=6 (consult every specialist in depth) at every horizon, i.e. the bounded
budget never paid for itself on accuracy (b=0 is clearly worse: e.g. H=60 AUPRC .147 vs .188). Coordinator function ablations (no corroboration / contradiction /
staleness / missing) change log loss by ≤0.0002 – none matters materially; removing follow-up (=b0) is the only ablation with a visible cost.

## E7 availability (specialists down per network, persistent; q = 0,.1,.25,.5; 3 availability seeds) — `e7_e12_robustness.py`, `e7_paired.py`
Paired network-bootstrap (seed-0 pattern; `results/statistical_analysis/e7_paired.csv`; negative = first better; no multiple-comparison correction applied here):
* D vs A (clean-trained centralised): significantly better at every H for q=.25 and .5 (e.g. q=.5, H=60: −0.0055 [−0.0074,−0.0039]).
* **A_aug (centralised model trained with the same dropout augmentation) closes the gap**: D − A_aug ≈ 0 (q=.25 all H CIs include 0; q=.5: −0.0004 at H=30, −0.0005 at H=60 with CIs barely excluding 0).
* D vs D_clean_trained: availability-aware training matters (q=.5, H=60: −0.0085). E (single agent, clean-trained) degrades like A.
* D vs C3 (no coordination features): small, mostly significant gains (−0.0002…−0.0005).
**Reading:** the robustness comes from *training for failures*, not from the agent decomposition; coordination features add a small extra.

## E8 noisy / delayed / dropped signals — `results/robustness/e8_perturbation.csv`
Dropping records, delaying observations and their combination degrade all architectures almost equally (A ≈ D ≈ E to 4 decimals). The decoy injection (10%/30% of leading
alerts copied to wrong nodes) had **no measurable effect** (contradiction-flag rate 6.8% → 7.4%): that perturbation was too weak to test contradiction handling; a stronger one is needed before any claim.

## E8b strong decoys (100% / 300% extra misattributed leading alerts) — `e8b_strong_decoys.py`
Contradiction-flag rate rises 6.8% → 8.6% → 11.8%, but forecast quality barely changes for any model (H=30 log loss A .1237→.1245, D .1239→.1250, E .1237→.1244): D is not
more robust than A or E to this contradictory-evidence stress; the Coordinator's contradiction detection has no measurable forecasting benefit in this benchmark.

## E12 early warning, test, 5% alert budget frozen on validation — `e12_early_warning.py`, `results/early_warning/e12_test.csv`
60-day window (1,499 onsets): event recall A .452, D .454, E .460, C3 .440, C1 .366; median lead 29–34 d; warning precision ≈ .22; ≈0.17 false alerts per supplier-month.
30-day window (1,576 onsets): recall A .400, D .386, E .398; median lead 18 d. No architecture warns materially more events than the centralised model.
About 55% of onsets are missed at this budget (unwarnable by design; Phase 2 reported 63% unwarnable at H=30).

## FINAL HOLDOUT (`holdout_iid`, 400 fresh networks; evaluated once, design frozen) — `final_holdout.py`
Log loss H=7/14/30/60 (full availability): A .0393/.0696/.1288/.2183; D .0392/.0696/.1289/.2182; E .0394/.0698/.1290/.2185; C3 .0394/.0699/.1290/.2185; C1 .0410/.0725/.1326/.2233.
Paired D−A (full): +0.00003…−0.00012, all CIs include 0. D−C3: −0.0001…−0.0003 (significant at H=7,14,60 without correction). D−E: CIs include 0 at H=14,30,60.
Availability q=0.5 (one seed): D − A = −0.0020/−0.0033/−0.0036/−0.0073 (all CIs exclude 0); D − A_aug = −0.0001/−0.0002/−0.0004/−0.0008 (CIs exclude 0, tiny); A_aug − A = −0.0019…−0.0065.
Early warning (5% budget from validation): recall at 60 d: A .445, D .439, E .460, C3 .451; median lead 31–32 d.
The holdout reproduces the test-split conclusions: no advantage with complete information; large benefit of failure-aware training; negligible residual benefit of the agent decomposition.

## Test-split paired statistics (Holm within horizon, `results/statistical_analysis/paired_test.csv`)
D − A log loss: +0.00007/+0.00016/+0.00032/+0.00036 (H=7..60; CIs include 0 except H=30 [0.00006, 0.00056], Holm p=0.108). D − C3: −0.00007/−0.00026/−0.00037/−0.00047 (Holm p=.97/.018/.018/.024). D − E: CIs include 0.
OOD (H=30 log loss, A/D/E): ood_network .1320/.1325/.1323; ood_noise .1386/.1387/.1385; ood_severe .1993/.2000/.1997; ood_signal .1210/.1209/.1209. Calibration is identical across architectures
(severe: intercept +0.48 for all — probabilities too low, as in Phase 3; noise slope .89–.92). Coordination does not repair OOD miscalibration.
Per disruption type (H=30 AUROC, pooled over tiers): discontinuation .94–.95, regulatory .83, logistics .81–.82, quality .81, natural disaster .58–.59, API shortage .33–.36 (below 0.5
because API-maker nodes have lower base rates and API-shortage positives are all API nodes: a pooled-tier artefact, not within-tier skill; no architecture differs materially).

## Original MAPSC regression suite (`python -m pytest -q tests`, repo root, after our work)
Result: **154 passed, 6 skipped, 1 failed** (200 s). The failure, `tests/test_v2_impact.py::test_impact_split_contamination`, is a `FileNotFoundError` for the gitignored
Phase 4 cache `cache/v2p4/train.parquet`, which a fresh checkout does not contain (it is generated by Phase 4 scripts we did not run). Phase 3 caches (`cache/v2p3/`) were supplied from our
identical val/test tables to let the other tests run. `git diff HEAD -- mapsc tests experiments docs results figures` is empty, so no original file changed; the failure is an environment
prerequisite, not a regression, but it was NOT verified by regenerating that cache, so the original suite is not shown fully green.

## Task 4 — API-shortage investigation (validation split only; `experiments/ablations/api_shortage_investigation.py`, `results/ablations/api_*.csv|json`)
1. **The "below chance" figure is a pooling artefact.** API-shortage positives sit on API-maker nodes, whose onset base rate is ~2.4× lower than manufacturers' (H=30: 1.9% vs 4.5%; H=7 0.44% vs 1.06%).
   Pooled AUROC (positives vs all negatives) = 0.34–0.37; **tier-matched AUROC (vs other API-tier negatives) = 0.60–0.62 at every horizon** (LightGBM, val). The same artefact depresses natural-disaster
   (pooled .55–.59 vs tier-matched .76–.77 when positives are API nodes). Our earlier statement "below chance" described pooled numbers and must not be read as inverse skill.
2. **Labels are consistent:** all 371 API-shortage onsets in val hit API nodes only (hit_nodes = the API maker); no manufacturer onset is attributed to an API shortage (impact reaches manufacturers through physics, by design).
   Durations are comparable (median 132 d vs 122 d for quality failures). No label error found.
3. **Signal availability (benchmark design):** API nodes have *no* operational signals (OTIF, lead-time deviation, fulfilment CV, responsiveness, utilisation) and no payment-stress feed; they have quality reports (99% of rows have ≥1 by day t, but 35% of monthly reports missing) and credit scores; there is no dedicated leading-alert type for API shortages (only after-onset `api_constraint`/`api_shortage` reports).
4. **Single-feature strength is not lower for API shortage**: best single-feature |AUROC−.5| = 0.079 (trade-risk index; credit score .066; deviations .041) vs 0.077 for quality failures on manufacturers. The weakness is the lack of *many diverse* leading indicators, not an absence of signal.
5. **Oracle on the hidden hazard (analysis only):** for API-shortage-vs-rest on API nodes, oracle AUROC .76–.81 vs model .60–.61 (a ~0.15–0.20 gap); for all onsets on manufacturer nodes oracle .68–.70 vs model .64–.69 (nearly closed).
   The generator gives the unobserved factor U weight 0.65 in the API hazard (a documented design choice), so part of the oracle gap is unobservable by construction.
**Conclusion:** (a) no inverse skill; (b) a real but moderate predictive limitation on API nodes, (c) driven mainly by benchmark observability design (missing operational/leading signals + hidden factor) rather than a modelling failure; whether real API-maker visibility is this poor is an empirical question outside this study.

## Task 2/3 — Multi-seed validation and missing-information study (TEST split only; holdout untouched; `experiments/ablations/multiseed_{eval,aggregate}.py`, `results/multiseed/`)
Design: 5 independent training seeds (0–4; 10 not run — ~25 min/seed, deferred). Seed changes: GBM/LightGBM seeds, 3-fold network→fold assignment (seed 0 = original GroupKFold), availability-augmentation seeds. Splits, hyperparameters, budget selection (b*=6 at all horizons, all seeds), calibrators and the evaluation data are fixed; calibration/threshold fitting on validation only. Seed-SD (training randomness) is reported separately from the paired network-cluster bootstrap CI; "two-way" resamples networks and seeds jointly. Differences are log-loss (negative = first-named better). Effect size d_z = mean paired diff / SD of per-network diffs.
Variant mapping to the task's A–F: A = centralised complete-trained (A); B = centralised failure-trained (A_aug); C = independent specialists (C1_mean); D = coordinated; E = single all-information agent (trained on clean-ish meta data; **no failure-augmented E was implemented — limitation**); F = missingness-aware learned fusion (C3_gbm).
Results (H=7/14/30/60; seed SD ≈ 0.00003–0.0010, always ≤ the diff scale only for the large effects):
* **Complete information (q=0):** D−A = +0.00003/+0.00014/+0.00029/+0.00037 (D slightly *worse*; two-way CI excludes 0 only at H=30,60, 0 of 5 seeds negative at H≥14); D−A_aug +0.0001–+0.0003 (worse, CI includes 0 at H=7,30(−.00002),60); D−C3 −0.00008…−0.00043 (D better in 5/5 seeds, CI excludes 0 — tiny). d_z ≤ 0.13 (D−A), ≤ 0.28 (D−C3). **No multi-agent superiority under complete information; if anything a negligible deficit.**
* **Random persistent failures q=0.50/0.75:** D beats clean-trained A by −0.0014…−0.0040 (q=.5) and −0.0021…−0.0051 (q=.75) log loss, 5/5 seeds, CI far from 0, d_z 0.3–0.47 (large relative to other effects). Same for E (clean-trained single agent). 
* **D vs failure-trained centralised A_aug:** q=.5 diff −0.00002/−0.00005/−0.00014/−0.00022 (two-way CIs include 0 at H=7,14,30 and 60: [−.00057,+.00011]); q=.75 −0.00001/−0.00011/−0.00027/−0.00035 (all CIs include 0 or touch it). Not distinguishable from failure-aware training; point estimates favour D by ≤ ~0.3% of log loss.
* **D vs F (C3_gbm, missingness-aware fusion):** D better by 0.00001–0.0006 at q ≤ .5 (CI excludes 0 mostly), indistinguishable at q=.75 (H=7 −0.00001, others CI touches 0).
* **Structured failures:** external (weather+logistics) down: D beats A (−0.0008…−0.0012, CI excludes 0 for H≤30, H=60 includes 0) but A_aug beats D by 0.00007–0.00035 (CI excludes 0 for H≥14: failure-trained centralised model is *better*); compliance (reg+fin) down and internal (ops+net) down: D≈A_aug (CIs include 0). Row-iid transient failures q=.5: D−A_aug −0.00004…−0.00026 (CI includes 0 except H=30 [−.00037,−.00001]); D ≫ E.
* AUROC at q=.5 H=30 (mean of 5 seeds): A .629, A_aug .664, C1 .661, F .663, D .664, E .621; at q=0: A .697, D .693.
**Conclusion on the missing-information hypothesis:** robustness to missing information is obtained by *training for missingness*; the coordinator/decomposition adds at most a very small, mostly statistically indistinguishable gain beyond a failure-trained centralised model (≤0.0004 log loss, ≤0.3%), and is slightly worse under complete data and under external-pair failure. The practical advantage of the agent system is architectural (explicit per-specialist provenance, graceful degradation without re-training per failure pattern), not predictive. Caveat: augmentation used persistent per-network q∈{0,.2,.4} only; q=.75, row-iid and structured failures are shifted conditions for every failure-trained model; A_aug and D share the same augmentation family (a fair comparison), E was not augmented.

## Phase 3 / limitation 6 — original test-suite failure RESOLVED
Cause: `tests/test_v2_impact.py::test_impact_split_contamination` reads gitignored `cache/v2p4/{train,val,test}.parquet`, which are derived caches not present in a fresh container (only `val` existed). Fix (no code or data change): regenerated the missing caches with the project's own `mapsc.forecast.impact_dataset.build_impact_table` (test 13,149 rows/1,656 onsets, train 68,759 rows/8,740 onsets) from the verified-by-hash `data_v2/`. Result: **full suite (original `tests/` + `research/pharma_mas_forecasting/tests/`): 166 passed, 5 skipped, 0 failed** (355 s). The 5 skips are the original suite's own conditional skips. `cache/` is gitignored; regenerating requires `data_v2/` (see README).

## Phase 3 / limitations 1–2 — failure-trained single agent (E_aug) and three-architecture comparison (test split, 5 seeds; holdout untouched)
`experiments/architectures/train_e_aug.py`, `experiments/ablations/multiseed_eval_eaug.py`, `results/multiseed/eaug_seed*.joblib`, `three_architecture_availability.csv`.
Protocol identical to D and A_aug: same persistent per-network availability matrices (q∈{0,.2,.4}, seeds 100+k+1000·SEED), masked column groups (NaN; tier/region→UNK), same 3-fold network-grouped OOF assignment, same GBM meta family; the single agent's base models are trained on the masked stack. Same evaluation scenarios, validation-only calibration. Availability 100/75/50/25% = q 0/.25/.5/.75.
Mean over 5 seeds, H=30 log loss (seed SD): 100%: A_aug .12373 (.00005), D .12393 (.00005), E_aug .12378 (.00005); 75%: .12571 / .12575 / .12572; 50%: .12789 (.00029) / .12776 (.00043) / .12788 (.00036); 25%: .13089 / .13062 / .13087. (Clean-trained E: .12373/.12703/.13079/.13574.)
* **E_aug ≈ A_aug** everywhere (|diff| ≤ 0.00014, all two-way CIs include 0): the single failure-trained agent is the centralised failure-aware model.
* **E_aug vs E (clean-trained):** −0.0013 to −0.0062 log loss at 75–25% availability (5/5 seeds, CIs exclude 0) — the whole robustness gain of the single agent comes from failure-aware training.
* **D vs E_aug** (neg = D better): 100%: +0.00015/+0.00017 (H=30/60; D slightly worse; CI includes 0); 75%: ≈0; 50%: −0.00005…−0.00032 (H=60 CI [−.00064,−.00001]); 25%: −0.00010…−0.00033 (H=30 CI [−.00047,−.00004]; H=60 includes 0). Row-iid, compliance and internal failures: CIs include 0 at H≥30. External-feed failure: E_aug better than D by 0.00015–0.0002 (H=30 CI [.00001,.00039]).
**Conclusion:** with matched training, the coordinated architecture's maximum advantage over a single failure-trained model is ≈0.0003 log loss (≈0.25%), reached only at ≥50% failures and mostly within CI; it is slightly worse with complete information or external-feed loss. No evidence that decomposition improves accuracy beyond failure-aware training.

## Phase 3 / limitation 3 — provenance, coverage, failure isolation (`experiments/ablations/mas_properties.py`, seed 0, test; `results/ablations/mas_p*.csv`; `results/multiseed/single_feed_outage_damage.csv`)
Analysis-only; reference map event type→specialist (natural_disaster→weather, logistics_disruption→logistics, quality_failure→operations, regulatory_action→regulatory, discontinuation→financial, api_shortage→network) is MY ASSUMPTION about which feed carries leading signals, not a simulator fact.
* **P1 provenance fidelity** (alerted rows with true onset ≤30 d): top-credited specialist agrees with the reference in 73.6% (D, native lift) vs 74.4% (A, post-hoc TreeSHAP grouped by specialist) vs 74.3% (A_aug). No accuracy advantage in attribution; D's advantage is that attribution is native/auditable by construction, whereas the centralised model needs a post-hoc explainer.
* **P2 deletion faithfulness:** removing the credited specialist lowers the logit by 1.63 (D) / 1.86 (A) / 1.61 (A_aug) more than removing a random other one (paired diff 1.64 [1.52,1.76] / 1.65 [1.56,1.74] / 1.60 [1.49,1.70]; top>random in 98.7–99.3% of rows). Attributions are causally faithful for all three; none is better.
* **P3 corroboration:** 73% of D's alerts are supported by ≥2 specialist feeds above their own thresholds, 25% by one, 1.6% by none. Precision: 0.112 (≥2), 0.162 (1), 0.323 (0) — **corroboration does NOT raise precision** here (it tracks static high-risk states; the few zero-feed alerts are rare discontinuation-type cases). So the coverage/corroboration metadata is descriptive, not a calibration signal, in this benchmark.
* **P4a flagged single-feed outage damage** (mean over 6 feeds, 5 seeds, log-loss increase; H=7/14/30/60): A .0011/.0016/.0021/.0035 (clean-trained); A_aug .0007/.0010/.0013/.0017; E_aug .0007/.0010/.0013/.0017; D ≈ same as A_aug (H=30: .00118 vs .00126). No isolation advantage over failure-trained centralised models; all failure-trained models beat clean-trained A.
* **P4b silent corruption** of one feed (values permuted, availability flag stays 1; H=30 raw log loss; clean D .1239): worst feeds financial (+.0050 D, +.0063 A_aug, +.0047 A), logistics (+.0033 D/+.0034 A_aug), weather (+.0024 all). Only **operations** differs: D +.0016, E_aug +.0016, A_aug +.0022, A +.0040. No architecture detects silent corruption (contradiction rules are not triggered), so there is no demonstrated isolation benefit.
**Conclusion:** independent of accuracy, the agent decomposition provides (i) native, per-specialist, auditable findings (provenance by construction; same fidelity as post-hoc SHAP on the centralised model), (ii) an explicit per-row availability/staleness interface, (iii) per-feed fault attribution that does not require re-training — but we found no measurable advantage in attribution quality, precision conditioning, or isolation of flagged/silent failures versus failure-trained centralised models. These are engineering/governance properties, not demonstrated predictive or robustness gains.

## Phase 3 / limitation 4 — 5 vs 10 seeds (`experiments/ablations/seed_budget_analysis.py`, `results/multiseed/seed_budget.csv`)
Seed SD is small relative to network sampling: median seed share of total variance at 5 seeds 16% (90th pct 50%); going to 10 seeds shrinks CI half-widths by a median 4.1% and flips 9 of 400 contrasts' "CI excludes 0" status (all borderline: |diff| within ~10% of the CI half-width; the headline D−A, D−A_aug, D−E_aug conclusions do not flip; the closest is D−F at q=.75 H=14). Cost ≈ 25 min training + 4 min evaluation + ≈17 min E_aug per seed ≈ 45–50 min/seed (≈4 h for 5 more) on this machine. **Decision: not worthwhile**; uncertainty is dominated by the 400 test networks (a larger test set, not more seeds, would tighten conclusions).

## FINAL ANALYSIS (Phase 3 consolidation; test split, 5 seeds; holdout untouched) — `experiments/ablations/{final_analysis,props_aggregate}.py`, `results/final/`
**Consolidated table** (A, A_aug, C1, F, D, E, E_aug × H=7/14/30/60 × availability 100/75/50/25%; mean±SD over seeds, AUROC/AUPRC/Brier): `results/final/consolidated_results.csv`, `consolidated_table.md`; paired contrasts with two-way CIs: `paired_contrasts.csv`. Identical splits, scenarios (availability matrices seeded 5000+SEED), evaluation and validation-only calibration for all variants.
**Primary family** (D−A_aug, D−E_aug; 4 availabilities × 4 horizons; 32 contrasts; Holm over the family; two-way seed×network bootstrap B=4000): 0/32 significant (min Holm p = 0.78); 31/32 equivalent within δ = 0.5% of the A_aug log loss; 1 inconclusive (100%, H=7, vs A_aug: +0.0001 [−0.00002, 0.00021], δ=0.00018). Max |diff| 0.00035/0.00033. Sign pattern: D worse at 100% (+0.00015…+0.00028 at H=30–60), better at 25% (−0.00025…−0.00035), neither significant.
**Reference contrasts** (uncorrected, H=30): D−A +0.00029 [+.00007,+.00051] at 100% (D worse, 0/5 seeds negative), −0.0025 (50%), −0.0037 (25%); D−E −0.0030, −0.0051 (50, 25%); A_aug−A −0.0023/−0.0035; E_aug−E −0.0029/−0.0049; A_aug−E_aug ≈ 0 (|Δ| ≤ 0.0001, CIs ±0.0002); D−F −0.0003…−0.0004 (CIs exclude 0 at 100%, 50%; 25% touches 0).
**Central research question — answer:** No. Agent decomposition offers no demonstrated predictive advantage beyond failure-aware training: against matched failure-trained comparators D is statistically equivalent within 0.5%; its advantage over clean-trained comparators is fully explained by training for missing information. The coordinator features add a small consistent gain over learned fusion without them (D−F), meaning the Coordinator compensates for the loss from decomposing, not that decomposing beats the monolithic model.
**Architecture properties (5 seeds; `p1_provenance_5seeds.csv`, `p2_faithfulness_5seeds.csv`, `p3_corroboration_5seeds.csv`, `p4b_corruption_5seeds.csv`):** definitional check of P1 — the first version used NON-equivalent attributions (D native specialist-logit lift vs TreeSHAP of the centralised models) on different alert rows; redone with (a) rows alerted by all three architectures and (b) an identical occlusion definition (feed whose removal lowers the model's own score most). Agreement with the reference map on common rows: occlusion A .780 / A_aug .781 / D .782 (paired D−A_aug +.001, seed SD .007; D−A +.002, .013); native .792/.790/.787. => provenance accuracy indistinguishable. P2 deletion faithfulness: diff vs random-other removal 1.91 (A), 1.88 (A_aug), 1.87 (D), common rows; top>random in 99% for all. P3: corroboration shares 74% (≥2 feeds), 24% (1), 1.7% (0); precision .112/.165/.298 (inverse relation; corroboration is not a reliability signal here; defined for D only). P4a flagged single-feed outage: no difference (see above). P4b silent corruption, damage differences D−A_aug (negative = D better) weather +.00017, logistics +.00033, operations −.00060 (5/5 seeds), regulatory −.00045 (5/5), financial −.00136 (5/5), network +.00024; D−E_aug +.00014, +.00038, −.00016 (3/5), −.00035 (5/5), −.00094 (5/5), +.00023. Mixed, small; **one corruption draw per feed and a fixed test set → seed SD reflects only training randomness; not tested for network/corruption-draw uncertainty; treated as hypothesis**.
**Which properties are genuinely improved:** none demonstrated as improved at statistical standard. Statistically indistinguishable: predictive performance, provenance accuracy, deletion faithfulness, flagged-outage isolation. Mixed/unreplicated: silent-corruption robustness. Descriptive only: corroboration. Qualitative (non-statistical): native per-feed findings and fault attribution without retraining.

## Phase 5: G2 retrain, 3 seeds (generalisation_analysis.py g2_retrain)
Same splits/budget/metrics as G1; frozen G1 margin; Holm over 32 primary contrasts.
- D vs A_aug: 15 equivalent, 1 "D worse [practically negligible]"; D vs E_aug: 13 equivalent, 3 "D worse [practically negligible]". 0 superior. Remaining cells (of 32 incl. H7/14/60) see results/final/g2_retrain_contrasts.csv.
- H=30 log loss (100/75/50/25%): A .1763/.1840/.1932/.2044; A_aug .1765/.1802/.1844/.1894; D .1770/.1804/.1843/.1892; E_aug .1763/.1801/.1844/.1894; F .1774/.1806/.1844/.1891.
- D-A_aug +.00052 at 100% (CI excludes 0, < delta), -.00019 at 25% (equivalent). Failure-aware gain is large (A_aug-A -.0088 at 50%); D-F ~ -.0004 at 100% only.
- Reading: G1 conclusion reproduces (failure-aware training is what matters; D is equivalent to A_aug/E_aug, slightly worse when all feeds are up, never superior). Frozen G1->G2 transfer is a separate distribution-shift result and is not used for architectural comparison.

### G2 per-type analysis (3 seeds, H=30, sensitivity at 5% alert rate, D minus A_aug/E_aug; exploratory, uncorrected, network bootstrap)
- D higher: natural_disaster +1.8 to +3.2 pp (CI excl. 0 at both 100% and 50%); api_shortage +1.0 pp at 50% (not at 100%); discontinuation +1.9 pp vs E_aug at 50%.
- D lower: quality_failure -1.5 to -1.7 pp at 100% (-1.2 vs A_aug at 50%); regulatory_action -1.1 pp at 100%.
- Logistics: no difference. Heterogeneity is mixed in sign, exploratory, and only partly matches G1 (G1: D lower for regulatory/quality at 100%, higher for discontinuation at 50%). Not a basis for a type-specific superiority claim; natural_disaster is the smallest-n (355) of the positive differences.

## Phase 5: GRU family, G1 splits, seed 0 only (generalisation_analysis.py gru)
Fixed untuned GRU (hidden 48, lr 2e-3, 6 epochs on random 50% rows/epoch); same GBM meta family, protocol, calibration and margin as the GBM family. ONE seed: no seed-level uncertainty; CIs are network-level only.
H=30 log loss (100/75/50/25%): A .1257/.1283/.1317/.1386; A_aug .1304/.1319/.1334/.1344; E .1242/.1266/.1289/.1321; E_aug .1267/.1284/.1300/.1330; D .1243/.1263/.1280/.1307; F .1244/.1264/.1282/.1312.
- Primary family: D "superior" to A_aug in 16/16 and to E_aug in 16/16 (3 flagged practically negligible). BUT:
- Failure-aware centralised GRUs are WORSE than their clean counterparts at 100% (A_aug-A +.0047, E_aug-E +.0025) and at 50% for A (+.0017); in the GBM family augmentation never costs this much. Under the fixed epoch budget, the 3x-stacked augmented training set gets no more optimisation per row; the failure-aware centralised GRU is therefore an under-optimised baseline. The superiority of D over A_aug/E_aug in this family is NOT evidence of decomposition value; it is confounded by baseline optimisation quality.
- Against the clean, stronger-at-100% E: D-E +.00007 at 100% (equivalent-range), -.00095 at 50% (CI excl. 0, < delta(H30)=.00179, i.e. negligible). D-F -.0002 (small, CI excludes 0).
- Conclusion for the GRU family: no evidence of practically meaningful multi-agent advantage; any D>A_aug difference is attributable to an under-trained failure-aware centralised baseline. A fair test would need a val-selected epoch budget for A_aug/E_aug (not done; tuning on test is not allowed). Inconclusive about architecture, informative about training-budget sensitivity.
- Cost: GRU agent fit ~190 s, central GRUs ~30 s, meta/budget stages dominate (hours/seed under contention); GBM ~45-50 min/seed.

## Phase 6: fair-budget GRU (3 seeds) and evidence audit
See docs/PHASE6_FINAL_SUMMARY.md, docs/EQUIVALENCE_AUDIT.md, results/final/grufair_*.csv, results/final/equivalence_audit*.csv, manuscript 5.7b. Fair GRU: D vs A_aug 15/16 superior-negligible, vs E_aug 14/16 equivalent; no practically meaningful difference; reused G1 test split.
