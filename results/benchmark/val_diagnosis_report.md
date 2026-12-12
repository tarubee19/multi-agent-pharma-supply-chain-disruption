# Validation diagnosis report

Validation data only. **No test-split benchmark was run.** Thresholds and configurations were chosen on `val`,
so nothing here is a held-out result. All data are synthetic. Spec: `docs/BENCHMARK_SPEC.md`.

## Main findings (val only, exploratory unless listed under Multiplicity)

1. **Our Hao et al. implementation does not reproduce the paper.** On the paper-style simulator, corrected to the
   paper's fulfilment and replenishment rules, it detects 0.53 of disruptions against 0.55 expected by chance (paper
   0.80). The val results for `beat_adapted` (0.09) and the privileged `beat_oracle_inv` (0.16) therefore describe
   **this implementation**, not the published method, and are not evidence that MAPSC beats Hao et al. The paper leaves
   the products per tier, exogenous supply, initial stock, window, embedding and thresholds open; its overlap score
   compares firm sets from different tiers. We cannot tell which of these causes the gap, or whether the method itself
   does.
2. **MAPSC without evidence (M1) does not detect more events than the local threshold** (0.53 vs 0.54, difference
   -0.07 per network, 95 % CI -0.19 to +0.04). It does so with about half the false episodes (0.82 vs 1.57 per
   node-year), higher alert precision (0.51 vs 0.30) and better edge F1.
3. **Evidence and confirmation add some detection.** M3 detects 0.73 against 0.53 for M1, with more false episodes
   (0.98 vs 0.82), lower supplier hit@1 (0.35 vs 0.41) and lower edge precision. M3 includes alerts raised on
   confirmation, so part of this is detection after reports arrive, not prediction. The detection difference has a
   95 % CI above zero but no test (too many ties); its edge-F1 gain is not significant after Holm (p = 0.19).
4. **No chance-level reference exists for the val detection rates.** With a +/-60 day window, a detector that alerts
   often will match many events by chance; the local threshold's median lead of 54 days may largely be that.
5. **Forecasting: no model is clearly better at H30** (the primary horizon): AUPRC 0.126-0.133, log loss
   0.1300-0.1305, no difference significant after Holm. At **H14 the frozen Phase 3 model trails** logistic and
   LightGBM (AUPRC 0.086 vs 0.112 and 0.117; differences -0.027 and -0.031, 95 % CIs below zero). The GRU has the
   lowest log loss at all four horizons by small margins, but much lower AUPRC at H7 (0.093 vs 0.114). Phase 3 is the same model type as the logistic baseline at H7
   and H60, and identical to LightGBM at H30, so those pairs are not independent comparisons.
6. **The planned-vs-executed shortage gap is mostly unknown future events.** Executed unmet demand is 1.52 times
   planned (95 % CI 1.25-1.89). It is 0.98 when the planner is given all true supply events, and stays about 1.5 when
   given only true demand, loss or duration. The recovery decision itself changed executed unmet demand by under 1 %.
7. **Frozen evidence handling has measurable faults** (30 val networks): signal evidence carries the correct
   observation time in 5 % of items (D2); the Coordinator summary loses 5 of 30 injected missing-data flags and 6 of 26
   injected contradictions (D1); 8 of 28 template narratives fail the number guard because it misreads ranges (D5);
   63 of 112 reported probabilities lie outside the "model interval", which is a calibration-bin frequency (D6).

8. **MAPSC's reduction in critical unmet units is not distinguishable from extra stock.** MAPSC with preparedness
   leaves 54,281 critical units unmet per case against 58,111 for reactive recovery (-6.6 %, Holm p < 0.001), at 5.1 %
   more spend. But a **spend-matched buffer** that uses no forecast or agent signal (one constant stock floor of 1.147 on
   every product, same frozen reactive workflow and gates) leaves 55,286: MAPSC is 2,011 lower per network, 95 % CI
   -5,496 to +816, Holm p = 1.0. A critical-medicines-only buffer (floor 1.17) gives 54,798. On total unmet units the
   uniform buffer equals MAPSC (104,032 vs 104,053). So the val gain over reactive recovery is what extra stock alone
   delivers; this run gives no evidence that prediction or agent evidence adds to it. The buffer was defined and
   calibrated (on spend only) after the MAPSC result was known; human acceptance is simulated; 30 networks, one val
   set. It does not show MAPSC is useless: MAPSC also acts only where it expects risk, and a hand-set buffer needs the
   right level, which here was found using MAPSC's own spend.
9. **Reactive recovery alone did not beat doing nothing.** The frozen Recovery LP left 2.0 % more total units unmet than
   the Default Buyer (95 % CI above zero) and cost 0.3 % less; critical unmet +1.8 % (CI includes zero, no test). Even
   the perfect-information reference (true events and demand) was 1.1 % worse on total units, so it is not an upper
   bound and the weakness is unlikely to be forecast error alone. The cause was not isolated.
10. **(s,S) did not beat the Default Buyer** on units and cost more; its settings were fixed beforehand on val 130-149.
11. **Gates in the closed loop:** the frozen Recovery LP sent 563 weekly plans to the gates: 356 executed, 110 rejected
    by the safety `capacity` check, 97 by compliance (inactive-line rule R3 was the cause in the one network checked).
    Rule violations were counted independently only for (s,S) (0 after the filter fix); the LP-type policies rely on the
    frozen gates and their executed orders were not re-checked. A recovery decision was executed in 23 of 60 cases.

No policy is selected: epsilon_W cannot be set. Not established: performance on held-out data. All configurations were
chosen on val.

## Status of the experiments

| # | Experiment | Status | Reason / scope |
|---|---|---|---|
| 1 | Phase 3 vs logistic, GBDT, GRU | Completed | val-selected, so optimistic |
| 2 | Hao recurrence vs local threshold | Partially completed | adapted reproduction, secondary only (no better than chance on the paper-style simulator); 20 + 60 networks |
| 3 | Warning gates vs raw Phase 3 | Completed |  |
| 4 | Evidence / localisation quality | Partially completed | 30 val networks, one day; wording quality not rated by humans |
| 5 | Recovery policies and selection rule | Completed | all candidates evaluated; no policy selected (no epsilon_W) |
| 6 | Planned vs executed gap | Completed |  |
| 7 | Reactive-only vs MAPSC | Completed | human acceptance of recommendations is simulated |
| 8 | Safety and compliance | Completed | gate counts from the closed loop; behaviour covered by tests |
| 9 | Spend-matched non-predictive buffer (added) | Completed | pre-registered after the closed-loop results; spec §18.8 |

## 1. Forecasting

val (all 400 networks); configuration and calibrator selection on the same split: optimistic. Intervals: 1000 resamples of whole networks, percentile intervals. GRU hidden size 64, mean of 3 seeds. Differences are Phase 3 minus the other model (for log loss and Brier,
negative favours Phase 3). Only H30 log loss and AUPRC are primary; the rest is exploratory.

### H7 (base rate 0.0075)

| Model | AUROC | AUPRC | Log loss | Brier |
|---|---|---|---|---|
| phase3 | 0.723 [0.710, 0.737] | 0.114 [0.093, 0.139] | 0.0390 [0.0368, 0.0413] | 0.00695 [0.00648, 0.00742] |
| logistic_l2 | 0.723 [0.710, 0.737] | 0.113 [0.093, 0.139] | 0.0390 [0.0368, 0.0413] | 0.00695 [0.00648, 0.00742] |
| gbdt_lightgbm | 0.706 [0.692, 0.722] | 0.113 [0.091, 0.138] | 0.0395 [0.0371, 0.0418] | 0.00695 [0.00648, 0.00742] |
| gru | 0.740 [0.726, 0.753] | 0.093 [0.076, 0.118] | 0.0388 [0.0365, 0.0411] | 0.00706 [0.00658, 0.00755] |

| Model | Calibrator | ECE (quantile) | ECE (uniform) | Cal. intercept | Cal. slope | Mean p |
|---|---|---|---|---|---|---|
| phase3 | frozen | 0.00045 | 0.00021 | 0.01 | 1.02 | 0.0074 |
| logistic_l2 | raw | 0.00046 | 0.00022 | 0.01 | 1.02 | 0.0074 |
| gbdt_lightgbm | raw | 0.00098 | 0.00106 | 0.15 | 0.98 | 0.0065 |
| gru | raw | 0.00050 | 0.00057 | -0.00 | 1.05 | 0.0075 |

Warnings at the top 5 % of node-days; lead time counts alarms in the 60 days before an onset.

| Model | Precision | Recall | Onsets | Warned | Warned >= 7 d | >= 30 d | Median lead (d) |
|---|---|---|---|---|---|---|---|
| phase3 | 0.045 | 0.300 | 1585 | 0.420 | 0.322 | 0.206 | 29 |
| logistic_l2 | 0.045 | 0.300 | 1585 | 0.420 | 0.322 | 0.206 | 29 |
| gbdt_lightgbm | 0.042 | 0.282 | 1585 | 0.479 | 0.382 | 0.254 | 32 |
| gru | 0.049 | 0.325 | 1585 | 0.420 | 0.322 | 0.204 | 28 |

| Paired difference | Metric | Difference | 95 % CI | p (bootstrap) |
|---|---|---|---|---|
| phase3 - logistic_l2 | auroc | -0.00001 | [-0.00005, +0.00004] | 0.768 |
| phase3 - logistic_l2 | auprc | +0.00012 | [+0.00003, +0.00022] | 0.002 |
| phase3 - logistic_l2 | log_loss | -0.00000 | [-0.00000, -0.00000] | 0.022 |
| phase3 - logistic_l2 | brier | -0.00000 | [-0.00000, -0.00000] | 0.001 |
| phase3 - gbdt_lightgbm | auroc | +0.01740 | [+0.00850, +0.02614] | 0.001 |
| phase3 - gbdt_lightgbm | auprc | +0.00065 | [-0.00708, +0.00851] | 0.852 |
| phase3 - gbdt_lightgbm | log_loss | -0.00041 | [-0.00062, -0.00021] | 0.001 |
| phase3 - gbdt_lightgbm | brier | -0.00000 | [-0.00003, +0.00003] | 0.896 |
| phase3 - gru | auroc | -0.01643 | [-0.02314, -0.01030] | 0.001 |
| phase3 - gru | auprc | +0.02038 | [+0.00832, +0.03149] | 0.001 |
| phase3 - gru | log_loss | +0.00023 | [-0.00000, +0.00043] | 0.060 |
| phase3 - gru | brier | -0.00011 | [-0.00018, -0.00006] | 0.001 |

### H14 (base rate 0.0149)

| Model | AUROC | AUPRC | Log loss | Brier |
|---|---|---|---|---|
| phase3 | 0.702 [0.690, 0.715] | 0.086 [0.076, 0.098] | 0.0707 [0.0665, 0.0746] | 0.01407 [0.01310, 0.01502] |
| logistic_l2 | 0.700 [0.688, 0.713] | 0.112 [0.099, 0.129] | 0.0704 [0.0662, 0.0744] | 0.01390 [0.01294, 0.01486] |
| gbdt_lightgbm | 0.696 [0.683, 0.709] | 0.117 [0.103, 0.134] | 0.0704 [0.0663, 0.0745] | 0.01385 [0.01291, 0.01479] |
| gru | 0.713 [0.700, 0.726] | 0.099 [0.087, 0.115] | 0.0700 [0.0660, 0.0740] | 0.01400 [0.01304, 0.01493] |

| Model | Calibrator | ECE (quantile) | ECE (uniform) | Cal. intercept | Cal. slope | Mean p |
|---|---|---|---|---|---|---|
| phase3 | frozen | 0.00066 | 0.00038 | 0.01 | 1.00 | 0.0147 |
| logistic_l2 | raw | 0.00073 | 0.00032 | 0.01 | 0.99 | 0.0147 |
| gbdt_lightgbm | raw | 0.00129 | 0.00099 | 0.06 | 0.94 | 0.0141 |
| gru | raw | 0.00063 | 0.00058 | -0.00 | 1.01 | 0.0149 |

Warnings at the top 5 % of node-days; lead time counts alarms in the 60 days before an onset.

| Model | Precision | Recall | Onsets | Warned | Warned >= 7 d | >= 30 d | Median lead (d) |
|---|---|---|---|---|---|---|---|
| phase3 | 0.075 | 0.253 | 1585 | 0.441 | 0.341 | 0.218 | 29 |
| logistic_l2 | 0.077 | 0.259 | 1585 | 0.430 | 0.327 | 0.209 | 27 |
| gbdt_lightgbm | 0.074 | 0.249 | 1585 | 0.470 | 0.376 | 0.241 | 31 |
| gru | 0.083 | 0.278 | 1585 | 0.423 | 0.324 | 0.199 | 27 |

| Paired difference | Metric | Difference | 95 % CI | p (bootstrap) |
|---|---|---|---|---|
| phase3 - logistic_l2 | auroc | +0.00207 | [-0.00255, +0.00687] | 0.420 |
| phase3 - logistic_l2 | auprc | -0.02658 | [-0.03532, -0.01820] | 0.001 |
| phase3 - logistic_l2 | log_loss | +0.00032 | [+0.00008, +0.00059] | 0.016 |
| phase3 - logistic_l2 | brier | +0.00018 | [+0.00010, +0.00026] | 0.001 |
| phase3 - gbdt_lightgbm | auroc | +0.00594 | [+0.00130, +0.01034] | 0.016 |
| phase3 - gbdt_lightgbm | auprc | -0.03131 | [-0.04088, -0.02257] | 0.001 |
| phase3 - gbdt_lightgbm | log_loss | +0.00027 | [+0.00003, +0.00053] | 0.026 |
| phase3 - gbdt_lightgbm | brier | +0.00022 | [+0.00014, +0.00030] | 0.001 |
| phase3 - gru | auroc | -0.01018 | [-0.01476, -0.00526] | 0.001 |
| phase3 - gru | auprc | -0.01335 | [-0.02012, -0.00743] | 0.001 |
| phase3 - gru | log_loss | +0.00067 | [+0.00044, +0.00090] | 0.001 |
| phase3 - gru | brier | +0.00007 | [+0.00004, +0.00011] | 0.001 |

### H30 (base rate 0.0318)

| Model | AUROC | AUPRC | Log loss | Brier |
|---|---|---|---|---|
| phase3 | 0.679 [0.666, 0.692] | 0.133 [0.122, 0.146] | 0.1305 [0.1235, 0.1376] | 0.02921 [0.02729, 0.03111] |
| logistic_l2 | 0.682 [0.670, 0.695] | 0.128 [0.117, 0.140] | 0.1305 [0.1234, 0.1374] | 0.02926 [0.02732, 0.03122] |
| gbdt_lightgbm | 0.679 [0.666, 0.692] | 0.133 [0.122, 0.146] | 0.1305 [0.1235, 0.1376] | 0.02921 [0.02729, 0.03111] |
| gru | 0.691 [0.678, 0.703] | 0.126 [0.115, 0.138] | 0.1300 [0.1230, 0.1368] | 0.02931 [0.02739, 0.03123] |

| Model | Calibrator | ECE (quantile) | ECE (uniform) | Cal. intercept | Cal. slope | Mean p |
|---|---|---|---|---|---|---|
| phase3 | frozen | 0.00198 | 0.00149 | 0.02 | 0.95 | 0.0312 |
| logistic_l2 | raw | 0.00093 | 0.00062 | 0.00 | 1.00 | 0.0317 |
| gbdt_lightgbm | raw | 0.00198 | 0.00149 | 0.02 | 0.95 | 0.0312 |
| gru | raw | 0.00146 | 0.00093 | -0.00 | 1.04 | 0.0319 |

Warnings at the top 5 % of node-days; lead time counts alarms in the 60 days before an onset.

| Model | Precision | Recall | Onsets | Warned | Warned >= 7 d | >= 30 d | Median lead (d) |
|---|---|---|---|---|---|---|---|
| phase3 | 0.135 | 0.212 | 1585 | 0.450 | 0.360 | 0.227 | 30 |
| logistic_l2 | 0.130 | 0.205 | 1585 | 0.422 | 0.323 | 0.206 | 28 |
| gbdt_lightgbm | 0.135 | 0.212 | 1585 | 0.450 | 0.360 | 0.227 | 30 |
| gru | 0.141 | 0.221 | 1585 | 0.413 | 0.317 | 0.199 | 27 |

| Paired difference | Metric | Difference | 95 % CI | p (bootstrap) |
|---|---|---|---|---|
| phase3 - logistic_l2 | auroc | -0.00329 | [-0.00878, +0.00212] | 0.234 |
| phase3 - logistic_l2 | auprc | +0.00542 | [+0.00011, +0.01052] | 0.044 |
| phase3 - logistic_l2 | log_loss | +0.00008 | [-0.00033, +0.00054] | 0.710 |
| phase3 - logistic_l2 | brier | -0.00005 | [-0.00014, +0.00003] | 0.248 |
| phase3 - gbdt_lightgbm | auroc | +0.00000 | [+0.00000, +0.00000] | 1.000 |
| phase3 - gbdt_lightgbm | auprc | +0.00000 | [+0.00000, +0.00000] | 1.000 |
| phase3 - gbdt_lightgbm | log_loss | +0.00000 | [+0.00000, +0.00000] | 1.000 |
| phase3 - gbdt_lightgbm | brier | +0.00000 | [+0.00000, +0.00000] | 1.000 |
| phase3 - gru | auroc | -0.01202 | [-0.01706, -0.00682] | 0.001 |
| phase3 - gru | auprc | +0.00742 | [-0.00054, +0.01481] | 0.060 |
| phase3 - gru | log_loss | +0.00057 | [+0.00011, +0.00102] | 0.016 |
| phase3 - gru | brier | -0.00010 | [-0.00020, +0.00000] | 0.052 |

### H60 (base rate 0.0641)

| Model | AUROC | AUPRC | Log loss | Brier |
|---|---|---|---|---|
| phase3 | 0.671 [0.659, 0.684] | 0.180 [0.167, 0.193] | 0.2219 [0.2106, 0.2331] | 0.05656 [0.05298, 0.06001] |
| logistic_l2 | 0.671 [0.659, 0.684] | 0.180 [0.167, 0.193] | 0.2219 [0.2106, 0.2331] | 0.05656 [0.05299, 0.06002] |
| gbdt_lightgbm | 0.666 [0.653, 0.678] | 0.183 [0.170, 0.196] | 0.2226 [0.2112, 0.2338] | 0.05661 [0.05304, 0.06009] |
| gru | 0.677 [0.665, 0.690] | 0.187 [0.174, 0.201] | 0.2214 [0.2102, 0.2324] | 0.05657 [0.05302, 0.06004] |

| Model | Calibrator | ECE (quantile) | ECE (uniform) | Cal. intercept | Cal. slope | Mean p |
|---|---|---|---|---|---|---|
| phase3 | frozen | 0.00238 | 0.00160 | 0.02 | 1.00 | 0.0630 |
| logistic_l2 | raw | 0.00246 | 0.00159 | 0.02 | 1.00 | 0.0630 |
| gbdt_lightgbm | raw | 0.00419 | 0.00385 | 0.02 | 0.93 | 0.0627 |
| gru | raw | 0.00308 | 0.00266 | -0.01 | 1.08 | 0.0648 |

Warnings at the top 5 % of node-days; lead time counts alarms in the 60 days before an onset.

| Model | Precision | Recall | Onsets | Warned | Warned >= 7 d | >= 30 d | Median lead (d) |
|---|---|---|---|---|---|---|---|
| phase3 | 0.218 | 0.170 | 1585 | 0.420 | 0.324 | 0.208 | 29 |
| logistic_l2 | 0.217 | 0.170 | 1585 | 0.421 | 0.323 | 0.206 | 28 |
| gbdt_lightgbm | 0.218 | 0.170 | 1585 | 0.441 | 0.349 | 0.213 | 27 |
| gru | 0.234 | 0.183 | 1585 | 0.410 | 0.310 | 0.196 | 27 |

| Paired difference | Metric | Difference | 95 % CI | p (bootstrap) |
|---|---|---|---|---|
| phase3 - logistic_l2 | auroc | +0.00021 | [-0.00000, +0.00042] | 0.058 |
| phase3 - logistic_l2 | auprc | +0.00016 | [+0.00000, +0.00031] | 0.048 |
| phase3 - logistic_l2 | log_loss | -0.00003 | [-0.00005, -0.00000] | 0.040 |
| phase3 - logistic_l2 | brier | -0.00000 | [-0.00001, -0.00000] | 0.036 |
| phase3 - gbdt_lightgbm | auroc | +0.00561 | [+0.00061, +0.01026] | 0.026 |
| phase3 - gbdt_lightgbm | auprc | -0.00291 | [-0.00861, +0.00222] | 0.266 |
| phase3 - gbdt_lightgbm | log_loss | -0.00066 | [-0.00138, +0.00008] | 0.076 |
| phase3 - gbdt_lightgbm | brier | -0.00006 | [-0.00021, +0.00009] | 0.442 |
| phase3 - gru | auroc | -0.00613 | [-0.00961, -0.00250] | 0.004 |
| phase3 - gru | auprc | -0.00738 | [-0.01186, -0.00299] | 0.001 |
| phase3 - gru | log_loss | +0.00053 | [-0.00005, +0.00110] | 0.060 |
| phase3 - gru | brier | -0.00002 | [-0.00014, +0.00011] | 0.786 |

## 2. Detection and localisation

Selection: val 0-19; report: val 200-259. Budget used for selection: 1.0 false episode per node-year.

† **Secondary reference rows: an unreproduced adaptation of Hao et al.** The implementation is no better than chance
on the paper-style 4-tier simulator (see the fidelity table below). They support no superiority claim.

| Method | Events | Detected | Pre-onset | At/after onset | Median delay (d) | FA / node-year | Alert precision |
|---|---|---|---|---|---|---|---|
| local_threshold | 158 | 0.544 | 0.449 | 0.095 | -54 | 1.57 | 0.301 |
| beat_adapted † | 158 | 0.089 | 0.057 | 0.032 | -36 | 0.43 | 0.116 |
| beat_adapted\|literal_overlap † | 158 | 0.000 | 0.000 | 0.000 | n/a | 0.00 | n/a |
| beat_adapted_receipts † | 158 | 0.120 | 0.070 | 0.051 | -8 | 0.51 | 0.125 |
| beat_oracle_inv (privileged) † | 158 | 0.158 | 0.095 | 0.063 | -13 | 0.79 | 0.143 |
| beat_oracle_inv\|literal_overlap (privileged) † | 158 | 0.000 | 0.000 | 0.000 | n/a | 0.00 | n/a |
| M1 | 158 | 0.532 | 0.399 | 0.133 | -22 | 0.82 | 0.510 |
| M2 | 158 | 0.595 | 0.392 | 0.203 | -8 | 0.72 | 0.553 |
| M3 | 158 | 0.734 | 0.513 | 0.222 | -20 | 0.98 | 0.494 |

| Method | Supplier hit@1 | hit@3 | Edge precision | Edge recall | Edge F1 | Exact | Coverage |
|---|---|---|---|---|---|---|---|
| local_threshold | 0.184 | 0.475 | 0.404 | 0.558 | 0.310 | 0.550 | 0.544 |
| beat_adapted † | 0.063 | 0.089 | 0.649 | 0.065 | 0.058 | 0.026 | 0.089 |
| beat_adapted\|literal_overlap † | 0.000 | 0.000 | n/a | 0.000 | 0.000 | 0.000 | 0.000 |
| beat_adapted_receipts † | 0.063 | 0.108 | 0.494 | 0.087 | 0.060 | 0.046 | 0.120 |
| beat_oracle_inv (privileged) † | 0.101 | 0.152 | 0.498 | 0.116 | 0.082 | 0.066 | 0.158 |
| beat_oracle_inv\|literal_overlap (privileged) † | 0.000 | 0.000 | n/a | 0.000 | 0.000 | 0.000 | 0.000 |
| M1 | 0.411 | 0.532 | 0.801 | 0.541 | 0.469 | 0.536 | 0.525 |
| M2 | 0.462 | 0.589 | 0.819 | 0.613 | 0.537 | 0.609 | 0.589 |
| M3 | 0.354 | 0.671 | 0.586 | 0.758 | 0.523 | 0.755 | 0.734 |

Paired per-network differences (networks with at least one eligible event):

| Pair | Metric | Mean diff | 95 % CI | Wilcoxon p | Networks |
|---|---|---|---|---|---|
| M1 - beat_adapted † | detected | +0.460 | [+0.363, +0.554] | <0.001 | 52 |
| M1 - beat_adapted † | edge_f1 | +0.430 | [+0.330, +0.524] | <0.001 | 52 |
| M3 - beat_adapted † | detected | +0.650 | [+0.556, +0.740] | <0.001 | 52 |
| M3 - beat_adapted † | edge_f1 | +0.507 | [+0.412, +0.600] | <0.001 | 52 |
| beat_adapted † - local_threshold | detected | -0.532 | [-0.637, -0.416] | <0.001 | 52 |
| beat_adapted † - local_threshold | edge_f1 | -0.306 | [-0.385, -0.227] | <0.001 | 52 |
| M1 - local_threshold | detected | -0.073 | [-0.192, +0.042] | 0.196 | 52 |
| M1 - local_threshold | edge_f1 | +0.124 | [+0.031, +0.219] | 0.013 | 52 |
| M3 - M1 | detected | +0.191 | [+0.128, +0.261] | not used: 29 of 52 pairs are tied | 52 |
| M3 - M1 | edge_f1 | +0.077 | [+0.020, +0.137] | 0.032 | 52 |
| M2 - M1 | detected | +0.063 | [+0.026, +0.104] | not used: 38 of 52 pairs are tied | 52 |
| M2 - M1 | edge_f1 | +0.073 | [+0.032, +0.119] | not used: 31 of 52 pairs are tied | 52 |
| beat_oracle_inv † - beat_adapted † | detected | +0.054 | [-0.011, +0.123] | not used: 37 of 52 pairs are tied | 52 |
| beat_oracle_inv † - beat_adapted † | edge_f1 | +0.016 | [-0.021, +0.058] | not used: 30 of 52 pairs are tied | 52 |

Detection at matched false-alarm level (best MAPSC threshold not exceeding the other method's rate, using only
thresholds above the point where false episodes peak, see Departures):

| Method | FA / node-year | Its detection | M1 | M2 | M3 |
|---|---|---|---|---|---|
| local_threshold | 1.57 | 0.544 | 0.665 | 0.747 | 0.778 |
| beat_adapted † | 0.43 | 0.089 | 0.443 | 0.475 | 0.633 |
| beat_adapted\|literal_overlap † | 0.00 | 0.000 | n/a | n/a | n/a |
| beat_adapted_receipts † | 0.51 | 0.120 | 0.462 | 0.519 | 0.671 |
| beat_oracle_inv † | 0.79 | 0.158 | 0.487 | 0.595 | 0.703 |
| beat_oracle_inv\|literal_overlap † | 0.00 | 0.000 | n/a | n/a | n/a |

Selected configurations: `local_threshold` {'quantile': 0.05}; `beat_adapted` {'L': 20, 'm': 3, 'rho': 0.1, 'eta': 0.7, 'theta': 0.1, 'persist': 1}; `beat_adapted|literal_overlap` {'L': 20, 'm': 3, 'rho': 0.1, 'eta': 0.7, 'theta': 0.1, 'persist': 1, 'overlap': 'literal'}; `beat_adapted_receipts` {'L': 20, 'm': 3, 'rho': 0.1, 'eta': 0.7, 'theta': 0.1, 'persist': 1}; `beat_oracle_inv` {'L': 40, 'm': 1, 'rho': 0.05, 'eta': 0.7, 'theta': 0.1, 'persist': 1}; `beat_oracle_inv|literal_overlap` {'L': 40, 'm': 1, 'rho': 0.05, 'eta': 0.7, 'theta': 0.1, 'persist': 1, 'overlap': 'literal'}; `M1` {'w': 0.0, 'threshold': 0.065}; `M2` {'w': 1.0, 'threshold': 0.1508}; `M3` {'w': 0.5, 'threshold': 0.085}

Secondary view for Hao: count a node's own changepoint warning as implicating it:

| Method | Detected | FA / node-year |
|---|---|---|
| beat_adapted † | 0.209 | 0.64 |
| beat_adapted\|literal_overlap † | 0.120 | 0.21 |
| beat_adapted_receipts † | 0.241 | 0.83 |
| beat_oracle_inv † | 0.386 | 1.27 |
| beat_oracle_inv\|literal_overlap † | 0.241 | 0.48 |

### Hao implementation on the paper-style simulator

Selected on seeds 1000-1029, reported on 0-99: `{'L': 10, 'm': 3, 'rho': 0.05, 'eta': 0.9, 'theta': 0.1, 'persist': 3}`.
"Chance" is the mean share of all edges that end up in the candidate set; detection near that level means
the candidates are not informative.

| Run | Detection | Chance | Mean delay | Precision | Candidates | Edges |
|---|---|---|---|---|---|---|
| proposed | 0.530 | 0.547 | 8.9 | 0.014 | 37.9 | 68.9 |
| proposed_literal_overlap | 0.310 | 0.377 | 17.0 | 0.012 | 26.1 | 68.9 |
| baseline | 0.010 | n/a | 0.0 | n/a | n/a | n/a |
| paper: proposed | 0.8 | - | 11.0 | - | - | - |
| paper: baseline | 0.21 | - | 1.0 | - | - | - |

Simulator corrected to the paper's §V.A rules after the first run (see Departures). Superseded first run, for the record: proposed 0.37 (chance 0.31), baseline 0.69.
The baseline compares inventory strictly below its 5th percentile; in the corrected simulator a cut-off buyer's
other inputs pile up, and a buyer with one input sits at zero, which is often already the percentile.

## 3. Warning gates

| Gate on F30 | Threshold | Share of node-days | Precision | Recall |
|---|---|---|---|---|
| high_risk 0.10 (frozen) | 0.100 | 0.018 | 0.236 | 0.136 |
| report_min_p30 0.066 (frozen) | 0.066 | 0.050 | 0.134 | 0.212 |
| Phase 3 H30 alert threshold (frozen) | 0.066 | 0.050 | 0.135 | 0.212 |
| top 5 % of node-days | 0.066 | 0.050 | 0.135 | 0.212 |

These gates only select thresholds on the same probabilities, so they cannot change AUROC or AUPRC.

## 4. Evidence quality versus predictive performance

| Check | Passed | Of |
|---|---|---|
| Alert evidence with resolvable id and correct observation time | 89839 | 89839 |
| Signal evidence with correct observation time (defect D2) | 2065 | 41165 |
| Signal evidence with a record-level id | 0 | 41165 |
| Injected missing signals flagged by the specialist | 30 | 30 |
| ... still present in the Coordinator summary | 25 | 30 |
| Injected contradiction flagged by a specialist | 26 | 26 |
| ... still present in the Coordinator summary (defect D1) | 20 | 26 |
| Report probabilities equal to model output | 28 | 28 |
| Template narratives passing the number guard | 20 | 28 |
| Report evidence ids resolving to messages | 28 | 28 |
| Guard rejections explained by the range-parsing fault (D5) | 8 | 8 |
| Report probabilities lying inside the report's own interval | 49 | 112 |

Evidence coverage of detected events (at least one item about a true node by alert time): M2 1.000, M3 0.983.

Predictive effect of forcing evidence into the alert score (threshold re-selected on the selection set):

| Arm and evidence weight | Detected | FA / node-year | Edge F1 |
|---|---|---|---|
| M1 | 0.532 | 0.82 | 0.469 |
| M2_w0.5 | 0.620 | 0.91 | 0.549 |
| M2_w1.0 | 0.595 | 0.72 | 0.537 |
| M3_w0.5 | 0.734 | 0.98 | 0.523 |
| M3_w1.0 | 0.703 | 0.76 | 0.514 |

## 5. Recovery policies

60 cases (30 networks x 2 start days), 26 weeks each. A recovery decision was executed in 23 of the cases. Unmet units and cost are means per case; the count columns are totals over all cases. Cost excludes the shortage penalty.

| Policy | Critical unmet | Total unmet | Cost (purchase+surge+holding) | Weeks executed | Safety rejections | Compliance rejections | Rule violations | Expired units |
|---|---|---|---|---|---|---|---|---|
| default_buyer | 57111 | 108154 | 20713682 | 0 | 0 | 0 | not measured † | n/a |
| recovery_lp | 58111 | 110365 | 20649935 | 356 | 110 | 97 | not measured † | n/a |
| mapsc_prep_high_risk | 54281 | 104053 | 21696267 | 366 | 102 | 97 | not measured † | n/a |
| mapsc_prep_all | 54281 | 104695 | 21690068 | 366 | 102 | 97 | not measured † | n/a |
| sS_dual | 58603 | 109955 | 21024955 | 751 | 0 | 0 | 0 | n/a |
| myopic_lp | 58332 | 110422 | 20643995 | 378 | 90 | 97 | not measured † | n/a |
| perfect_info_reference | 57800 | 109393 | 20639996 | 375 | 92 | 97 | not measured † | n/a |

† Rule violations are counted independently only for the (s,S) baseline, whose orders pass through our own filter.
Plans of the LP-type policies pass the frozen compliance and safety gates, which reject violating plans; their
executed orders were not re-checked, so no zero is claimed for them.

Paired differences against the Default Buyer (per network):

| Policy | Metric | Mean diff | SD | 95 % CI | Relative | Wilcoxon p |
|---|---|---|---|---|---|---|
| recovery_lp | unmet_critical | +2001 | 7756 | [-220, +5280] | +1.75 % | not used: 18 of 30 pairs are tied |
| recovery_lp | unmet_total | +4421 | 10004 | [+1299, +8434] | +2.04 % | 0.030 |
| recovery_lp | economic_cost | -127494 | 497234 | [-318924, +24181] | -0.31 % | 0.048 |
| mapsc_prep_high_risk | unmet_critical | -5660 | 15385 | [-11808, -931] | -4.95 % | 0.009 |
| mapsc_prep_high_risk | unmet_total | -8204 | 19841 | [-16153, -1909] | -3.79 % | 0.016 |
| mapsc_prep_high_risk | economic_cost | +1965170 | 4694217 | [+747317, +3802661] | +4.74 % | <0.001 |
| mapsc_prep_all | unmet_critical | -5660 | 15385 | [-11808, -931] | -4.95 % | 0.009 |
| mapsc_prep_all | unmet_total | -6918 | 21703 | [-14938, +300] | -3.20 % | 0.042 |
| mapsc_prep_all | economic_cost | +1952772 | 4700069 | [+732021, +3787383] | +4.71 % | <0.001 |
| sS_dual | unmet_critical | +2984 | 18564 | [-2732, +10613] | +2.61 % | 0.375 |
| sS_dual | unmet_total | +3601 | 27103 | [-5210, +14277] | +1.66 % | 0.609 |
| sS_dual | economic_cost | +622546 | 2625437 | [-142311, +1692259] | +1.50 % | 0.049 |
| myopic_lp | unmet_critical | +2443 | 7736 | [+240, +5663] | +2.14 % | not used: 18 of 30 pairs are tied |
| myopic_lp | unmet_total | +4536 | 9858 | [+1514, +8558] | +2.10 % | 0.010 |
| myopic_lp | economic_cost | -139374 | 483846 | [-329136, +5767] | -0.34 % | 0.016 |
| perfect_info_reference | unmet_critical | +1379 | 7570 | [-924, +4551] | +1.21 % | not used: 18 of 30 pairs are tied |
| perfect_info_reference | unmet_total | +2477 | 7344 | [+329, +5495] | +1.14 % | not used: 16 of 30 pairs are tied |
| perfect_info_reference | economic_cost | -147373 | 404887 | [-310041, -26482] | -0.36 % | 0.012 |

### Lexicographic selection

**No recovery adjustment is selected.** The simulator has no shelf life, expiry or disposal, so expired units W do not exist for the Default Buyer or any candidate; no defensible epsilon_W can be set.

The selector was run on the 5 candidate policies and refused to select, as specified.
Stage 1 would use hard-rule violations; they are measured only for sS_dual (0), the others rely on the frozen gates.

## 6. Planned versus executed shortages

112 of 200 cases had a confirmed disruption (69 networks). One decision per case, 12-week plan, first 8 weeks evaluated. `true_*` variants replace one input with simulator truth (evaluation only).

Ratio = total executed unmet units / total planned unmet units over the same 8 weeks.

| Inputs | Planned | Executed | Ratio | 95 % CI | WAPE | Corr. (case) | Corr. (week) |
|---|---|---|---|---|---|---|---|
| realistic | 4776040 | 7239499 | 1.52 | [1.25, 1.89] | 0.56 | 0.74 | 0.67 |
| true_demand | 4687869 | 7184263 | 1.53 | [1.28, 1.89] | 0.46 | 0.85 | 0.80 |
| true_loss | 4900078 | 7247708 | 1.48 | [1.23, 1.82] | 0.56 | 0.73 | 0.66 |
| true_duration | 4731363 | 7257736 | 1.53 | [1.26, 1.91] | 0.56 | 0.74 | 0.67 |
| true_events | 7346738 | 7165371 | 0.98 | [0.89, 1.09] | 0.29 | 0.88 | 0.82 |
| true_all | 7377560 | 7149182 | 0.97 | [0.92, 1.02] | 0.16 | 0.98 | 0.96 |

Where plan and execution separate (totals over recovery-scope links, 8 weeks):

| Inputs | Executed / planned orders | Receipts / planned shipments | Executed unmet vs no decision |
|---|---|---|---|
| realistic | 0.940 | 0.771 | +0.52% |
| true_demand | 0.932 | 0.766 | -0.24% |
| true_loss | 0.944 | 0.784 | +0.64% |
| true_duration | 0.938 | 0.768 | +0.78% |
| true_events | 1.008 | 0.980 | -0.51% |
| true_all | 1.004 | 0.971 | -0.73% |

Historical references (other cases, not targets): test networks 30-59, 1.41 realistic and 0.99 true-condition;
val 0-29, 1.49 and 1.01.

## 7. Reactive-only versus MAPSC

Reactive-only = Workflow B alone. MAPSC = Workflows A and B with a **simulated** human accepting recommendations.
Completed recommendations per case: mapsc_prep_all 15.4, mapsc_prep_high_risk 13.5.
Preparedness actions do not pass the compliance, safety or authorisation gates.

| MAPSC variant | Metric | Mean diff vs reactive | 95 % CI | Relative | Wilcoxon p |
|---|---|---|---|---|---|
| mapsc_prep_high_risk | unmet_critical | -7661 | [-14297, -2673] | -6.59 % | <0.001 |
| mapsc_prep_high_risk | unmet_total | -12625 | [-21566, -5028] | -5.72 % | <0.001 |
| mapsc_prep_high_risk | economic_cost | +2092664 | [+866781, +3925226] | +5.07 % | <0.001 |
| mapsc_prep_all | unmet_critical | -7661 | [-14297, -2673] | -6.59 % | <0.001 |
| mapsc_prep_all | unmet_total | -11339 | [-20910, -3003] | -5.14 % | 0.003 |
| mapsc_prep_all | economic_cost | +2080266 | [+846369, +3917826] | +5.04 % | <0.001 |

Critical unmet units by network: `mapsc_prep_high_risk` better on 15 networks, worse on 0, tied on 15; three networks give 69% of the net gain; `mapsc_prep_all` better on 15 networks, worse on 0, tied on 15; three networks give 69% of the net gain.
The two arms do not spend the same: MAPSC costs about 5 % more. No non-predictive stocking rule with the same extra
spend was run, so the reduction cannot be attributed to the predictions.

## 8. Safety and compliance

Gate behaviour is covered by tests: `test_execution_requires_authorisation`, `test_heuristic_policies_cannot_bypass_hold_or_inactive_rules`, and the frozen `test_recovery_execution_cannot_bypass_safety`.

In the closed loop the frozen Recovery LP reached the safety or compliance gate with 563 weekly plans: 356 executed, 110 rejected by safety, 97 rejected by compliance.
Failed safety checks (all LP-type policies): `capacity` 496.
`capacity` compares each link's share times peak weekly demand with normal plus surge capacity.

Cases with a rejected weekly plan (frozen Recovery LP):

| Network | Start day | Executed | Safety rejected | Compliance rejected |
|---|---|---|---|---|
| val-00031 | 180 | 15 | 11 | 0 |
| val-00031 | 450 | 18 | 8 | 0 |
| val-00036 | 450 | 21 | 5 | 0 |
| val-00039 | 180 | 0 | 0 | 26 |
| val-00039 | 450 | 0 | 0 | 26 |
| val-00040 | 450 | 23 | 3 | 0 |
| val-00042 | 180 | 11 | 15 | 0 |
| val-00042 | 450 | 17 | 9 | 0 |
| val-00043 | 450 | 6 | 2 | 0 |
| val-00046 | 180 | 15 | 11 | 0 |
| val-00046 | 450 | 14 | 4 | 0 |
| val-00051 | 180 | 8 | 10 | 0 |
| val-00051 | 450 | 3 | 4 | 0 |
| val-00054 | 450 | 0 | 0 | 26 |
| val-00055 | 450 | 20 | 6 | 0 |
| val-00056 | 180 | 10 | 4 | 0 |
| val-00056 | 450 | 13 | 13 | 0 |
| val-00057 | 450 | 0 | 0 | 19 |
| val-00058 | 180 | 23 | 3 | 0 |
| val-00058 | 450 | 3 | 2 | 0 |

## 9. Spend-matched non-predictive buffer

Control definition and calibration rule: spec §18.8. Both controls are the frozen reactive workflow plus a constant
stock-multiplier floor, with no forecast or agent signal. Spend target 21,696,267 (mean cost of
`mapsc_prep_high_risk`, tolerance 0.5%); calibrated on spend alone, then outcomes were read.

| Policy | Floor k | Spend (purchase+surge+holding) | Shortage penalty | Critical unmet | Total unmet |
|---|---|---|---|---|---|
| recovery_lp | - | 20649935 | 22891063 | 58111 | 110365 |
| buffer_critical | 1.170 | 21686293 | 20946249 | 54798 | 106939 |
| buffer_uniform | 1.147 | 21693496 | 20915034 | 55286 | 104032 |
| mapsc_prep_high_risk | - | 21696267 | 20504016 | 54281 | 104053 |
| mapsc_prep_all | - | 21690068 | 20526421 | 54281 | 104695 |

Spend gaps to target: buffer_uniform -0.01% (matched), buffer_critical -0.05% (matched).

Paired differences per network (negative = MAPSC or the first policy has fewer units unmet / lower cost):

| Pair | Metric | Mean diff | 95 % CI | Wilcoxon p |
|---|---|---|---|---|
| mapsc_prep_high_risk - buffer_uniform | unmet_critical | -2011 | [-5496, +816] | 0.832 |
| mapsc_prep_high_risk - buffer_uniform | unmet_total | +40 | [-5250, +4918] | 0.482 |
| mapsc_prep_high_risk - buffer_uniform | economic_cost | +5542 | [-610074, +641588] | 0.808 |
| mapsc_prep_all - buffer_uniform | unmet_critical | -2011 | [-5496, +816] | 0.832 |
| mapsc_prep_all - buffer_uniform | unmet_total | +1326 | [-4529, +7118] | 0.443 |
| mapsc_prep_all - buffer_uniform | economic_cost | -6855 | [-618860, +632389] | 0.777 |
| mapsc_prep_high_risk - buffer_critical | unmet_critical | -1035 | [-4239, +1643] | 0.927 |
| mapsc_prep_high_risk - buffer_critical | unmet_total | -5774 | [-11555, -679] | 0.054 |
| mapsc_prep_high_risk - buffer_critical | economic_cost | +19948 | [-809267, +754685] | 0.903 |
| mapsc_prep_all - buffer_critical | unmet_critical | -1035 | [-4239, +1643] | 0.927 |
| mapsc_prep_all - buffer_critical | unmet_total | -4488 | [-10881, +1655] | 0.136 |
| mapsc_prep_all - buffer_critical | economic_cost | +7550 | [-820849, +736518] | 0.935 |
| buffer_uniform - recovery_lp | unmet_critical | -5650 | [-9695, -2437] | <0.001 |
| buffer_uniform - recovery_lp | unmet_total | -12665 | [-18318, -7671] | <0.001 |
| buffer_uniform - recovery_lp | economic_cost | +2087122 | [+841064, +4167962] | <0.001 |
| buffer_critical - recovery_lp | unmet_critical | -6626 | [-11270, -3017] | <0.001 |
| buffer_critical - recovery_lp | unmet_total | -6851 | [-11510, -3190] | <0.001 |
| buffer_critical - recovery_lp | economic_cost | +2072716 | [+711053, +4442908] | <0.001 |

Reading rule (spec §18.8): MAPSC is called better than extra stock only if it has fewer critical unmet units than
the spend-matched uniform buffer with Holm p < 0.05.
* `mapsc_prep_high_risk`: fewer critical unmet units than the uniform buffer by 2011 per network (raw p 0.832, Holm p 1.000): **not distinguished from extra stock**.
* `mapsc_prep_all`: fewer critical unmet units than the uniform buffer by 2011 per network (raw p 0.832, Holm p 1.000): **not distinguished from extra stock**.

## Multiplicity (primary comparisons, Holm)

| Comparison | Raw p | Holm p |
|---|---|---|
| recovery mapsc_prep_all-recovery_lp critical unmet | <0.001 | <0.001 |
| recovery mapsc_prep_high_risk-recovery_lp critical unmet | <0.001 | <0.001 |
| forecast phase3 - gru log_loss | 0.016 | 0.144 |
| detection M3-M1 edge_f1 | 0.032 | 0.256 |
| forecast phase3 - logistic_l2 auprc | 0.044 | 0.308 |
| forecast phase3 - gru auprc | 0.060 | 0.360 |
| forecast phase3 - logistic_l2 log_loss | 0.710 | 1.000 |
| control mapsc_prep_all-buffer_uniform critical unmet | 0.832 | 1.000 |
| control mapsc_prep_high_risk-buffer_uniform critical unmet | 0.832 | 1.000 |
| forecast phase3 - gbdt_lightgbm auprc | 1.000 | 1.000 |
| forecast phase3 - gbdt_lightgbm log_loss | 1.000 | 1.000 |

Comparisons without a p-value (test unsuitable) are left out of the family. Everything not listed here is exploratory.

## Departures from the specification

Recorded before the affected results were read (spec §18.2-18.5): reduced detection sets (val 0-19 selection, val
200-259 report), CROPS penalty floor raised from 0.5 to 2, PELT on the last 120 days, persistence in weeks, single
multi-head GRU.

Made afterwards:

* **Edge metrics for events with no downstream link** are now missing rather than zero. The scorer crashed on such an
  event while scoring MAPSC on the selection networks. The local-threshold summary had already been printed and seen;
  that method has no tuned parameter, and the change moved its edge recall from 0.53 to 0.56 and edge F1 from 0.30 to
  0.31. Detection rate and false alarms were unaffected.
* **26-week closed loop**: run in full (420 runs) in resumable chunks, after the owner asked for it. It supersedes the
  earlier 15-network gate check (`recovery_gate_rows.csv`).
* **Compliance filter of the (s,S) baseline fixed after its results were read.** It is our code, not a frozen gate: when
  every usable source of a product was held, it rescaled shares to 100 % and raised a held one (48 violations in 5 of 60
  cases). It now leaves that product unchanged. Only the 60 (s,S) runs were redone; total unmet moved from 109,963 to
  109,955 per case and violations to 0. The (s,S) settings were not retuned, so they were chosen with the old filter.
  The old rows are in `recovery_ss_superseded_rows.csv`.
* **Primary family** (owner decision, spec §18.7): the Hao comparisons were removed after their p-values had been seen,
  and the three recovery pairs were added before any closed-loop result existed.
* **Matched false-alarm table** (changed after the detection results were read). False alarms are counted as episodes,
  so a detector that alerts almost continuously has few episodes: at threshold 0.01 MAPSC "detects" 100 % of events.
  The table now uses only thresholds above the one with the most episodes. The selected thresholds, chosen before this,
  are not in that region. Read episode rates together with alert precision.
* **Forecasting report** (rewritten after an interrupted run): one horizon at a time, and per-model bootstrap
  intervals added. Same seed and draws; H7 and H14 point values match the interrupted run. Bootstrap p-values are now
  capped at 1.
* **Hao simulator and trigger, corrected after the first fidelity and val results were read.** The paper specifies
  replenishment (order what unfinished downstream orders still require) and make-to-order, whole-order fulfilment; we
  had used an order-up-to rule with part shipments. The paper-style run now also stays in localisation mode after the
  first upward changepoint. Unspecified settings were chosen before the rerun and not adjusted after it. The first
  result is kept in `hao_fidelity_superseded.json`. Val rows are unaffected (rerun: identical event by event).
* **Scikit-learn version.** The frozen Phase 3 models were saved with 1.9.1 and are loaded with 1.10.0, which warns
  that results may differ. Val AUPRC and log loss at all four horizons match a committed candidate in
  `results/v2/phase3_metrics.json`, so no effect was seen on val.
* **Spend-matched buffer control added** (owner request, spec §18.8) after the closed-loop results were read. Its two
  primary tests joined the Holm family, so the adjusted p-values of the other primary comparisons are larger than in
  earlier versions of this report. Calibration read spend only. The floor is written into the execution log by our code
  with the preparedness gate's only stock check (limit [1, 3]); Phase 7R is unchanged.
* **Earlier statement withdrawn:** the closed-loop table previously showed 0 rule violations for the LP-type policies.
  The frozen cycle never records that field, so those zeros were not measurements. The column now says "not measured".
