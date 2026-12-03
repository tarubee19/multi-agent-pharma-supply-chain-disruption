# Phase 4 report: probabilistic impact forecasting and scenario generation

All numbers come from `results/v2/phase4/impact_metrics.json` and `scenario_metrics.json`.
"Test" is the IID held-out split; OOD splits are labelled. CIs are 95% **network-cluster bootstrap**
intervals (seed 0). Everything is **synthetic** (PharmaNet-Disrupt v2) and is not a claim about real
supplier outcomes.

## 1. Objective and relationship to Phase 3

Phase 3 gives F_i(H) = P(new disruption at node *i* within H days | information at *t*). Phase 4 keeps
**occurrence**, **type**, **impact** and **downstream consequence** separate:
* q_i(k) = P(type k | onset)
* severity / capacity loss, duration and the simulator ramp parameters
* consequences computed with the **unchanged v1 simulator**

These are assembled into weighted scenarios for Phase 5. A high-risk node is not assumed to be a
high-impact node: impact is simulated through the network.

## 2. Targets (as implemented)

| Target | Definition (verified in code) |
|---|---|
| Unit | Phase 1 node onset (episode start); primary event = the highest-severity event starting that day at that node. There are 0 same-day multi-event onsets in any split |
| Type | 6 types; applicability by tier — manufacturers: quality, regulatory, logistics, disaster, discontinuation; API makers: API shortage, disaster. Inapplicable types get probability exactly 0 |
| Severity = capacity loss | the simulator's own `severity`: 1 − floor (capacity events), transit loss (logistics), 1 (discontinuation, permanent loss of one product line) |
| Severity category | mild < 0.5 ≤ moderate < 0.75 ≤ severe < 0.95 ≤ catastrophic. Logistics is "mild" by construction |
| Duration | end − start in days (known, including beyond day 730); discontinuation is permanent |
| Not predicted, sampled jointly | ramp speeds θ_down / θ_up, quality reject rate, logistics lead-time multiplier |
| Downstream | counterfactual v1 simulation (scenario run minus a run with planned maintenance only, same seed), window (t, t + 240]: incremental unmet demand (all / critical), shortage product-days (> 2% unmet), products short, sites and product lines impaired (`cap_eff` < 90% of baseline), max inventory depletion, delivery shortfall, API availability drop |

## 3. Dataset sizes

Rows are onset × weekly prediction day t ∈ [onset − 60, onset − 1] with the node in the risk set.
Each onset's rows have total weight 1.

| Split | Onsets | Without a prediction row (onset < day 7) | Rows |
|---|---|---|---|
| train | 8,740 | 123 | 68,759 |
| val | 1,754 | 23 | 13,803 |
| test | 1,656 | 17 | 13,149 |
| ood_severe / network / noise / signal | 1,380 / 1,682 / 928 / 808 | 29 / 27 / 11 / 16 | 10,572 / 13,174 / 7,353 / 6,346 |

Train type mix: quality 34%, API 20%, disaster 16%, logistics 13%, regulatory 9%, discontinuation 8%.

## 4. Feature availability and leakage controls

* **Predictors:** the 150 Phase 3 as-of features at t < onset, from the cached Phase 3 tables. These
  apply `observation_time ≤ t`, entity resolution from text, and no hidden columns.
* **Targets only:** event parameters, downstream outcomes, hidden health, pathway and event ids are
  never inputs.
* **Prediction-time forecasting** (`scenarios.py`) reads only observable tables plus a **digital
  twin** (v1 network parameters from the network seed) stripped to *planned maintenance* (announced
  in advance).
* **Perfect information** (`impact_evaluate.PerfectInformation`, `oracle_occurrence_generator`)
  is the only code that reads event truth. A test checks that it is not imported anywhere else.

## 5. Event-type model

Validation log loss, overall: historical 1.194, **multinomial logistic C = 0.01: 1.005 (selected)**,
logistic C = 0.1: 1.007, HGB: 1.016.

| Split | Log loss (historical → selected) | Brier | Accuracy | Δ log loss [95% CI] |
|---|---|---|---|---|
| test | 1.194 → **1.008** | 0.625 → 0.532 | 0.53 → 0.61 | −0.187 [−0.208, −0.167] |
| ood_severe | 1.119 → 0.960 | | | [−0.186, −0.137] |
| ood_network | 1.217 → 0.998 | | | [−0.242, −0.193] |
| ood_noise | 1.164 → 1.026 | | | [−0.174, −0.114] |
| ood_signal | 1.199 → 0.996 | | | [−0.237, −0.167] |

**Per class (test, argmax):**

| Type | Precision | Recall | Mean q vs frequency |
|---|---|---|---|
| quality | 0.52 | 0.93 | 0.342 vs 0.331 |
| API | 0.75 | 0.99 | 0.196 vs 0.202 |
| discontinuation | 0.86 | 0.61 | |
| logistics | 0.76 | 0.18 | |
| regulatory | 0.46 | 0.17 | |
| natural disaster | 0.86 | 0.09 | 0.154 vs 0.150 |

**By tier (test log loss):** manufacturers 1.186 (historical 1.427); API makers 0.538 (historical
0.580).

**Interpretation:**
* **Probabilities are calibrated on average** for every class (`figures/v2/p4_type_calibration.png`).
* **Argmax recall is low for disasters, logistics and regulatory.** Their leading signals (storm and
  port forecasts, warning letters) are weak or short-lived, so most such onsets look like quality
  failures. This is why scenarios **sample** types from q rather than taking the argmax.
* **No classes are grouped.** The smallest class has 665 train onsets.

## 6–8. Severity (= capacity loss) and duration models

The selection rule is set before evaluation: lowest mean relative **validation** CRPS among the
sampling methods.

| Method | Validation relative CRPS |
|---|---|
| **historical joint by type (selected)** | 1.000 |
| independent | 1.009 |
| conditional joint (HGB median + joint residuals) | 1.010 |

**Test:**

| Method | Severity MAE | RMSE | CRPS | 50 / 80 / 95% coverage | Duration MAE / MedAE (d) | log-dur CRPS | 50 / 80 / 95% coverage |
|---|---|---|---|---|---|---|---|
| A historical (selected) | 0.118 | 0.140 | **0.0780** | 0.51 / 0.85 / 0.97 | 86 / 57 | **0.500** | 0.50 / 0.84 / 0.97 |
| D conditional joint | 0.120 | 0.142 | 0.0791 | 0.48 / 0.77 / 0.92 | 86 / 60 | 0.507 | 0.49 / 0.80 / 0.93 |
| C independent | 0.120 | 0.143 | 0.0794 | 0.47 / 0.78 / 0.91 | 86 / 60 | 0.505 | 0.49 / 0.79 / 0.93 |
| B mean (point) | 0.119 | 0.140 | 0.1190 | 0 / 0 / 0 | 86 / 57 | 0.750 | 0 / 0 / 0 |
| HGB quantile regression | 0.119 | – | pinball(0.5) 0.0596 | 80%: 0.84 | – / 57 | – | 80%: 0.76 |

* **Paired difference (D − A), test:** severity CRPS +0.0013 [+0.0003, +0.0023]; log-duration CRPS
  +0.007 [+0.0001, +0.013]. **Conditioning on prediction-time features makes impact slightly worse.**
  The leading signals inform *whether* a disruption happens much more than *how bad* it is. In the
  generator the health effect on severity is small (−0.08 · Q).
* **Point predictions are not enough:** the mean model has a far worse CRPS (0.119) and zero interval
  coverage.
* **Coverage:** historical over-covers (80% intervals cover 85%). The conditional sampler is near
  nominal in-distribution. Spread calibration (2-fold over val networks) left the scale at 1.0 (80%
  coverage 0.77 / 0.79).
* **Duration exceedance Brier, historical (test):** P(> 30 d) 0.103, P(> 90 d) 0.180, P(> 180 d) 0.162.
  The mean model scores 0.175 / 0.280 / 0.256.
* **Severity categories** are hard: category Brier 0.565, with severe and catastrophic often confused
  (`p4_severity_distributions.png`).
* **By type, historical, test:**

  | Type | Severity MAE | Severity 80% coverage | Duration MedAE (days) |
  |---|---|---|---|
  | regulatory | 0.08 | 0.90 | 170 |
  | logistics | 0.08 | – | 13 |
  | quality | 0.15 | 0.91 | 69 |
  | API | 0.12 | – | 74 |
  | disaster | 0.11 | 0.74 | 20 |

* **By tier, severity MAE:** manufacturers 0.119, API makers 0.116. Every draw stays within its
  physical bounds.

## 9. Joint uncertainty strategy

* **Within an event:** the selected sampler draws a **whole historical event of the same type (and
  tier, when ≥ 30 are available)**. Severity, duration, ramps, reject and lead-time multiplier
  therefore always come from a physically realised combination.
* **Dependence check (test, Spearman of severity vs log-duration):**

  | Type | Truth | Historical | Independent |
  |---|---|---|---|
  | quality | 0.08 | 0.05 | 0.01 |
  | regulatory | 0.16 | 0.06 | −0.19 |
  | disaster | 0.10 | 0.11 | – |

  Dependence in the generator is weak, so independent sampling costs little (C vs A, §16). The joint
  design matters most for keeping ramps and severity consistent.
* **Across nodes:** dependence comes from shared roots (§11).

## 10. Scenario generation (`mapsc/forecast/scenarios.py`)

1. **Risk.** F(H) = `p_cal_monotone` → probability mode → API mode → clip to [0, 0.999] → running
   maximum over H. Changes are reported in `meta.transform_report`.
2. **Timing.** Interval probabilities are p(1–7) = F7, p(8–14) = F14 − F7, p(15–30), p(31–60), and
   p(none ≤ 60) = 1 − F60, all non-negative and summing to 1. The onset day is uniform within its
   interval, and nothing is generated beyond 60 days.
3. **Types.** p_ik = F60 · q_ik. A manufacturer with no product line gets q(discontinuation) = 0,
   renormalised (55 of 1,378 test manufacturers).
4. **Correlation** (§11) and **idiosyncratic** draws; at most one onset per node, the earliest
   (Phase 1 episode rule).
5. **Impact** from per-(node, type) draw banks; a regional root shares a single draw.
6. **Weights.** Monte Carlo with N draws (seeded). All no-disruption draws collapse into scenario
   `S_NONE`; each disruptive draw has weight 1/N.
   * test: weight sums are 1 ± 2·10⁻¹⁶
   * mean no-disruption weight 0.716, against the independence-analytic 0.698
7. **Simulation.** Each disruptive scenario runs through the adapter and the v1 simulator.

**Horizon consistency** (Phase 3 test predictions): 1.94% of node-days violate monotonicity. Raw =
calibrated at every horizon (Phase 3 chose "raw").

| H | Node-days changed by `p_cal_monotone` | Brier (cal → mono) | Log loss | AUPRC | ECE |
|---|---|---|---|---|---|
| 7 | 0% | – | – | – | – |
| 14 | 0.53% | 0.01326 → 0.01319 | 0.0669 → 0.0668 | 0.087 → 0.103 | 0.0011 → 0.0014 |
| 30 | 0.66% | 0.02763 → 0.02769 | 0.1242 → 0.1244 | – | – |
| 60 | 1.11% | 0.05349 → 0.05351 | – | – | – |

The adjustment is essentially free in probability quality and removes the incoherence that interval
probabilities cannot tolerate.

## 11. Correlated events

* **ρ_k** (train share of onsets that belong to a multi-node root): natural disaster 0.724,
  logistics 0.287 (corridor, ≤ 7 d), discontinuation 0.012 (parent, ≤ 30 d); 0 otherwise.
* **Mechanism.** The root probability is max_i ρ p_ik, and each node is hit with probability
  ρ p_ik / max. Marginals are preserved and nodes are **not** forced to fail together: on test, a
  shared root hits 1.57 nodes on average.
* **Result.** Regional co-failure (≥ 2 onsets in one region within 60 d) is predicted at 2.2% vs
  2.0% realised on test. On the 60-network-day ablation subset, the predicted rate is 2.1% with correlation and 1.6% without; no co-failure was realised there, so the subset cannot discriminate.
* **One root, one event:** each root is one type (tested). A disaster root has one shared severity
  and duration, and is simulated as per-node capacity events, so unaffected sites in the region stay
  unaffected (tested).
* **API shortages** reach customer sites **only through simulated API stocks**; customers get no
  separate onset.

## 12. Physical simulator integration (`scenario_adapter.py`; v1 code unchanged, `git diff v1-baseline -- mapsc/sim` empty)

**Event-level check:** 200 test onsets. For each, the true event is simulated with its **true**
parameters (E), and that is compared with 15 draws from each impact method, given the true type and
onset.

| Metric | True mean | Historical (selected): 80% coverage / CRPS | Conditional joint: 80% coverage | Mean (point): 80% coverage |
|---|---|---|---|---|
| incremental unmet fraction | 0.0254 | 0.81 / 0.0100 | 0.81 | 0.47 |
| critical unmet fraction | 0.0228 | 0.86 | 0.88 | 0.65 |
| shortage product-days | 43.4 | 0.83 / 17.6 | 0.81 | 0.47 |
| products short | 0.95 | 0.93 | 0.94 | 0.72 |
| sites impaired | 0.89 | 0.95 | 0.94 | 0.86 |
| max inventory depletion | 0.81 | 0.92 | 0.92 | 0.78 |
| delivery shortfall | 0.043 | 0.74 | 0.73 | 0.27 |

**Simulated consequences are physically sensible by type** (true means per event):

| Type | Shortage product-days | Unmet fraction | Note |
|---|---|---|---|
| regulatory | 114 | 0.052 | |
| quality | 84 | 0.047 | |
| discontinuation | 45 | 0.039 | |
| API shortage | 8.8 | 0.006 | buffered by API stocks, yet 1.1 sites impaired |
| disaster | 8.6 | 0.009 | |
| logistics | 6.8 | 0.004 | |

The simulation set covers everything the brief lists:

| Case | Where it is evaluated |
|---|---|
| no disruption | `S_NONE` |
| individual site disruptions | event level |
| API-maker disruptions | event level |
| correlated multi-site disruptions | shared roots |
| regional disruptions | disaster roots |
| severe and prolonged disruptions | regulatory and 1.5× / severe modes |
| low-probability, high-impact scenarios | CVaR tails (§13) |

## 13. Scenario quality vs realised held-out outcomes (test: 100 networks × t ∈ {180, 450} = 200 network-days, N = 200)

The realised outcome = actual onsets in (t, t + 60] at nodes not already disrupted, with impact from
simulating the actual events (E) through the same adapter.

| Quantity | Predicted mean / realised | P(> 0) pred / real | CRPS (model / no-disruption F) | 80% coverage* | CVaR90 pred / real |
|---|---|---|---|---|---|
| onsets | 0.345 / 0.305 | 0.284 / 0.23 | **0.236 / 0.305** | 0.94 | 1.61 / 1.75 |
| unmet fraction | 0.0109 / 0.0137 | 0.162 / 0.175 | **0.0128 / 0.0137** | 0.90 | 0.105 / 0.133 |
| critical unmet fraction | 0.0096 / 0.0086 | 0.119 / 0.130 | 0.0083 / 0.0086 | 0.89 | 0.096 / 0.084 |
| shortage product-days | 19.7 / 19.4 | 0.161 / 0.175 | **18.0 / 19.4** | 0.89 | 184 / 177 |
| products short | 0.358 / 0.355 | – | **0.319 / 0.355** | 0.92 | 2.97 / 2.80 |
| sites impaired | 0.318 / 0.310 | 0.223 / 0.21 | **0.255 / 0.310** | 0.93 | 1.95 / 2.0 |

\* With about 72% of the mass at zero, interval coverage is inflated (a realised 0 lies inside most
intervals). The informative checks are P(> 0), CRPS against the no-disruption baseline, and the tail
(CVaR). The PIT histograms (in JSON) show the expected spike at the zero mass.

* **Severe shortage** (critical unmet ≥ 1% or ≥ 30 shortage product-days; fixed in advance): mean
  predicted probability 0.127 vs frequency 0.135. Brier 0.1155 vs climatology 0.1168, so **almost no
  skill** beyond calibration-in-the-large.
* **Onset timing (share of events by interval):**

  | Interval | 1–7 d | 8–14 d | 15–30 d | 31–60 d |
  |---|---|---|---|---|
  | predicted | 0.10 | 0.12 | 0.26 | 0.52 |
  | realised (61 onsets) | 0.16 | 0.15 | 0.20 | 0.49 |

* **Types, expected vs realised** over 200 network-days:

  | Type | Expected | Realised |
  |---|---|---|
  | quality | 24.3 | 21 |
  | API | 14.1 | 12 |
  | disaster | 10.9 | 4 |
  | regulatory | 6.5 | 10 |
  | logistics | 7.4 | 10 |
  | discontinuation | 5.7 | 4 |

  Disaster is over-predicted; the counts are small.

## 14. Downstream impact evaluation

* **Event level:** §12.
* **Network level:** §13.
* **Pooled tail** (mixture of all predictive distributions vs realised, test):

  | Quantity | Quantile | Predicted | Realised |
  |---|---|---|---|
  | shortage product-days | q90 | 52 | 54 |
  | | q95 | 147 | 137 |
  | | q99 | 364 | 327 |
  | unmet fraction | q90 | 0.017 | 0.017 |
  | | q95 | 0.071 | 0.081 |
  | | q99 | 0.235 | 0.323 |
  | products short | q95 | 3 | 3 |
  | | q99 | 5 | 4 |

  Tails are reproduced well for shortage-days and products. The extreme tail of unmet demand is
  under-stated by about 27% at q99.
* **Expected impact error:** unmet fraction −0.0028 (under-prediction, about 20%); shortage
  product-days +0.3; products short +0.003. The unmet under-prediction is partly definitional: the
  realised outcome includes events at nodes already disrupted at *t* and repeated events per node,
  which the scenario rules exclude by design (Phase 1 risk set and episodes).

## 15. OOD results (selected generator unless stated; 20 networks × 2 days = 40 network-days per split)

| Split | Onsets pred / real | Unmet frac pred / real | CVaR90 shortage-days pred / real | Severe-shortage Brier / climatology |
|---|---|---|---|---|
| ood_severe | 0.331 / **0.675** | 0.012 / **0.047** | 205 / 406 | 0.231 / 0.210 |
| ood_severe, severe-regime mode | 0.534 / 0.675 | 0.020 / 0.047 | 280 / 406 | 0.215 / 0.210 |
| ood_network | 0.661 / 0.725 | 0.012 / 0.020 | 275 / 395 | 0.233 / 0.219 |
| ood_noise | 0.388 / 0.375 | 0.012 / 0.020 | 193 / 204 | 0.159 / 0.160 |
| ood_noise, noisy-regime mode | 0.372 / 0.375 | 0.012 / 0.020 | 193 / 204 | 0.163 / 0.160 |
| ood_signal | 0.395 / 0.275 | 0.018 / 0.028 | 217 / 331 | 0.130 / 0.144 |

**CRPS still beats the no-disruption baseline in every split** (e.g. ood_severe onsets: 0.494 vs
0.675). However:
* **Severe regime:** occurrence is under-predicted about 2×, impact about 4×, and the tail about 2×.
  The "severe" probability mode recovers most of the occurrence gap but not the impact gap, because
  the regime also shifts **severity**, which the historical impact sampler cannot see.
* **Structural and observation shifts:** occurrence is roughly right, but expected impact is
  under-predicted by 35–40%.

## 16. Ablations and sensitivity (test subset: 30 networks × 2 days = 60 network-days, N = 150, identical seeds; paired cluster bootstrap)

| Variant | E[onsets] (real 0.25) | CRPS onsets | E[unmet] (real 0.0106) | CRPS unmet | CVaR90 shortage-days (real 140) | Paired Δ CRPS vs selected [95% CI] |
|---|---|---|---|---|---|---|
| **selected** | 0.332 | 0.206 | 0.0098 | 0.01084 | 168 | – |
| D conditional joint impact | 0.332 | 0.206 | 0.0100 | 0.01077 | 172 | unmet −0.00007 [−0.0003, 0.0001] |
| B mean impact | 0.332 | 0.206 | 0.0096 | 0.01095 | 166 | unmet **+0.00011 [+0.00001, +0.00022]** |
| C independent impact | 0.337 | 0.205 | 0.0100 | 0.01066 | 172 | unmet −0.0002 [−0.0004, 0.0001] |
| no uncertainty (point impacts) | 0.332 | 0.206 | 0.0105 | 0.01105 | 176 | unmet **+0.0002 [+0.0001, +0.0004]**; shortage-days **+0.25 [+0.01, +0.53]**; products **+0.010 [+0.005, +0.016]** |
| G historical risk | 0.337 | 0.218 | 0.0096 | 0.01071 | 161 | onsets +0.013 [−0.008, +0.037] |
| no type model | 0.341 | 0.206 | 0.0098 | 0.01072 | 164 | n.s. |
| no correlation | 0.343 | 0.208 | 0.0099 | 0.01057 | 167 | n.s.; predicted co-failure 1.6% vs 2.1% with correlation (0 realised in this subset) |
| no dependency graph (API → site ignored) | 0.332 | 0.206 | 0.0091 | 0.01085 | 160 | n.s.; expected unmet −8%, products short −12% |
| scale 0.7 | 0.241 | 0.201 | 0.0071 | 0.01054 | 126 | unmet **−0.0003 [−0.0005, −0.0001]** |
| scale 1.5 | 0.515 | 0.251 | 0.0156 | 0.01143 | 224 | onsets **+0.046 [+0.018, +0.077]**; unmet **+0.0006** |
| severe regime | 0.528 | 0.254 | 0.0161 | 0.01156 | 227 | onsets **+0.048 [+0.015, +0.082]** |
| noisy regime | 0.331 | 0.209 | 0.0102 | 0.01078 | 168 | n.s. |
| API historical / API shrink | 0.330 / 0.332 | 0.221 / 0.213 | 0.0097 / 0.0098 | – | – | shrink: onsets **+0.008 [+0.0004, +0.018]** |
| Phase 3 logistic forecaster | 0.321 | 0.213 | 0.0098 | 0.01085 | 169 | n.s. |
| oracle occurrence (evaluation only) | 0.300 | **0.049** | 0.0078 | 0.00985 | 133 | onsets **−0.156 [−0.244, −0.054]**; products **−0.148** |

(Bold = the CI excludes 0; n.s. = not significant.)

**Readings:**
1. **Occurrence risk is the dominant source of scenario error.** Knowing which nodes fail (oracle)
   cuts the onset CRPS by 76%. Every impact-model variant moves CRPS by less than 3%.
2. **Representing impact uncertainty matters.** Point impacts are significantly worse on three
   outcome scores.
3. **The learned Phase 3 risk is better than historical risk** on onset CRPS (0.206 vs 0.218), but
   the paired CI includes 0 at this sample size. The learned API-maker risk is at least as good as
   both API alternatives.
4. **Probability scaling changes the tail roughly in proportion:** CVaR90 is 126 / 168 / 224 at
   0.7× / 1× / 1.5×. On IID data, 1.5× and "severe" are significantly worse calibrated, as expected.
   Phase 5 should test decisions against these modes.
5. **Power.** 60 network-days contain only 15 realised onsets, so differences below about 5% are not
   resolvable. Effects that are not significant are reported as such, not as equivalence.

## 17. Real-world plausibility (FDA / ASHP / ASPE; a plausibility check only)

**Causes.**
* An FDA review cited by ASHP found that more than 60% of shortages from 2013–2017 stemmed from
  quality problems. Of 2024 shortages, ASHP attributes 17% to manufacturing issues, 9% to Hurricane
  Helene, 9% to business decisions, 8% to supply and demand and 2% to raw materials. Manufacturers
  gave no reason for 55% of shortages.
* Synthetic (shortages ≥ 14 d at the single hospital):

  | Cause | Synthetic share | Real-world evidence | Verdict |
  |---|---|---|---|
  | quality | 36% | dominant (FDA review) | **consistent** |
  | regulatory | 16% | – | – |
  | API (raw material) | 18% | 2% | **over-represented** |
  | demand | 14% | – | – |
  | disaster | 10% | about 9% (2024) | **consistent** |
  | discontinuation | 4% | – | – |

  Real data cannot separate API supply problems hidden inside "manufacturing" or "unknown" reasons,
  so the API comparison is only indicative.

**Durations: not plausible as national shortages.**

| Source | Median duration |
|---|---|
| synthetic (single hospital, window-limited), all | 15 d |
| synthetic, shortages ≥ 14 d | 57 d |
| ASPE, FDA data 2018–2023 (injectables) | 4.6 years |
| ASPE, oral products | 1.6 years |
| FDA Drug Shortage Database (Nov 2023 snapshot) | 24 months |

These measure different things: national market shortages versus local stock-outs over a 2-year
simulation. The synthetic **supplier-event** durations (quality median 117 d, regulatory 263 d) are
closer to plausible plant-remediation times, but there is no public supplier-level duration data to
validate them.

**Product form.**
* Synthetic: 83% of shortages ≥ 14 d involve sterile injectables or biologics.
* Real: injectables are 50–70% of new shortages each year (ASHP), and 71% of 2025 shortages (USP).
* The synthetic share is plausible but high.

**Not comparable at all:**
* supplier-level onset probabilities
* leading-signal timing
* capacity loss
* API-to-site propagation

Public shortage records only list shortages after they are reported, with incomplete causes.

## 18. Limitations and failure cases

1. **Impact is not predictable from leading signals here.** Feature-conditional severity and duration
   models lose to historical by-type distributions. The selected sampler is therefore historical, so
   impact uncertainty is essentially **type-conditional, not node-conditional**.
2. **Severity-regime shift is not captured.** Under ood_severe, impacts are under-predicted about
   4×. A recalibration or regime-detection step would be needed before trusting tails in a harsher
   world.
3. **Severe-shortage probability has almost no skill** beyond climatology at network-day level.
4. **Impact is computed from the nominal operating state of the twin,** not the true inventory state
   at t (which is unobservable). Realised impacts that include already-ongoing events are
   systematically larger, about 20% on test.
5. **Disaster type is over-predicted and regulatory under-predicted** at scenario level. The type
   model's argmax recall is low for disaster, logistics and regulatory.
6. **Single-hospital buyer;** shortage durations are much shorter than real national shortages.
7. **Uniform onset within each interval;** nothing beyond 60 days.
8. **Small samples:** ablations use 60 network-days and OOD 40 per split.
9. **Bugs found and fixed during the runs:**
   * a discontinuation drawn for a manufacturer with no product line
   * an empty events table when every draw is no-disruption
   * NaN instead of 0 impact in the graph ablation (the variant was rerun with
     `v2_p4_rerun_variant.py` and metrics rebuilt from raw results)

## 19. Phase 5 interface

```python
from mapsc.forecast.predict import RiskForecaster
from mapsc.forecast.scenarios import ScenarioGenerator
from mapsc.forecast.scenario_adapter import network_twin, to_sim_events, run
fc  = RiskForecaster.load("results/v2/models/selected")
gen = ScenarioGenerator.load("results/v2/phase4/generator")
res = gen.generate(tables, prediction_day=t, risk_forecaster=fc, twin=network_twin(split, i), n_scenarios=1000, seed=0,
                   probability_mode="nominal",        # | scale_0.7 | scale_1.5 | severe | noisy | historical
                   api_mode="learned",                # | historical | shrink
                   active_nodes=currently_disrupted,  # handled by Phase 5 recovery, excluded from new-onset sampling
                   simulate=True)
res.scenarios  # scenario_id, weight (sum 1; S_NONE = no disruption), n_events, n_roots, simulated impact metrics
res.events     # scenario_id, root_id, shared_root, node_id, tier, event_type, onset_day, severity (=capacity loss), duration,
               # permanent, theta_down/up, reject_rate, leadtime_mult, link_id, exposed_sites/apis/products
res.node_risk  # per node: p_raw/p_cal/p_cal_monotone_H, F_H (after mode), p_1_7..p_31_60, p_none_60, q_<type>, provenance
res.meta       # versions (probability, type and impact model), seed, mode, transform report, weight checks
```

**How Phase 5 should consume it:**
* For a candidate preparation plan, convert each scenario's `events` with `to_sim_events`, add the
  plan's actions, and run the simulator (or the optimiser's own model) on the same twin.
* Weight the outcomes by `weight`. A two-stage stochastic programme uses `events` as the second-stage
  uncertainty.
* `scenarios` impact columns are the **do-nothing** consequences.
* Use the probability modes for robustness.
* **The perfect-information reference is not reachable from this interface.** It exists only in
  `impact_evaluate` for evaluation.

## 20. Reproduction

```
python experiments/v2_p3_build_tables.py               # if cache/v2p3 is absent
python experiments/v2_p4_impact.py                     # ~17 min: type and impact models, evaluation, generator
python experiments/v2_p4_scenarios.py                  # ~75 min (2 CPU): network-day scenarios, ablations, OOD
python experiments/v2_p4_scenarios.py --from-raw       # rebuild metrics from results/v2/phase4/scenario_raw.joblib
python experiments/v2_p4_figures.py
python -m pytest -q tests
```

## 21. Files

**New code:**
* `mapsc/forecast/{impact_dataset,event_type,impact_models,impact_calibration,impact_evaluate,scenario_adapter,scenarios}.py`
* `experiments/v2_p4_{impact,scenarios,figures,rerun_variant}.py`
* `tests/test_v2_impact.py`

**Docs:** `docs/v2/PHASE4_DESIGN.md`, `docs/v2/PHASE4_REPORT.md`.

**Outputs:**
* `results/v2/phase4/`: generator; impact models (historical, mean, independent, joint); historical
  type model; `impact_metrics.json`, `scenario_metrics.json`, `plausibility_synthetic.json`; per
  network-day and event-level parquet files; raw results
* figures: `figures/v2/p4_*.png` (9)

**Modified:** none of v1, Phase 1, 2 or 3 (git diff empty for `mapsc/sim`, `mapsc/sim2`, all Phase 1–3
forecast modules, models and results).

## 22. Tests

`python -m pytest -q tests` → **47 passed, 0 failed**:
* Phases 1–3: 31
* Phase 4: 16

| Brief item | Test |
|---|---|
| 1, 13: no hidden inputs | AST check of imports and source in `scenarios.py` |
| 2: future observations cannot change scenarios | future-record perturbation leaves scenarios and events identical |
| 3, 5, 6, 7, 8, 9: validity | across 5 probability modes |
| 4: physical bounds | bounds and discontinuation line |
| 10, 15: reproducibility | identical with the same seed, different with another seed |
| 11: v1 simulator unchanged | git diff against `v1-baseline` |
| 12: adapter semantics | capacity drop, logistics, discontinuation, a regional event on one node leaves sister sites untouched |
| 14: perfect information isolated | grep and attribute checks |

Also covered: dataset integrity, split contamination, the all-disrupted edge case, and the documented
transform behaviour.

## 23. Acceptance criteria and recommendation

| # | Criterion | Evidence |
|---|---|---|
| 1 | Event-type probabilities | §5; beats historical on test and all OOD splits with CIs |
| 2 | Severity distributions | §6–8, `p4_severity_distributions.png`, `p4_capacity_loss_cdf.png` |
| 3 | Duration distributions | §6–8, `p4_duration_distributions.png`, exceedance Brier |
| 4 | Capacity-loss distributions | = simulator severity; §6–8 by type and tier, bounds test |
| 5 | Downstream via the existing simulator | §12, adapter tests, `p4_predicted_vs_observed_impact.png` |
| 6 | Uncertainty and dependence | §9, §11; no-uncertainty ablation significantly worse |
| 7 | Timing coherent with Phase 3 | §10; interval probabilities from `p_cal_monotone`; test 7 |
| 8 | No-disruption scenario | `S_NONE`, mean weight 0.72; test 6 |
| 9 | Correlation without forced co-failure | 1.57 nodes per shared root; co-failure 2.2% vs 2.0% |
| 10 | Valid, reproducible weights | sums 1 ± 2e-16; tests 5, 10, 15 |
| 11 | Quality vs held-out outcomes | §13 (200 test network-days), §14 |
| 12 | OOD and probability scaling | §15, §16, `p4_probability_sensitivity.png` |
| 13 | Historical-risk and perfect-information baselines | G and oracle-occurrence in §16; E as truth in §12–14 |
| 14 | Phase 5 interface | §19; exercised for every network-day in §13–16 |
| 15 | All tests pass | 47 / 47 |
| 16 | Earlier phases unchanged | §21 git diff |
| 17 | Report and plots | this file and 9 figures |

**Ready for Phase 5: yes, with explicit caveats for the optimiser design.**
1. **Optimise against `events` + `weight`,** and evaluate plans under the nominal, 0.7×, 1.5× and
   severe modes. Tails move roughly in proportion to the probability scale.
2. **Do not trust tail magnitudes under a severity-regime shift** (about 4× under-prediction). Add a
   stress scenario set or a severity multiplier.
3. **Treat impact uncertainty as type-level.** Node-specific severity prediction did not work.
4. **Decision value must be measured in Phase 5:** occurrence risk dominates scenario error, so it is
   an open question whether the Phase 3 risk beats historical risk *in decisions*. Phase 4 cannot
   show it at this sample size.
