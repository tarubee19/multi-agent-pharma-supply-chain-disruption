# Phase 3 report: calibrated proactive supplier-disruption forecasting

All numbers come from `results/v2/phase3_metrics.json`, produced by one run of
`experiments/v2_p3_forecasting.py`. Unless stated otherwise, CIs are 95% **network-cluster bootstrap**
intervals: 200 resamples on test and 100 on OOD, seed 0, with 400 test clusters and 200 per OOD split.
All data are **synthetic** (PharmaNet-Disrupt v2). Nothing here is evidence about real FDA events.

## 1. Task

For a supply node *i* (manufacturer site or API maker) that is disruption-free on prediction day *t*,
the models estimate **P(a new disruption episode starts at i within (t, t+H] | information observed
by t)** for H ∈ {7, 14, 30, 60}. Every forecast is made **before onset**; ongoing disruptions are never
scored as predictions.

## 2. Prediction unit and risk set

* **Unit:** one (node, weekly prediction day t ∈ {6, 13, …, 727}) row. Labels come unchanged from
  Phase 1 (`labels.py`).
* **Risk set:** rows where an episode is active at *t* are removed. For horizon H, rows with
  `yH = −1` (right-censored: no onset observed and t + H > 729) are excluded.
* **Splits:** network-disjoint. A separate chronological check with an embargo is in §9.

## 3. Dataset sizes and base rates (rows used per horizon / positives / base rate)

| Split | Node-days | Removed (active) | Rows kept | H=7 | H=14 | H=30 | H=60 |
|---|---|---|---|---|---|---|---|
| train | 1,346,904 | 171,180 | 1,175,724 | 1,165,096 / 8,617 / 0.74% | 1,154,553 / 17,072 / 1.48% | 1,133,644 / 35,847 / 3.16% | 1,082,581 / 68,759 / 6.35% |
| val | 269,880 | 36,041 | 233,839 | 231,732 / 1,731 / 0.75% | 229,644 / 3,419 / 1.49% | 225,493 / 7,162 / 3.18% | 215,385 / 13,803 / 6.41% |
| test | 268,840 | 33,024 | 235,816 | 233,692 / 1,639 / 0.70% | 231,582 / 3,253 / 1.40% | 227,407 / 6,829 / 3.00% | 217,167 / 13,149 / 6.05% |
| test_ood_severe | 135,720 | 27,949 | 107,771 | 106,834 / 1,351 / 1.26% | 105,906 / 2,661 / 2.51% | 104,064 / 5,584 / 5.37% | 99,679 / 10,572 / 10.61% |
| test_ood_network | 250,744 | 34,225 | 216,519 | 214,561 / 1,655 / 0.77% | 212,614 / 3,286 / 1.55% | 208,776 / 6,878 / 3.29% | 199,400 / 13,174 / 6.61% |
| test_ood_noise | 136,656 | 19,073 | 117,583 | 116,513 / 917 / 0.79% | 115,447 / 1,819 / 1.58% | 113,339 / 3,815 / 3.37% | 108,228 / 7,353 / 6.79% |
| test_ood_signal | 138,632 | 16,782 | 121,850 | 120,732 / 792 / 0.66% | 119,619 / 1,572 / 1.31% | 117,411 / 3,312 / 2.82% | 111,991 / 6,346 / 5.67% |
| val_stress | 269,880 | 36,041 | 233,839 | 231,732 / 1,731 / 0.75% | 229,644 / 3,419 / 1.49% | 225,493 / 7,162 / 3.18% | 215,385 / 13,803 / 6.41% |

`val_stress` is the validation OOD proxy: the same networks with 40% of numeric records and 30% of alerts removed and observation times delayed by 10 days. It is used only for model selection. Censored rows are those with yH = −1 and no observed onset.

* **Training rows:** **biweekly** prediction days (t ≡ 6 mod 14) of all 2,000 train networks
  (≈ 590k rows). A first run on all weekly rows ran out of memory on this 7 GB machine.
* **Evaluation rows:** every weekly day on val, test and OOD.

## 4. Features and leakage controls (`mapsc/forecast/features.py`)

There are 150 features in 7 families. `results/v2/phase3_feature_dictionary.json` gives the source,
availability rule, transform and leakage risk for each.

| Family | n | Content |
|---|---|---|
| network (static) | 10 | tier, region (encoders fitted on train), declared headroom, products made, partners, single-source products, sterile share, sister nodes, same-region nodes |
| operational | 45 | for OTIF, lead-time deviation, fulfilment CV, responsiveness, utilisation: last, age, own-past z, Δ30, mean30, mean90, n90 (missingness), trend, never-observed |
| quality | 36 | the same 9 statistics for reject rate, deviations, open investigations, release delay |
| financial | 18 | the same for credit score and payment stress |
| external index | 3 | regional trade-risk last, Δ90, age |
| external forecast | 10 | open storm / port probability, number open, age, revisions, cancellations in 30 d |
| alerts | 28 | node-resolved counts in 30 / 180 d by category, rumours, past event reports, distinct sources, duplicates, days since last leading alert, resolution confidence, region-vague and region event reports |

**Controls:**
* Only records with `observation_time ≤ t` are used, and windows are defined on observation time.
* Normalisation inside a feature uses only the node's own earlier records.
* Model preprocessing (imputer, scaler, encoders) sits inside the sklearn pipeline and is fitted on
  train only.
* Alerts are attributed to nodes by **parsing `entity_text`**, not the canonical id. Vague mentions
  ("a IN-based manufacturer") are counted only at region level.
* Hidden tables and columns are filtered on entry.
* Event and label tables are never read by the feature code.
* The prediction day *t* itself is **not** a feature.

## 5. Models and hyperparameters (seed 0; tuned on val log loss)

| Family | Configurations (chosen in bold) | Notes |
|---|---|---|
| base rate | train rate by tier | uses train labels only |
| logistic regression | C ∈ {0.01, **0.1**, 1} (**0.01** at H=60) | median impute + missing indicators + standardise + one-hot; no class weights |
| HistGradientBoosting | leaves **31** / min_leaf 200, leaves 63 / min_leaf 500 | lr 0.05; early stopping on 10% of train |
| random forest | 100 trees, min_leaf 100, max_features √p, 50% bootstrap, 300k rows | reduced for compute |
| LightGBM 4.7 (optional) | leaves 31 / lr 0.05, leaves **63** / lr 0.03 | 600 trees, row and column subsampling |
| numeric vs numeric + alerts | ablation N vs H at every horizon (§8) | |

## 6. Main results (test, calibrated, with 95% cluster-bootstrap CIs)

| H | Model | AUROC | AUPRC | AUPRC / base | Brier | Log loss |
|---|---|---|---|---|---|---|
| 7 | base rate | 0.613 [0.603, 0.623] | 0.009 | 1.3 | 0.00695 | 0.0411 |
| 7 | **logistic (selected)** | 0.731 [0.716, 0.744] | **0.103** [0.083, 0.129] | 14.7 | 0.00660 | 0.0371 |
| 7 | HGB | 0.735 [0.721, 0.746] | 0.072 [0.057, 0.088] | 10.2 | 0.00671 | 0.0373 |
| 7 | LightGBM | 0.719 | 0.104 [0.083, 0.128] | 14.8 | 0.00658 | 0.0373 |
| 7 | random forest | 0.721 | 0.090 | 12.8 | 0.00672 | 0.0377 |
| 14 | base rate | 0.614 | 0.019 | 1.3 | 0.01381 | 0.0724 |
| 14 | logistic | 0.711 | 0.104 [0.090, 0.121] | 7.4 | 0.01320 | 0.0669 |
| 14 | **HGB (selected)** | 0.714 [0.701, 0.724] | 0.087 [0.076, 0.101] | 6.2 | 0.01326 | 0.0669 |
| 14 | LightGBM | 0.706 | 0.110 [0.096, 0.126] | 7.9 | 0.01313 | 0.0669 |
| 30 | base rate | 0.614 | 0.040 | 1.3 | 0.02895 | 0.1318 |
| 30 | logistic | 0.691 | 0.127 [0.116, 0.138] | 4.2 | 0.02770 | 0.1243 |
| 30 | HGB | 0.688 | 0.119 | 4.0 | 0.02781 | 0.1248 |
| 30 | **LightGBM (selected)** | 0.690 [0.678, 0.701] | **0.131** [0.118, 0.143] | 4.4 | 0.02763 | 0.1242 |
| 60 | base rate | 0.615 | 0.079 | 1.3 | 0.05620 | 0.2223 |
| 60 | **logistic (selected)** | 0.678 [0.664, 0.689] | **0.182** [0.167, 0.195] | 3.0 | 0.05349 | 0.2120 |
| 60 | LightGBM | 0.679 | 0.185 [0.171, 0.199] | 3.1 | 0.05346 | 0.2117 |

**Paired comparisons:**
* **Against the base rate:** every learned model beats it at every horizon. For example, at H=30 the
  AUPRC difference is +0.091 [0.080, 0.103], and Brier and log loss are lower.
* **Logistic vs LightGBM:** **not distinguishable**. At H=30, LightGBM − logistic AUPRC is +0.004
  [−0.001, 0.009]; at H=60, +0.003 [−0.001, 0.007].
* **HGB:** significantly lower AUPRC at H=7 (−0.031 [−0.044, −0.019] vs logistic) and at H=14.
* **AUROC across families:** the intervals overlap.

## 7. Calibration (fitted on val only; chosen by 2-fold network cross-fitting)

* **Method chosen:** **raw** at every horizon for every selected model. Platt was never better than
  raw by the 0.5% rule, and isotonic was worse out of fold. For example at H=30 (log loss): raw
  0.13046, Platt 0.13051, isotonic 0.13072.
* **Why raw wins:** no class weighting was used, and val and test come from the same generator, so
  the models are already calibrated.
* **Random forest** chose Platt at H=14.
* **Reliability plot:** in `figures/v2/p3_reliability.png` the raw and calibrated curves therefore
  coincide.

**Test calibration of the selected models (ECE with 15 equal-count bins):**

| H | ECE | Intercept | Slope | Mean p vs base rate |
|---|---|---|---|---|
| 7 | 0.0009 | −0.04 | 1.05 | 0.0073 vs 0.0070 |
| 14 | 0.0011 | −0.06 | 1.04 | 0.0148 vs 0.0140 |
| 30 | 0.0024 | −0.04 | 0.99 | 0.0312 vs 0.0300 |
| 60 | 0.0038 | −0.05 | 1.04 | 0.0633 vs 0.0605 |

* **Exclusions:** random forest was excluded from selection at H=7, 30 and 60 by the
  "ECE > 2 × best" rule, with a slope of 1.19–1.24, meaning its probabilities are too compressed.
* **Low-risk bins:** these are stable. The bins near p ≈ 0.003 sit on the diagonal within their
  binomial intervals, so no special handling was needed.

## 8. Ablations (HGB, fixed configuration, Platt-calibrated on val, identical test rows)

**H=30, all variants** (paired Δ vs H_all, 100 cluster resamples):

| Variant | n features | AUROC | AUPRC | Recall @ top 5% | Δ AUPRC vs all [95% CI] |
|---|---|---|---|---|---|
| A base rate | 0 | 0.614 | 0.040 | 0.076 | −0.079 [−0.091, −0.069] |
| B network only | 10 | 0.625 | 0.043 | 0.074 | −0.076 |
| C operational | 45 | 0.636 | 0.049 | 0.109 | −0.070 |
| D quality + financial | 54 | 0.641 | 0.049 | 0.107 | −0.069 |
| E external (index + forecasts) | 13 | 0.527 | 0.052 | 0.101 | −0.067 |
| F structured alerts | 28 | 0.617 | 0.086 | 0.146 | −0.033 [−0.042, −0.023] |
| G numeric signals (C+D+E) | 112 | 0.677 | 0.082 | 0.164 | −0.036 |
| **H all** | 150 | 0.688 | **0.119** | 0.212 | – |
| I all − network | 140 | 0.690 | 0.121 | 0.213 | +0.001 [−0.001, 0.004] |
| J all − quality / financial | 96 | 0.682 | 0.119 | 0.203 | −0.001 [−0.005, 0.003] |
| K all − external | 137 | 0.664 | 0.098 | 0.166 | −0.021 [−0.028, −0.014] |
| L all − alerts | 122 | 0.673 | 0.080 | 0.160 | −0.039 [−0.047, −0.030] |
| N numeric + network (no alerts, no forecasts) | 112 | 0.656 | 0.053 | 0.115 | −0.065 [−0.076, −0.056] |

**Numeric only vs numeric + alerts and forecasts at every horizon** (AUPRC, N → H):

| H | N | H | Δ [95% CI] |
|---|---|---|---|
| 7 | 0.013 | 0.072 | +0.058 [0.043, 0.075] |
| 14 | 0.025 | 0.087 | +0.061 [0.051, 0.076] |
| 30 | 0.053 | 0.119 | +0.065 [0.056, 0.076] |
| 60 | 0.104 | 0.182 | +0.077 [0.067, 0.089] |

**Interpretation:**
* **Most of the precision comes from structured alerts and external forecasts.** Removing them costs
  the most (L, K), and alone they give the largest single-family AUPRC (F).
* **Numeric signals mainly improve ranking (AUROC 0.66 vs 0.62 for network only) but give little
  precision.**
* **Network information adds nothing beyond the time-varying features** (I ≈ H).
* **Quality and financial signals are redundant given everything else** (J ≈ H, CI includes 0),
  even though alone they beat the base rate (D: AUROC 0.641). In the generator their information
  overlaps with deviation and distress alerts. This is a substantive finding, not a bug.

## 9. OOD generalisation (selected models; no retraining or recalibration)

| Split (H=30) | Base | AUROC [CI] | AUPRC / base | ECE | Intercept / slope | Recall @ top 5% | Alerts / 100 at frozen threshold |
|---|---|---|---|---|---|---|---|
| test (IID) | 3.00% | 0.690 [0.678, 0.701] | 4.36 | 0.0024 | −0.04 / 0.99 | 0.215 | 4.9 |
| ood_severe | 5.37% | 0.665 [0.652, 0.677] | 3.11 | **0.0191** | **+0.50 / 0.80** | 0.189 | 7.0 |
| ood_network | 3.29% | 0.688 [0.677, 0.699] | 4.39 | 0.0027 | +0.01 / 0.95 | 0.223 | 5.9 |
| ood_noise | 3.37% | 0.643 [0.623, 0.663] | 3.49 | 0.0084 | −0.10 / **0.78** | 0.178 | **10.0** |
| ood_signal | 2.82% | 0.659 [0.635, 0.673] | 3.98 | 0.0069 | −0.20 / 0.84 | 0.189 | 7.7 |

The pattern is the same at the other horizons. For example, at H=60 ood_severe has an intercept of
+0.49 and a mean predicted probability of 0.070 against a 0.106 base rate.

* **Changed network structure:** robust (ood_network ≈ IID on every metric).
* **More severe or frequent events:** ranking degrades a little, but **probabilities are too low**
  (intercept +0.5). An optimiser fed these numbers would under-prepare.
* **More noise or missingness:** AUROC falls by 0.03–0.05. Probabilities are over-dispersed (slope
  0.78–0.84). The frozen threshold fires 1.5–2× more often than designed (7.7–10 alerts per 100
  instead of 5), at lower precision.

**Conclusion:** the models are **not** robust in calibration under severity or noise shifts, even
where AUROC holds. Phase 4 must not treat these probabilities as exact outside the IID regime (§15).

**Chronological check** (H=30; train networks with t + 30 < 365 → test networks with t ≥ 365, HGB):
AUROC 0.691, AUPRC 0.139, ECE 0.0034. This matches the main result, so there is no sign that
performance depends on time-period mixing.

## 10. Site vs API maker, and other subgroups (selected model, test)

| H | Tier | Base | AUROC | AUPRC | Recall @ top 5% (within tier) |
|---|---|---|---|---|---|
| 7 | manufacturer | 1.02% | 0.697 | 0.097 | 0.301 |
| 7 | API maker | 0.39% | 0.672 | 0.115 | 0.235 |
| 30 | manufacturer | 4.33% | 0.651 | 0.154 | 0.215 |
| 30 | API maker | 1.67% | 0.623 | 0.056 | 0.124 |
| 60 | manufacturer | 8.67% | 0.632 | 0.219 | 0.171 |
| 60 | API maker | 3.42% | 0.597 | 0.064 | 0.102 |

**What the model learns:**
* **Tier base rate.** AUROC within each tier (0.62–0.70) is lower than pooled (0.69–0.73), so part of
  the pooled AUROC is the tier difference. The network-only model gives AUROC 0.62.
* **Genuinely time-varying signal.** **Within-node AUROC** (ranking days of the *same* node, which
  removes identity, region and structure entirely) is 0.665 (H=7), 0.644 (H=14), 0.601 (H=30) and
  0.579 (H=60), over about 1,250 test nodes. This is time-varying information, and it is stronger at
  short horizons.

**API makers are the weak spot.** They have no operational signals, and their quality reports are
35% missing. At the frozen H=60 threshold only **2.6% of API-shortage onsets** received any warning.
The "high-missingness" subgroup is the API tier (identical numbers), so missingness and tier cannot
be separated in this data.

**By region (H=30 AUROC):** 0.66–0.70 for all five regions. No region-specific shortcut is evident.

## 11. Fixed alert budgets (test; budget = % of eligible nodes flagged per prediction day)

| H (selected) | Base | Top 1%: recall / precision | Top 5% | Top 10% | Frozen val threshold: recall / precision / alerts per 100 |
|---|---|---|---|---|---|
| 7 logistic | 0.70% | 0.204 / 0.140 | 0.313 / 0.044 | 0.402 / 0.028 | 0.312 / 0.044 / 5.0 |
| 14 HGB | 1.40% | 0.160 / 0.220 | 0.267 / 0.075 | 0.363 / 0.051 | 0.272 / 0.075 / 5.1 |
| 30 LightGBM | 3.00% | 0.115 / 0.336 | 0.215 / 0.129 | 0.297 / 0.089 | 0.216 / 0.131 / 4.9 |
| 60 logistic | 6.05% | 0.084 / 0.496 | 0.174 / 0.209 | 0.265 / 0.160 | 0.182 / 0.213 / 5.2 |

The base-rate model reaches recall 0.013 / 0.077 / 0.148 at the same budgets. The val-frozen threshold
reproduces about 5 alerts per 100 on test.

**Lead time (event level)** uses the H=60 model at its frozen threshold (5 per 100), over 1,499 test
onsets with a full 60-day look-back:

| Warning lead | Share of onsets |
|---|---|
| any warning | 43.5% |
| ≥ 7 d ahead | 33.8% |
| ≥ 14 d | 28.4% |
| ≥ 30 d | 21.3% |
| ≥ 60 d | 1.3% |

The median lead time when warned is 28.5 days.

| Event type | Warned ≥ 30 d ahead | Notes |
|---|---|---|
| discontinuation | 69% | |
| regulatory action | 32% | |
| quality failure | 25% | |
| logistics | 18% | 62% are warned ≥ 7 d ahead |
| natural disaster | 9% | 60% warned at all, but mostly at short lead: median 4 d, storm forecasts |
| API shortage | 2% | |

## 12. Cluster-bootstrap CIs

CIs appear throughout §6, §8 and §9. All are network-level resamples with seed 0 (test: B = 200 over
400 networks; OOD: B = 100 over 200; ablation: B = 100). Paired differences use the same resamples.
Overlapping intervals are reported as "not distinguishable".

## 13. Feature importance and error analysis (validation, H=30, LightGBM)

* **Family permutation importance** (shuffle a whole family; AUPRC drop, base 0.133):

  | Family | AUPRC drop |
  |---|---|
  | external forecast | 0.057 |
  | alerts | 0.043 |
  | operational | 0.033 |
  | quality | 0.008 |
  | financial | 0.004 |
  | network | 0.001 |
  | external index | 0.000 |

* **Top single features:**

  | Feature | AUPRC drop |
  |---|---|
  | discontinuation notices in 180 d | 0.049 |
  | open storm probability | 0.035 |
  | days since last leading alert | 0.013 |
  | open port probability | 0.009 |

  These are followed by small contributions from the 90-day means of responsiveness, deviations and
  investigations, and from lead-time and OTIF levels. Importance describes model use, **not causation**.
* **High-risk predictions with no disruption:** the top false positives (p 0.73–0.88) are all nodes
  under an **open storm forecast** (probability 0.52–0.77) that did not make landfall. That is correct
  behaviour on a forecast that failed, not a modelling error. Example: `test-00237` at t=118, where
  three IN-region nodes all received p ≈ 0.75 from one storm watch.
* **Disruptions that got very low risk** (p ≈ 0.006, below the base rate): all eight lowest-scored
  positives are **API makers** (e.g. `test-00255 API-CN-00`, onset 5–26 days later) with no alerts,
  no forecasts and a few monthly quality reports. They are the "no warning" pathway the generator
  includes by design (hidden factor U), compounded by sparse API observability.

## 14. Model selection (validation only) and justification

**Rule** (designed in advance): mean rank over val AUPRC, log loss, Brier, ECE, recall at the top-5%
budget, val-stress AUPRC, val-stress log loss, and bootstrap SD. A model with ECE > 2 × best is
excluded, and ties go to the simpler model.

| H | Selected | Mean ranks |
|---|---|---|
| 7 | **logistic** | 1.50 vs HGB 1.88, LightGBM 2.62 (RF excluded) |
| 14 | **HGB** | 2.25 vs logistic 2.38, LightGBM 2.38, RF 3.0 |
| 30 | **LightGBM** | 1.88 vs logistic 2.00, HGB 2.12 (RF excluded) |
| 60 | **logistic** | 1.88, tied with LightGBM 1.88; simpler wins |

The rule was applied as specified. **However, the differences between logistic and LightGBM are inside
the bootstrap CIs at every horizon.** At H=14 the rule picked HGB for its stability and stress ranks,
even though its test AUPRC is significantly below logistic and LightGBM. That cost was invisible at
selection time and is reported, not corrected after the fact.

**Recommendation for Phase 4:** use the saved selected forecaster as is (the protocol result). A
**single-family logistic forecaster** is an equally defensible alternative: it is simpler, monotone
in its inputs, never significantly worse than the selected models, and better than HGB at H=7 and 14.
It is already trained and saved (`results/v2/models/H*/lr_C*.joblib`).

## 15. Limitations and failure cases

1. **Synthetic data.** The leading-signal structure is designed (Phase 2), so these numbers measure
   how well models recover it. They say nothing about real supplier forecasting. Real validation
   (FDA/ASHP) is outstanding.
2. **Precision is low in absolute terms.** At the 5-per-100 budget, H=30 precision is 13% and H=7 is
   4.4%. Most alerts are false alarms by design: forecasts that fail, rumours, warnings that resolve.
3. **A few channels dominate.** A large share of the AUPRC comes from discontinuation notices and
   storm and port forecasts, which are high-precision but short-lead or type-specific. Quality,
   financial and operational trends add ranking but little precision.
4. **API makers** are poorly forecast (H=30 AUROC 0.62, 2.6% of shortages warned).
5. **Calibration under shift:**
   * ood_severe: under-prediction (intercept +0.5)
   * ood_noise and ood_signal: over-dispersion (slope about 0.8)
   * frozen thresholds fire 1.5–2× more often under noise or delay
6. **Horizon consistency.** Separate per-horizon models violate P(≤7) ≤ P(≤14) ≤ … on 2.0% of test
   node-days. `predict.py` provides `p_cal_monotone` (running maximum across horizons); Phase 4
   should use it.
7. **Compute-driven choices:**
   * training uses biweekly rows
   * the random forest is reduced
   * no SHAP and no XGBoost (not installed)
   * permutation importance used 80k validation rows
8. **Missingness and tier are confounded,** so a missingness effect cannot be separated from a tier
   effect.
9. **Uncertainty band.** The `p_lo` / `p_hi` interval is an **empirical reliability-bin band**, not a
   posterior. It can exclude p itself where a bin is slightly miscalibrated.

## 16. Reproduction

```
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2    # if data_v2 absent (~10 min)
python experiments/v2_p3_build_tables.py                                     # prediction tables (~6 min)
python experiments/v2_p3_forecasting.py                                      # all stages (~67 min, 2 CPU)
python experiments/v2_p3_figures.py
python -m pytest -q tests
P3_SMOKE=1 python experiments/v2_p3_forecasting.py                           # 8-min smoke run on 40 networks (writes /tmp/p3smoke)
```

Phase 4 usage:

```python
from mapsc.forecast.predict import RiskForecaster
fc = RiskForecaster.load("results/v2/models/selected")
fc.predict(tables, t)        # tables: observable tables of a network; returns one row per node x horizon
```

Each row contains `p_cal`, `p_cal_monotone`, `p_raw`, `p_lo` / `p_hi`, `alert`, `model_version`,
`calibration`, `asof_day` and `last_obs_*` (provenance).

## 17. Files

**New code:**
* `mapsc/forecast/{dataset,features,train,calibration,evaluate,interpret,predict}.py`
* `experiments/v2_p3_{build_tables,forecasting,figures}.py`
* `tests/test_v2_forecasting.py`

**Docs:** `docs/v2/PHASE3_DESIGN.md`, `docs/v2/PHASE3_REPORT.md`.

**Outputs:**
* `results/v2/phase3_metrics.json`, `phase3_dataset_report.json`, `phase3_feature_dictionary.json`
* `results/v2/models/` (all models; `selected/` forecaster; `H*_selection.joblib` with calibrators and
  thresholds; `config.json` with seed, row policy, data-manifest hash and selected configs)
* `results/v2/phase3_predictions/*.parquet` (test and OOD predictions, all families)
* `figures/v2/p3_*.png`: PR, ROC, reliability, calibration comparison, by horizon, OOD, ablation,
  recall vs budget, lead time

**Modified:** none of v1, Phase 1 or Phase 2. `git diff` against the Phase 2 commit is empty for
`mapsc/sim`, `mapsc/sim2`, `mapsc/forecast/labels.py` and the Phase 0–2 results and docs.

## 18. Tests

`python -m pytest -q tests` → **31 passed, 0 failed, 0 skipped**:
* Phase 1: 7
* Phase 2: 8
* Phase 3: 16, covering all 13 required checks plus the forecaster-level future-perturbation test:
  * #1 future-record perturbation at t = 100, 377 and 650
  * #2 hidden columns
  * #3 event table ignored
  * #4 scaler fitted on train
  * #5 encoders fitted on train
  * #6 calibrators `fitted_on == "val"`, including the saved ones
  * #7 the selection stage contains no test or OOD reference and precedes evaluation
  * #8 splits are network-disjoint
  * #9 embargo
  * #10 deterministic features
  * #11 reproducible predictions
  * #12–13 probabilities in [0, 1] and no duplicate node-day-horizon-model rows
  * table integrity checks
  * `RiskForecaster.predict` unchanged when future records are perturbed

## 19. Acceptance criteria and recommendation

| # | Criterion | Evidence |
|---|---|---|
| 1 | Datasets for all four horizons | §3; `check_table` passes on every split |
| 2 | As-of features | tests #1, #3 and the forecaster perturbation test; observation-time windows |
| 3 | ≥ 3 model families | logistic, HGB, random forest, LightGBM (+ base rate) |
| 4 | Base-rate baseline | §6 and §11 |
| 5 | Alerts vs numeric | §8, N vs H at all horizons with paired CIs |
| 6 | Calibration | §7: raw, Platt and isotonic, cross-fitted on val; reliability, ECE, intercept and slope |
| 7 | Rare-event metrics | AUPRC, AUPRC/base, Brier, log loss throughout |
| 8 | Fixed alert budgets | §11 (1%, 5%, 10% and a frozen threshold) plus lead time |
| 9 | Cluster-bootstrap CIs | §6, §8, §9, §12 |
| 10 | All OOD splits | §9, five splits × four horizons |
| 11 | Site vs API maker | §10 |
| 12 | Leakage and reproducibility tests | §18: 31 / 31 pass |
| 13 | Multi-criteria selection | §14, 8 validation criteria plus the ECE exclusion |
| 14 | Phase 4 interface | `RiskForecaster`, exercised in tests and on test data |
| 15 | Report and plots | this file and 9 figures |
| 16 | v1 and Phase 2 unchanged | §17 git diff; v1 data hashes verified in Phase 2 |

**Ready for Phase 4: yes, with conditions.**

* **The forecasts are usable:** they carry genuine pre-onset information (within-node AUROC 0.58–0.67;
  every model beats the base rate with tight CIs) and are well calibrated in-distribution.
* **Conditions for Phase 4:**
  1. use `p_cal_monotone`
  2. treat API-maker risk as close to the base rate
  3. run a **probability-scaling sensitivity analysis** (e.g. p × 0.7 and p × 1.5)
  4. include the ood_severe / ood_noise regimes, because miscalibration under shift could change
     preparation decisions
  5. compare against historical-risk and perfect-information inputs, so the decision value of the
     forecasts is measured, not assumed
