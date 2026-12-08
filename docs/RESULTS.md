# Results (generated from `results/*.json` by `experiments/make_tables.py`)

> **Historical (v1 baseline).** These tables are from the v1 study (reproduction of the PIML paper and the first
> reactive agent system). The v1 "early warning" results were later shown to measure detection after onset
> ([`v2/AUDIT.md`](v2/AUDIT.md)). Current results: [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md).

## Experiment 1 - Early warning

### 1a. Supplier-link detection (test split; threshold = 5% false-alarm rate on validation)

| Model | AUROC | PR-AUC | Recall | Detected <=30 d | Median delay after onset (d) | False alarms / supplier-year |
|---|---|---|---|---|---|---|
| Rule (open-order cover) | 0.609 | 0.278 | 0.27 | 0.14 | 20 | 0.54 |
| Paper: PIML residual detection | 0.682 | 0.306 | 0.58 | 0.31 | 26 | 1.98 |
| Logistic regression | 0.738 | 0.488 | 0.56 | 0.28 | 29 | 1.11 |
| Random forest | 0.791 | 0.587 | 0.59 | 0.33 | 22 | 1.03 |
| XGBoost-style GBT (signals only) | 0.800 | 0.597 | 0.60 | 0.35 | 21 | 1.09 |
| GRU (signals only) | 0.755 | 0.541 | 0.54 | 0.24 | 36 | 0.59 |
| **Early Warning Agent (signals + alerts)** | 0.812 | 0.609 | 0.63 | 0.38 | 19 | 1.06 |

### 1b. Out-of-distribution robustness (supplier-link, PIML detection vs Early Warning Agent)

| Split | AUROC (paper -> agent) | Median delay d (paper -> agent) | False alarms/yr (paper -> agent) |
|---|---|---|---|
| iid test | 0.682 -> **0.812** | 26 -> **19** | 1.98 -> **1.06** |
| OOD severe | 0.719 -> **0.763** | 5 -> **0** | 2.41 -> **2.08** |
| OOD network | 0.684 -> **0.821** | 26 -> **20** | 1.96 -> **1.02** |
| OOD noise | 0.682 -> **0.823** | 15 -> **16** | 2.57 -> **1.31** |

### 1c. Medicine shortage warning 15-60 days ahead (test split; sustained alarm on 7-day smoothed risk, 5% FA on validation)

| Model | AUROC | PR-AUC | Warned >=15 d ahead | Warned >=30 d ahead | Median lead (d) | False alarms / product-year |
|---|---|---|---|---|---|---|
| Rule (open-order cover) | 0.829 | 0.213 | 0.74 | 0.58 | 44 | 0.55 |
| Paper: PIML residual detection | 0.683 | 0.153 | 0.22 | 0.12 | 0 | 1.29 |
| Logistic regression | 0.857 | 0.251 | 0.85 | 0.64 | 44 | 0.86 |
| Random forest | 0.891 | 0.407 | 0.73 | 0.59 | 41 | 0.72 |
| XGBoost-style GBT (signals only) | 0.895 | 0.426 | 0.70 | 0.57 | 39 | 0.76 |
| GRU (signals only) | 0.871 | 0.279 | 0.85 | 0.69 | 58 | 0.53 |
| **Early Warning Agent (signals + alerts)** | 0.903 | 0.440 | 0.69 | 0.56 | 39 | 0.73 |

## Experiment 2 - PIML diagnosis (retrospective, the paper's setting)

| Split | Episodes | Median onset error d (change-point -> PIML) | Onset within 21 d | Median duration error d | Severity MAE | Physical consistency rate |
|---|---|---|---|---|---|---|
| iid test | 779 | 61 -> **13** | 0.15 -> **0.65** | 32 -> **23** | 0.179 -> 0.186 | 0.45 -> **0.83** |
| OOD severe | 418 | 54 -> **15** | 0.21 -> **0.58** | 40 -> **29** | 0.177 -> 0.233 | 0.37 -> **0.75** |
| OOD noise | 458 | 56 -> **16** | 0.19 -> **0.58** | 32 -> **24** | 0.221 -> 0.174 | 0.41 -> **0.80** |

Raw implied-capacity ratio (no model) physical consistency on iid test: 0.49.

## Experiments 3-5 - Decisions, end to end (test split, 1235 disruptions, scored on hidden truth)

Decision day: the paper's detection acts on 87% of disruptions (median 12 d after onset); the Early Warning Agent on 94% (median 8 d).

### Experiment 5 - Ablation (agents added one at a time)

| Configuration | Cost removed vs no action | Cost reduction vs paper [95% CI] | Service level | Critical unmet (x no action) | Infeasible orders |
|---|---|---|---|---|---|
| A. Paper: PIML detect + PIML diagnosis + greedy | 2.2% | +0.0% [-0.0, -0.0] | 0.223 | 0.97 | 2.2% |
| B. + Global optimiser (MILP) | 1.5% | -0.8% [-1.1, -0.5] | 0.211 | 0.98 | 1.2% |
| C. + Early Warning agent | 1.2% | -1.0% [-3.1, 0.5] | 0.208 | 0.99 | 1.4% |
| D. + Pharma Knowledge agent | 1.5% | -0.8% [-2.8, 0.7] | 0.213 | 0.98 | 1.1% |
| E. + Supplier Intelligence agent | 1.5% | -0.8% [-2.8, 0.8] | 0.214 | 0.98 | 1.1% |
| F. + Alert-conditioned diagnosis (Agent 2 decision mode) | 8.9% | +6.8% [4.7, 9.3] | 0.324 | 0.85 | 1.9% |
| G. + Uncertainty (stochastic MILP) | 17.7% | +15.8% [12.0, 20.3] | 0.426 | 0.72 | 2.2% |
| **H. + Validator = FULL multi-agent** | 16.6% | +14.7% [11.0, 19.0] | 0.418 | 0.73 | 2.2% |
| Full stack but paper's detector (value of Agent 1) | 15.8% | +13.8% [10.6, 18.0] | 0.406 | 0.74 | 1.9% |
| Oracle (perfect information, upper bound) | 32.2% | +30.6% [24.0, 39.1] | 0.595 | 0.50 | 0.0% |

### Experiment 3 - Optimiser (all other agents on)

| Configuration | Cost removed vs no action | Cost reduction vs paper [95% CI] | Service level | Critical unmet (x no action) | Infeasible orders |
|---|---|---|---|---|---|
| No outsourcing | 0.0% | -2.3% [-4.6, -0.5] | 0.201 | 1.00 | 0.0% |
| Paper's greedy | 9.7% | +7.6% [5.4, 10.2] | 0.335 | 0.84 | 2.2% |
| Global MILP (point forecast) | 8.6% | +6.5% [4.3, 8.9] | 0.321 | 0.86 | 1.9% |
| **Stochastic MILP (uncertainty-aware)** | 16.6% | +14.7% [11.0, 19.0] | 0.418 | 0.73 | 2.2% |

### Experiment 4 - Pharmaceutical knowledge (stochastic MILP)

| Configuration | Cost removed vs no action | Cost reduction vs paper [95% CI] | Service level | Critical unmet (x no action) | Infeasible orders |
|---|---|---|---|---|---|
| Generic: any plant can make any medicine | 17.7% | +15.8% [12.0, 20.5] | 0.410 | 0.74 | 11.0% |
| Generic + Validator agent | 13.7% | +11.7% [8.7, 15.5] | 0.382 | 0.79 | 2.4% |
| Approved sources only (conservative) | 11.2% | +9.1% [6.5, 12.5] | 0.345 | 0.84 | 2.9% |
| **Pharma Knowledge agent** | 17.7% | +15.8% [12.1, 20.3] | 0.425 | 0.72 | 2.2% |

### Agent 2 at decision time - diagnosis mode (selected on VALIDATION, test shown for completeness)

| Mode | Validation cost removed | Test cost removed |
|---|---|---|
| prior | 25.0% | 16.6% |
| learned | 23.9% | 16.0% |
| piml | 12.9% | 7.4% |
| oracle | 23.2% | 14.5% |

Learned diagnosis head on validation: duration MAE 75 d vs 102 d (prior); severity MAE 0.188 vs 0.224; severity correlation 0.52. More accurate, but not better decisions than the hedged cause-conditioned prior.
