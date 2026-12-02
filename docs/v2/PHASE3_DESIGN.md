# Phase 3 design: calibrated supplier-disruption forecasting

This design was written before implementation and checked against the code and data.

## 0. Verified facts about the inputs

* **Labels.** `mapsc/forecast/labels.build_node_labels(root, split)` returns per-node arrays of shape
  (G, 730), with `y[H]` ∈ {1, 0, −1} (−1 = ineligible or censored), plus `eligible`, `ongoing`,
  `days_to_onset` and `onsets`. Rows follow `nodes.parquet` sorted by (scenario_id, node_id).
  These labels are authoritative and are not changed.
* **v2 splits** (`data_v2/<split>/`):

  | Split | Networks |
  |---|---|
  | train | 2,000 |
  | val | 400 |
  | test | 400 |
  | test_ood_severe | 200 |
  | test_ood_network | 200 |
  | test_ood_noise | 200 |
  | test_ood_signal | 200 |

  Splits are **network-disjoint**: different simulated networks, independent seeds.
* **Observable inputs:**
  * `signals` (long format, four timestamps)
  * `alerts_v2` (`true_event_id` and `true_is_false_alarm` are hidden)
  * `nodes_v2` (tier, region, parent_id, corridor, n_links)
  * `dependencies`, `links` (static structure)
  * from `nodes.parquet`, **only** `headroom`, as declared spare capacity (the v1 assumption).
    `fg_stock_days`, `api_stock_days`, `base_reject`, `surge_max` and `ramp_days` are treated as
    not observable.
* **Hidden:** `node_health`, `node_daily`, `api_daily`, `true_*`, `label_*`, `v2_pathway`,
  `decision_day`, `is_false_alarm`.
* **Libraries:** scikit-learn 1.9.1. LightGBM 4.7.0 is installed as an optional model.
  XGBoost and SHAP are not available, so there is no SHAP; permutation importance is used instead.

## 1. Prediction unit and table

* **Unit.** One row = one (supply node, prediction day t), with t ∈ {6, 13, …, 727}: weekly, 104 days.
* **Targets.** `y7`, `y14`, `y30`, `y60` come straight from the Phase 1 arrays. For horizon H, a row is
  used only if `yH ≥ 0`. This excludes active-disruption days and right-censored days, per horizon.
  Rows are kept once, and horizons are separate columns.
* **Embargo.** No temporal embargo is needed for the main splits, because they are disjoint networks.
  A separate **chronological check** trains on train networks with t + H < 365 and tests on test
  networks with t ≥ 365, so it uses Phase 1 `embargo_mask`.
* **Row bookkeeping.** For every split the builder reports total node-days, ineligible rows (active),
  censored rows per H, and the rows kept.
* **Automated checks:**
  * unique (scenario, node, t)
  * labels re-derived from `days_to_onset` match
  * no active day kept
  * no censored row with H used
  * node identity consistent with `nodes_v2`
  * network-disjoint splits

## 2. Features (`mapsc/forecast/features.py`)

One function, `build_features(tables, node_index, days)`, serves both batch training (all weekly days)
and single-snapshot prediction (one day). The **same code path** is used for Phase 4.

**Availability rule.** Every record used has `observation_time ≤ t`. Trailing windows (t − W, t] are
defined on observation time, so each window is fully observed by t.

**Normalisation.**
* **Inside a feature:** only the node's own past.
* **Model-level scaling:** scaler and imputer are fitted on train only, inside the sklearn pipeline.

**Entity resolution.** Alerts are attributed to nodes from `entity_text` with a deterministic resolver,
not the canonical `entity` column, so the model sees what a buyer could parse.

| Text form | Example | Confidence |
|---|---|---|
| exact id | `MFR-IN-00` | 1.0 |
| site / API maker form | `site IN-00`, `API maker CN-01` | 1.0 |
| plant / facility number | `IN plant #0` | 0.9 |
| vague | `a IN-based manufacturer` | not attributable; counted as a region-level vague alert |

**Feature families:**

| Family | Features |
|---|---|
| **A. network** (static) | tier; region (one-hot, fitted on train); declared headroom; n_links (products made); n API suppliers (sites) or n customer sites (API makers); n single-source products served; share of sterile/biologic products; n sister nodes under the same parent; n nodes in the same region in the network |
| **B. operational** (weekly) | otif_rate, lead_time_dev_days, fulfil_cv, responsiveness_days, utilisation |
| **C. quality** (monthly) | batch_reject_rate, deviations, open_investigations, release_delay_days |
| **D. financial** (monthly) | credit_risk_score, payment_terms_stress_days |
| **E. external** | regional trade_risk_index (last, Δ90); open storm and port forecast probability (latest non-cancelled forecast with event_time ≥ t); days since that forecast was observed; number of revisions; cancelled forecasts in the last 30 d |
| **F. structured alerts** (node-resolved, duplicates removed) | counts in (t−30, t] and (t−180, t] for warning letters, Form 483 findings, corrective actions, quality deviations, financial distress, discontinuation notices, planned shutdowns, allocations, unverified reports, resolved/closed notices, event reports about the node; distinct sources in 90 d; duplicate reports in 90 d; days since the last leading alert (capped at 365); mean resolution confidence; region-level vague and region event reports in 30 d |
| **G. temporal** | built into B–E: for each numeric signal, the trailing 30 d and 90 d mean, an observed-record count (missingness), and a trend (mean(t−30,t] − mean(t−90,t−30]), each only if records exist in the window |

For each numeric signal in B–D:
* the last value and its age in days
* z against the node's own past observations (≥ 3 past records)
* Δ vs. the as-of value 30 days earlier
* never-observed flag

A feature dictionary (`results/v2/phase3_feature_dictionary.json`) records each feature's name,
family, source, availability rule, transformation and leakage risk.

**Never used:** hidden columns, the hazard, onset or severity or duration, event ids, raw text,
node/scenario ids as numbers, and any full-series statistic.

## 3. Models (separate per horizon)

1. **Base rate:** train rate overall and by tier.
2. **Logistic regression:** median imputation + missing indicators + standardisation (fitted on
   train), L2. C is chosen on val log loss from {0.01, 0.1, 1}. No class weights, so probabilities
   stay interpretable.
3. **HistGradientBoosting:** 3 configurations tuned on val by log loss and AUPRC. Early stopping
   uses an internal split of **train** only.
4. **Random forest:** 300 trees, min_samples_leaf 100, on a 400k-row train subsample (compute limit).
5. **LightGBM** (optional): 2 configurations.
6. **Numeric only vs numeric + alerts and forecasts:** ablation G vs H, run at every horizon.

## 4. Ablations (HGB, fixed hyperparameters, identical rows)

A base rate · B network · C operational · D quality + financial · E external forecasts ·
F structured alerts · G all numeric (B–E + network, no alerts) · H all · I all − network ·
J all − quality/financial · K all − external · L all − alerts.

* **All 12** run at H = 30.
* **G, H and L** run at every horizon.

A within-node analysis (AUROC computed inside each node, averaged) separates time-varying signal
from node identity and base-rate learning.

## 5. Calibration (validation only)

* **Methods:** raw, Platt (logistic on logit p), isotonic.
* **Choosing a method:** 2-fold cross-fitting **over val networks** (fit on half A, score on half B,
  and the reverse), choosing by out-of-fold log loss with ECE as the tie-break. The chosen method is
  then refit on all of val.
* **Small samples:** isotonic is used only if each val half has ≥ 200 positives.
* **Reported:**
  * Brier score and log loss
  * ECE with 15 equal-count bins, plus ECE with 10 fixed-width bins on [0, max p]
  * calibration intercept and slope (logistic recalibration of y on logit p)
  * reliability diagrams

## 6. Evaluation

* **Discrimination:** AUROC, AUPRC, AUPRC / base rate.
* **Probability quality:** Brier score, log loss, ECE, intercept and slope.
* **Alert budgets:**
  * per prediction day, flag the top 1%, 5% and 10% of eligible nodes in the split, and report
    recall and precision
  * a fixed threshold, frozen on val, giving 5 alerts per 100 eligible node-days
* **Event-level metrics (H = 60 model, val-frozen threshold):** for each onset, the earliest alarm in
  [onset − 60, onset − 1] on a node-day that was still eligible. Report the lead-time distribution and
  the share of onsets warned at least 7, 14, 30 and 60 days ahead. Results are shown next to the
  base rate.
* **Uncertainty:** 95% **network-cluster bootstrap** CIs, 200 resamples (scenarios drawn with
  replacement, seed 0), with paired differences on the same resamples.

## 7. Model selection: validation only

Test and OOD labels are **never** used for selection.

* **Ranking criteria on val, after calibration:**
  * AUPRC
  * log loss and Brier score
  * ECE
  * recall at the 5% budget
  * stability: bootstrap SD of AUPRC across val networks
  * **val-stress robustness:** the same val networks with 40% of numeric records and 30% of alerts
    removed and observation times delayed by 10 days. This is an OOD proxy built from validation
    data only.
* **Rule:** average rank across these criteria. Ties go to the simpler model. A model whose calibrated
  ECE is more than 2× the best is excluded.
* **OOD results** are reported after selection, only to describe robustness.

## 8. Outputs

* **Modules:** `mapsc/forecast/{dataset,features,train,evaluate,calibration,interpret,predict}.py`
* **Experiment:** `experiments/v2_p3_forecasting.py`
* **Tests:** `tests/test_v2_forecasting.py`
* **Model artefacts:** `results/v2/models/` (models, preprocessing, calibrators, thresholds, config,
  seeds, data-manifest hash)
* **Predictions:** `results/v2/phase3_predictions/` (parquet)
* **Metrics:** `results/v2/phase3_metrics.json`
* **Figures:** `figures/v2/p3_*.png`
* **Report:** `docs/v2/PHASE3_REPORT.md`

**Phase 4 interface.** `RiskForecaster.load(dir).predict(tables, t)` returns, per node and H:
* `p_cal` and `p_raw`
* `model_version`
* an interval from the val reliability bin (Wilson)
* `asof_day` and the latest observation_time per family (provenance)
