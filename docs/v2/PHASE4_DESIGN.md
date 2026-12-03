# Phase 4 design: probabilistic impact forecasting and scenario generation

This design was written before implementation and checked against the code and data on 2026-12-03.
Phase 4 adds modules only. v1, Phase 1 (`labels.py`), Phase 2 (`sim2/`) and Phase 3 (forecast models,
results) are read-only.

## 0. Verified facts

**Simulator** (`mapsc/sim/pharmasim.simulate(sc)`): deterministic given `sc["seed"]`, about 0.08 s per
730-day run.

**Event semantics** (v1, unchanged):

| Event type | What the simulator does |
|---|---|
| any event with a `floor` | capacity path at the node named in `event["node"]` (quality, regulatory, API shortage, disaster) |
| natural disaster | applied to every node in the region if `node = "REGION-r"`, or to one node if `node` is a node id |
| quality failure | also raises batch rejection from 10 days before onset |
| logistics | sets lead-time multiplier `lt_mult` and transit loss `loss` on the site's lanes |
| discontinuation | sets one product line (`LINK-l`) to 0 permanently |

**Severity in the simulator** (`generate.py`): `severity = 1 − floor` for capacity events, `loss` for
logistics, and 1 for discontinuation. This is reused as the **capacity-loss target**; no new scale is
invented.

**Catalogue ranges:**

| Type | Floor | Duration (days, log-uniform) |
|---|---|---|
| quality | 0–0.6 | 21–365 |
| regulatory | 0–0.3 | 60–720 |
| API | 0–0.5 | 21–365 |
| disaster | 0–0.4 | 5–180 |
| logistics | – (lt_mult 1.5–3, loss 0–0.3) | 5–90 |
| discontinuation | – | permanent |

The v2 generator shifts floor and duration slightly by the hidden quality state.

**Durations** (`end_day − start_day`) are known for every event, including those running past day 730
(stored up to day 1,436). There is no target censoring in the synthetic truth, except
discontinuations, which are permanent. Real data would need survival methods (§9).

**Correlation in the train data:**
* natural disasters hit 1.87 nodes on average (50% hit ≥ 2)
* every other type hits exactly 1 node
* logistics co-failure comes from port events: separate events per site, a few days apart

**Phase 3 output:** `RiskForecaster.predict(tables, t)` → per node × H: `p_raw`, `p_cal`,
`p_cal_monotone`, `p_lo` / `p_hi` (reliability band, **not** a posterior), `alert`, `model_version`,
`calibration`, `asof_day`, `last_obs_*`.

## 1. Targets (event level = Phase 1 node onset)

The unit is a Phase 1 episode onset (node *i*, onset day *d*). Overlapping events are already merged,
so there is one row per onset. The **primary event** is the event starting on day *d* that hits *i*; if
several start that day, the one with the highest simulator severity is used, and the count is
recorded.

| Target | Definition | Applies to |
|---|---|---|
| A. type *k* | primary event type | manufacturers: quality, regulatory, logistics, natural disaster, discontinuation. API makers: API shortage, natural disaster |
| B. severity | simulator severity ∈ [0, 1]; categories mild < 0.5 ≤ moderate < 0.75 ≤ severe < 0.95 ≤ catastrophic | all; logistics severity (loss ≤ 0.3) is always "mild" by construction |
| C. duration | days = end − start (log scale for models); permanent for discontinuation | all except discontinuation |
| D. capacity loss | = severity. Nominal = 1. Effective = floor at the trough. Temporary = duration-limited. Permanent = discontinuation (one product line → 0) | all |
| E. downstream impact | counterfactual simulation (§5): sites impaired, products short, unmet demand, inventory depletion, delivery shortfall | network level |

The simulator also draws `theta_down` / `theta_up` (ramp speeds), the quality `reject` and logistics
`lt_mult`. These are **not predicted**. They are sampled jointly with severity and duration from
historical events of the same type (§3).

## 2. Predictors and leakage control

For each onset (i, d), the predictor rows are the Phase 3 prediction-time feature vectors of node *i*
on **every weekly prediction day t ∈ [d − 60, d − 1]** where *i* was in the Phase 1 risk set (cached in
`cache/v2p3`). This mirrors deployment, where a forecast is made up to 60 days before a possible onset.

* **Weights:** each row has weight 1/k for the onset's k rows, so each onset counts once.
* **Excluded onsets:** those with d < 7 have no row and are reported as excluded.
* **Inputs:** all 150 Phase 3 features.
* **Never used:** hidden health, hazard, onset date, the event's own parameters or post-onset records.
  Since t < d, no record about the event itself is observable unless published before onset; leading
  notices are allowed by design.

## 3. Models

* **Type model** (`event_type.py`), **one model per tier** so inapplicable types get exactly 0:
  * historical frequencies by tier
  * multinomial logistic regression
  * HistGradientBoosting classifier

  Selection is by validation multiclass log loss. Calibration is checked per class (one-vs-rest
  reliability). If the selected model's validation log loss is not better than historical, historical
  is used.
* **Impact models** (`impact_models.py`). The quantities are capacity loss (= severity) and
  log-duration. Methods compared:
  1. **historical**: joint empirical draw of (severity, duration, ramps, lt_mult, reject) from train
     events of the same type
  2. **mean**: ridge regression point prediction (no uncertainty)
  3. **quantile**: HGB quantile regression at q ∈ {0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95}, for quantile
     metrics
  4. **joint residual (proposed)**: HGB median models (pooled, with type one-hot) plus **joint residual
     pairs** drawn from held-out validation events of the same type. The whole parameter vector of the
     drawn event comes along, so dependence is preserved and every draw is a physically realised
     combination. Results are clipped to the type's catalogue bounds.
  5. **independent**: same as 4, but the residuals of severity and duration are drawn from different
     events, which breaks dependence. This is the ablation baseline.
* **Spread calibration** (`impact_calibration.py`): 2-fold cross-fitting over validation networks
  checks the 50 / 80 / 95% interval coverage of the joint sampler. A scale factor on the residuals is
  fitted only if 80% coverage is off by more than 3 percentage points.

## 4. Scenario generation (`scenarios.py`)

**Inputs:**
* observable tables at t
* the network twin: v1 network parameters from the scenario seed (the planner's digital twin, as in
  v1). Only **planned maintenance** is kept from its event list.
* the Phase 3 forecaster
* the Phase 4 models

**Per-node risk:**
* cumulative F(H) = `p_cal_monotone` at H ∈ {7, 14, 30, 60}
* interval probabilities: (0,7] = F7, (7,14] = F14 − F7, (14,30] = F30 − F14, (30,60] = F60 − F30,
  none-within-60 = 1 − F60. These are non-negative by construction.
* onset day within an interval: uniform (no finer timing is claimed)
* nothing is generated beyond 60 days

**Types.** The per-type probability is p_ik = F60_i · q_i(k), assuming type is independent of timing.

**Correlated events.** For a shared type k (natural disaster: group = region; logistics: group =
corridor; discontinuation: group = parent company), ρ_k is the train share of onsets of type k that
are part of a multi-node root event (disaster: same event id; logistics / discontinuation: another
group member's onset of the same type within 7 days).

1. **Shared part:** s_ik = ρ_k · p_ik.
2. **Root event per group:** probability P_g = max_i s_ik.
3. **Node hits:** given the root, node *i* is hit with probability s_ik / P_g. The marginal shared
   probability is preserved exactly, and nodes are not forced to fail together.
4. **Root timing:** the onset interval is drawn from the highest-probability node's curve.
   * logistics: each hit site gets an extra 0–7 day lag
   * disaster: one shared severity and duration (one physical event)
   * logistics: severity drawn per site (as in Phase 2)
5. **Idiosyncratic part:** an independent Bernoulli with a_i = F60_i · (1 − Σ_shared s_ik / F60_i);
   the type is drawn from q restricted to its non-shared mass.

**Episode rule (Phase 1).** At most one onset per node in the 60-day window (the earliest). One root
event becomes **one** root id with several hit nodes, never several unrelated roots. API shortages
affect customer sites **only through the simulator's API stocks**; there is no onset at the customer.

**Monte Carlo.**
* N draws (default 1,000) with a numpy `default_rng(seed)`
* all no-disruption draws collapse into one scenario whose weight is the empirical share
* every other draw is one scenario with weight 1/N
* weights are non-negative and sum to 1, and the no-disruption weight is reported analytically too
  (Π(1 − F60) under independence) as a check

**Probability modes** (applied to F(H) before anything else):

| Mode | Transform |
|---|---|
| nominal | F |
| scale_0.7, scale_1.5 | s · F |
| severe | logit(F) + 0.5 |
| noisy | 0.8 · logit(F) + 0.2 · logit(base rate H) |
| historical | Phase 3 train base rate by tier |

* **API alternatives:** `learned`, `historical`, `shrink` (0.5 · learned + 0.5 · base).
* **After any transform:** clip to [0, 0.999], then running maximum across horizons. Both steps are
  reported (how many values were changed).
* **Where the stress modes come from:** severe and noisy are *stress settings* motivated by the Phase 3
  OOD diagnostics, used for sensitivity only, never for selection.

## 5. Physical simulation (`scenario_adapter.py`)

**Translating a scenario event into v1 event dicts:**

| Scenario event | v1 event dict |
|---|---|
| capacity types | `{type, category: "supply", node: <node id>, start, end, floor, theta_down, theta_up[, reject]}` |
| natural disaster | one dict **per hit node** (node id, not REGION, so unaffected sites in the region stay unaffected), all sharing the root parameters |
| logistics | `{node: mfr, lt_mult, loss}` |
| discontinuation | `{node: "LINK-l", end: None}`, with the line chosen uniformly among the site's lines |

**Simulation.** `simulate(twin with planned maintenance + scenario events)` minus
`simulate(twin with planned maintenance only)`, using the same seed (common random numbers). Impact
window: (t, min(t + 240, 730)), long enough for buffers to deplete.

**Impact metrics:**
* incremental unmet demand / window demand (all products; critical products)
* incremental shortage product-days (unmet > 2% of demand)
* number of products with an incremental shortage
* sites and product lines impaired (`cap_eff` below 90% of baseline)
* API availability drop (`api_scale`)
* maximum inventory depletion
* delivery shortfall (receipts)

These are reported alongside graph exposure: the sites, APIs and products downstream of the disrupted
node in the dependency graph.

## 6. Evaluation

**Event-level** (test and OOD onsets; 95% network-cluster bootstrap, B = 200):
* **type:** multiclass log loss and Brier, per-class precision and recall, confusion matrix,
  one-vs-rest reliability, by tier, OOD
* **severity:** MAE, pinball loss, 50 / 80 / 95% coverage, CRPS (from samples), category confusion
* **duration:** MAE, median absolute error (days), pinball loss on log-duration, coverage, P(> 30,
  90, 180 d) Brier
* **capacity loss:** MAE, RMSE, pinball, coverage, bounds check, by type and tier

**Downstream (event level):** for 300 sampled test onsets, the simulated impact with **true**
parameters (perfect information, E) is compared with 20 draws from each impact method (A–D),
conditional on the true type and onset. Reported: coverage, error, CRPS.

**Network-day scenario quality** (test: 100 networks × t ∈ {180, 450}; OOD: 50 × 2 per split):
* scenario distributions are compared with **realised** outcomes: the actual onsets in (t, t + 60]
  simulated through the same adapter (E)
* the realised value's position in the scenario distribution (PIT) and 50 / 80 / 95% coverage for:
  number of onsets, disrupted sites, regional co-failure, products short, unmet fraction
  (all / critical), shortage product-days
* also: type frequencies, onset timing, Brier for P(severe shortage), expected and tail (CVaR 90%)
  impact error

**Baselines:**
* A: historical impact
* B: mean impact
* C: independent sampling
* D: proposed (joint conditional)
* E: perfect information (**evaluation only**; `impact_evaluate.PerfectInformation`, never imported by
  `scenarios.py`)
* F: no disruption
* G: historical-risk probabilities

**Ablations** (40 network-days):
* the impact models: no type model, no severity / duration / capacity models
* no dependency graph and no regional correlation (all events independent)
* no uncertainty (point impacts)
* historical vs learned risk; selected vs logistic Phase 3 models
* scaled probabilities (0.7×, 1.5×) and the severe / noisy regimes

**Horizon consistency.** Using Phase 3 test predictions: Brier, log loss and reliability for raw,
calibrated and monotone probabilities; violation counts; the effect of the adjustment.

## 7. Phase 5 interface

```python
from mapsc.forecast.scenarios import ScenarioGenerator, network_twin
gen = ScenarioGenerator.load("results/v2/phase4/generator")
res = gen.generate(tables, prediction_day=t, risk_forecaster=fc, twin=network_twin("test", 7),
                   n_scenarios=1000, seed=0, probability_mode="nominal", api_mode="learned", simulate=True)
res.scenarios   # one row per scenario: weight, is_no_disruption, n_events, impact metrics
res.events      # one row per (scenario, node event): type, onset day, severity, capacity loss, duration, ...
res.node_risk   # per-node F(H) raw / cal / monotone / transformed, interval probabilities, type probabilities, provenance
res.meta        # versions, seed, mode, warnings
```

Phase 5 consumes `events` (to build its stochastic capacity paths) and `weight` (scenario
probability). `scenarios` impact columns are evaluation and diagnostics for policies that do nothing.

## 8. Tests (`tests/test_v2_impact.py`)

These cover the 15 items of the brief, plus the dataset checks:
* event-to-node alignment and duplicate events
* episode overlap and type applicability
* target integrity and prediction-time availability
* split contamination and hidden-field exclusion

## 9. Known limitations, decided in advance

* Impact is computed from the **nominal operating state**, not the inventory state on day t. The buyer
  cannot observe the true state, and the twin starts healthy.
* Ramp parameters are not predicted.
* There is no censoring in the synthetic durations.
* The FDA/ASHP comparison is a plausibility check only.
