# v2 Audit and Phase 1 report: proactive supplier-disruption forecasting

The v1 code, results and paper draft are frozen at git tag `v1-baseline`. Nothing below changes them.
All numbers come from `experiments/v2_p0_audit.py` → `results/v2/audit.json`.

## 1. Audit answers

### 1.1 What already satisfies the proactive objective
| Component | Verdict |
|---|---|
| Simulator physics (capacity ODE, backlog, API, QC, lead times) | Reusable. It is the right base for Stage B and the closed loop |
| Event catalogue, hidden truth, splits, seeds | Reusable |
| Agent 3 Pharma Knowledge, Agent 4 Supplier Intelligence, Agent 6 Validator | Reusable without modification |
| Agent 5 greedy / MILP / stochastic MILP | Reusable as **Stage B baselines**. They are reactive: they plan only after detection |
| Agent 2 PIML diagnosis | Reusable for **Stage B** (after onset). It cannot predict before onset: there is nothing to fit yet |
| Product-shortage forecaster (`label_onset_15_60d`) | A valid but **different** task (medicine shortage). Kept as a separate benchmark |

Nothing in v1 makes Stage A preparation decisions or forecasts supplier-level onset probabilities.

### 1.2 Components that only detect after onset
* **v1 link target** = "disrupted now OR within 14 days". On test, **88.9%** of positive link-days are
  already-disrupted days. Only 11.1% are genuine future-onset days.
* The v1 event metric is *delay after onset* (median 19 days).
* With its validation threshold, the **v1 Agent 1** alarm first fires after onset for 48.5% of events.
  It fires 1–14 days before onset for 38.3%. Those early alarms are mostly carried over from earlier
  ongoing events on the same link, because the label mixes detection and prediction.
* Every planner (`planning.build_instance`) starts at the detection day `t_d`. It also reads the
  true affected links and anchors the cost window to the true start (an evaluation convenience,
  but not a Stage A decision).

### 1.3 Components that predict medicine shortages, not supplier disruptions
* `prod_model` in `early_warning.py` and the product part of Experiment 1 (`label_onset_15_60d`,
  lead time before a *shortage*). A shortage is downstream of a supplier disruption and lagged by
  stock buffers. Forecasting it is not supplier-disruption prediction.

### 1.4 Information that may be unavailable at prediction time (checked, not assumed from `*_obs`)
| Item | Finding | Severity |
|---|---|---|
| `c_hat`, `w_c_hat` (features.py) | Normalised by `share.mean()` over **all 730 days**, which includes future sourcing shares | Mild. v2 uses an expanding past-only mean |
| Text alerts | Event-linked alerts of every type except discontinuation and planned maintenance are published **at or after onset (100%)**. Median lags: quality +33 d, API +57 d, regulatory +16 d, logistics +5 d, disaster +2 d | Not leakage, but **zero leading text information**. Valid for detection only |
| Alert timestamps | A single `day` column. There is no separate publication / ingestion / event time | Must be added (Phase 2) |
| Supplier allocation notices (generator) | Centred 14-day window (looks up to 7 days ahead) and normalisation by the full-horizon mean of orders | Measured effect: **0 of 862** notices were issued before the condition was first true, because the 0–10 day reporting delay absorbs the look-ahead. It still gets fixed in v2 |
| National shortage list | Centred window plus a 7–21 day delay | Lagging indicator by construction. Fine |
| QC reject precursor | The reject rate rises 10 days before shutdown, but it is a **hidden** state | Its observable effect before onset is negligible (see 1.5) |
| `share` | The buyer's own sourcing share: observable | Safe |

### 1.5 Is advance prediction even possible on v1 data? (measured)
These are median changes in observable link signals of the hit node, comparing days −14..−1 with a
−90..−30 baseline, over 1,194 test onsets:

* receipts / nominal: +0.004 to +0.021 for every type except discontinuation (−0.04)
* outstanding-order cover, cancellations, alert counts: about 0 before onset

**Conclusion:** apart from discontinuation notices (and planned maintenance, which is not a
disruption), v1 contains **no leading indicators**. Any supplier-level forecaster trained on it can
only learn base rates (network risk, region, dosage form). This is the reason Phase 2 is required,
not optional.

### 1.6 Labels and metrics that need correction
* The supplier-level target must be **future onset only**, with ongoing days excluded from the risk
  set. Done in Phase 1.
* Separate benchmarks: (a) supplier future onset, (b) ongoing-event detection, (c) medicine shortage.
* The v1 link "false alarms per link-year" counts alarms during ongoing events as correct. v2
  counts false alarms per **supplier-year** on eligible days only.
* v1 confidence intervals resample events. Events share networks, so v2 uses a
  **network-level cluster bootstrap**.
* v1 lead-time metrics are reported at a single 5% false-alarm threshold. v2 adds calibration
  metrics (Brier, log loss, ECE, reliability) and recall at a fixed alert budget.

### 1.7 New modules and experiments required
`mapsc/forecast/labels.py` (done) · generator v2 with timestamped leading / concurrent / lagging
evidence · prediction-time feature builder with an availability check · calibrated forecasters
(P1–P4) · impact and scenario generator · two-stage stochastic preparation optimiser (O1–O2) ·
forecast-to-decision link (O3) · closed-loop rolling-horizon simulator (O6) · sensitivity and
ablations (O4–O5) · real-data plausibility check (FDA/ASHP) · optional LLM extraction module (L1–L4),
built last.

## 2. Phase 1: future supplier-disruption labels

**Files:** `mapsc/forecast/labels.py`, `tests/test_labels.py`, `experiments/v2_p0_audit.py`, `docs/v2/AUDIT.md`.

**Formulation.** Each supply node *i* is a manufacturer site or an API supplier.
`T_i(t)` = the first episode onset strictly after *t*.

* Risk set: R(t) = {i : no episode active at i on day t}
* y_H(i,t) = 1[T_i(t) ≤ t+H] for i ∈ R(t), H ∈ {7, 14, 30, 60}
* Label unknown (masked) if i ∉ R(t), or if no onset is observed and t+H > T−1 (right-censored)
* The model's target is P(T_i ≤ t+H | I_t, T_i > t)

**Rules.**
* Disruption types: quality, regulatory, API shortage, natural disaster, logistics,
  discontinuation. Planned maintenance and demand surge are confounders.
* Overlapping events at a node are merged into one episode, and only its first day is an onset.
* A new event after an episode has ended is a new onset, even during the capacity-recovery tail.
* Episodes active on day 0 are left-censored and have no onset.
* Ongoing detection (`ongoing`, `days_since_onset`) is stored separately.
* `embargo_mask` keeps a chronological partition with no outcome window crossing the cut.

**Tests:** 7/7 pass. They cover a single event, overlap merging, a new onset after the end,
confounder exclusion, left censoring, permanent events with right censoring, and the embargo.

**Label statistics (base rate = positives / labelled eligible node-days):**

| Split | Nodes | Onsets | H=7 | H=14 | H=30 | H=60 |
|---|---|---|---|---|---|---|
| train | 12,951 | 7,692 | 0.63% | 1.27% | 2.72% | 5.42% |
| val | 2,595 | 1,509 | 0.62% | 1.24% | 2.66% | 5.28% |
| test | 2,585 | 1,450 | 0.60% | 1.20% | 2.57% | 5.15% |
| ood_severe | 1,305 | 1,331 | 1.20% | 2.39% | 5.08% | 10.0% |
| ood_network | 2,411 | 1,358 | 0.60% | 1.20% | 2.57% | 5.14% |
| ood_noise | 1,314 | 777 | 0.63% | 1.26% | 2.69% | 5.37% |

About 10% of node-days are ongoing (excluded from the risk set). There are 8,900 train disruption
events but 7,692 node onsets: region events add onsets, and overlaps remove them.

**Acceptance:** met. The labels are defined, tested and computed on every split (cached in
`cache/v2_labels_*.npz`). The remaining issue: v1 observations hold almost no pre-onset
information, which Phase 2 fixes.
