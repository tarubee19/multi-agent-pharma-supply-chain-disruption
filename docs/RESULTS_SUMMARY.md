# Results summary (baseline and Phases 1–7)

All numbers below come from the phase reports in [`v2/`](v2/) and the result files in `results/`. Unless stated,
results are on **held-out test networks**, with **95% cluster-bootstrap confidence intervals** in brackets.
Negative cost percentages mean *cheaper*.

**How to read the metrics**

| Term | Meaning |
|---|---|
| AUROC | Probability that a supplier that *will* fail is ranked above one that won't. 0.5 = coin flip, 1.0 = perfect |
| AUPRC | Precision–recall area; important when failures are rare. Compare it with the base rate |
| Brier score | Mean squared error of probabilities; lower is better |
| CI | 95% confidence interval. If it does not contain 0, the difference is statistically significant |
| Critical unmet | Demand for critical medicines that could not be supplied |
| M0 reactive | Baseline: do nothing in advance and react once a disruption is detected |

---

## v1: baseline study (paper reproduction vs. first multi-agent system)

On 400 unseen networks (1,235 disruptions), a reactive multi-agent system beat the published PIML + greedy pipeline.

| | Paper pipeline | v1 multi-agent | Oracle |
|---|---|---|---|
| Cost vs paper pipeline | — | **−14.7%** [−19.0, −11.0] | −30.6% |
| Service level on the supply gap | 22.3% | **41.8%** | 59.5% |
| Supplier-disruption detection AUROC / median delay | 0.68 / 26 d | **0.81 / 19 d** | — |

**Key finding that shaped v2:** on audit, 88.9% of v1's "early warning" positives were days *already* disrupted. v1
mostly **detected** disruptions after onset; it did not **predict** them. The v1 data contained almost no leading
indicators. This motivated Phases 1–2. ([`v2/AUDIT.md`](v2/AUDIT.md))

## Phase 1: future-disruption labels

* Target redefined as **"a new disruption starts at this supplier within the next H days"**, H ∈ {7, 14, 30, 60}.
* Ongoing disruptions are excluded from the risk set; right-censored rows are dropped.
* Labels are tested and computed for all splits.

## Phase 2: dataset with genuine warning signs

3,600 scenarios × 730 days: the six v1 splits (3,400 networks, reused) plus a new 200-scenario shifted-signal test
split. Supply failures are now driven by a hidden supplier "health" state
(equipment, quality system, labour, finances, regional risk, capacity pressure, and a hidden factor with no signal).

| Check | Result |
|---|---|
| Leading signals exist | Composite signals + alerts: AUROC 0.63–0.67 (vs 0.5) |
| Not "labels in disguise" | Oracle on hidden health: 0.73; only 13–21% of warnings convert to onsets |
| Some failures are unwarnable | 63% are unwarnable at the 30-day horizon (by design, as in reality) |
| False alarms and decoys present | Rumours, cancelled storm forecasts, resolved investigations, etc. |
| As-of correctness | Perturbing every future record leaves the decision-day snapshot unchanged (tested) |

All 10 acceptance criteria met. ([`v2/PHASE2.md`](v2/PHASE2.md))

## Phase 3: risk forecasting

| Horizon | Selected model | AUROC | AUPRC | Base-rate AUPRC | Brier (model / base) |
|---|---|---|---|---|---|
| 7 days | logistic | **0.731** [0.716, 0.744] | **0.103** | 0.009 | 0.00660 / 0.00695 |
| 14 days | gradient boosting | 0.714 [0.701, 0.724] | 0.087 | 0.019 | 0.01326 / 0.01381 |
| 30 days | LightGBM | 0.690 [0.678, 0.701] | 0.131 | 0.040 | 0.02763 / 0.02895 |
| 60 days | logistic | 0.678 [0.664, 0.689] | 0.182 | 0.079 | 0.05349 / 0.05620 |

**Early warning (event level, 60-day model at 5 alerts per 100 suppliers):**

| Warned at least... | Share of disruptions |
|---|---|
| any time before onset | 43.5% |
| 7 days ahead | 33.8% |
| 14 days ahead | 28.4% |
| 30 days ahead | 21.3% |

Median lead time when warned: **28.5 days**.

**Reading.** Every learned model beats the base rate at every horizon. Skill is real but modest, strongest at short
horizons, and calibration degrades under severe or noisy out-of-distribution conditions. ([`v2/PHASE3_REPORT.md`](v2/PHASE3_REPORT.md))

## Phase 4: scenario generation

200 test network-days, 200 Monte Carlo scenarios each, compared with what actually happened next.

| Quantity (per network, next 60 days) | Predicted mean | Realised | Model CRPS vs "no disruption" baseline |
|---|---|---|---|
| New disruptions | 0.345 | 0.305 | **0.236** vs 0.305 |
| Unmet demand fraction | 0.0109 | 0.0137 | **0.0128** vs 0.0137 |
| Shortage product-days | 19.7 | 19.4 | **18.0** vs 19.4 |
| Sites impaired | 0.318 | 0.310 | **0.255** vs 0.310 |

| Tail check | Predicted | Realised |
|---|---|---|
| Shortage product-days, 95th percentile | 147 | 137 |
| Shortage product-days, 99th percentile | 364 | 327 |
| Unmet fraction, 99th percentile | 0.235 | 0.323 |

**Reading.** Averages and most tails are reproduced; the extreme unmet-demand tail is under-stated (~27%), and severe
shortages have little skill beyond overall calibration. Correlated regional failures are realistic (2.2% predicted
vs 2.0% realised). ([`v2/PHASE4_REPORT.md`](v2/PHASE4_REPORT.md))

## Phase 5: network-wide stochastic optimisation

100 test networks × 2 decision days, 26-week window, executed in the physical simulator.

| Method | Cost vs reactive | 95% CI | Critical unmet vs reactive |
|---|---|---|---|
| M1 reactive, faster recourse | −2.5% | [−4.4, −0.6] | −2.5% |
| M2 paper-style greedy recourse | +0.0% | [−0.5, +0.5] | −0.0% |
| M3 greedy proactive (local) | −1.9% | [−3.8, +0.2] | −0.9% |
| M4 deterministic (single expected future) | −2.7% | [−5.2, −0.8] | −0.1% |
| M5 stochastic, historical risk | −8.2% | [−12.5, −3.4] | −4.7% |
| **M6 stochastic, learned risk** | **−8.3%** | **[−12.4, −3.7]** | **−4.6%** |
| M7/M8 stochastic + CVaR (risk-averse) | −8.3% | — | — |

| Out-of-distribution split | M6 vs reactive |
|---|---|
| Severe disruptions | −10.5% [−19.9, −3.1] |
| Unseen network structures | −10.5% [−16.1, −4.1] |
| Noisy observations | −7.1% [−12.9, +2.8] |
| Shifted signals | −3.1% [−16.7, +0.3] |

**Reading.**
* Planning over many possible futures clearly beats reacting, greedy/local choices, and planning for one expected
  future (M6 vs M4: **−5.7%** [−8.9, −1.7]).
* Learned risk was **not** better than historical risk here (−0.12%, CI [−0.41, +0.02]). Most of the gain comes from
  planning against scenarios at all.
* The stochastic plan costs more in quiet periods (it buys insurance) and saves in disrupted ones.
([`v2/PHASE5_REPORT.md`](v2/PHASE5_REPORT.md))

## Phase 6: closed-loop recovery and adaptive re-planning

30 test networks × 2 decision days (60 cases).

| Method | Cost vs reactive | Critical fill rate | Re-plans per case |
|---|---|---|---|
| M0 reactive | — | 0.912 | — |
| M2 static Phase 5 plan | −4.1% | 0.916 | 1 |
| M2s static, Phase 6 machinery | −6.0% | 0.917 | 1 |
| M3 closed loop, historical risk | −5.8% | 0.917 | 7.7 |
| **M4 closed loop, learned risk** | **−6.1%** [−12.5, −1.0] | 0.918 | 7.7 |
| M5 closed loop + risk-triggered gate | −5.6% | 0.918 | 7.7 |
| M6 closed loop, oracle information | −6.5% | 0.917 | 7.7 |

| Key comparison | Result |
|---|---|
| Closed loop (M4) vs same plan made once (M2s) | −0.05% [−1.7, +2.3] (no cost difference) |
| ...shortage cost | **−1.1%** [−2.9, −0.4] (significant) |
| ...in quiet windows | +56.6% (over-preparation) |
| Risk-triggered gating vs always re-planning | +0.5% [0.0, +1.7] (did not help) |
| Planned vs executed unmet demand (4 weeks after re-plans) | 1.41M vs **7.80M** units (5.5× gap) |

**Reading.** Adapting weekly reduces shortages but over-prepares in calm periods, so total cost does not fall. The
optimiser's internal model of the supply chain is too optimistic compared with the simulator's physics. This
**plan-vs-execution gap** is the main issue for the next phase. ([`v2/PHASE6_REPORT.md`](v2/PHASE6_REPORT.md))

## Phase 7, development step: first orchestration version (historical)

> This first version (tag `v2-phase7`) placed nine agents in one graph around the Phase 1–6 pipeline. Its safety
> layer is reused in the final architecture below; its planning against predicted scenarios was replaced.

6 test networks × 2 start days = 12 cases, 26 weeks each. Identical worlds and seeds for every configuration.

| Configuration | Description |
|---|---|
| B0 | Phase 6 closed loop, no agents |
| B1 | Agents with a fixed sequence |
| B2 | Agents with dynamic rule-based routing |
| B3 | Agents with LLM coordination (**mock LLM**: no API access in the build environment) |
| B3f | LLM that always fails (fallback test) |

| Metric (mean per case) | B0 | B1 | B2 | B3 (mock) | B3f |
|---|---|---|---|---|---|
| Runs completed | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| Weekly cycles invoked | — | 7.6 | 26 | 26 | 26 |
| Quiet cycles ended early | — | 0 | 11.3 | 11.3 | 11.3 |
| Plans executed | 7.6 | 7.6 | 11.3 | 11.3 | 11.3 |
| Agent errors / solver failures | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Evidence cycles that skipped diagnosis | — | 0 | 0 | 0 | 0 |
| Messages with complete provenance | — | 100% | 100% | 100% | 100% |
| Routing decision source | — | fixed | rules | LLM | fallback |
| Wall time per run (s) | 40.3 | 41.4 | 70.4 | 70.6 | 72.7 |
| 26-week cost, sum of 12 cases | 51.90M | 51.90M | 52.41M | 52.41M | 52.41M |
| Critical unmet units, sum | 141,777 | 141,777 | 141,777 | 141,777 | 141,777 |

**Reading.**
1. The agent architecture reproduces the Phase 6 pipeline **exactly** (B1 = B0 in all 12 cases).
2. Dynamic routing works and is traceable: quiet weeks end early, warnings trigger only a risk check unless material,
   disruptions trigger the full chain.
3. Re-planning more often did not lower cost (+1.0% total over 12 cases, mixed per case). Too few cases to conclude.
4. **LLM value is not established**: B3 used a mock LLM.
5. Safety works: an injected non-approved supplier was rejected by compliance and re-planned; forged, reused, stale or
   tampered authorisations are refused (tested).

([`v2/PHASE7.md`](v2/PHASE7.md), traces in `results/v2/phase7/traces.md`)

## Phase 7: final multi-agent architecture (two workflows; tag `v2-phase7r`)

Final runtime: **Phase 3 is the only probability source**; reports are templates (no LLM in any experiment); human
decisions are simulated.

**Exploratory: fusion of specialist evidence vs Phase 3** (test; experts on train, selected on validation;
paired network bootstrap with **B = 1000 for log loss / Brier and B = 200 for AUROC / AUPRC**):

| H | Phase 3 log loss / AUPRC | Selected fusion log loss / AUPRC | Δ log loss [95 % CI] | Verdict |
|---|---|---|---|---|
| 7 | 0.03706 / 0.103 | 0.03707 / 0.104 | [−0.00005, +0.00007] | no difference |
| 14 | 0.06678 / 0.103 | 0.06674 / 0.105 | [−0.00014, +0.00005] | no difference |
| 30 | 0.12437 / 0.129 | 0.12418 / 0.131 | [−0.00041, +0.00002] | no difference |
| 60 | 0.21208 / 0.182 | Phase 3 selected | — | — |

Specialists alone are significantly worse. Additional information (the buyer's ledger, network propagation) added
nothing measurable. Only feature re-grouping was tested, not coordination.

**Recovery plan vs physical execution** (next 8 weeks after the first confirmed disruption):

| Set | Optimiser | Executed ÷ planned unmet | WAPE | Correlation |
|---|---|---|---|---|
| **Fresh test networks 30–59** (39 cases, not used in the final architecture's development; used earlier in the Phase 5 evaluation) | old | 16.8 (realistic) / 5.5 (true conditions) | 0.94 / 0.82 | 0.77 / 0.76 |
| | new | **1.41** (realistic) / **0.99** (true conditions) | 0.57 / **0.13** | 0.76 / **0.99** |
| Development test 0–29 (38 cases) | old | 3.46 / 3.35 | 0.75 / 0.77 | 0.66 / 0.63 |
| | new | 1.23 / 0.86 | 0.62 / 0.36 | 0.80 / 0.94 |

Recovery decisions did not reduce executed shortages versus the default buyer (fresh networks: +0.3 % with realistic
inputs, −0.4 % under true conditions). Development-set results (networks 0–29) are not clean held-out estimates,
because some corrections were developed while inspecting those cases.

**End-to-end** (12 cases, 26 weeks; descriptive):

| Configuration | Cost vs default buyer | Unmet demand vs default |
|---|---|---|
| Humans reject all recommendations | −0.6 % | −0.8 % |
| Humans accept recommendations | +34 to +35 % | −2.3 % |
| First Phase 7 version (B0 = Phase 6 loop) | +44 % | −5.0 % |

* Network 2's surge pricing dominates the cost differences.
* 0 recovery actions occurred before an observable confirmation.
* **Early warning (60-day window before the true onset):** of 9 true onsets, 3 were warned (10–55 days
  ahead), 2 ambiguous and 4 missed. Only 13 % of warnings were followed by an onset within 60 days. This is **not
  validated** (far too few onsets).

([`v2/PHASE7R_REPORT.md`](v2/PHASE7R_REPORT.md))

## Overall picture

| Research goal | Evidence so far | Status |
|---|---|---|
| Predict disruptions before they happen | Phase 3: real but modest skill; ~21% of disruptions warned ≥ 30 days ahead | Partially supported |
| Network-wide decisions beat local ones | Phase 5: stochastic network plan −8.3% vs reactive; greedy/local gives ≈ 0 to −1.9% | Supported (in simulation) |
| Learned risk adds value over historical rates | Phases 5–6: no significant difference in decisions | Not yet supported |
| Adapting to new information helps | Phase 6: fewer shortages, same total cost | Mixed |
| Agents coordinate components correctly and safely | Phase 7: exact reproduction (first version), safety, traceability, workflow separation (tests) | Supported (architecture) |
| Specialist coordination improves prediction | Phase 7: feature re-grouping gave no significant gain over Phase 3; coordination itself not tested | Not supported / untested |
| Early warning in the end-to-end system | Phase 7: 3 of 9 onsets warned within 60 days, 13 % warning precision, tiny sample | Not validated |
| Prediction and recovery cleanly separated; recovery only on confirmed evidence | Phase 7: tested | Supported (architecture) |
| Recovery plans physically executable | Phase 7, fresh networks: executed/planned 16.8 / 5.5 → 1.41 (realistic) / 0.99 (true conditions) | Partially supported |
| Recovery optimiser beats the default buyer | Phase 7: about equal (−0.4 % to +0.3 % unmet) | Not supported |
| Human preparedness improves outcomes | Phase 7: −2.3 % unmet at +35 % cost (12 cases) | Not supported |
| An LLM improves outcomes | No LLM invoked in any reported experiment | Not tested |
