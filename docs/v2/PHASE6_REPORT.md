# Phase 6 report: closed-loop recovery, adaptive re-optimisation and risk-triggered preparation

Design: `docs/v2/PHASE6_DESIGN.md`. Code: `mapsc/closedloop/`. Experiments: `experiments/v2_p6_experiments.py` and
`experiments/v2_p6_report.py`. Tables: `results/v2/phase6/`. Figures: `figures/v2/phase6/`. Tests:
`tests/test_v2_phase6.py`. v1 and Phases 1–5 are unchanged, which a test verifies with `git diff` against the
`v1-baseline` and `v2-phase5` tags.

## Answer to the research question (summary)

**Does closed-loop updating beat a one-time preventive plan? Not on total cost, in this simulator and at this sample
size.**

* **Total cost.** On 30 test networks × 2 decision days, the learned-risk closed loop (M4) costs about the same as
  the same machinery planned once at t0 (M2s): −0.05 %, 95 % CI [−1.7 %, +2.3 %], 25 wins and 35 losses. It is 2.1 %
  cheaper than the published Phase 5 static plan (M2), but that difference is not significant (CI [−8.3 %, +1.2 %]).
* **Medicine availability.** The closed loop does significantly reduce shortages relative to M2s: shortage cost
  −1.1 % [−2.9, −0.4], unmet units −1.3 % [−2.6, −0.4]. These gains are paid for by more preparation (holding and
  surge).
* **Why the cost does not fall:** the two effects cancel.
  * In windows where disruptions hit (45 of 60 cases), M4 is 0.7 % cheaper than M2s (CI [−2.4, +0.3]).
  * In quiet windows (15 cases), it is 57 % more expensive (CI [−3, +69]). Every replan re-raises stock targets
    against risks that never materialise, and in the physical simulator each build triggers surge charges.
* **Main plan/physics gap:** over the next 4 weeks after each replan, physically executed unmet demand is 5.5× what
  the plan predicted (planned 1.41M vs executed 7.80M units, correlation 0.48).
* **Risk-triggered preparation did not help.**
  * On validation, the ungated loop was best. κ = 1 was selected; the fixed-probability gates were worse than
    reactive recovery.
  * On test, the consequence-aware gate (M5) is +0.5 % vs M4 [0.0, +1.7], 19 wins and 34 losses.
  * Gating relies on the plan's own benefit estimate, and that estimate is what is biased.
* **Learned vs historical risk.** Learned risk is not significantly better: M4 vs M3 −0.3 % [−1.4, +0.4]. As a
  forecaster, though, the refreshed learned F_30 has skill (Brier 0.0265 vs climatology 0.0275, AUC 0.63), whereas
  the historical rates have none (Brier 0.0275, AUC 0.56).
* **Against reactive recovery,** all planning approaches win clearly: M4 vs M0 −6.1 % [−12.5, −1.0]; critical
  unmet −5.4 % [−9.7, −1.9].

## 1. Architecture and implementation

New package `mapsc/closedloop/` (Phases 1–5 untouched):

| Module | Side | Role |
|---|---|---|
| `world.py` | evaluation | truth network (Phase 2 `sample_v2`), unchanged v1 simulator execution, v1 observation layer (gaps and noise drawn once per network) |
| `oracle.py` | evaluation | perfect-information scenario provider (true supply events with true severity and end, true demand multiplier) |
| `execution.py` | planning | `LogPolicy`: executes the committed decision log through the v1 hook. Each decision ramps from the *executed* share and stock multiplier; recourse between decisions is the Phase 5 rule RR. It records every hook snapshot and every executed action. |
| `state.py` | planning | `StateSnapshot` with known / historical / estimated / unknown / assumption classes and a deterministic digest |
| `diagnosis.py` | planning | event reports → resolved nodes; observed loss, PIML-estimated loss, residual-duration branches (Kaplan–Meier on the training split, conditioned on survival) |
| `scenarios.py` | planning | Phase 4 refresh at the current day with diagnosed-active nodes removed from the risk set; cross product with the diagnosis branches; availability adapter (§5) |
| `reopt.py` | planning | Phase 5 `PlanData` rebuilt from the current state (re-based share origin, inactive lines down); Phase 5 LP unchanged |
| `gating.py` | planning | always / never / fixed-probability / consequence-aware preparation, per product |
| `engine.py` | planning | the weekly closed loop and the decision log |

## 2. Interfaces reused from Phases 1–5

* **v1:** `pharmasim.simulate(sc, policy)` (weekly hook, observable `obs`), the observation-layer rules of `sim/generate.py`,
  `agents/diagnosis.online_piml` (v1 PIML), `economics`.
* **Phase 1:** `build_node_labels`, used only to score forecasts after updates (evaluation).
* **Phase 2:** exogenous `signals` / `alerts_v2` / `nodes_v2` tables and `sample_v2` truth worlds (evaluation).
* **Phase 3:** `RiskForecaster` (selected model) through Phase 4; `features.resolve` and `observable_tables`;
  `dataset.perturb_tables` for the noise, missing-data and delay variants.
* **Phase 4:** `ScenarioGenerator.generate(..., active_nodes=…)` and `node_risk`; `scenario_adapter.to_sim_events`,
  `network_twin`.
* **Phase 5:**
  * planning: `data.build`, `data.scenario_availability`, `data.regulatory_holds`, `milp.solve` (unchanged LP), and
    `planner.plan_method` / `make_context` (static baselines);
  * execution and evaluation: `policies.PlanPolicy` (static execution), `evaluation.truth_world` /
    `stress_world` / `window_cost`.

**Backward-compatible adapters (documented):**
* replay-to-observe, needed because the hook only gives weekly snapshots;
* the observed active status, replacing Phase 5's label-based status;
* the re-based `PlanData`;
* the quality-failure rejection availability adapter.

## 3. Rolling execution lifecycle

On each weekly simulator hook day d from t0 to t0 + 182:

1. The unchanged v1 simulator executes the complete committed log.
2. `World.observe` returns the `*_obs` series for days < d plus the hook snapshot at d.
3. A trigger fires:
   * on a schedule (every 4 weeks), or
   * on new evidence: a new event report, a reported closure, or a production line stopping.
4. The engine then runs: state → diagnosis → risk and scenario refresh → re-optimisation from the current state →
   gating → commit from day d.

Earlier log entries are never edited, and the final outcome is the simulator's execution of the full log. Before t0,
all methods return the simulator's own state, so trajectories before t0 are bit-identical (checked in every
experiment row).

## 4. State update

The snapshot holds the following, each tagged by provenance:
* **known (buyer's books and reports):** inventory, outstanding orders per link, executed shares and stock
  multiplier, active lines, holds as of d, observed event reports, and the committed decisions;
* **historical observations:** daily orders, receipts and outstanding per link, inventory and demand per product,
  days < d;
* **estimated quantities:** demand rate, Little's-law lead, current loss;
* **named unknowns:** residual duration, final severity, future onsets.

No `true_*`, label or event field is read. A test shows that deleting every record observed after d leaves the
digest unchanged.

## 5. Diagnosis and scenario update

* **Event reports** (`family = event_report`) are resolved to network nodes from the text only, using the Phase 3
  resolver. Region reports cover their region. Vague reports ("a IN-based manufacturer") are resolved only when the
  network has a single manufacturer in that region; otherwise they are kept as unresolved.
* **Kept separately:** reported onset and observation time.
* **Reported closure:** an `investigation_closed` / `inspection_closed` alert observed after the report.
* **Physically recovered:** no receipts shortfall and no PIML impact long after the buffer window.
* **Three loss figures are kept apart:**
  * observed loss: receipts in the last 14 days against orders one lead time earlier (fact);
  * estimated current loss: v1 PIML on days < d, or the type prior if PIML sees no impact;
  * uncertain future loss: three residual-duration branches, quantiles 0.25 / 0.5 / 0.75 of D − e given D > e,
    weights 0.25 / 0.5 / 0.25.
* **Event types:** an unknown type uses pooled priors. No restart date or true duration is read.
* **Scenario refresh:**
  * Phase 4 runs at the current day with the diagnosed-active nodes removed from the ordinary risk set (no double
    counting), S_NONE kept and shared-root correlation kept.
  * The Phase 4 scenarios are crossed with the diagnosis branches, weight w_s · v_b (independence assumption, not a
    posterior). Weights are renormalised to sum to 1.
  * Inactive lines are known permanent discontinuations.
  * With branches present, disruptive scenarios are subsampled to 20 (unbiased, mass-preserving).
* **Availability adapter (pilot finding, applied to all Phase 6 planners and the oracle):** in v1 a quality failure
  also rejects a fraction of released batches (reject rate about 0.35–0.57). Phase 5's availability ignored this,
  so a planner, even with perfect knowledge, believed a single-sourced critical product was safe at 47 % capacity
  while it actually ran short. The adapter multiplies availability by (1 − reject) during the failure, with the
  finished-goods delay. Its effect is measured by the `A_no_reject_fix` ablation. Phase 5's own runs (M2, M2p) keep
  Phase 5 physics unchanged.

## 6. Re-optimisation

* `PlanData` comes from the *current* state:
  * I0 = inventory on hand;
  * outstanding orders with their pipeline;
  * observed demand rate and lead;
  * holds as of d;
  * inactive lines down;
  * share origin = currently executed share;
  * contract capacity unchanged.
* **Committed (sunk):** stock and orders already placed, and earlier log entries.
* **Adjustable:** m_p and σ_l from d.
* **New:** reallocation to alternatives after an observation, through σ.
* The objective, constraints and solver settings are Phase 5's, unchanged.
* On a solver failure the previous decision stays in force (logged; 0 occurred).
* **Planned vs executed recourse:** only (m, σ) is executed; the LP's per-scenario second stage is a planning device.
  Between replans the simulator executes RR. Every replan logs the planned unmet units for the next 4 weeks, so the
  report can compare them with the executed unmet units over the same weeks (§9).

## 7. Risk-triggered preparation

Per product, comparing the stochastic plan with the no-preparation first stage in the same scenarios:
* benefit = expected avoided shortage penalty;
* cost = incremental holding, surge and sourcing premium.

These enter through the LP, so they reflect probability, horizon, severity, duration, critical penalty, alternative
suppliers, inventory, lead time and capacity.

| Policy | Rule |
|---|---|
| fixed-probability | prepare p if max F_30 over p's suppliers ≥ θ, or p has an observed active event |
| consequence-aware | prepare p if benefit ≥ κ · cost and benefit > 0 |
| never / always | (no condition) |

θ and κ were selected on validation networks only (`results/v2/phase6/thresholds.json`, written before any test run;
the selection code asserts validation-only rows).

## 8. Experimental setup

* **Networks and days:** the same networks, decision days (t0 ∈ {180, 450}, 26-week window), truth worlds,
  observation streams, simulator and execution pathway for every method. Trajectories before t0 are identical in
  100 % of rows (checked).
* **Sample sizes** (reduced from the design for compute, about 30 s per closed-loop run):

| Set | Networks × decision days |
|---|---|
| validation (threshold selection) | val 0–7 × 2 |
| main | test 0–29 × 2 = 60 cases |
| OOD | `test_ood_severe` and `test_ood_noise`, 0–5 × 2 each |
| ablations | test 0–5 × 2 |
| world variants | test 0–3 × 2 per variant |

| Id | Method |
|---|---|
| M0 | reactive default (simulator buyer) |
| M1 | reactive fast recourse (Phase 5 RR) |
| M2 | static Phase 5 SP (learned risk), planned once at t0 with **observed** disruption status, Phase 5 code and execution |
| M2p | Phase 5 M6 exactly as published (label status), continuity check |
| M2s | Phase 6 machinery (diagnosis, availability adapter, re-based state) with a **single** decision at t0 = the fair static comparator |
| M3 | closed loop, historical risk |
| M4 | closed loop, learned risk, no gating |
| M5 | closed loop, learned risk, consequence-aware gating, κ = 1 (validation) |
| M6 | closed-loop oracle: true supply events and true demand multiplier at every replan (evaluation only) |

**Continuity:** M2p reproduces the published Phase 5 costs exactly, for example test-00002 t = 180: 7.734M and
test-00031: 35.658M.

## 9. Main results (test, 60 cases)

![main](../../figures/v2/phase6/fig_main_paired.png)

| Method | mean cost | vs M0 | vs M2 | median | shortage | holding | surge | prep. cost excess vs M1 | critical fill | replans | replan time (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 reactive | 27.36M | — | +4.3 % | 2.13M | 26.77M | 0.43M | 0.22M | −0.04M | 0.912 | — | — |
| M1 fast recourse | 26.66M | −2.6 % | +1.6 % | 2.09M | 26.02M | 0.43M | 0.25M | 0 | 0.914 | — | — |
| M2 static P5 | 26.24M | −4.1 % | — | 2.58M | 25.24M | 0.51M | 0.48M | 0.36M | 0.916 | 1 | — |
| M2p P5 (label status) | 26.21M | −4.2 % | −0.1 % | 1.90M | 24.89M | 0.57M | 0.83M | 0.69M | 0.916 | 1 | — |
| M2s static P6 | 25.71M | −6.0 % | −2.0 % | 2.15M | 24.86M | 0.50M | 0.37M | 0.21M | 0.917 | 1 | 2.9 s (6.5) |
| M3 CL historical | 25.77M | −5.8 % | −1.8 % | 1.78M | 24.70M | 0.52M | 0.60M | 0.44M | 0.917 | 7.7 | 3.0 s (6.4) |
| **M4 CL learned** | **25.70M** | **−6.1 %** | **−2.1 %** | 1.62M | 24.59M | 0.53M | 0.62M | 0.47M | 0.918 | 7.7 | 3.0 s (8.1) |
| M5 CL learned + gate | 25.82M | −5.6 % | −1.6 % | 1.57M | 24.71M | 0.53M | 0.62M | 0.47M | 0.918 | 7.7 | 4.5 s (11.2) |
| M6 CL oracle | 25.57M | −6.5 % | −2.6 % | 1.81M | 24.95M | 0.44M | 0.27M | −0.02M | 0.917 | 7.7 | 0.04 s |

**Paired network bootstrap (B = 1000), total cost, a vs b:** relative difference [95 % CI], wins / losses (60 cases).

| Comparison | Relative cost [95 % CI] | Wins / losses |
|---|---|---|
| M4 closed loop vs M2s static (same machinery) | −0.05 % [−1.7, +2.3] | 25 / 35 |
| M4 vs M2 (published Phase 5 static) | −2.1 % [−8.3, +1.2] | 20 / 40 |
| M2s vs M2 (Phase 6 diagnosis and availability, static) | −2.0 % [−7.1, +0.7] | 23 / 36 |
| M5 gated vs M4 | +0.5 % [0.0, +1.7] | 19 / 34 |
| M4 learned vs M3 historical | −0.3 % [−1.4, +0.4] | 27 / 32 |
| M4 vs M0 | −6.1 % [−12.5, −1.0] | 25 / 35 |
| M4 vs M1 | −3.6 % [−12.1, +0.5] | 26 / 34 |
| M6 oracle vs M4 | −0.5 % [−4.6, +2.8] | 45 / 14 |

**Secondary metrics, M4 vs M2s:**
* shortage cost −1.1 % [−2.9, −0.4] (significant);
* unmet units −1.3 % [−2.6, −0.4] (significant);
* critical unmet −0.1 % [−0.8, +0.3].

**M4 vs M0:** critical unmet −5.4 % [−9.7, −1.9]; total unmet −4.7 % [−8.0, −2.4].

**Strata** (from the main run, no extra runs), M4 vs M2s:

| Stratum | Cases | Relative cost [95 % CI] |
|---|---|---|
| M0 had a shortage (disrupted) | 45 | −0.7 % [−2.4, +0.3] |
| quiet window | 15 | **+56.6 %** [−3.5, +68.8], W5 / L10 |
| multiple correlated supply onsets (≤ 30 days apart) | 11 | −0.2 % [−1.7, +0.1] |
| demand surge overlapping a supply disruption | 11 | +0.1 % [−2.6, +3.2] |

Against M0 in the multiple-correlated stratum: M4 −4.7 %, oracle −2.9 %.

**Preparation metrics:**
* Unnecessary preparation (preparation-cost excess on quiet cases, averaged over all cases): M4 0.29M, M2s 0.13M,
  M2 0.13M, oracle 0.01M.
* Late-preparation shortage (shortage in the 4 weeks after each in-window event report): M4 1.96M, M2s 2.00M,
  M0 2.18M.

**Recovery and operations:**

| Metric | M4 | M2s | M0 |
|---|---|---|---|
| backlog days | 67.0 | 68.3 | 70.6 |
| time to restore fulfilment (days) | 51.4 | 52.6 | 52.6 |
| alternative-supplier volume shift | 0.080 | 0.086 | 0.069 |
| capacity utilisation | 0.67 | 0.65 | 0.64 |

For M4:
* observation to revised plan: 3.6 days on average (event triggers fire at the next weekly hook);
* 7.7 replans per case, 0.67 of them event-triggered, 6.7 with changed decisions;
* 0 solver failures and 0 kept-previous fallbacks;
* replan time 3.0 s mean, 8.1 s max.

## 10. Forecast, diagnosis and scenario performance after updates

| Quantity (eligible nodes at replans, F_30 vs Phase 1 labels) | Learned, as used by M4 | Historical, as used by M3 |
|---|---|---|
| n (node, replan) | 2368 | 2369 |
| base rate / mean p | 0.028 / 0.030 | 0.028 / 0.032 |
| Brier (climatology 0.0275) | **0.0265** | 0.0275 |
| AUC (risk ranking of remaining eligible suppliers) | **0.63** | 0.56 |
| ECE (10 bins) | 0.008 | — |
| update stability, mean \|ΔF_30\| between consecutive replans | 0.012 | 0 (constant) |

* **Learned forecasts:** they keep modest skill after updates, but that skill does not translate into significantly
  lower cost. This is the same conclusion as Phase 5.
* **Diagnosis vs truth** (active capacity disruptions at replan time, evaluation only): recall 0.49, precision 0.42
  (160 TP, 225 FP, 168 FN). Sources of error:
  * missed events are mostly not yet reported (median report delay about 10 days) or unresolvable vague reports;
  * false positives are reported events kept active after physical recovery, because closure is rarely reported.
* **Scenario validity:** 1,900 scenario sets; maximum |Σw − 1| = 4.4e-16; minimum weight 0.0013. Active nodes are
  excluded from ordinary risk (tested).
* **PIML:** replacing PIML by the type prior (`A_no_piml`) changes cost by −0.1 %, and the Phase 5 down heuristic
  (`A_no_diagnosis`) by +0.1 %. With 3-quantile residual branches and late reports, the diagnosis detail barely
  moves the plan.

## 11. Ablations and sensitivity

**Ablations** (test 0–5 × 2, 12 cases, relative to M4).

These networks are mostly quiet: on them M4 is +21 % vs M2s in the main run, so the ablations mainly measure
behaviour in quiet periods. Read them with that in mind; the CIs are wide.

![ablations](../../figures/v2/phase6/fig_ablations.png)

| Variant | vs M4 [95 % CI] | Reading |
|---|---|---|
| no state update (plans keep the t0 picture) | −21.7 % [−46.1, −0.1] | fewer repeated stock builds in quiet windows |
| no scenario refresh (t0 scenarios reused) | −19.3 % [−39.3, −0.6] | same mechanism: refreshing risk keeps re-arming preparation |
| never prepare (reactive inside the loop) | −27.4 % [−57.0, −0.6] | quiet windows: no preparation is best |
| fixed probability gate θ = 0.10 | −26.0 % [−54.7, −0.5] | blocks most preparation here; on validation it was 6 % worse than M4 overall |
| consequence gate κ = 1 (M5) | −0.3 % [−1.8, +0.1] | the gate trusts the plan's benefit estimate |
| historical risk (M3) | −3.7 % [−8.8, +2.5] | not significant |
| no PIML / Phase 5 heuristic diagnosis | −0.1 % / +0.1 % | diagnosis detail does not matter |
| no reject-rate adapter | +10.9 % [−0.5, +23.7] | the fidelity fix helps (W6 / L6) |
| replan every 2 / 8 weeks | +11.4 % / +7.6 % | 4 weeks (default) best of the three |
| holding cost × 2 in the plan | +5.4 % [−1.0, +11.3] | not significant |
| static plans M2 / M2s | −17.8 % / −17.6 % | static wins in quiet windows |

**World and information variants** (test 0–3 × 2, 8 cases, 50 % of them disrupted). In the base world on these
networks, M4 costs +28.0 % vs M2s.

| Variant | M4 vs M2s [95 % CI] |
|---|---|
| base | +28.0 % |
| alerts and signals delayed 7 days | +39.4 % [+0.3, +99] |
| alerts and signals delayed 14 days | +26.8 % [+0.2, +67] |
| noisy and missing data (40 % signals and 30 % alerts dropped, 3× data gaps) | +37.8 % [−0.2, +96] |
| unexpected severity and duration (stress world) | +28.0 % [+0.8, +70] |

Delays and missing information hurt the closed loop more than the static plan, as expected, since it is the method
that reacts to information.

**OOD** (6 networks × 2 days per split):

| Split | M4 vs M0 | M4 vs M2s | M4 vs M2 | M4 vs M3 | Oracle vs M0 |
|---|---|---|---|---|---|
| severe | −12.2 % [−47.4, −4.1] | +0.3 % [−5.5, +2.0] | +1.9 % [−5.9, +3.7] | +0.1 % | −16.0 % |
| noise | −10.2 % [−18.7, −1.0] | **−5.9 %** [−9.8, −0.2] | **−3.2 %** [−4.9, −0.3] | −0.9 % | −4.0 % |

In the high-noise split the closed loop does beat both static plans significantly. In severe conditions it ties.

## 12. Statistical interpretation

* All CIs come from a paired network-cluster bootstrap (B = 1000).
* With 30 networks, effects below about 2 % on total cost are not resolvable. Costs are heavy-tailed: a few severe
  windows dominate the means, and medians are reported alongside.
* **Closed loop vs static:**
  * Total cost: the CI includes 0.
  * Shortage and unmet demand: significantly lower.
  * Quiet periods: clearly more expensive.
* **Gating:** no evidence that it helps.
* **Learned vs historical:** no significant cost difference, although the learned forecast is the better forecast.
* The ablation and variant subsets are small and skewed toward quiet windows. Their directions are informative; their
  magnitudes are not representative.

## 13. Test results

* `tests/test_v2_phase6.py`: 21 tests pass. They cover the 17 required items:
  1. no future information in snapshots (digest invariant to deleting future records; history only before t; same
     inputs give the same snapshot);
  2. diagnosis free of true durations (identical with the hidden tables removed; the conditional residual model only);
  3. as-of forecast correctness;
  4. disrupted nodes excluded from ordinary risk;
  5. committed decisions never alter the past;
  6. inventory and orders carried forward into the re-optimisation;
  7. no double counting;
  8. valid scenario weights after updates;
  9. no leakage through regeneration;
  10. capacity respected after updates;
  11. holds and inactive lines respected;
  12. physical inventory conservation (I_t = I_{t−1} + receipts − dispensed; demand = dispensed + unmet);
  13. non-anticipativity: the first decision is identical when the future physics is changed;
  14. oracle and world isolation (static import checks);
  15. reproducibility of the full loop;
  16. thresholds selected from validation only (the code asserts validation-only rows; `thresholds.json` records its
      source);
  17. v1 and Phases 1–5 unchanged.
* Full suite (all phases): see §15 for the command; result: **86 passed**.

## 14. Limitations and unresolved issues

1. **Plan/physics mismatch is the binding constraint.**
   * The LP's idealised second stage, together with the simplified availability model (no batch release, no API
     stage, and the batch-rejection rate missing until the Phase 6 adapter), underestimates near-term shortages
     5.5×.
   * It also under-prices builds: the physics surge charge on 28-day receipts above capacity exceeds the plan's
     surge cost.
   * Replanning more often re-applies this bias more often, which is why the quiet-window over-preparation grows
     with the number of replans (`A_interval2` +11 %).
   * Not resolved in Phase 6; documented.
2. **Recourse:** between replans the simulator executes the rule RR. The planned second stage is never executed
   (§3 of the design).
3. **Not executable in v1:** capacity reservation and new-site qualification. They remain extensions.
4. **Diagnosis is limited by observability:** late reports, rare closure reports, vague entities. Recall and precision
   are below 0.5, and PIML adds little.
5. **Independence assumption:** the ongoing-event residual duration × new-onset combination is assumed independent;
   no Bayesian posterior is claimed.
6. **Sample sizes** were reduced for compute: 30 main networks, small ablation and variant subsets.
7. **Stress-world alerts** describe the original events (an intended mismatch, but it confounds "unexpected" with
   "misreported").
8. **The fixed-probability gate** uses Phase 4's F_30. On validation every θ was about 5 % worse than reactive
   recovery, so a probability threshold alone is not a sound trigger, as the brief anticipated.

## 15. Reproduce


```
python experiments/v2_p6_experiments.py --stage select     # validation -> results/v2/phase6/thresholds.json
python experiments/v2_p6_experiments.py --stage test       # main, OOD, ablations, variants (checkpointed; resumable)
python experiments/v2_p6_report.py                         # tables -> results/v2/phase6, figures -> figures/v2/phase6
python -m pytest -q tests                                  # full suite
```

* Add `--budget SECONDS` to run in time-boxed chunks. Completed (case, method) units are reused.
* Seeds: scenario seed 1000·i + day; observation noise seeded per network; the simulator is deterministic.
* Compute: about 30 s per closed-loop run on one CPU (7–9 replans, 27 simulator executions).

## 16. Phase 7 integration interface

* `run_closed_loop(world_iface, twin, tables, fc, gen, dur, ClosedLoopConfig, t0, kcap, scenario_override=None)`
  returns:
  * `out`: simulator output;
  * `log`: committed decisions `{day, m, sigma, held}`;
  * `recs`: one decision record per replan;
  * `policy`: the executed hook actions.
* `world_iface` needs only `run(policy)` and `observe(out, t, snapshot)`. A Phase 7 agent layer can wrap the engine's
  steps without touching Phases 1–6:
  * `build_state`
  * `diagnose`
  * `refresh_risk` / `attach`
  * `make_pdata` / `solve`
  * `gate`
* The record fields (trigger, information cut-off, forecasts, scenario summary, state digest, decisions, solver status)
  are the messages such agents would exchange.
