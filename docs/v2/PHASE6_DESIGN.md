# Phase 6 design: closed-loop recovery, adaptive re-optimisation and risk-triggered preparation

Status: written before implementation. Phases 1–5 and v1 are read-only; Phase 6 code lives in `mapsc/closedloop/`,
outputs in `results/v2/phase6/` and `figures/v2/phase6/`.

Research question: does updating decisions as evidence arrives (closed loop) reduce total cost and protect
critical-medicine availability compared with a one-time Phase 5 plan and with reactive recovery?

---------------------------------------------------------------------------------------------------------------------

## 1. Existing architecture and interfaces (inspected)

| Phase | Interface reused | Notes |
|---|---|---|
| v1 | `pharmasim.simulate(sc, policy)` | Deterministic given `sc` (rng seeded by `sc["seed"]`). The policy hook is called weekly (t % 7 == 0, t ≥ burn) with `obs = {t, outstanding[L], inventory[P], share[L], active[L], stock_mult[P]}` and returns `{share, stock_mult}`. The simulator zeroes inactive lines, renormalises shares per product and clips stock_mult to [1, 3]. Capacity cannot be raised by the hook. |
| v1 | `generate.py` observation layer | buyer-observed link series `orders/receipts/outstanding_obs` (data-feed gaps), product `inventory_obs` (1 % noise, gaps), `demand_obs` (2 % noise). |
| v1 | `agents/diagnosis.py`: `online_piml`, cause-conditioned duration quantiles | PIML window model fitted on days ≤ t only: onset and severity (1 − capacity floor) from receipts vs orders/backlog. |
| Phase 1 | `build_node_labels` | Future-onset labels. **Evaluation only** in Phase 6 (forecast calibration after updates). |
| Phase 2 | `data_v2/*` exogenous tables `signals`, `alerts_v2`, `nodes_v2`; `sample_v2` truth worlds | Signals and alerts are generated from the latent health processes and true events, **not** from the buyer's actions, so they stay valid observations under any policy. |
| Phase 3 | `RiskForecaster.predict_features`; `build_features(tables, nodes, days)` | Features use only `signals`, `alerts_v2`, `nodes_v2`, `nodes` (as-of `observation_time ≤ t`). Refreshing a forecast at τ = re-predicting at τ. |
| Phase 4 | `ScenarioGenerator.generate(tables, t, fc, twin, n, seed, probability_mode, active_nodes, …)` → `ScenarioResult(scenarios, events, node_risk)` | `active_nodes` are removed from the ordinary risk set (`F = 0`); S_NONE is kept; shared-root correlation kept. `node_risk` exposes per-node `p_cal_monotone_H`. |
| Phase 5 | `data.build`, `data.scenario_availability`, `milp.solve`, `planner.plan_method`, `policies.PlanPolicy`, `evaluation.window_cost` | The LP and its constraints are reused unchanged; Phase 6 passes a re-based `PlanData` (current state) through backward-compatible adapters. |

**Compatibility findings that shape the design**

* F1 (Phase 5 status input): Phase 5 obtained "currently disrupted" nodes from Phase 1 episode labels (hidden
  truth about the present, not the future). Phase 6 replaces this with an **observed** status from alerts, line
  activity and PIML (§4–5). The static baseline M2 is run with the observed status. A Phase 5-faithful run
  (label status) is kept as a continuity check and reproduces the Phase 5 numbers.
* F2 (buyer-side series are policy-dependent): the hook sees weekly snapshots only. PIML needs daily
  orders/receipts/outstanding, and those change once a policy deviates. Adapter: replay-to-observe (§2).
* F3 (Phase 5 "down" heuristic): currently-down nodes were modelled as availability 0.3 for 8 weeks. Phase 6 replaces
  this with diagnosed events (observed or estimated loss, residual-duration branches) expressed as ordinary
  simulator-format capacity events, so the same `scenario_availability` physics applies.

## 2. Execution lifecycle (rolling)

```
log = {}                                      # committed decisions, keyed by effective day
for t in t0, t0+7, …, t0+7(W-1):               # weekly, the simulator's decision resolution
    out  = world.run(LogPolicy(log))           # unchanged v1 simulator executes every committed decision
    obs  = world.observe(out, t)               # buyer-observable series for days < t + hook snapshot at t
    if trigger(t, obs):                        # scheduled (every k weeks) or new evidence (event report / line stop)
        state  = build_state(t, obs, tables≤t) # §4
        diag   = diagnose(state)               # §5
        scen   = refresh_scenarios(state, diag)# §6
        plan   = reoptimise(state, scen)       # §7
        plan   = gate(plan, state)             # §8
        log[t] = plan                          # committed from day t; earlier entries untouched
final = world.run(LogPolicy(log)); cost = window_cost(final, t0, W)
```

* **Causality.** Decisions at day t cannot change days < t, so replaying the committed log reproduces the
  past exactly. This is tested: the trajectory before t is bit-identical across replays.
* **Observations.** `World.observe` applies the v1 observation layer (gaps, multiplicative noise) with noise arrays
  drawn once per world (seeded by network, independent of the policy), so the observed value of day d never depends
  on when it is read. Only `*_obs` fields for days < t are returned, together with the hook snapshot at t (inventory,
  outstanding, shares, active lines, stock multiplier, which are the buyer's own books).
* **Separation.** `World` holds the truth and is evaluation-side (`closedloop/world.py`). Planning modules never import
  it (static test). The engine receives `World` only through `run`/`observe`.
* **Settings.** Decision interval k = 4 weeks by default (ablations: 2 and 8), plus event triggers. The window is the
  same as Phase 5 (t0 ∈ {180, 450}, 26 weeks, rolling horizon W = 26 at each replan).

## 3. Executed decisions (what the simulator can and cannot do)

* **Executable:** stock multiplier m_p (order-up-to level) and order shares σ_l. A new decision at τ ramps from the
  *currently executed* share and multiplier to the new targets over 4 weeks (the Phase 5 ramp). The executed recourse
  between decisions is the Phase 5 rule RR (suspect link → reallocate to unheld, active links in proportion to capacity;
  emergency stock if all links are suspect).
* **Planned but not executable (reported as such):** the LP's per-scenario second-stage
  orders/production/surge/backlog vectors. They are planning devices: what the simulator executes is
  (m, σ) plus RR, and the final cost is always the simulator's cost.
* **Not executable at all in v1:** capacity reservation and new-site qualification. They remain fixed at 0 and are
  documented as future extensions.

**Planned vs executed recourse (Phase 5 limitation, investigated here).** Planned recourse is an ideal reallocation
after τ_s, whereas executed recourse is RR. The closed loop narrows the gap: after an event is *observed*, the
optimiser's first-stage σ is re-solved and executed, so the reallocation actually performed is optimiser-chosen rather
than rule-chosen. We measure the gap directly by logging, at each replan, the planned cost of the S_NONE-or-branch
scenario against realised cost over the same weeks (planned − executed discrepancy).

## 4. Rolling state snapshot (`closedloop/state.py`)

`StateSnapshot` at decision day t, with explicit provenance classes:

| Class | Contents | Source |
|---|---|---|
| known (facts) | inventory[P], outstanding[L], executed shares[L], executed stock_mult[P], active lines[L], committed decision log, regulatory holds, event reports (entity, reported type, reported onset `event_time`, `observation_time`, status) | hook snapshot; alerts with `observation_time ≤ t` |
| historical observations | daily orders/receipts/outstanding obs (L × days < t), demand/inventory obs (P × days < t) | `World.observe` |
| estimated | demand rate (28-day mean), effective lead (Little's law), current capacity loss per affected node (PIML or prior), observed fulfilment shortfall | computed from history |
| unknown | residual duration and final severity of active events; future events | represented only as distributions (§5, §6) |
| future assumptions | scenario ids and weights, diagnosis branches | §6 |

`StateSnapshot.digest()` hashes the known and historical parts. The test asserts that the same inputs give the same
digest, and that deleting every record observed after t leaves the snapshot unchanged.

## 5. Event observation and diagnosis (`closedloop/diagnosis.py`)

1. **Observed events:** alerts with `family == "event_report"` (supplier notification / regulatory news) or an
   inactive line in the hook snapshot.
   * Entity resolution uses the Phase 3 resolver.
   * The reported type is `reported_category` when it is a supply type, else "unknown".
   * Reported onset (`event_time`) and `observation_time` are stored separately.
   * Status: active until a later observed `resolved` report for the same entity.
   * Rumours (`family == rumour`) and leading indicators are **not** treated as events; they enter through the
     Phase 3 forecast.
2. **Affected links:** all links whose manufacturer, or whose manufacturer's API supplier, is the entity (regional
   events: all nodes of the region).
3. **Observed capacity loss** (fact, may be zero if buffers hide it) = 1 − (receipts over the last 14 days /
   expected receipts at the observed order rate) on affected links.
4. **Estimated current loss** = the PIML severity from `online_piml` (fitted on days < t only) when the impact is
   visible in receipts, else the training-set median severity of the reported type (prior). Its uncertainty is the
   distance between the PIML and prior values, together with whether the type is known.
5. **Uncertain future loss:** the residual duration is drawn from training events of the reported type, *conditioned
   on survival*. With elapsed time e = t − onset, the branches are the quantiles (0.25, 0.5, 0.75) of D − e
   given D > e, with weights (0.25, 0.5, 0.25).
   * The restart date is never read. Censored training durations are treated as ≥ their observed length.
   * Each branch becomes a simulator-format capacity event (floor = 1 − estimated loss, end = t + residual, θ from
     type priors).
6. An inactive line (discontinuation) is a known fact: link down permanently.

The "no PIML" ablation replaces step 4 by the type prior. An oracle diagnosis exists only in `closedloop/oracle.py`.

## 6. Risk and scenario refresh (`closedloop/scenarios.py`)

At each replan:
* **Forecast:** `gen.generate(tables, t, fc, active_nodes = diagnosed-active nodes, probability_mode = learned
  (nominal) | historical)`.
  * Active nodes are excluded from ordinary risk (their F is set to 0 by Phase 4), so an observed disruption is
    represented once, by the diagnosis branches. This prevents double counting.
  * S_NONE and shared-root correlation are preserved.
* **Combination:** the plan scenarios are the cross product (Phase 4 scenario s) × (diagnosis branch b), with weight
  w_s · v_b.
  * This assumes the residual duration of an ongoing event is independent of future new onsets (documented; no
    Bayesian posterior is claimed).
  * With several active events, branches are joint quantile levels (comonotone: all short / median / long), which
    keeps 3 branches.
  * Weights are renormalised to sum to 1 (tested).
* **Static vs rolling comparison:** the logs record, per replan, the disruptive mass 1 − w(S_NONE), the number of
  scenarios, the expected availability loss, and the per-node F_30 of the refreshed forecast, alongside the t0
  values (static Phase 5) and the historical-mode values.

## 7. Adaptive re-optimisation (`closedloop/reopt.py`)

`PlanData` is rebuilt from the state at τ through an adapter around Phase 5 `data.build`:
* **Current state:** I0 = current inventory, outstanding = current outstanding (orders placed, with their pipeline),
  demand rate and effective lead from the observed history, holds as of τ.
* **Re-based share origin:** `share0` is replaced by the currently executed share for the ramp origin and the hold bound
  (no extra volume to a held site relative to now). `Kcap` keeps the contract-based capacity from the twin.
* **Inactive lines:** `down = True` (σ = 0).
* **Committed vs adjustable vs new decisions:**
  * Committed: inventory, placed orders and the decisions in the log before τ are sunk; they are inputs, not
    variables.
  * Adjustable: m_p and σ_l from τ.
  * New: decisions on links that become alternatives after an observation, through the same σ variables.
* **Objective and constraints are those of Phase 5 (unchanged LP):** E[cost], or CVaR, on premium, surge, backlog,
  holding and shortage, with capacity, conservation, holds, down lines, lead times and critical penalties.
  Solver: HiGHS, with the same limits.
* **Rolling horizon:** 26 weeks from τ. Only the first-stage (m, σ) is executed (§3).
* **Solver failure:** keep the previous committed decision (recorded), never silently "no preparation".

## 8. Risk-triggered preparation (`closedloop/gating.py`)

At each replan the full SP plan (m*, σ*) is compared with the no-preparation first stage (m = 1, σ = current).
Both are evaluated in the same scenario set (Phase 5 `solve(fixed=…)`). Per product p:

* benefit_p = Σ_s w_s Σ_w penalty_p · (u⁰ − u*)  (expected shortage cost avoided)
* prepcost_p = Σ_s w_s Σ_w [h_p (I* − I⁰) + Σ_{l∈p} (prem_l·price_l (g* − g⁰) + prem_unit_l (o* − o⁰))]⁺
  (incremental holding, surge and sourcing premium)

These two quantities account for probability, horizon (the scenario onset timing), severity, duration, critical
penalty, preparation cost, alternative suppliers (σ), current inventory, lead time and capacity, because all of them
enter the LP.

Policies:
| Policy | Rule (per product) |
|---|---|
| always | execute (m*, σ*) (= full SP, no gating) |
| never | m = 1, σ = current (reactive RR only) |
| fixed probability θ | prepare p iff max F_30 over p's suppliers (mfr + API) ≥ θ or p has an observed active event |
| consequence-aware κ | prepare p iff benefit_p ≥ κ · prepcost_p and benefit_p > 0 |

* **Threshold selection:** θ ∈ {0.02, 0.05, 0.10, 0.20} and κ ∈ {1, 2, 4, 8}, selected by lowest mean closed-loop cost
  on **validation** networks (val 0–19 × t0 ∈ {180, 450}). The chosen values are frozen in
  `results/v2/phase6/thresholds.json` before any test run (tested).
* **Partial gating:** non-prepared products keep m = 1 and current shares. The combined first stage is re-evaluated
  with `solve(fixed=…)` for logging.

## 9. Closed-loop engine and logging (`closedloop/engine.py`)

* `ClosedLoopConfig`: interval, event triggers, risk mode, gating (θ / κ), ablation switches (state_update,
  diagnosis = piml | prior | none, scenario_refresh, reoptimise), n_scenarios, seed, CVaR λ.
* **Seeds:** the scenario seed is 1000·i + t, deterministic.
* **Checkpointing:** one file per (split, network, t0) case, as in Phase 5.
* **Decision log** (one entry per replan):
  * t and trigger
  * information cut-off and the alert ids seen
  * forecast probabilities (eligible nodes)
  * scenario ids and weights (mass summary)
  * state digest and key state values
  * committed decision in force
  * new (m, σ), gating outcome per product
  * solver status, runtime and objective
  * executed actions: hook outputs recorded by `LogPolicy`
  * observed outcomes until the next replan

## 10. Experiments

**Methods** (identical networks, days, event realisations, observation streams and simulator; identical trajectories
before t0):

| Id | Method |
|---|---|
| M0 | reactive default (simulator buyer) |
| M1 | reactive fast recourse (Phase 5 RR) |
| M2 | static Phase 5 SP, learned risk, planned once at t0 with the observed status (F1), executed by Phase 5 `PlanPolicy` |
| M2p | Phase 5 M6 exactly as reported (label status): continuity check only |
| M3 | closed loop, historical risk |
| M4 | closed loop, learned risk, no gating |
| M5 | closed loop, learned risk, consequence-aware gating (κ from validation) |
| M5f | closed loop, learned risk, fixed-probability gating (θ from validation) |
| M6 | closed-loop oracle (evaluation only): true supply events (onsets, true severity, true end) and the true demand multiplier as one scenario at every replan |

**Main runs:**
* test networks 0–99 × t0 ∈ {180, 450}, truth world;
* OOD: `test_ood_severe` and `test_ood_noise` (30 × 2 each).

**Ablations** (test 0–19 × 2, M4-based unless stated):

| Ablation | Change |
|---|---|
| no state update | state frozen at t0; plans re-solved with the t0 state |
| no PIML | type prior instead of PIML |
| no diagnosis | Phase 5 "down" heuristic |
| no scenario refresh | t0 scenarios reused |
| no re-optimisation | single decision at t0, Phase 6 machinery |
| no preparation | never |
| fixed vs consequence | M5f vs M5 |
| historical vs learned | M3 vs M4 |
| observation delay | alerts +7 / +14 days |
| decision interval | 2 / 8 weeks; no event triggers |
| noisy and missing | Phase 3 `perturb_tables` (40 % signals, 30 % alerts dropped) and 3× link-data gaps |
| unexpected severity and duration | Phase 5 stress world |
| preventive cost | holding ×2 |

**Strata from the main run** (no extra runs):
* multiple correlated supplier disruptions: ≥ 2 supply onsets in the window within 30 days, or a shared root;
* demand surge overlapping a supplier disruption;
* severe (OOD split).

**Metrics** (§11 of the brief):
* economic: total, premium, surge, holding, shortage;
* preparation cost = holding + surge + premium in excess of M1;
* unnecessary preparation = that excess on network-days where M0 had no shortage;
* late preparation = shortage cost in the 4 weeks after each event observation;
* availability: fill rates, unmet, backlog duration, time to restore fulfilment (days from first stockout to 14
  consecutive days of fill ≥ 99 %);
* operations: observation-to-replan latency, alternative-supplier volume share, capacity utilisation;
* forecast after updates (evaluation-only labels): Brier score, AUC and update stability of F_30 at replans for
  eligible nodes;
* scenario validity and impact coverage;
* computation: runtime, solver failures, number of replans, changed decisions, feasibility.

**Statistics:** paired network-cluster bootstrap (B = 1000), means, medians, CIs and per-case win/loss counts.

## 11. Leakage prevention and non-anticipativity

* Planning code reads only `World.observe` outputs, which are `*_obs` and the hook snapshot for days before t, plus
  exogenous tables filtered at `observation_time ≤ t`, the twin and the training-split duration statistics.
* No `true_*`, label, event or truth-world field is read; this is enforced by a static import test and by
  future-deletion invariance tests.
* Decisions at t depend only on information at t. A plan made at τ is never edited later; later plans supersede it
  from their own day.
* The oracle (`closedloop/oracle.py`) and `world.py` are imported only by experiments.

## 12. Known limitations and compatibility constraints (anticipated)

* Capacity reservation and qualification are not executable in v1.
* The second-stage plan is not executed; RR executes the recourse between replans.
* Alerts and signals tables are fixed per network. In the stress world, alerts describe the original events, which
  turns "unexpected severity and duration" into a mismatch between reports and physics, as intended.
* The cross-product independence assumption between ongoing residual duration and new onsets.
* Compute: the closed loop replays the simulator weekly (0.08 s per run) and solves about 7–10 LPs per case.
