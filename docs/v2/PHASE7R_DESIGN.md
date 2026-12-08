# Phase 7R design: two-workflow architecture (proactive risk intelligence, confirmed-disruption recovery)

Status: written before the Phase 7R implementation, then extended with the gap findings (§5) that were measured
before any fix was coded. Approved scope: the file-by-file plan of 8 Dec 2026, with the five additional
requirements (fusion protocol, reorganised vs additional information, physically constrained execution,
observable-only confirmation, reproducible simulated humans).

**Preserved:** Phases 1–6 code and results, the Phase 7 graph and runner (`graph.py`, `runner.py`,
`MultiAgentRunner`; B0–B3 remain reproducible baselines), all datasets and the Phase 3 models. No data is
regenerated and no historical experiment is rerun.

## 1. Objective restated

| | Workflow A: before disruption | Workflow B: after confirmed disruption |
|---|---|---|
| Purpose | Identify, investigate and explain future risks; recommend human actions | Best feasible network-wide recovery from the actual state |
| Trigger | Every weekly cycle | Only a disruption confirmed by observable, reliable evidence |
| May change the network? | Only through human-confirmed, completed preparedness actions | Yes, through compliance → safety → authorised gateway |
| Numbers from | Phase 3 forecaster (or a fusion model only if it beats Phase 3 on held-out data) | Recovery LP on the latest observed state |
| LLM role | Writes the explanation from recorded facts; cannot create or change probabilities | None in the numbers; audit narrative only |

A predicted risk can never start Workflow B. Scenario generation (Phase 4) is kept for impact assessment in the
risk reports, never for recovery allocation.

## 2. Workflow A (graph `graph_v7r.build_proactive_graph`)

```
START -> dispatch -> [weather | logistics | operations | regulatory | financial | network]  (parallel, one superstep)
      -> aggregate (coordinator: collect, contradictions, missing / failed / late, follow-up?) -?-> dispatch (round 2, bounded)
      -> forecast (Phase 3; fusion only if selected on validation) -> risk_assessment (reports) -> preparedness -> END
```

* **Parallelism.** LangGraph fan-out from `dispatch` to one node per registered specialist, fan-in at `aggregate`.
  Findings are merged with a list reducer, so independent agents never write to the same state key. Each specialist
  runs under a deadline. A failure or timeout becomes a finding with `status="failed"|"timeout"`, never a silent gap.
* **Modularity.** Specialists register in `specialists.REGISTRY`. A new specialist is one class and one register
  call; the graph is built from the registry.
* **Communication.** Controlled messages only:
  * Coordinator → specialist: `SpecialistTask`;
  * specialist → shared state: `SpecialistFinding`;
  * Coordinator → shared state: `EvidenceSummary`.

  There is no peer-to-peer channel.
* **Follow-up trigger, as implemented.** Follow-up is triggered by specialist flags only: a node flagged `elevated` by
  at least one specialist that has contradictory, stale or failed evidence. The model probability is not passed to
  the aggregation (`graph_v7r.py`, `aggregate(..., probs30=None)`), so "high-risk nodes" below means nodes flagged by
  specialists.
* **Evidence handling.** Each finding carries, per node:
  * evidence ids and observation times;
  * the age of the newest observation (delayed or stale evidence);
  * source reliability (official / reputable / unverified);
  * missing signals;
  * contradictions (for example a cancelled storm forecast, a closed investigation after findings, a rumour without
    official corroboration, or financial-distress alerts while the credit score improves).

  The Coordinator requests one bounded follow-up round (a longer look-back) for high-risk nodes whose evidence is
  contradictory or incomplete.
* **As-of rule.** Every specialist reads only through tools that filter `observation_time <= t` and the observable
  columns (Phase 3 `observable_tables`). Hidden `true_*` columns are never registered.

## 3. Specialists and information class

| Specialist | Reorganised Phase 3 information | Additional information (not used by Phase 3) |
|---|---|---|
| Weather | storm forecasts (prob, revisions, cancellations), regional disaster reports | — |
| Logistics | port-congestion forecasts, trade-risk index, lead-time deviation | — |
| Supplier operations | OTIF, fill variability, responsiveness, utilisation, quality signals, allocation and planned-shutdown notices | **buyer's own ledger** per supplier: 28-day fill ratio, outstanding-order cover and its change, data gaps |
| Regulatory | warning letters, Form 483, CAPA, resolved inspections, days since leading alert | — |
| Financial | credit-risk score, payment-terms stress, distress alerts, discontinuation notices | — |
| Network | tier, region, links, partners, single-source counts, sterile share, sisters | **propagation**: partner (API ↔ site), sister-site and region-peer evidence |
| (Coordinator) | corroboration: rumours, event reports, distinct sources, duplicates, resolution confidence | — |

Every Phase 3 feature column belongs to exactly one reorganised group (asserted in the experiment), so
"reorganised" and "additional" information are measured separately.

## 4. Forecasting and fusion protocol (requirements 1–2)

* Experts: one regularised logistic regression per group and horizon, fitted on **train** only.
* Their predictions on validation are out-of-sample (disjoint networks). Meta-model variants are fitted on
  **validation** with 2-fold network cross-fitting (out-of-fold meta predictions):

| Variant | Inputs | Measures |
|---|---|---|
| `phase3` | Phase 3 probability | baseline |
| `experts_reorg` | 7 reorganised experts | specialists alone |
| `phase3+reorg` | Phase 3 + reorganised experts | value of reorganisation |
| `phase3+additional` | Phase 3 + buyer-books + propagation experts | value of additional information |
| `phase3+reorg+additional` | all | combined |

* The variant is **selected per horizon on cross-fitted validation log loss** (Phase 3 is a candidate). The test set
  is used once, and all variants are reported against Phase 3 with paired network-cluster bootstrap CIs.
* If Phase 3 is selected, the system keeps Phase 3 probabilities and the specialists contribute explanations,
  evidence and reliability flags only.
* Probabilities in every report are copied from the model output. Model uncertainty = the Phase 3 reliability-bin
  Wilson interval. Evidence reliability is a separate, categorical field.

## 5. Plan-vs-execution gap: findings measured before the fix

Phase 6/7 measured executed unmet demand 5.5× the planned value. A diagnosis on the Phase 7 cases (test networks
0–5 × t0 ∈ {180, 450}), at the first day with an observable confirmed disruption, found:

| # | Candidate cause | Finding |
|---|---|---|
| G1 | Inventory / pipeline accounting | **Main cause.** The Phase 5 LP adds *all* outstanding orders as certain arrivals spread over the lead time (`pipe`), including backlog at a supplier that is down. Example: test-00001, day 184, product 3. The plan expected about 115k units of outstanding orders to arrive and planned 0 unmet; the simulator's suppliers shipped about 2.4k/week and 16k units were unmet in 4 weeks. |
| G2 | Execution policy | Only the first stage (m, σ) is executed; the LP's second stage (re-optimised orders, surge) is a planning device. In the cases examined the plan changed nothing (executed = no-action outcome), because the LP saw no shortage. |
| G3 | Buyer ordering rule | The simulator buyer counts backlog at a failed supplier in its inventory position and therefore under-orders. The LP did not model this. |
| G4 | Capacity / surge timing | The LP gives full surge capacity in week 0; the simulator ramps surge over the plant's ramp time and only under backlog pressure. |
| G5 | Lead time | The LP uses a structural qc+transit (or Little's-law) lead for shipments; production lag is already inside the availability buffer delay. |
| G6 | Metric | Same units (product units, weekly sums over the same days); not a cause. Shortage *timing* within an equal total is arbitrary in an LP (see C6). |
| G7 | State estimation | Separate from model fidelity: the Phase 6 diagnosis can mis-estimate current loss (e.g. PIML 0.69 where the observed shortfall was 0 and the true loss 0.06) and residual duration. |

## 6. Workflow B (graph `graph_v7r.build_recovery_graph`)

```
confirmation (observable evidence only) --none--> (Workflow B not invoked)
             --confirmed--> recovery_state -> recovery_plan -> compliance -> safety -> execute -> audit
```

* **Confirmation (requirement 4).** A disruption at a node is confirmed only by:
  * a non-duplicate `event_report` from an authoritative source (FDA enforcement / recall, supplier notification,
    government emergency notice, carrier notice, regulatory news) resolved to a network node with confidence ≥ 0.9;
  * two independent event reports (news / trade press) on the same node within 30 days;
  * or an observed line stop in the buyer's own snapshot.

  Rumours, forecasts and model probabilities never confirm. The tool exposes only observable columns. A test asserts
  that hidden columns cannot be read and that high predicted risk without such evidence never invokes Workflow B.
* **State.** Phase 6 `build_state` (observed inventory, outstanding, shares, stock levels, holds, line status,
  history) plus the Phase 6 diagnosis, restricted to confirmed nodes. Confirmed and completed preparedness actions are
  already part of the state, because they were executed through the simulator hook. Recommendations that were not
  completed are not.
* **Recovery LP** (`recovery_lp.py`): the Phase 5 variables, costs and availability physics, with corrections
  C1–C6:

| Fix | Correction |
|---|---|
| C1 | Outstanding = estimated in-transit (recent receipts × transit) + supplier backlog B0. The backlog ships only through available capacity |
| C2 | Buyer ordering rule as constraints: S_base ≤ IP_w ≤ 3·S_base |
| C3 | Surge ramps up instead of being available in week 0 |
| C4 | Shipments arrive after the transit time |
| C5 | Scenarios = confirmed events × Phase 6 residual-duration branches only; orders are non-anticipative until the earliest branch end |
| C6 | Tie-break: shortages are taken as late as physically possible (the buyer dispenses while stock lasts) |

  The objective is Phase 5's (premium, surge, backlog, holding, critical-weighted shortage). Unmet demand is allowed
  when resources are insufficient. "Optimal" means optimal for this LP under HiGHS tolerances.
* **Execution (requirement 3).** `RecoveryPolicy` translates the authorised week-w plan into the simulator's two
  levers: shares = planned order split, and stock multiplier = planned inventory position / S_base (clipped to [1, 3]
  by the simulator). Capacity, surge ramps, API supply, quality rejects, batch release, transit, the buyer's daily
  ordering rule and order caps remain the simulator's physics, so planned quantities are never copied into the world.
* **Compliance and safety:**
  * Phase 7 `ComplianceAgent` rules R1–R4 are applied to the schedule (max share per link over all weeks).
  * A recovery safety check validates every week (shares valid, m ∈ [1, 3], capacity, solver optimal,
    branch-weighted cost consistent, freshness, hash, compliance approved for the same hash).
  * The gateway (same HMAC single-use authorisation) is the only path to the simulator.
* **Re-planning:** weekly while a confirmed disruption is active, always from the newest observed state.

## 7. Human-led preparedness (requirement 5)

| Recommendation | Executable in the simulator? | Effect if completed |
|---|---|---|
| contact supplier, increase monitoring | no (information) | none |
| review safety stock | yes | stock multiplier 1.5 for the affected products |
| order extra inventory | yes | stock multiplier 2.0 for the affected products |
| confirm additional supply from an approved alternative supplier | yes, if the alternative link is active, not held and has normal capacity | order share shifted to it |
| qualify an alternative supplier | **no** (qualification is not executable in v1) | tracked only |

* **Ledger states:** recommended → accepted / rejected → completed / failed. Only *completed* executable actions
  reach the gateway (`commit_preparedness`, with deterministic checks). Effects expire after 8 weeks unless renewed.
* **Simulated decision-makers:**
  * `none` rejects everything.
  * `high_risk` accepts if the node's F_30 ≥ 0.10, or if a critical medicine is exposed with F_30 ≥ the Phase 3
    alert threshold.
  * `all` accepts everything.
* **Completion** depends on the action type: inventory and stock review succeed with probability 0.95 after 2–7 days;
  supplier commitments with probability 0.7 after 3–10 days.
* **Seeds** are fixed per (seed_base, network, day, recommendation), so runs are reproducible.

## 8. LLM Risk Assessment Agent

* **Reports.** It builds per-node reports and one network summary from structured facts:
  * probabilities (7/14/30/60 d) and model intervals;
  * evidence reliability;
  * drivers;
  * contradictions and missing evidence;
  * affected APIs, medicines and critical medicines;
  * Phase 4 impact indication;
  * recommendations.
* **Narrative.** The narrative is a template; an LLM may rewrite it. A validator rejects any LLM narrative containing
  a number not present in the facts, and the report then falls back to the template.
* **Numbers.** Report probability fields are never parsed from LLM text. In this environment there is no LLM access:
  the reported experiments use the template only, and the LLM guard is exercised in a unit test with a deterministic
  mock.

## 9. Tests (tests/test_v7r.py) and targeted experiments

* **Tests** cover the 15 items of the brief, plus the regression that the Phase 7 graph and runner are unchanged.
* **Experiments:**
  1. `v7r_fusion.py`: fusion vs Phase 3.
  2. `v7r_gap.py`: controlled plan-vs-execution consistency. Old vs new optimiser on the same confirmed-disruption
     cases. Controlled = the planner is given the true events and demand, to isolate model fidelity from estimation
     error. Realistic = diagnosis inputs. The loss-source choice (PIML vs observed shortfall) is selected on
     validation networks.
  3. `v7r_workflows.py`: Workflow A + B on the 12 Phase 7 cases × human policy {none, high_risk, all}, compared
     with the Phase 7 B0 numbers. This is descriptive and claims no superiority.


## 10. Addendum (final Phase 7R audit, 8 Dec 2026)

* **Probability source.** The final runtime uses the Phase 3 forecaster as the **only** source of probabilities and
  intervals (`V7RConfig.use_fusion=False`, `fusion_dir=""`). The fusion experiment (§4) is kept as exploratory
  research with a negative result. Because the fusion experts are not loaded, specialist findings carry
  `score=None` and are flagged by their rules.
* **Preparedness gate.** The preparedness gateway (`preparedness.PreparednessGateway.commit`) has only its own
  deterministic checks: the recommendation must be accepted, the line active and the site not under a reported hold;
  stock levels are clipped to [1, 3]. It does **not** pass through the Phase 7 compliance agent, the per-week safety
  checks, the capacity rule, or the signed single-use authorisation used by Workflow B. Preparedness actions are
  simulated, human-accepted actions. This path is not production-ready.
* **Corrections C7–C10 and the development history.** These are documented in `PHASE7R_REPORT.md` §4 and §7,
  including which corrections were informed by test cases.
