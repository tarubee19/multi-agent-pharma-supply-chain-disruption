# Phase 7 design: dynamic hybrid multi-agent architecture

> **Historical (Phase 7 design).** Preserved unchanged. Final design: [`PHASE7R_DESIGN.md`](PHASE7R_DESIGN.md).

Status: written after inspecting the repository and before implementation. Phases 1–6 and v1 are read-only.
New code lives in `mapsc/agents_v2/`, `experiments/v2_p7_*.py` and `tests/test_v2_phase7.py`; outputs go to
`results/v2/phase7/`.

The research objective stays at the centre: predict disruptions before they occur, and coordinate network-wide
decisions (the Phase 5 LP over all products and links) instead of picking locally attractive suppliers. The agents
exist to decide **when** each numerical capability must run, to keep evidence traceable, and to make sure nothing
reaches the simulator without deterministic compliance and safety checks.

---------------------------------------------------------------------------------------------------------------------

## 0. Repository inspection (verified in code, not in documentation)

| Item | Finding |
|---|---|
| Environment | Python 3.13. Pydantic 2.13 present. LangGraph was not installed: installed `langgraph` 1.2.25 (+ `langchain-core` 1.9.2) and added it to `requirements.txt`. No OpenAI or Anthropic SDK is installed and no LLM API key is configured. |
| v1 | `mapsc/orchestrator.py` is a **fixed** sequence over `mapsc/agents/*` with a different data model (v1 instance). It is not reused as orchestration. Its rule ideas (eligibility classes, concentration rule) and `planning.QUAL_DAYS_TYPICAL` are reused in the compliance agent. |
| Phase 1 | `forecast/labels.build_node_labels`: evaluation only (never an agent input). |
| Phase 2 | Exogenous `signals`, `alerts_v2`, `nodes_v2` tables. `observable_tables` drops hidden columns. Alerts have `observation_time`, `family`, `reported_category`, `entity_text`, `source`, `duplicate_of`, `status`. |
| Phase 3 | `features.build_features(tables, index, days)` → `RiskForecaster.predict_features(F)` gives `p_raw`, `p_cal`, `p_cal_monotone` for H ∈ {7, 14, 30, 60}. `features.resolve(text)` gives `(node, confidence, region)`. |
| Phase 4 | `ScenarioGenerator.generate(tables, t, forecaster, twin, n_scenarios, seed, probability_mode, active_nodes, …)` gives `ScenarioResult(scenarios, events, node_risk)`; `node_risk` recomputes Phase 3 internally from the forecaster object. |
| Phase 5 | `prescribe.data.build/regulatory_holds`, `prescribe.milp.solve` (LP, HiGHS). |
| Phase 6 | Reusable lower-level operations: `closedloop.state.build_state`, `closedloop.diagnosis.{observed_events, diagnose, DurationModel}`, `closedloop.scenarios.{refresh_risk, attach, node_probs}`, `closedloop.reopt.{make_pdata, solve}`, `closedloop.gating.{gate, combine, decompose}`, `closedloop.execution.LogPolicy`, `closedloop.world.World` (evaluation side), `closedloop.engine.run_closed_loop` (the baseline). |
| Conflicts | (a) The Phase 6 engine mixes routing, planning and execution in one function, so Phase 7 re-composes the lower-level operations and keeps the engine untouched as baseline B0. (b) The simulator hook is weekly, so observations are processed weekly at their availability time (alerts with `observation_time ≤ t`). (c) The v1 simulator cannot qualify new sites or reserve capacity: the compliance agent rejects such proposals as *not executable*, instead of pretending to support them. |

## 1. Overall architecture

```
 weekly simulator hook day t  ──►  ObservationBatch (as-of t: alerts with observation_time ≤ t, buyer books, *_obs series)
                                         │
                                ┌────────▼────────┐
                                │   LangGraph     │  run-specific state (RunState), bounded budgets
                                │  StateGraph     │
                                └────────┬────────┘
  monitor ─► coordinator ─┬─► diagnose ─────┐
                          ├─► forecast ─────┤          (every specialist returns a typed message
                          ├─► scenarios ────┼─► coordinator    and control goes back to the coordinator)
                          ├─► plan ─► compliance ─► safety ─► execute (gateway) ─► audit ─► END
                          └─► audit/END (no material change)
```

* **The Coordinator is the only router.** After every specialist it re-evaluates the shared state and picks the next
  action from an *allowed-action set* that depends on the state (for example, `plan` is only allowed once scenarios
  exist for the current day).
* **Compliance → safety → execute is a fixed, deterministic sub-chain.** The coordinator can enter it only through
  `plan`, and the execution gateway accepts only an authorisation object issued by the safety agent for exactly that
  plan.

## 2. Agents

| Agent | Type | Tools (authorised) | Output message |
|---|---|---|---|
| A Coordinator | LLM (B3) or deterministic rule policy (B1 fixed, B2 dynamic); LLM output is validated against the allowed actions, with a deterministic fallback | none (routing only) | `CoordinatorDecision` |
| B Monitoring and extraction | deterministic parsing + optional LLM interpretation of ambiguous text | `alerts_asof`, `dedupe`, `parse_alert`, `resolve_entity_text`, LLM `interpret_alert` (candidates restricted to network nodes) | `ExtractedAlert[]`, `OperationalSignal[]` |
| C Diagnosis and entity resolution | hybrid: Phase 6 diagnosis (PIML + duration model) + deterministic resolver; LLM may rank ambiguous candidates only from the network's node list | `build_state`, `observed_events`, `diagnose`, `resolve_candidates`, LLM `rank_entity_candidates` | `EntityResolution[]`, `Diagnosis` |
| D Risk forecasting | deterministic ML (Phase 3) | `forecast_nodes` (`build_features` + `RiskForecaster.predict_features`), `ood_check` | `RiskForecast` |
| E Scenario generation | deterministic probabilistic (Phase 4 + Phase 6 conditioning) | `generate_scenarios` (Phase 4 `generate` with diagnosed-active nodes), `attach_branches` (Phase 6) | `ScenarioSet` |
| F Planning and optimisation | deterministic optimisation (Phase 5 LP from the Phase 6 current state) | `make_plan_data`, `solve_lp`, `gate` (optional) | `PlanProposal` |
| G Pharmaceutical compliance | deterministic rules | `check_compliance` | `ComplianceResult` |
| H Validation and execution safety | deterministic validator + gateway | `validate_plan`, `authorise`; the gateway's `commit` | `SafetyResult`, `ExecutionAuthorisation`, `ExecutionOutcome` |
| I Explanation and audit | LLM (B3) or template (deterministic); every sentence is built from record fields | `read_records` | `DecisionReport` |

**Boundaries:** LLMs never produce probabilities, weights, capacities, quantities or plans. They cannot call
numerical tools directly, cannot run code, and cannot override compliance or safety. They choose among enumerated
options, or rank enumerated candidates, and the result is schema-validated.

## 3. Shared state and messages (Pydantic)

* **Envelope.** Every message carries `MessageMeta`:
  * `run_id`, `cycle` (decision day t), `msg_id`
  * `producer` (agent), `tool` (and model version)
  * `evidence` (alert ids, observation days, upstream `msg_id`s)
  * `available_at` (max `observation_time` used, ≤ t)
  * `status` (confirmed | predicted | uncertain | estimated)
* **Message types:**
  * `Observation`
  * `ExtractedAlert`
  * `OperationalSignal`
  * `EntityResolution`
  * `Diagnosis`
  * `RiskForecast`
  * `ScenarioSet`
  * `PlanRequest`
  * `PlanProposal`
  * `ComplianceResult`
  * `SafetyResult`
  * `ExecutionAuthorisation`
  * `ExecutionOutcome`
  * `CoordinatorDecision`
  * `DecisionReport`
  * `AuditEvent`
  * `ErrorEvent`
* **Run isolation.**
  * `RunState` holds `run_id`; every message's `run_id` must equal it (validator).
  * The per-run memory (processed alert ids, last forecast/scenario/plan, budgets, committed log) lives in a
    `RunContext` object created per run; nothing is stored at module level.
* **Numerical payloads.** Arrays are stored as lists inside messages and linked to the producing tool. The large
  Phase 5 `PlanData` object stays in the run context, referenced by `msg_id`.

## 4. LangGraph workflow and routing

* **Nodes:** `monitor`, `coordinator`, `diagnose`, `forecast`, `scenarios`, `plan`, `compliance`, `safety`, `execute`,
  `audit`.
* **Edges:**
  * conditional from `coordinator` → {diagnose, forecast, scenarios, plan, audit, END};
  * every specialist → `coordinator`;
  * `plan` → `compliance` → (approved → `safety`; rejected → `coordinator`, which may re-plan with the rejection
    reasons as constraints, bounded);
  * `safety` → (authorised → `execute`; rejected → `coordinator`);
  * `execute` → `audit` → END.

**Deterministic dynamic routing rules (B2)**, evaluated in order on the state:

1. Budget exhausted (tool calls, investigation rounds or plan attempts) → `audit` (keep the previous plan; logged).
2. An extracted alert has an ambiguous or unresolved entity and investigation rounds are left → `diagnose`
   (entity resolution).
3. New disruption evidence (event report on a network node, line stop, resolved closure) not yet diagnosed → `diagnose`.
4. No forecast for this cycle, and (evidence changed, or a scheduled reassessment is due every 4 weeks, or early-warning
   alerts — rumour, leading indicator or quality — touch a network node) → `forecast`.
5. A forecast exists and the risk change is material (max |ΔF_30| ≥ 0.02, a node crossing the high-risk threshold
   F_30 ≥ 0.10, or new diagnosed-active nodes), or scenarios are missing on a scheduled cycle → `scenarios`.
6. Scenarios exist and the scenario change is material (|Δ expected availability loss| ≥ 0.005 relative to the plan in
   force, a change in the diagnosed-active set, or a scheduled re-plan) → `plan`.
7. Otherwise → `audit` (no re-optimisation).

* **Fixed orchestration (B1):** the same nodes in a fixed order (monitor → diagnose → forecast → scenarios → plan →
  compliance → safety → execute → audit) on every Phase 6 trigger cycle (scheduled every 4 weeks or an event), with no
  materiality checks.
* **LLM coordination (B3):** the coordinator LLM receives a compact structured situation summary (counts, flags, budgets,
  allowed actions) and must return JSON `{"action": <one of allowed>, "reason": str}`. Invalid, unparseable or
  timed-out answers fall back to the B2 rule (logged as `fallback`).

**Bounds (configurable):** ≤ 20 tool calls, ≤ 2 investigation rounds, ≤ 2 plan attempts and ≤ 30 graph steps per
cycle (LangGraph `recursion_limit`).

## 5. Tool permissions and safety boundaries

* `tools.py` holds a registry `{tool_name: (callable, allowed_agents, input/output schema)}`.
* Agents receive a `ToolBox` bound to their identity. Calling a tool outside their permission raises
  `PermissionError` and records an `ErrorEvent`. Every call is logged as an `AuditEvent` (tool, inputs summary, output
  `msg_id`, duration, success).
* Hidden truth (`World`, `oracle`, `evaluation`, labels) is never registered as a tool. Planning-side modules never
  import it (static test).
* **Execution gateway** (`ExecutionGateway`):
  * holds the committed decision log and executes only through `LogPolicy` (Phase 6) on the unchanged simulator;
  * `commit(auth)` requires an `ExecutionAuthorisation` from the safety agent, whose `plan_hash` matches the plan, with
    `decision_day == current cycle` (not stale) and a state digest equal to the current state digest;
  * each authorisation is single-use;
  * anything else raises `UnauthorisedExecution`.

## 6. Compliance and safety rules (deterministic)

**Compliance (G)** — the simulator's rules, simplified and not real-world regulatory compliance. Per proposed
(product, site) allocation:
* Approved link (exists in the network's link set): eligible.
* Non-approved pair: rejected as "qualification not executable in simulator". The reason distinguishes *capable*
  (same dosage form and cold-chain capability present at the site, with typical tech-transfer days from v1
  `QUAL_DAYS_TYPICAL`) from *incapable*.
* Regulatory hold (Phase 5 `regulatory_holds`, as of t): the share may not exceed the current share.
* Inactive or discontinued line: share 0.
* Critical-concentration rule (adapted from v1): for a critical product, > 80 % on one site whose forecast F_30 ≥ 0.10
  gives a **warning** (not a rejection, because single-sourced products have no alternative).

**Safety (H):**
* finite numbers;
* shares ≥ 0 summing to 1 per product (±1e-6);
* stock multiplier m ∈ [1, 3];
* per-link planned weekly volume σ_l · max_w d_p,w ≤ 7 · K_l · (1 + surge_max) unless σ_l ≤ current share (capacity);
* LP status optimal, and the plan's expected cost equals Σ_s w_s cost_s (provenance consistency);
* scenario weights valid;
* the plan's `state_digest` and decision day equal the current ones (not stale);
* compliance approved for the same `plan_hash`.

Physical conservation is verified on the executed trajectory: I_t = I_{t−1} + receipts − dispensed, recorded in
`ExecutionOutcome`.

## 7. Event-driven execution

* `MultiAgentRunner.run(world, …)` steps weekly over the simulator hook days of the window (as Phase 6). At each day
  t it replays the committed log on the unchanged simulator, observes days < t plus the hook snapshot, builds an
  `ObservationBatch` containing only alerts with `observation_time ≤ t` not processed before, and invokes the graph
  once.
* Duplicates (`duplicate_of`, or already-processed ids) are dropped by the monitor, so they cannot trigger actions.
* Each cycle's trace (coordinator decisions, messages, tool calls) is appended to the run trace (JSONL).
* Reproducibility: seeds are 1000·i + t. The mock LLM is deterministic. A real LLM is called at temperature 0, with
  the model, provider and configuration recorded.

## 8. Integration with Phases 1–6

The planning operations reuse Phase 6 functions without copying numerical logic. The Phase 5 LP is called through
`closedloop.reopt.solve`. Phase 6 `run_closed_loop` remains callable unchanged (baseline B0). No Phase 1–6 file is
modified; a test runs `git diff` against tag `v2-phase6`.

## 9. Planned-vs-executed monitoring

* At each plan the planning agent records planned inventory and unmet units for the next 4 weeks (S-weighted).
* At the next cycle the safety agent compares the planned inventory with the **observed** inventory (an observable
  fact) and issues a `DiscrepancyWarning` when the relative gap is > 25 %.
* At the end of a run, the evaluation side compares planned unmet units with executed unmet units over the same
  weeks.
* Reports always label planned values as *planned*. Achieved improvements are only quoted from executed simulator
  outcomes.

## 10. LLM configuration

* `llm_config.py` reads `MAPSC_LLM_PROVIDER` (`openai` | `anthropic` | `mock` | `none`), `MAPSC_LLM_MODEL` and
  `MAPSC_LLM_API_KEY`.
* Optional settings:
  * `MAPSC_LLM_BASE_URL`
  * `MAPSC_LLM_TIMEOUT` (default 20 s)
  * `MAPSC_LLM_MAX_TOKENS` (default 300)
* Plain HTTPS via the standard library: no SDK dependency, no keys in code or files.
* Every call records provider, model, latency, token counts (from the API, or estimated as characters / 4 for mock)
  and success.
* Mode `none` (or any failure or timeout) gives deterministic fallback, recorded as such.

## 11. Testing strategy (`tests/test_v2_phase7.py`)

| Area | What is tested |
|---|---|
| Schemas | validation, `run_id` mismatch rejection |
| Permissions | unauthorised tool → `PermissionError` |
| Run isolation | two runners do not share state |
| Hidden-truth protection | static imports; messages contain no `true_*` fields; deleting future rows leaves the cycle output unchanged |
| Availability timestamps | every message has `available_at ≤ t` |
| Duplicates | duplicate alerts cause no plan |
| Routing (each a synthetic state) | alert → monitor + diagnose; ambiguous entity → resolution; material risk → scenarios; material scenario change → plan; confirmed disruption → recovery plan; irrelevant or duplicate → END without plan |
| Termination and bounds | termination and budget bounds |
| Planner | calls `milp.solve` (spy); its numbers equal the solver output |
| Compliance and safety | compliance rejection (held site, non-approved pair); safety rejection (capacity, shares, stale) |
| Gateway | refuses unauthorised, reused or stale authorisations |
| Planned vs executed | recorded separately |
| Baselines and fallback | Phase 6 baseline callable; LLM failure → fallback, still safe |
| Consistency | forecasting agent probabilities = Phase 4 node risk `p_cal_monotone` |
| Regression | full suite plus Phase 1–6 unchanged |

## 12. Preliminary experiment (architecture, not the research evaluation)

Test networks 0–5 × t0 ∈ {180, 450} (12 cases), 26-week window, identical worlds and observation streams:

| Id | Configuration |
|---|---|
| B0 | Phase 6 `run_closed_loop` (M4 configuration) |
| B1 | fixed deterministic orchestration through the agent graph on Phase 6 trigger cycles |
| B2 | dynamic deterministic multi-agent orchestration (rule coordinator), invoked every weekly cycle |
| B3 | hybrid: LLM coordinator and LLM alert interpretation |

**B3 without an API key.** No key is available in this environment, so B3 runs with the deterministic **mock** LLM.
This exercises the plumbing, validation and fallback, not LLM reasoning quality, and the report says so. A real-LLM
run needs `MAPSC_LLM_*` to be set.

**Measured:**
* completion and errors;
* routing correctness against the rule oracle on labelled cycles;
* tool-call counts and failures;
* unnecessary replans (re-optimisations whose executed decision changed by < 1 % from the one in force);
* latency;
* LLM calls, tokens and estimated cost;
* validation rejections;
* provenance completeness (share of messages with complete metadata and evidence);
* planned-vs-executed gaps;
* simulator cost (reported, not claimed as a research result).

## 13. Failure handling

| Failure | Handling |
|---|---|
| Specialist tool exception | `ErrorEvent`, bounded retry (1), then the coordinator chooses `audit` and the previous plan stays in force |
| LLM failure | rule fallback |
| Solver failure, compliance or safety rejection after retries | keep the previous plan |
| Unbounded loops | prevented by budgets and the LangGraph recursion limit |
