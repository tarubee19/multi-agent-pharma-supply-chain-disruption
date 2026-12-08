# Phase 7 architecture: hybrid multi-agent system for proactive pharmaceutical disruption management

> **Historical (Phase 7 orchestration layer).** Preserved unchanged. The final architecture is described in
> [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`PHASE7R_REPORT.md`](PHASE7R_REPORT.md).

Package: `mapsc/agents_v2/`. Orchestration: LangGraph `StateGraph` (one invocation per weekly decision cycle).
Numerical work is done by the unchanged Phase 3–6 components. LLMs only route, interpret ambiguous text among
enumerated candidates, and explain.

## 1. Diagram

```mermaid
flowchart TB
  subgraph SIM["Unchanged v1 simulator (physical world, evaluation side)"]
    W["World.run(LogPolicy(log))\nWorld.observe(out, t): *_obs for days < t + hook snapshot"]
  end
  subgraph LG["LangGraph cycle (run-specific RunContext, bounded budgets)"]
    MON["B Monitoring\n(det. parse + optional LLM interpret)"]
    COO{"A Coordinator\nLLM (B3) / rules (B2) / fixed (B1)\nchooses among ALLOWED actions"}
    DIA["C Diagnosis + entity resolution\n(Phase 6 PIML diagnosis; LLM ranks candidates only)"]
    FOR["D Risk forecasting\n(Phase 3 RiskForecaster)"]
    SCN["E Scenario generation\n(Phase 4 generator + Phase 6 branches)"]
    PLN["F Planning\n(Phase 5 LP on Phase 6 current state)"]
    CMP["G Compliance\n(deterministic rules)"]
    SAF["H Safety + authorisation\n(deterministic checks, HMAC single-use token)"]
    EXE["Execution gateway\n(only authorised, fresh plans)"]
    AUD["I Audit / explanation\n(template or LLM over recorded facts)"]
  end
  W -->|ObservationBatch as-of t| MON --> COO
  COO -->|diagnose| DIA --> COO
  COO -->|forecast| FOR --> COO
  COO -->|scenarios| SCN --> COO
  COO -->|plan| PLN --> CMP
  CMP -->|rejected: bounded re-plan| COO
  CMP -->|approved| SAF
  SAF -->|rejected| COO
  SAF -->|authorised| EXE --> AUD
  COO -->|audit / end| AUD
  EXE -->|commit to decision log| W
  subgraph DET["Deterministic components (tools)"]
    P3["Phase 3 features + RiskForecaster"]; P4["Phase 4 ScenarioGenerator"]; P5["Phase 5 milp.solve (HiGHS LP)"]
    P6["Phase 6 build_state / diagnose / attach / make_pdata / LogPolicy"]
  end
  FOR -.tool.-> P3; SCN -.tool.-> P4; SCN -.tool.-> P6; PLN -.tool.-> P5; PLN -.tool.-> P6; DIA -.tool.-> P6
```

**The LLM never reaches the deterministic components or the gateway.** It can only:

* return an action from the coordinator's allowed list,
* pick a candidate node from a list the deterministic resolver produced, or
* rewrite an audit template. Any number not present in the recorded facts makes the narrative fall back to the
  template.

## 2. Agents, types and authorised tools

| Agent | Type | Authorised tools (registry `tools.REGISTRY`) | Produces |
|---|---|---|---|
| A Coordinator | LLM (B3), rules (B2) or fixed sequence (B1). Invalid or failed LLM answers fall back to the rules. | none | `CoordinatorDecision` |
| B Monitoring | deterministic, plus optional LLM interpretation | `alerts_asof`, `resolve_text` | `ExtractedAlert`, `OperationalSignal` |
| C Diagnosis | hybrid | `resolve_text`, `build_cycle_state`, `run_diagnosis` | `EntityResolution`, `Diagnosis` |
| D Forecasting | deterministic ML | `forecast_nodes` | `RiskForecast` |
| E Scenarios | deterministic probabilistic | `generate_scenarios`, `attach_branches` | `ScenarioSet` |
| F Planning | deterministic optimisation | `solve_lp`, `plan_decompose` | `PlanProposal` |
| G Compliance | deterministic rules | none (pure rules on the plan) | `ComplianceResult` |
| H Safety | deterministic validation | none; it issues `ExecutionAuthorisation` | `SafetyResult`, `ExecutionAuthorisation` |
| Gateway | deterministic | — | `ExecutionOutcome` |
| I Audit | template, or LLM over recorded facts | none | `DecisionReport` |

**Permissions.** A `ToolBox` is bound to one agent. A call outside its permission raises `PermissionError` and is
recorded. Every call is audited (`AuditEvent`) and counted against the per-cycle tool budget.

**Never registered as tools:** hidden truth (`World`, `oracle`, `evaluation`, Phase 1 labels, `true_*` and hidden
`entity` alert columns).

## 3. Shared state and messages

* **`RunContext` (one per run):** `run_id`, the planning-safe inputs, the per-run memory (processed alert ids, last
  diagnosis, forecast, scenarios and plan in force), the message store, the audit trail, the gateway and its log.
* **`GraphState` (one cycle):** path, step counter, investigations, plan attempts, flags and the next action.
* **`MessageMeta`** on every message:
  * `msg_id` and `run_id` (cross-run messages are refused);
  * `cycle`, `producer`, `tool`, `model_version`;
  * `evidence`: alert ids, upstream message ids and `obs:<day>`;
  * `available_at`, which must be ≤ `cycle` (validated);
  * `status`: confirmed, predicted, uncertain, estimated, approved or rejected.

**Traceability chain of an executed decision:**

`ExecutionOutcome → ExecutionAuthorisation → PlanProposal → ScenarioSet → {RiskForecast, Diagnosis} → ExtractedAlert ids / observation days`

This chain is tested.

## 4. Dynamic routing (deterministic rules, B2; also the LLM fallback)

Preconditions (`allowed_actions`):
* `scenarios` needs this cycle's diagnosis and forecast;
* `plan` needs this cycle's scenarios;
* the budgets are respected.

The rules, in order:

| Condition | Route |
|---|---|
| budget exhausted, executed, or safety rejected | `audit` (the plan in force continues) |
| compliance rejected | `plan` again, with the rejected links as constraints (≤ 2 attempts) |
| ambiguous in-network entity | `diagnose` (entity resolution) |
| disruption report, closure, line stop or restart, scheduled review (every 4 weeks), or first cycle | `diagnose` |
| a trigger or an early warning (rumour, regulatory, quality, financial, external forecast, allocation, planned notice) | `forecast` |
| material risk change (max \|ΔF_30\| ≥ 0.02 or a change in the high-risk set F_30 ≥ 0.10), change in the diagnosed-active set, evidence, discrepancy or schedule | `scenarios` |
| material scenario change (\|Δ expected availability loss\| ≥ 0.005 vs the plan in force), active-set change, evidence, schedule or no plan in force | `plan` |
| otherwise | `audit` (something was observed) or `end` (nothing new) |

Bounds per cycle (`config.py`):
* ≤ 20 tool calls
* ≤ 2 investigations
* ≤ 2 plan attempts
* LangGraph `recursion_limit` 40

## 5. Safety-critical ordering

* `plan → compliance → safety → execute` are fixed graph edges. The coordinator cannot route to compliance, safety or
  execution itself.
* **Compliance** (simulator rules, not real-world regulatory compliance):
  * approved (product, site) links only; a non-approved pair is rejected as *qualification not executable*, with a
    capable/incapable reason;
  * no extra share for sites under a reported regulatory hold;
  * no share on inactive lines;
  * critical-concentration warning.
* **Safety:**
  * finite numbers, m ∈ [1, 3], shares valid, capacity;
  * LP optimal; expected cost = Σ w·scenario cost;
  * valid weights;
  * same decision day and same state digest (not stale);
  * plan hash unchanged;
  * compliance approved for this hash.
* **Gateway:** accepts only an authorisation from this run's safety agent with a valid HMAC token, single use, matching
  the plan hash, day and current state digest. Otherwise it raises `UnauthorisedExecution`. Only the gateway's log
  reaches the simulator (Phase 6 `LogPolicy`).

## 6. Planned-vs-executed monitoring

* Every `PlanProposal` stores planned inventory and unmet units, labelled *predicted*.
* At later cycles, Monitoring compares the plan's planned inventory with the **observed** inventory. A relative gap
  > 25 % produces an `OperationalSignal(inventory_discrepancy)` with a warning, and the coordinator treats it as a
  trigger for reassessment.
* `ExecutionOutcome` records the actions the simulator actually executed on the commit day. The experiment compares
  planned with executed unmet units.
