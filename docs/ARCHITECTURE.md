# System architecture

This document describes the final architecture of the framework (implementation tag `v2-phase7r`). It contains the
five reference diagrams:

1. Overall architecture
2. Workflow A: proactive risk intelligence
3. Coordinator fan-out / fan-in
4. Workflow B: confirmed-disruption recovery
5. Data and decision flow: where ML, the optional LLM, optimisation and humans act

Every box corresponds to implemented code (`mapsc/agents_v2/graph_v7r.py` and the modules named below).

A short development note at the end explains how the architecture evolved.

## 1. Overall architecture

The system has two workflows with a hard boundary between them.

* **Workflow A: before disruption.**
  * Six specialist agents investigate risk **concurrently**: threads within one LangGraph step, not separate
    processes.
  * The Coordinator aggregates their findings and handles missing, late or contradictory evidence (one bounded
    follow-up round).
  * The validated Phase 3 models compute disruption probabilities.
  * The Risk Assessment agent writes reports.
  * **Humans decide** what preparation to do.

  Workflow A has **no planning or execution node**. Only preparedness actions that a human accepted and that were
  actually completed can change the network.
* **Workflow B: after confirmed disruption.**
  * It starts only when a deterministic confirmation agent sees reliable **observable** evidence: an authoritative
    report, two independent reports, or an observed line stop.
  * It then plans network-wide recovery from the **latest observed state**.
  * The plan passes compliance, safety and an authorised gateway, and is executed week by week through the
    simulator's own physics.

<p align="center">
  <img src="images/01_overall.png" alt="Complete architecture" width="100%">
</p>

In Workflow A, the **ML forecasting path** (as-of features → Phase 3 model → probabilities) and the **specialist
evidence path** (findings → Coordinator aggregation → evidence context) are separate. They meet only in the
recommendations and risk reports. The specialist findings are not inputs to the probability model.

`V7RRunner` runs both workflows every simulated week. Workflow A always runs. Workflow B ends immediately unless a
disruption is confirmed. While a confirmed disruption is active, it re-plans every week from the newest state.

## 2. Workflow A: proactive risk intelligence

<p align="center">
  <img src="images/02_workflow_a.png" alt="Workflow A" width="100%">
</p>

Thick arrows show data; the dotted arrow shows that LangGraph runs `forecast` after `aggregate`, without passing it the
findings.

| Workflow A agent | Kind | Information |
|---|---|---|
| Weather | rules | storm forecasts (probability, revisions, cancellations), regional disaster reports |
| Logistics | rules | port-congestion forecasts, trade-risk index, lead-time deviation |
| Supplier operations | rules | OTIF, fill variability, utilisation, quality signals, allocation notices; **buyer's own ledger** |
| Regulatory | rules | warning letters, Form 483, CAPA, closed inspections |
| Financial | rules | credit risk, payment stress, distress and discontinuation notices |
| Network | rules | affected medicines, critical / single-source exposure, APIs, downstream sites; **partner / sister / region evidence** |
| Coordinator | deterministic | dispatch, aggregation, contradictions, follow-up, failures and timeouts |
| Forecasting | validated ML | Phase 3 probabilities (7/14/30/60 d) and reliability-bin intervals. The exploratory fusion model (`fusion.py`) showed no significant gain and is not used at runtime |
| Risk Assessment | template (used in all experiments); optional guarded LLM rewrite of the narrative (implemented, tested with a mock, not invoked in experiments) | per-supplier reports and network summary combining probabilities and specialist evidence. Any number not in the facts makes the narrative fall back to the template |
| Preparedness | rules + (simulated) human | recommendations; ledger of recommended / accepted / rejected / completed / failed / expired actions. Its gateway has simpler deterministic checks than Workflow B and **no** signed authorisation. Not production-ready |

## 3. Coordinator fan-out / fan-in

<p align="center">
  <img src="images/03_coordinator.png" alt="Coordinator fan-out and fan-in" width="100%">
</p>

* Each specialist runs under a deadline. A failure or timeout is recorded as a finding and is never silently dropped.
* Communication is hub-and-spoke: there is no peer-to-peer channel between specialists.
* The follow-up trigger uses specialist flags only. The model probability is **not** an input to it.
* Message types (`messages.py`): `SpecialistTask`, `SpecialistFinding`, `EvidenceSummary`, `RiskEstimate`,
  `RiskReport`, `NetworkRiskSummary`, `Recommendation`, `RecommendationUpdate`, `ConfirmedDisruption`,
  `RecoveryPlanProposal`.

  Each message carries a run ID, cycle, producer, tool, evidence references and availability time. The availability
  time must not be later than the decision day.

## 4. Workflow B: confirmed-disruption recovery

<p align="center">
  <img src="images/04_workflow_b.png" alt="Workflow B" width="100%">
</p>

**Confirmation rules (observable evidence only).** A disruption is confirmed by any one of:

* an authoritative report resolved to the node with confidence ≥ 0.9;
* two news / trade-press reports within 30 days;
* a line stop observed in the buyer's own data.

Rumours, forecasts and model probabilities never confirm.

| Workflow B agent | Kind |
|---|---|
| Confirmation | deterministic rules on observable alerts and the buyer's own line status |
| Recovery planning | recovery LP (HiGHS), Phase 5 costs, physical corrections C1–C10 (see [README §13](../README.md#13-mathematical-optimisation-and-physical-constraints)) |
| Compliance | Phase 7 rules R1–R4, applied to every week of the schedule |
| Safety | per-week checks + HMAC single-use authorisation |
| Gateway | the only path to the simulator; week-by-week levers |

## 5. Data and decision flow: where ML, LLM, optimisation and humans act

<p align="center">
  <img src="images/05_dataflow.png" alt="Data and decision flow" width="100%">
</p>

* **ML produces numbers:**
  * the disruption probabilities (Phase 3);
  * the diagnosed capacity loss and residual duration of *confirmed* events (Phase 6).
* **The LLM's intended role is explanation, and it may only rephrase** report text. This path is implemented and
  tested with a mock; no real LLM was invoked in the reported experiments, where reports were templates. Using an LLM
  to interpret unstructured alerts inside the specialists is a possible extension, not part of the implementation. Probability fields are copied from the model output, and a narrative that
  contains any number not present in the facts is rejected.
* **Optimisation** decides recovery allocations, only after confirmation.
* **Deterministic rules** gate everything that reaches the network.
* **Humans** decide on preparedness. In the experiments they are three seeded policies.

## 6. Code map (final architecture)

| File | Role |
|---|---|
| `graph_v7r.py` | `build_proactive_graph`, `build_recovery_graph`, `V7RRunner` |
| `specialists.py` | specialist registry, six specialists, `aggregate` |
| `risk_assessment_agent.py` | reports, network summary, LLM guard |
| `preparedness.py` | recommendations, ledger, simulated humans, `PreparednessGateway` |
| `confirmation.py` | `ConfirmationAgent` |
| `recovery_lp.py` | recovery LP (C1–C10) |
| `recovery_exec.py` | `RecoveryPolicy` (order shares + stock level) |
| `recovery_agent.py` | recovery safety, `RecoveryGateway` |
| `fusion.py` | exploratory fusion experiment, not used at runtime |
| `messages.py` | typed messages |
| `config.py` | `V7RConfig` |

Design: [`v2/PHASE7R_DESIGN.md`](v2/PHASE7R_DESIGN.md). Results: [`v2/PHASE7R_REPORT.md`](v2/PHASE7R_REPORT.md).

---

# Development note

The architecture was built in two steps. A first version (tag `v2-phase7`) placed nine agents in one LangGraph graph
around the Phase 1–6 pipeline and prepared allocations against predicted scenarios. Its safety layer (typed messages
with provenance, compliance rules R1–R4, safety checks with HMAC single-use authorisation, the execution gateway and
the audit trail) is reused unchanged by Workflow B. Its planning against predictions is superseded by the separation
shown above. The first version's code (`graph.py`, `runner.py`, `coordinator.py`) and results are preserved for
reproducibility. Its explanation is in [`v2/PHASE7_OVERVIEW.md`](v2/PHASE7_OVERVIEW.md), and its full specification
is in [`v2/PHASE7_ARCHITECTURE.md`](v2/PHASE7_ARCHITECTURE.md).
