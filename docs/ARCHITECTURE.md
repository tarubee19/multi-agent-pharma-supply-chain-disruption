# System architecture

> **Current architecture: Phase 7R (two workflows).** Section 0 describes it. Sections 1–8 describe the Phase 7
> single-graph architecture, which is preserved unchanged as a baseline.

## 0. Phase 7R: two separated workflows

The system now has two workflows with a hard boundary between them.

* **Workflow A: before disruption.** Six specialist agents investigate risk **concurrently**: threads within one
  LangGraph step, not separate processes. The Coordinator
  aggregates their findings and handles missing, late or contradictory evidence (one bounded follow-up round). A
  validated model computes disruption probabilities, the Risk Assessment agent writes reports, and **humans decide**
  what preparation to do. Workflow A has **no planning or execution node**. Only preparedness actions that a human
  accepted and that were actually completed can change the network.
* **Workflow B: after confirmed disruption.** It starts only when a deterministic confirmation agent sees reliable
  **observable** evidence: an authoritative report, two independent reports, or an observed line stop. It then plans
  network-wide recovery from the **latest observed state**. The plan passes compliance, safety and an authorised
  gateway, and is executed week by week through the simulator's own physics.

```mermaid
flowchart TB
  subgraph A["WORKFLOW A — proactive risk intelligence (every week)"]
    direction TB
    IN["Intake: as-of features, completed human actions"] --> DSP{"Coordinator: dispatch"}
    DSP -->|parallel| W1["Weather"] & W2["Logistics"] & W3["Supplier operations"] & W4["Regulatory"] & W5["Financial"] & W6["Network / dependencies"]
    W1 & W2 & W3 & W4 & W5 & W6 --> AGG["Coordinator: aggregate<br/>contradictions · missing · late · failed"]
    AGG -->|"contradictory / incomplete<br/>(one follow-up round)"| DSP
    AGG --> FC["Forecast<br/>Phase 3 model (only source of probabilities)"]
    FC --> REC["Preparedness recommendations"]
    REC --> RA["Risk Assessment agent<br/>supplier reports + network summary<br/>(template; optional guarded LLM;<br/>numbers copied, never generated)"]
    RA --> HUM(["Human decision-maker<br/>accept / reject → complete / fail"])
  end
  HUM -->|"only COMPLETED executable actions"| PG["Preparedness gateway<br/>(simpler checks; no signed authorisation)"] --> NET[("Actual network<br/>(simulator)")]
  subgraph B["WORKFLOW B — recovery after CONFIRMED disruption"]
    direction TB
    CF{"Confirmation agent<br/>observable, reliable evidence only"} -->|confirmed| RS["Latest observed state + diagnosis<br/>(confirmed events only)"]
    RS --> LP["Recovery LP (network-wide, Phase 5 costs,<br/>physical corrections C1–C9)"]
    LP --> CMP["Compliance (deterministic)"] --> SAF["Safety + single-use authorisation"] --> GW["Execution gateway"]
  end
  NET -->|"observations as of today"| IN
  NET --> CF
  GW -->|"week-by-week levers: order split + stock level"| NET
  FC -.->|"NO path: a prediction never starts recovery"| CF
```

| Workflow A agent | Kind | Information |
|---|---|---|
| Weather | rules | storm forecasts (probability, revisions, cancellations), regional disaster reports |
| Logistics | rules | port-congestion forecasts, trade-risk index, lead-time deviation |
| Supplier operations | rules | OTIF, fill variability, utilisation, quality signals, allocation notices; **buyer's own ledger** (additional) |
| Regulatory | rules | warning letters, Form 483, CAPA, closed inspections |
| Financial | rules | credit risk, payment stress, distress and discontinuation notices |
| Network | rules | affected medicines, critical / single-source exposure, APIs, downstream sites; **partner / sister / region propagation** (additional) |
| Coordinator | deterministic | dispatch, aggregation, contradictions, follow-up, failures and timeouts |
| Forecasting | validated ML | Phase 3 probabilities (7/14/30/60 d) and reliability-bin intervals. The fusion model is research only (no significant gain), so it is not used |
| Risk Assessment | template; optional LLM (narrative only) | per-supplier reports and network summary. Any number not in the facts makes the narrative fall back to the template. The reported experiments used the template only (no LLM) |
| Preparedness | rules + (simulated) human | recommendations; ledger of accepted / completed / failed / expired actions. Its gateway has simpler deterministic checks than Workflow B and **no** signed authorisation. Not production-ready |

| Workflow B agent | Kind |
|---|---|
| Confirmation | deterministic rules on observable alerts and the buyer's own line status |
| Recovery planning | recovery LP (HiGHS), Phase 5 costs, corrections C1–C9 |
| Compliance | Phase 7 rules R1–R4, applied to every week of the schedule |
| Safety | per-week checks + HMAC single-use authorisation |
| Gateway | the only path to the simulator; week-by-week levers |

Code: `mapsc/agents_v2/graph_v7r.py` (graphs, runner `V7RRunner`), `specialists.py`, `fusion.py` (exploratory, not
used at runtime),
`risk_assessment_agent.py`, `preparedness.py`, `confirmation.py`, `recovery_agent.py`, `recovery_lp.py`,
`recovery_exec.py`. Design: [`v2/PHASE7R_DESIGN.md`](v2/PHASE7R_DESIGN.md). Results: [`v2/PHASE7R_REPORT.md`](v2/PHASE7R_REPORT.md).

---

# Phase 7 architecture (baseline, unchanged)

This document explains how the pieces fit together. The detailed technical specification (message schemas, tool
permissions, exact routing thresholds) is in [`v2/PHASE7_ARCHITECTURE.md`](v2/PHASE7_ARCHITECTURE.md).

## 1. Two layers: intelligence and coordination

The system has two layers:

1. **Intelligence layer (Phases 1–6).** Deterministic, tested components that compute things: risk forecasts,
   scenarios, an optimised plan, diagnoses, re-plans.
2. **Coordination layer (Phase 7).** Agents that decide *which* computation is needed *now*, pass evidence between
   them, and make sure nothing unsafe is executed.

```mermaid
flowchart TB
  subgraph COORD["Coordination layer — Phase 7 (LangGraph agents)"]
    direction LR
    A["Coordinator"] --- B["Monitoring"] --- C["Diagnosis"] --- D["Forecasting"] --- E["Scenarios"] --- F["Planning"] --- G["Compliance"] --- H["Safety + gateway"] --- I["Audit"]
  end
  subgraph INTEL["Intelligence layer — Phases 1–6 (deterministic tools)"]
    direction LR
    P1["Phase 1<br/>future-disruption labels"]
    P2["Phase 2<br/>signals + as-of data"]
    P3["Phase 3<br/>RiskForecaster"]
    P4["Phase 4<br/>ScenarioGenerator"]
    P5["Phase 5<br/>stochastic LP (HiGHS)"]
    P6["Phase 6<br/>state, PIML diagnosis,<br/>re-optimisation, execution"]
  end
  subgraph WORLD["Physical world"]
    SIM["Pharma supply-chain simulator<br/>(v1 physics, unchanged)"]
  end
  COORD -->|calls tools| INTEL
  H -->|authorised plans only| SIM
  SIM -->|observations available as of today| B
```

## 2. How the phases feed each other

```mermaid
flowchart LR
  L["Phase 1<br/>Labels: 'disrupted within H days?'"] --> F3
  D2["Phase 2<br/>Dataset with leading signals<br/>(hidden supplier health)"] --> F3["Phase 3<br/>Risk forecast F(H)<br/>per supplier, H = 7/14/30/60 d"]
  F3 --> S4["Phase 4<br/>Scenarios: type, severity,<br/>duration, correlation, impact"]
  S4 --> O5["Phase 5<br/>Two-stage stochastic optimisation<br/>stock levels + order shares"]
  O5 --> C6["Phase 6<br/>Closed loop: observe → diagnose →<br/>refresh scenarios → re-optimise → execute"]
  C6 --> A7["Phase 7<br/>Agents coordinate all of the above"]
```

## 3. The agent graph (one weekly decision cycle)

```mermaid
flowchart TB
  W["Simulator: observations as of day t"] --> MON["B Monitoring<br/>(parse alerts; optional LLM interpretation)"]
  MON --> COO{"A Coordinator<br/>LLM (B3) / rules (B2) / fixed (B1)<br/>chooses from ALLOWED actions"}
  COO -->|diagnose| DIA["C Diagnosis + entity resolution<br/>(Phase 6 PIML; LLM ranks candidates only)"] --> COO
  COO -->|forecast| FOR["D Forecasting<br/>(Phase 3)"] --> COO
  COO -->|scenarios| SCN["E Scenarios<br/>(Phase 4 + diagnosis branches)"] --> COO
  COO -->|plan| PLN["F Planning<br/>(Phase 5 LP on current state)"] --> CMP["G Compliance<br/>(rules R1–R4)"]
  CMP -->|rejected: bounded re-plan| COO
  CMP -->|approved| SAF["H Safety<br/>(checks + HMAC single-use token)"]
  SAF -->|rejected| COO
  SAF -->|authorised| EXE["Execution gateway"] --> AUD["I Audit"]
  COO -->|audit / end| AUD
  EXE -->|commit decision| W
```

The edges `plan → compliance → safety → execute` are fixed. The Coordinator **cannot** skip them.

## 4. End-to-end story: what the system does over time

This is the intended operation, from first warning sign to recovery.

```mermaid
sequenceDiagram
  autonumber
  participant W as Supply network (simulator)
  participant M as Monitoring
  participant C as Coordinator
  participant D as Diagnosis
  participant F as Forecasting
  participant S as Scenarios
  participant P as Planning
  participant G as Compliance + Safety
  participant A as Audit
  Note over W: Before disruption: a supplier shows<br/>deteriorating quality/financial signals
  W->>M: New alerts and observations (as of today)
  M->>C: Structured alerts (new, deduplicated)
  C->>F: Re-assess risk
  F-->>C: F_30 rises to 0.127 (high risk)
  C->>S: Update scenarios
  S-->>C: Weighted futures incl. "no disruption"
  C->>P: Re-optimise network-wide
  P->>G: Plan: raise safety stock, rebalance order shares
  G-->>W: Approved + authorised → executed
  G->>A: Decision record
  Note over W: Weeks later: disruption is reported
  W->>M: "Regulatory action at site X"
  M->>C: Disruption report
  C->>D: Diagnose impact
  D-->>C: Capacity loss ~0.21, duration uncertain (3 branches)
  C->>F: Forecast
  C->>S: Scenarios with diagnosis branches
  C->>P: Recovery plan from the current physical state
  P->>G: Shift shares, raise stock
  G-->>W: Executed
  Note over W,A: Each week: compare planned vs observed inventory;<br/>a large gap triggers re-assessment
```

Steps 1–9 and 10–18 correspond to example traces 2 and 3 recorded from real runs
(`results/v2/phase7/traces.md`).

## 5. Who may do what (trust boundaries)

| Capability | LLM allowed? | Why |
|---|---|---|
| Interpret ambiguous alert text | Yes (optional) | Language understanding is what LLMs are good at |
| Choose the next agent to run | Yes, but only from the allowed list; else rules | Routing is low-risk and checked |
| Pick which supplier a vague alert refers to | Only from candidates the deterministic resolver produced; recorded as *uncertain* | Prevents invented suppliers |
| Produce probabilities, scenarios, quantities, costs | **No** | Numbers must come from validated models and the optimiser |
| Approve or execute a plan | **No** | Compliance and safety are deterministic and non-bypassable |
| Write the explanation | Yes, but any number not in the recorded facts reverts it to the template | Prevents hallucinated figures |

If the LLM is missing, times out, or returns invalid output, the Coordinator falls back to deterministic rules. This was
tested with an always-failing LLM (configuration B3f): all 802 routing decisions fell back and every run completed.

## 6. Routing rules in plain words

| Situation this week | What the Coordinator does |
|---|---|
| Nothing new | Stop (quiet week). The plan in force continues |
| An early warning (rumour, inspection finding, financial news, storm forecast, allocation notice) | Re-check risk. Only if risk changed materially (ΔF_30 ≥ 0.02, or a supplier crosses F_30 ≥ 0.10) continue to scenarios |
| An ambiguous alert ("an EU plant") | Run entity resolution first |
| A disruption report, closure, line stop, restart, or the 4-weekly review | Diagnose, then forecast and scenarios |
| Scenarios changed materially (expected availability loss moved ≥ 0.005) or no plan in force | Re-plan |
| Compliance rejects the plan | Re-plan with the rejected links excluded (at most 2 attempts) |
| Safety rejects the plan, or a budget is exhausted | Keep the current plan and record why |
| Planned inventory differs from observed by > 25% | Treat as a trigger for reassessment |

Every cycle is bounded: at most 20 tool calls, 2 investigations, 2 plan attempts and 40 graph steps.

## 7. Messages and traceability

Agents communicate through typed messages (Pydantic). Each carries: run id, decision day, producer agent, tool used,
the evidence it relies on (alert ids, upstream messages, observation days), the time the information became available
(which must not be in the future), and a status (*confirmed*, *predicted*, *uncertain*, *estimated*, *approved*,
*rejected*).

So every executed decision can be traced back to its evidence:

`Executed plan → Authorisation → Plan → Scenarios → {Risk forecast, Diagnosis} → Alerts / observations`

In the experiments, 100% of messages carried complete provenance.

## 8. Code map

| Component | File |
|---|---|
| Graph definition | `mapsc/agents_v2/graph.py` |
| Run a full simulation with agents | `mapsc/agents_v2/runner.py` (`MultiAgentRunner`) |
| Coordinator and fallback rules | `coordinator.py`, `fallback.py` |
| Specialist agents | `monitoring_agent.py`, `diagnosis_agent.py`, `forecasting_agent.py`, `scenario_agent.py`, `planning_agent.py` |
| Compliance, safety, gateway | `compliance_agent.py`, `safety_agent.py` |
| Audit | `audit_agent.py` |
| Messages, state, tools and permissions | `messages.py`, `state.py`, `tools.py` |
| LLM client (OpenAI, Anthropic, OpenAI-compatible, mock, none) | `llm_config.py` |
| Configuration and thresholds | `config.py` |
