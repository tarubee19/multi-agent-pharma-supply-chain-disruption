# First Phase 7 version: single-graph orchestration layer (historical)

> **Historical.** The sections below describe the Phase 7 single-graph orchestration layer. Its compliance rules,
> safety checks, signed authorisation, gateway and audit trail are reused by Workflow B of the final architecture ([`../ARCHITECTURE.md`](../ARCHITECTURE.md)). Its planning against
> *predicted* scenarios is superseded by the two-workflow design. The code is preserved unchanged
> (`mapsc/agents_v2/graph.py`, `runner.py`) so Phase 7 results stay reproducible.

This document explains how the pieces fit together. The detailed technical specification (message schemas, tool
permissions, exact routing thresholds) is in [`PHASE7_ARCHITECTURE.md`](PHASE7_ARCHITECTURE.md).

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
  Note over W,A: Each week: compare planned vs observed inventory.<br/>a large gap triggers re-assessment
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
