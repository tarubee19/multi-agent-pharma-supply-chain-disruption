# System architecture

This document describes the final architecture of the framework (implementation tag `v2-phase7r`). It contains the
five reference diagrams:

1. Overall architecture
2. Workflow A: proactive risk intelligence
3. Coordinator fan-out / fan-in
4. Workflow B: confirmed-disruption recovery
5. Data and decision flow: where ML, the optional LLM, optimisation and humans act

Every box corresponds to implemented code (`mapsc/agents_v2/graph_v7r.py` and the modules named below).

> The earlier Phase 7 orchestration layer is described at the end as **historical**. Its compliance, safety,
> authorisation, gateway and audit components are reused by Workflow B.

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

```mermaid
flowchart TB
  subgraph A["WORKFLOW A — proactive risk intelligence (every week)"]
    direction TB
    IN["Intake: as-of features, due human actions"] --> DSP{"Coordinator: dispatch"}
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
    RS --> LP["Recovery LP (network-wide, Phase 5 costs,<br/>physical corrections C1–C10)"]
    LP --> CMP["Compliance (deterministic)"] --> SAF["Safety + single-use authorisation"] --> GW["Execution gateway"]
  end
  NET -->|"observations as of today"| IN
  NET --> CF
  GW -->|"week-by-week levers: order split + stock level"| NET
  FC -.->|"NO path: a prediction never starts recovery"| CF
```

`V7RRunner` runs both workflows every simulated week. Workflow A always runs. Workflow B ends immediately unless a
disruption is confirmed. While a confirmed disruption is active, it re-plans every week from the newest state.

## 2. Workflow A: proactive risk intelligence

```mermaid
flowchart LR
  I["intake<br/>build_features (as-of)<br/>complete / fail due actions"] --> D{"dispatch"}
  D -->|Send| S1["weather"] & S2["logistics"] & S3["operations"] & S4["regulatory"] & S5["financial"] & S6["network"]
  S1 & S2 & S3 & S4 & S5 & S6 --> G["aggregate<br/>specialists.aggregate"]
  G -->|"follow-up needed and round = 1"| D
  G --> F["forecast<br/>RiskForecaster (Phase 3)<br/>+ reliability-bin interval"]
  F --> R["recommend<br/>PreparednessAgent"]
  R --> T["risk_assessment<br/>RiskAssessmentAgent"]
  T --> H["human<br/>simulated policy: none / high_risk / all"]
  H --> E(["end of Workflow A"])
```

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
| Risk Assessment | template; optional LLM (narrative only) | per-supplier reports and network summary. Any number not in the facts makes the narrative fall back to the template. The reported experiments used the template only (no LLM was invoked) |
| Preparedness | rules + (simulated) human | recommendations; ledger of recommended / accepted / rejected / completed / failed / expired actions. Its gateway has simpler deterministic checks than Workflow B and **no** signed authorisation. Not production-ready |

## 3. Coordinator fan-out / fan-in

```mermaid
flowchart TB
  D{"Coordinator: dispatch<br/>one SpecialistTask per registered specialist"}
  D -->|"Send(task)"| T1["thread 1: Weather"]
  D -->|"Send(task)"| T2["thread 2: Logistics"]
  D -->|"Send(task)"| T3["thread 3: Operations"]
  D -->|"Send(task)"| T4["thread 4: Regulatory"]
  D -->|"Send(task)"| T5["thread 5: Financial"]
  D -->|"Send(task)"| T6["thread 6: Network"]
  T1 & T2 & T3 & T4 & T5 & T6 -->|"SpecialistFinding<br/>(ok / failed / timeout)"| L[["findings: list reducer<br/>(append-only; no overwrite)"]]
  L --> A["Coordinator: aggregate → EvidenceSummary<br/>per node: flags, reliability, staleness,<br/>missing signals, contradictions, failures"]
  A --> Q{"node flagged *elevated* AND<br/>contradictory / stale / failed evidence<br/>AND round = 1?"}
  Q -->|yes| D2["follow-up round 2<br/>365-day look-back, flagged nodes only"] --> L
  Q -->|no| OUT["to forecast"]
```

* Each specialist runs under a deadline. A failure or timeout is recorded as a finding and is never silently dropped.
* Communication is hub-and-spoke: there is no peer-to-peer channel between specialists.
* The follow-up trigger uses specialist flags only. The model probability is **not** an input to it.
* Message types (`messages.py`): `SpecialistTask`, `SpecialistFinding`, `EvidenceSummary`, `RiskEstimate`,
  `RiskReport`, `NetworkRiskSummary`, `Recommendation`, `RecommendationUpdate`, `ConfirmedDisruption`,
  `RecoveryPlanProposal`.

  Each message carries a run ID, cycle, producer, tool, evidence references and availability time. The availability
  time must not be later than the decision day.

## 4. Workflow B: confirmed-disruption recovery

```mermaid
flowchart LR
  C{"confirm<br/>ConfirmationAgent"} -->|"no confirmed, active disruption"| X(["end"])
  C -->|confirmed| P["recovery_plan<br/>build_state + diagnose (confirmed nodes)<br/>recovery_lp.plan (12 weeks)"]
  P -->|solver failure| AU["audit"]
  P --> CM{"compliance<br/>R1–R4 on every week"}
  CM -->|reject| AU
  CM --> SF{"safety<br/>validate_recovery (per week)<br/>+ HMAC single-use authorisation"}
  SF -->|reject| AU
  SF --> GW["execute<br/>RecoveryGateway.commit_recovery"]
  GW --> AU
  GW --> W[("simulator: RecoveryPolicy<br/>order shares + stock level")]
```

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

```mermaid
flowchart TB
  subgraph DATA["Observable data (as-of filtered; hidden simulator fields never reachable)"]
    SIG["numeric signals + alerts<br/>(regulatory, news, weather, credit, ports)"]
    LED["buyer's own orders, receipts,<br/>inventory, line status"]
    NETS["network structure"]
  end
  subgraph RULES["Deterministic rules"]
    SPC["6 specialists + Coordinator"]
    CNF["Confirmation agent"]
    CMP["Compliance R1–R4"]
    SAF["Safety + HMAC authorisation"]
  end
  subgraph ML["Machine learning (validated)"]
    P3["Phase 3 RiskForecaster<br/>P(disruption) 7/14/30/60 d"]
    DIAG["Phase 6 diagnosis<br/>PIML loss + survival duration"]
  end
  subgraph LLM["LLM (optional, narrative only)"]
    NAR["report rewrite<br/>rejected if it adds any number<br/>(not invoked in experiments)"]
  end
  subgraph OPT["Optimisation"]
    RLP["Recovery LP (HiGHS)"]
  end
  subgraph HUMAN["Humans (simulated in experiments)"]
    DEC["accept / reject preparedness"]
  end
  SIG & LED & NETS --> SPC
  SIG & LED & NETS --> P3
  SPC -->|"evidence reliability,<br/>contradictions (shown, not fused)"| REP["Risk reports"]
  P3 -->|"probability + model uncertainty"| REP
  REP --> NAR --> DEC
  REP --> DEC
  DEC -->|"completed actions"| WORLD[("Network")]
  SIG & LED --> CNF
  CNF -->|confirmed events| DIAG --> RLP --> CMP --> SAF --> WORLD
  WORLD --> SIG & LED
```

* **ML produces numbers:**
  * the disruption probabilities (Phase 3);
  * the diagnosed capacity loss and residual duration of *confirmed* events (Phase 6).
* **The LLM may only rephrase** text. Probability fields are copied from the model output, and a narrative that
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

# Historical: Phase 7 orchestration layer (preserved baseline)

> **Historical.** The sections below describe the Phase 7 single-graph orchestration layer. Its compliance rules,
> safety checks, signed authorisation, gateway and audit trail are reused by Workflow B above. Its planning against
> *predicted* scenarios is superseded by the two-workflow design. The code is preserved unchanged
> (`mapsc/agents_v2/graph.py`, `runner.py`) so Phase 7 results stay reproducible.

This document explains how the pieces fit together. The detailed technical specification (message schemas, tool
permissions, exact routing thresholds) is in [`v2/PHASE7_ARCHITECTURE.md`](v2/PHASE7_ARCHITECTURE.md).

## H1. Two layers: intelligence and coordination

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

## H2. How the phases feed each other

```mermaid
flowchart LR
  L["Phase 1<br/>Labels: 'disrupted within H days?'"] --> F3
  D2["Phase 2<br/>Dataset with leading signals<br/>(hidden supplier health)"] --> F3["Phase 3<br/>Risk forecast F(H)<br/>per supplier, H = 7/14/30/60 d"]
  F3 --> S4["Phase 4<br/>Scenarios: type, severity,<br/>duration, correlation, impact"]
  S4 --> O5["Phase 5<br/>Two-stage stochastic optimisation<br/>stock levels + order shares"]
  O5 --> C6["Phase 6<br/>Closed loop: observe → diagnose →<br/>refresh scenarios → re-optimise → execute"]
  C6 --> A7["Phase 7<br/>Agents coordinate all of the above"]
```

## H3. The agent graph (one weekly decision cycle)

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

## H4. End-to-end story: what the system does over time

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

## H5. Who may do what (trust boundaries)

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

## H6. Routing rules in plain words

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

## H7. Messages and traceability

Agents communicate through typed messages (Pydantic). Each carries: run id, decision day, producer agent, tool used,
the evidence it relies on (alert ids, upstream messages, observation days), the time the information became available
(which must not be in the future), and a status (*confirmed*, *predicted*, *uncertain*, *estimated*, *approved*,
*rejected*).

So every executed decision can be traced back to its evidence:

`Executed plan → Authorisation → Plan → Scenarios → {Risk forecast, Diagnosis} → Alerts / observations`

In the experiments, 100% of messages carried complete provenance.

## H8. Code map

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
