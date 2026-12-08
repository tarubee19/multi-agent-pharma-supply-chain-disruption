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

```mermaid
flowchart TB
  subgraph A["WORKFLOW A — proactive risk intelligence (every week)"]
    direction TB
    IN["Intake: as-of features, due human actions"] --> DSP{"Coordinator: dispatch"}
    DSP -->|parallel| W1["Weather"] & W2["Logistics"] & W3["Supplier operations"] & W4["Regulatory"] & W5["Financial"] & W6["Network / dependencies"]
    W1 & W2 & W3 & W4 & W5 & W6 --> AGG["Coordinator: aggregate<br/>contradictions · missing · late · failed"]
    AGG -->|"contradictory / incomplete<br/>(one follow-up round)"| DSP
    IN -->|"ML path: as-of features only"| FC["Forecast<br/>Phase 3 model (only source of probabilities)"]
    FC -->|probabilities| REC["Preparedness recommendations"]
    AGG -->|"evidence path: findings summary"| REC
    AGG -->|"evidence context"| RA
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

In Workflow A, the **ML forecasting path** (as-of features → Phase 3 model → probabilities) and the **specialist
evidence path** (findings → Coordinator aggregation → evidence context) are separate. They meet only in the
recommendations and risk reports. The specialist findings are not inputs to the probability model.

`V7RRunner` runs both workflows every simulated week. Workflow A always runs. Workflow B ends immediately unless a
disruption is confirmed. While a confirmed disruption is active, it re-plans every week from the newest state.

## 2. Workflow A: proactive risk intelligence

```mermaid
flowchart LR
  I["intake<br/>build_features (as-of)<br/>complete / fail due actions"] --> D{"dispatch"}
  D -->|Send| S1["weather"] & S2["logistics"] & S3["operations"] & S4["regulatory"] & S5["financial"] & S6["network"]
  S1 & S2 & S3 & S4 & S5 & S6 --> G["aggregate<br/>specialists.aggregate"]
  G -->|"follow-up needed and round = 1"| D
  G -.->|"execution order only"| F
  I ==>|"as-of features"| F["forecast<br/>RiskForecaster (Phase 3)<br/>+ reliability-bin interval"]
  F ==>|probabilities| R["recommend<br/>PreparednessAgent"]
  G ==>|"evidence summary"| R
  R --> T["risk_assessment<br/>RiskAssessmentAgent"]
  G ==>|"findings"| T
  F ==>|"probabilities + intervals"| T
  T --> H["human<br/>simulated policy: none / high_risk / all"]
  H --> E(["end of Workflow A"])
```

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
  subgraph LLM["LLM (intended role: explanation; optional)"]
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
