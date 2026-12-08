# A Predictive–Prescriptive Multi-Agent Framework for Proactive Pharmaceutical Supply-Chain Disruption Management

A research system that tries to **recognise pharmaceutical supply disruptions before they happen**, explains the risk
to human decision-makers, and, **once a disruption is actually confirmed**, plans a **network-wide recovery** that is
checked by deterministic compliance and safety rules before anything is executed.

Everything is built and evaluated on **PharmaNet-Disrupt**, a calibrated synthetic pharmaceutical supply-network
environment with a physics simulator. All results in this repository are simulated (see
[§21 Limitations](#21-limitations-and-current-research-status)).

| | |
|---|---|
| **Implementation version** | tag `v2-phase7r` (commit `40052e1`) |
| **Tests** | Recorded final run of `python -m pytest -q tests`: 137 passed, 0 failed |
| **Status** | Architecture complete and tested in simulation. Several research claims are not yet demonstrated (see [§16](#16-experimental-results)) |

**Reading guide:**

| Document | Contents |
|---|---|
| [`docs/PROFESSOR_UPDATE_PHASE7R.md`](docs/PROFESSOR_UPDATE_PHASE7R.md) | 2-page research summary |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | All architecture diagrams and agent details |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Every result table, phase by phase |
| [`docs/v2/PHASE7R_REPORT.md`](docs/v2/PHASE7R_REPORT.md) | Full report on the final architecture |
| [`docs/PLAIN_LANGUAGE_GUIDE.md`](docs/PLAIN_LANGUAGE_GUIDE.md) | Non-technical explanation |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Installation, running, LLM configuration, deployment scope |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Research plan and next phase |

---

## Contents

1. [Introduction](#1-introduction)
2. [The pharmaceutical supply-chain problem](#2-the-pharmaceutical-supply-chain-problem)
3. [Research motivation and objectives](#3-research-motivation-and-objectives)
4. [Proposed approach](#4-proposed-approach)
5. [Complete architecture](#5-complete-architecture)
6. [Workflow A: proactive risk intelligence](#6-workflow-a-proactive-risk-intelligence)
7. [The six specialist agents](#7-the-six-specialist-agents)
8. [Coordinator and evidence aggregation](#8-coordinator-and-evidence-aggregation)
9. [ML forecasting and probability estimation](#9-ml-forecasting-and-probability-estimation)
10. [Risk assessment and reporting (LLM-guarded)](#10-risk-assessment-and-reporting-llm-guarded)
11. [Human-in-the-loop preparedness](#11-human-in-the-loop-preparedness)
12. [Workflow B: confirmed-disruption recovery](#12-workflow-b-confirmed-disruption-recovery)
13. [Mathematical optimisation and physical constraints](#13-mathematical-optimisation-and-physical-constraints)
14. [Dataset and synthetic environment](#14-dataset-and-synthetic-environment)
15. [Phase-by-phase implementation](#15-phase-by-phase-implementation)
16. [Experimental results](#16-experimental-results)
17. [Testing and reproducibility](#17-testing-and-reproducibility)
18. [Repository structure](#18-repository-structure)
19. [Installation](#19-installation)
20. [Running the experiments](#20-running-the-experiments)
21. [Limitations and current research status](#21-limitations-and-current-research-status)
22. [Future research](#22-future-research)
23. [Research contribution](#23-research-contribution)

---

## 1. Introduction

The framework has two connected halves:

* **Predictive.** Estimate which suppliers may be disrupted in the next 7, 14, 30 or 60 days, collect the evidence,
  and tell a human what could be done to prepare.
* **Prescriptive.** When a disruption is confirmed, compute the best feasible recovery for the **whole network**:
  all medicines, suppliers and shared resources at once.

Specialised software agents, orchestrated with [LangGraph](https://github.com/langchain-ai/langgraph), coordinate
these steps. Each agent uses the method suited to its job:

| Job | Method |
|---|---|
| Disruption probabilities | Validated, calibrated machine-learning models |
| Allocations | A linear programme (HiGHS solver) |
| Pharmaceutical constraints | Deterministic rules |
| Specialist investigation | Deterministic rule-based agents (not LLMs) |
| Writing explanations | Templates. An optional, guarded LLM rewrite path is implemented but was not invoked in the reported experiments; it may not create, alter or approve any number |

## 2. The pharmaceutical supply-chain problem

```mermaid
flowchart LR
  API1["API supplier<br/>(active ingredient)"] --> M1["Manufacturer A"]
  API1 --> M2["Manufacturer B"]
  API2["API supplier 2"] --> M2
  M1 --> P1["Medicine 1"]
  M2 --> P1
  M2 --> P2["Medicine 2 (critical)"]
  P1 --> H["Buyer: hospitals /<br/>distributor"]
  P2 --> H
```

A medicine depends on manufacturers, and manufacturers depend on active pharmaceutical ingredient (API) suppliers.
API supply is geographically concentrated. One failure can therefore hit several medicines at once, and a
substitute supplier may already be serving other products.

* **Typical causes:** quality failures, regulatory actions, API shortages, natural disasters, logistics disruptions
  and product discontinuations.
* **What the buyer can see:** only its own orders, receipts and inventory, plus noisy, delayed public information
  such as regulatory notices, news, credit reports and weather forecasts.

**Why reactive management is not enough:**

1. **Late detection.** A disruption is typically noticed only when deliveries stop. By then, safety stock is being
   consumed and alternative supply takes weeks to arrive (production, quality release, transport).
2. **Local decisions.** The usual response switches to the backup that looks cheapest *now*. That backup may have
   limited capacity, depend on the same API maker, or already serve other critical medicines. Network-wide,
   locally attractive decisions can be poor.

## 3. Research motivation and objectives

**Research question.** Can we anticipate pharmaceutical supply disruptions early enough, and coordinate decisions
across the whole network, to reduce their impact, instead of reacting late with locally optimal but globally poor
decisions?

The system is meant to:

1. identify potential disruptions **before** they occur;
2. collect and analyse evidence from different sources through **specialist agents**;
3. estimate disruption probabilities with **validated machine-learning models**;
4. produce understandable **risk assessments and recommendations** for human decision-makers;
5. activate a **network-wide mathematical recovery optimiser** only when a disruption is **confirmed**;
6. **monitor execution** and re-optimise as the situation changes.

## 4. Proposed approach

The approach separates two decisions that are often mixed up:

| | Workflow A: before disruption | Workflow B: after confirmed disruption |
|---|---|---|
| **Question** | What might go wrong, how likely, and what should humans prepare? | Given what *has* happened, what is the best feasible network-wide response? |
| **Trigger** | Every weekly cycle | Only observable confirmation of an actual disruption |
| **Numbers come from** | Validated Phase 3 forecasting models | Recovery linear programme on the latest observed state |
| **Who acts** | A human accepts or rejects recommendations | The execution gateway, after compliance, safety and signed authorisation |
| **May change the network?** | Only through *completed* human preparedness actions | Yes, week by week, through the simulator's physical levers |

**A prediction never triggers recovery.** An earlier version of the pipeline (Phases 5–7) prepared allocations
against *predicted* scenarios. The resulting plans were not physically consistent with what the simulator then
executed (§15, Phase 6). The final design therefore keeps prediction for **warning and preparation**, and uses
optimisation for **recovery from confirmed facts**.

## 5. Complete architecture

```mermaid
flowchart TB
  NET[("Pharmaceutical supply network<br/>(physics simulator)")]
  subgraph A["WORKFLOW A — Proactive risk intelligence (weekly)"]
    direction TB
    subgraph EVP["Specialist evidence path"]
      CO1{"Coordinator"} -->|fan-out| SP["6 specialist agents<br/>run concurrently"]
      SP -->|fan-in| AG["Evidence aggregation<br/>contradictions · missing · late · failed<br/>(one bounded follow-up round)"]
    end
    subgraph MLP["ML forecasting path"]
      FE["Phase 3 as-of features"] --> FC["Validated Phase 3 models<br/>P(disruption) at 7/14/30/60 d<br/>+ model uncertainty interval"]
    end
    AG -->|"evidence context:<br/>reliability, drivers, contradictions"| RP["Risk assessment & reporting<br/>per-supplier reports + network summary"]
    FC -->|"probabilities"| RP
    RP --> HU(["Human decision-maker<br/>accept / reject recommendations"])
  end
  subgraph B["WORKFLOW B — Confirmed-disruption recovery"]
    direction TB
    CF{"Observable disruption<br/>confirmation"} -->|confirmed| ST["Current network state<br/>+ diagnosis of the confirmed event"]
    ST --> LP["Network-wide recovery optimiser<br/>(linear programme)"]
    LP --> CM["Compliance validation<br/>(deterministic rules)"]
    CM --> SF["Safety validation +<br/>signed single-use authorisation"]
    SF --> EX["Execution gateway"]
  end
  NET -->|"observations available today"| CO1
  NET -->|"observations available today"| FE
  NET -->|"observations available today"| CF
  HU -->|"completed preparedness actions only"| PG["Preparedness gateway"] --> NET
  EX -->|"week-by-week order split + stock level"| NET
  NET -.->|"next week: re-assess, re-optimise"| CF
  FC -.->|"no path: predictions cannot start recovery"| CF
```

Workflow A has **two separate paths** that meet only at the recommendations and risk reports. The probabilities come from the
validated Phase 3 models, computed from as-of features. The specialist findings do **not** feed the model. They
supply the evidence context (reliability, drivers, contradictions, affected medicines) shown alongside the
probabilities. Feeding specialist evidence into the forecast was tested experimentally and gave no significant gain
(§9, §16.2), so it is not part of the system.

Both workflows run every simulated week (`mapsc/agents_v2/graph_v7r.py`, class `V7RRunner`). Workflow A always runs.
Workflow B enters planning only if the confirmation agent finds an observable, reliable confirmation; otherwise it
ends immediately. More diagrams are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 6. Workflow A: proactive risk intelligence

```mermaid
flowchart LR
  I["Intake<br/>as-of features,<br/>due human actions"] --> D{"Coordinator:<br/>dispatch"}
  D --> W1["Weather"] & W2["Logistics"] & W3["Supplier operations"] & W4["Regulatory"] & W5["Financial"] & W6["Network"]
  W1 & W2 & W3 & W4 & W5 & W6 --> G["Coordinator:<br/>aggregate"]
  G -->|"contradictory / stale / failed<br/>evidence on a flagged node<br/>(max. 1 follow-up round)"| D
  I -->|"as-of features only"| F["Forecast<br/>(Phase 3 models)"]
  F -->|probabilities| R["Recommendations"]
  G -->|"evidence summary"| R
  R --> T["Risk reports +<br/>network summary"]
  G -->|"findings, contradictions"| T
  F -->|"probabilities + intervals"| T
  T --> H(["Human decision"])
```

Weekly sequence:

1. **Intake.** Builds the as-of feature table for every supply node and completes or fails human actions that are
   due.
2. **Dispatch → specialists → aggregate.** Concurrent investigation (§7–8).
3. **Forecast.** Probabilities from the validated Phase 3 models, computed from the as-of features built at intake
   (§9). The forecast node runs after aggregation in the graph, but it does not use the specialist findings.
4. **Recommendations and reports** (§10).
5. **Human decision.** Accept or reject; completed actions are recorded (§11).

Workflow A contains **no planning or execution node**. A test checks this, and a forecaster stub that predicts 99 %
risk everywhere never starts recovery (`tests/test_v7r.py::test_predicted_risk_cannot_activate_recovery`).

## 7. The six specialist agents

Each specialist investigates one risk category for **every** supply node. It reads only information observable on
the decision day, through as-of filtered tools; hidden simulator fields are not reachable. It returns a structured
finding per node (`mapsc/agents_v2/specialists.py`).

| Agent | What it investigates | Evidence used | Contradictions it detects |
|---|---|---|---|
| **Weather** | Storm and natural-hazard exposure of the node's region | Weather-service storm forecasts (probability, revisions, cancellations), regional disaster reports | Forecast cancelled after issue; forecast revised down |
| **Logistics** | Transport and port risk on the node's corridor | Port-congestion forecasts, trade-risk index, lead-time deviation signals, logistics-disruption reports | Port forecast cancelled; open forecast while observed lead times improve |
| **Supplier operations** | Operational and quality performance | On-time-in-full rate, fill variability, responsiveness, utilisation, batch rejects, deviations, open investigations, release delays, allocation / shutdown notices; **the buyer's own order, receipt and outstanding-order ledger** | Deviation later closed; deteriorating supplier signals while the buyer's receipts are normal; allocation notice while delivery is normal |
| **Regulatory intelligence** | Regulatory compliance risk | Warning letters, Form 483 observations, corrective actions, closed inspections, enforcement and regulatory-action reports | Findings followed by a closed inspection; unverified reports without official corroboration |
| **Financial intelligence** | Financial distress and discontinuation risk | Credit-risk score, payment-terms stress, financial-distress and discontinuation notices | Distress report while the credit score improves; rumour without corroboration |
| **Network intelligence** | Dependencies and exposure | Products supplied, critical and single-source medicines, API makers, downstream sites; **partner (API maker ↔ site), sister-site and region-peer evidence** | — (structural) |

**Structure of each finding:**

| Field | Meaning |
|---|---|
| `flag` | elevated / watch / normal |
| `evidence` | IDs, source, reliability class and **observation time** |
| `reliability` | official / reputable / unverified |
| `staleness_days` | age of the newest observation used |
| `missing` | signals not observed in 90 days |
| `contradictions` | conflicts found in this specialist's evidence |
| `details` | specialist-specific facts (e.g. affected medicines) |

Specialists are rule-based statistical investigators, not LLMs. New specialists are added by subclassing
`Specialist` and calling `register(...)`; the graph is built from the registry.

## 8. Coordinator and evidence aggregation

```mermaid
sequenceDiagram
  participant C as Coordinator
  participant W as Weather
  participant L as Logistics
  participant O as Operations
  participant R as Regulatory
  participant F as Financial
  participant N as Network
  C->>W: SpecialistTask (round 1)
  C->>L: SpecialistTask
  C->>O: SpecialistTask
  C->>R: SpecialistTask
  C->>F: SpecialistTask
  C->>N: SpecialistTask
  Note over W,N: run concurrently in one LangGraph step (each under a deadline)
  W-->>C: SpecialistFinding
  L-->>C: SpecialistFinding
  O-->>C: SpecialistFinding
  R-->>C: SpecialistFinding
  F-->>C: SpecialistFinding
  N-->>C: SpecialistFinding
  C->>C: aggregate → EvidenceSummary
  opt flagged node with contradictory / stale / failed evidence
    C->>O: follow-up task (round 2, 365-day look-back)
    O-->>C: SpecialistFinding (round 2)
  end
```

* **Concurrency.** LangGraph `Send` fans out one task per specialist, and every specialist edge leads to a single
  `aggregate` node (fan-in). Findings are merged by a list reducer, so concurrent agents never overwrite each other.
  Execution is thread-level concurrency inside one LangGraph step, not separate processes. In the workflow runs, all
  six investigations overlapped in time in 99.7 % of cycles.
* **Controlled communication.**
  * Coordinator → specialist: `SpecialistTask`.
  * Specialist → shared state: `SpecialistFinding`.
  * Coordinator → shared state: `EvidenceSummary`.

  There is no peer-to-peer channel; specialists do not need one, because the Coordinator reconciles their outputs.
* **Provenance.** Every message carries a run ID, cycle, producer, tool, evidence references and the time its
  information became available, which must not be later than the decision day (`mapsc/agents_v2/messages.py`). A
  test perturbs all future records and checks that predictions and findings are unchanged.
* **Missing, late, failed and contradictory evidence:**
  * Each specialist runs under a deadline.
  * A failure or timeout becomes a recorded finding (`status="failed" | "timeout"`), never a silent gap; forecasting
    continues on the remaining evidence.
  * Stale and missing signals are listed per node.
  * Contradictions are listed per specialist.
* **Bounded follow-up.** A node flagged *elevated* by at least one specialist, with contradictory, stale or failed
  evidence, gets one follow-up round with a longer look-back. The model probability is not an input to this trigger.

## 9. ML forecasting and probability estimation

**The validated Phase 3 `RiskForecaster` is the only source of disruption probabilities**
(`mapsc/forecast/predict.py`, used in `graph_v7r.forecast`).

* **Target.** "A new disruption starts at this supplier within H days", for H ∈ {7, 14, 30, 60} (Phase 1 labels).
* **Inputs.** About 150 as-of features per node:
  * numeric signal summaries (last value, z-score, 30-day change, age);
  * alert counts by category and source;
  * external forecasts;
  * network structure.

  These are computed by `mapsc/forecast/features.build_features` from data observable at the decision day.
* **Models.** Selected per horizon on validation: logistic regression (7 d, 60 d), gradient boosting (14 d),
  LightGBM (30 d). Probabilities are made monotone across horizons.

Three different quantities are reported and kept separate:

| Quantity | Meaning | Source |
|---|---|---|
| **Disruption probability** | Model estimate that a new disruption starts within H days | Phase 3 model |
| **Model uncertainty** | Interval around the probability, from the empirical reliability of that probability bin (Wilson interval) | Phase 3 reliability bins |
| **Evidence reliability** | How trustworthy and complete the supporting evidence is: official / reputable / unverified, staleness, missing signals, contradictions | Specialist findings + Coordinator |

A high probability with low-reliability evidence, or a low probability with a contradiction, is shown as such, not
merged into one number.

**Specialist evidence as a model input: not established.** An exploratory fusion model combined specialist-group
expert models with Phase 3 (fitted on train, selected on validation, tested once). It was **not significantly
better** than Phase 3 at any horizon (§16.2), so it is not used at runtime. Only the re-grouping of existing features
and two additional information sources were tested. Feeding the Coordinator's aggregated findings into the forecast
has **not yet been evaluated**.

## 10. Risk assessment and reporting (LLM-guarded)

The Risk Assessment agent (`mapsc/agents_v2/risk_assessment_agent.py`) produces:

* **Per-supplier reports** for nodes at or above the Phase 3 alert threshold (F_30 ≥ 0.066 *elevated*, ≥ 0.10
  *high*) or flagged by specialists. Each report contains:
  * probabilities at all four horizons, with intervals;
  * evidence reliability;
  * drivers, with evidence IDs and observation days;
  * contradictions and missing evidence;
  * affected medicines (critical / single-source), APIs and downstream sites;
  * recommended human actions;
  * a note when the node already has a confirmed disruption.
* **A network summary**: counts per risk level, highest-risk nodes, exposed critical medicines and unavailable
  specialists.

**Role of the LLM: implemented vs intended.**

| | Status |
|---|---|
| Template-generated reports | **Implemented and used** in all reported experiments |
| Guarded LLM rewrite of the report narrative | **Implemented and tested with a mock LLM**; no real LLM was invoked in the reported experiments |
| LLM interpretation of unstructured alerts (e.g. news text) inside the specialists | **Potential extension**, not implemented: specialists are deterministic rules |

The intended role of the LLM is explanation: turning the structured facts into readable narrative for decision-makers.
When a narrative rewrite is enabled:

1. probability and interval fields are copied from the model output and never parsed from text;
2. a rewrite containing any number not present in the facts is rejected, and the template is kept;
3. the LLM has no access to planning, compliance, safety or execution.

**In the reported experiments no LLM was invoked: all reports were templates.** The guard was tested separately with a
mock LLM that tried to claim "95 %" risk; the rewrite was rejected and the probabilities were unchanged
(`test_llm_cannot_fabricate_or_alter_probabilities`). LLM providers are configured through environment variables
only (see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)).

## 11. Human-in-the-loop preparedness

```mermaid
stateDiagram-v2
  [*] --> recommended
  recommended --> accepted: human accepts
  recommended --> rejected: human rejects
  accepted --> completed: action carried out
  accepted --> failed: e.g. supplier declines
  completed --> expired: effect ends (8 weeks)
```

Each step is a separate timestamped message in the preparedness ledger (`mapsc/agents_v2/preparedness.py`).
**Recommendations do not change the network. Only *completed* actions that the simulator can execute do:**

| Recommendation | Executable in the simulator? | Effect when completed |
|---|---|---|
| Contact supplier, increase monitoring | No (information) | None |
| Review safety stock | Yes | Stock level ×1.5 for the affected medicines |
| Order extra inventory | Yes | Stock level ×2.0 |
| Confirm additional supply from an approved alternative supplier | Yes, if the line is active and the site is not on hold | Order share +0.25 (max 0.5) to that supplier |
| Qualify an alternative supplier | No (not representable in the simulator) | Tracked only |

* **Human decisions are simulated** with three seeded policies: *reject all*, *accept high-risk*, *accept all*.
* Completion succeeds with probability 0.95 (stock actions) or 0.70 (supplier commitments), after a delay.
* A real user would replace the simulated policy with their own decisions.
* **Not production-ready:** the preparedness gateway checks only acceptance, line status, regulatory holds and stock
  bounds. It does **not** pass through the compliance agent, the per-week safety checks or the signed authorisation
  used for recovery.

## 12. Workflow B: confirmed-disruption recovery

```mermaid
flowchart LR
  C{"Confirmation agent<br/>observable evidence only"} -->|none| E1(["end of cycle"])
  C -->|confirmed| S["Latest observed state<br/>Phase 6 build_state<br/>+ diagnosis of confirmed events"]
  S --> P["Recovery LP<br/>network-wide, 12-week plan"]
  P -->|solver failure| AU["Audit"]
  P --> CM{"Compliance<br/>R1–R4, every week"}
  CM -->|rejected| AU
  CM --> SF{"Safety checks +<br/>signed single-use authorisation"}
  SF -->|rejected| AU
  SF --> EX["Execution gateway"]
  EX --> AU
  EX --> NET[("Simulator: order split +<br/>stock level, week by week")]
  NET -.->|"next week: new observations"| C
```

* **Confirmation** (`mapsc/agents_v2/confirmation.py`). A disruption at a node is confirmed only by evidence
  observable at that time:
  * an authoritative report (FDA enforcement / recall, supplier notification, government emergency notice, carrier
    notice, regulatory news), resolved to the node from its text with confidence ≥ 0.9;
  * two independent news / trade-press reports within 30 days;
  * or a supplier line observed as stopped in the buyer's own data.

  Rumours, forecasts and model probabilities never confirm. Hidden simulator fields are not read (tested).
* **State.** The latest observed inventory, outstanding orders, order split, stock levels, regulatory holds and line
  status, together with the Phase 6 physics-informed diagnosis of the *confirmed* events: current capacity loss,
  plus three residual-duration branches from survival analysis. Completed preparedness actions are already part of
  this state.
* **Validation:**
  * The Phase 7 compliance rules (approved suppliers, regulatory holds, inactive lines, concentration) are applied
    to every week of the schedule.
  * The safety agent checks every week (valid shares, stock level in [1, 3], capacity, solver optimality, schedule
    provenance, freshness) and issues an HMAC-signed, single-use authorisation bound to the plan hash, day and state.
  * The gateway is the only path to the simulator. Tampered, forged, reused or stale authorisations are refused
    (tested).
* **Monitoring and re-optimisation.** While a confirmed disruption is active, the plan is recomputed every week from
  the newest state. It ends when the disruption is observed to be over.

## 13. Mathematical optimisation and physical constraints

The recovery optimiser (`mapsc/agents_v2/recovery_lp.py`) is a linear programme solved with HiGHS. It reuses the
Phase 5 network formulation (variables per supplier link and week: orders, normal and surge shipments, supplier
backlog; per medicine: inventory and unmet demand) and its costs (supplier price premium, surge premium, backlog and
holding cost, and a shortage penalty weighted for critical medicines). It optimises all medicines jointly, so
substitutes, shared capacity and critical-medicine priorities are traded off across the network, not greedily per
supplier.

| Physical aspect | How it is modelled |
|---|---|
| Inventory | Weekly inventory balance from observed stock; terminal safety-stock requirement |
| Outstanding orders | Split into *in transit* (recent receipt rate × transit time) and *supplier backlog*. The backlog ships **only through available capacity** |
| Supplier / production capacity | Normal capacity × availability path of confirmed events (v1 capacity dynamics, finished-goods and API buffers, quality rejects) |
| Surge capacity | Ramps up over the plant's ramp time; not available in week 0 |
| Quality release | Extra output above the current shipping rate needs production + QC release + batch wait before it can ship |
| Lead times / transport | Shipments arrive after the link's transit time (extended during logistics disruptions) |
| Shared API constraints | All links using the same API maker share its capacity |
| Demand | Forecast from observed demand |
| Buyer ordering rule | Inventory position kept between the default order-up-to level and 3× that level; existing orders are not cancelled |
| Pharmaceutical rules | No order-share increase at a site under regulatory hold; no orders on inactive lines; no share above capacity |
| Scenarios | Confirmed events × three residual-duration branches; orders shared across branches until the earliest branch can end |

* **Shortages are allowed** when resources are insufficient: unmet demand is penalised, not forbidden. "Optimal"
  means optimal for this linear model under the solver's tolerance, not a guarantee about the real world.
* **Execution.** The simulator exposes two buyer levers: the **order split** across suppliers and the **stock
  level** (order-up-to multiplier, clipped to [1, 3]). `RecoveryPolicy` (`recovery_exec.py`) translates the
  authorised week's plan into these two levers. Capacity, surge, API supply, quality rejects, batch release, transit
  and ordering stay the simulator's own physics, so planned quantities are never copied into the world. The schedule
  only changes medicines linked to the confirmed disruption or sharing its API makers; others keep the default buyer
  behaviour.

## 14. Dataset and synthetic environment

**PharmaNet-Disrupt** (`mapsc/sim`, `mapsc/sim2`; details in [`docs/DATASET.md`](docs/DATASET.md) and
[`docs/v2/PHASE2.md`](docs/v2/PHASE2.md)):

* **Size (v2, used by Phases 2–7).** 3,600 scenarios (independent supply networks), 2 years of daily data each:
  about 26.5k medicines and 45k supplier–product links, in tiers (API suppliers → manufacturers → buyer). Counts are
  from the generator (`mapsc/sim2/generate_v2.py`) and the generated data. The v1 dataset of the baseline study had
  3,400 networks: the same splits without the shifted-signal split. The 3,400 v2 scenarios in those shared splits reuse
  their v1 networks.
* **Splits.**

| Split | Networks |
|---|---|
| train | 2,000 |
| validation | 400 |
| test | 400 |
| out-of-distribution: severe disruptions | 200 |
| out-of-distribution: unseen network structures | 200 |
| out-of-distribution: noisy observations | 200 |
| out-of-distribution: shifted signals (v2 only) | 200 |
| **total (v2)** | **3,600** |

* **Physics.** Production with capacity dynamics, surge, API supply and stock, batch QC release and rejects, transit,
  buyer ordering, hoarding and dispensing.
* **Disruptions.** Quality failures, regulatory actions, API shortages, natural disasters, logistics disruptions,
  discontinuations and demand surges. Rates are calibrated to public FDA / ASHP shortage statistics.
* **Hidden supplier health (v2).** Equipment, quality system, labour, finances, regional risk, capacity pressure, and
  an unobserved factor. These drive failure hazards and leave **leading signals**: numeric indicators and
  timestamped alerts with decoys, delays, missingness and duplicates.
* **As-of discipline.** Every record has an observation time, and hidden fields are filtered from all agent inputs.
  The data is deterministic and regenerable, and verified by content hashes.

## 15. Phase-by-phase implementation

```mermaid
flowchart LR
  V1["Baseline<br/>PIML paper<br/>reproduction"] --> P1["1 · Labels"] --> P2["2 · Data with<br/>leading signals"] --> P3["3 · Risk<br/>forecasting"] --> P4["4 · Scenario<br/>generation"] --> P5["5 · Stochastic<br/>optimisation"] --> P6["6 · Closed-loop<br/>recovery"] --> P7["7 · Multi-agent<br/>architecture<br/>(two workflows)"] --> P8["8 · Integrated<br/>evaluation (next)"]
```

Each phase was designed before implementation, preserved unchanged afterwards (verified by git diffs against phase
tags), and reported with its own design and report documents in [`docs/v2/`](docs/v2/).

### Baseline: reproduction of the PIML paper and a first agent system

* **Problem.** The starting point was *"PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing
  Optimization"*, which infers a supplier's disruption from the buyer's backlog using a physics-informed neural
  model.
* **Implemented.** The paper's method, the first PharmaNet-Disrupt dataset (v1), and a reactive multi-agent system
  (detection, physics-informed diagnosis, recovery planning).
* **Result.** On 400 unseen networks, the agent system cost 14.7 % less than the paper pipeline [95 % CI −19.0,
  −11.0].
* **Limitation discovered.** An audit showed that 88.9 % of its "early-warning" positives were days already
  disrupted. It *detected* disruptions after onset rather than *predicting* them, because the v1 data had almost no
  leading indicators ([`docs/v2/AUDIT.md`](docs/v2/AUDIT.md)).
* **Next.** Define and enable true prediction. (Historical v1 documents: [`docs/v1/`](docs/v1/), `docs/RESULTS.md`,
  `docs/PAPER_DRAFT.md`.)

### Phase 1: future-disruption labels

* **Problem.** Make "predicting a disruption" well-defined and leak-free.
* **Implemented.** The label "a new disruption starts at this node within H days", H ∈ {7, 14, 30, 60}. Nodes in an
  ongoing disruption are excluded from the risk set, and right-censored rows are dropped.
* **Next.** Data in which such labels can be predicted.

### Phase 2: PharmaNet-Disrupt v2, data with leading signals

* **Problem.** Without warning signs, prediction is impossible.
* **Implemented.** The latent supplier-health process; hazard-driven onsets; numeric and text signals with decoys
  and delays; the as-of mechanism. Same physics as v1. The six v1 splits reuse their v1 networks, and a new
  200-scenario shifted-signal test split brings the total to 3,600 scenarios.
* **Results.** All 10 acceptance criteria met:
  * signals are predictive (composite AUROC 0.63–0.67);
  * signals are not labels in disguise (oracle on hidden health 0.73);
  * 63 % of onsets are unwarnable at 30 days, as in reality.
* **Next.** Forecast models.

### Phase 3: risk forecasting

* **Implemented.** Feature engineering on as-of signals; logistic, gradient boosting and LightGBM models; selection
  and calibration on validation; event-level lead-time analysis.
* **Results (test).**

| Horizon | AUROC | AUPRC (base rate) |
|---|---|---|
| 7 d | 0.731 | 0.103 (0.009) |
| 14 d | 0.714 | 0.087 (0.019) |
| 30 d | 0.690 | 0.131 (0.040) |
| 60 d | 0.678 | 0.182 (0.079) |

  At 5 alerts per 100 suppliers, 43.5 % of disruptions were warned before onset and 21.3 % at least 30 days ahead
  (median lead time 28.5 days).
* **Limitations.** Skill is real but modest, and calibration degrades out of distribution.
* **Next.** Turn probabilities into consequences.

### Phase 4: probabilistic scenario generation

* **Implemented.** A generator of weighted "what could happen" scenarios: event type, severity, duration, regional
  correlation, and the resulting capacity loss and shortages.
* **Results.** Averages match reality: 0.345 predicted vs 0.305 realised new disruptions per network per 60 days;
  shortage-day q95 147 vs 137.
* **Limitations.** Extreme unmet demand is under-stated by about 27 %.
* **Next.** Plan against these scenarios.

### Phase 5: two-stage stochastic optimisation

* **Implemented.** A network-wide LP choosing safety-stock levels and order shares across scenarios (HiGHS; CVaR
  option), with admissibility repair.
* **Results (100 test networks).** −8.3 % cost [−12.4, −3.7] and −4.6 % critical-medicine unmet demand vs reactive;
  −5.7 % vs a single-forecast plan. Greedy/local preparation gave 0 to −1.9 %. Learned risk ≈ historical risk.
* **Limitations.** Value came from planning across scenarios, not from the learned forecasts.
* **Next.** Adapt as new information arrives.

### Phase 6: closed-loop recovery and adaptive re-optimisation

* **Implemented.** Rolling state reconstruction, physics-informed diagnosis with survival-based residual duration,
  scenario refresh, weekly re-optimisation, risk-triggered gating, and physical execution in the simulator.
* **Results (60 cases).** −6.1 % cost vs reactive. Weekly re-planning did not lower total cost vs a one-off plan
  (−0.05 %, CI [−1.7, +2.3]), although shortage cost fell 1.1 % (significant).
* **Limitation discovered.** The plan predicted far fewer shortages than were executed (executed unmet 5.5× planned).
* **Next.** An agent layer to coordinate the components, and later a fix for this gap.

![Planned vs executed (Phase 6)](figures/v2/phase6/fig_planned_vs_executed.png)

### Phase 7: multi-agent architecture (final system)

* **Problem.** Coordinate prediction, human preparation and recovery in one auditable multi-agent system, without
  letting a prediction trigger network changes.
* **Implemented.** The two-workflow architecture described in §5–13:
  * Workflow A: six concurrent specialists with Coordinator aggregation, Phase 3 probabilities, guarded reports, and a
    human preparedness ledger.
  * Workflow B: observable-only confirmation, a recovery LP with physical corrections, week-by-week execution, and
    deterministic compliance, safety checks and signed authorisation before anything executes.
* **Experiments:**
  1. Exploratory evidence fusion vs Phase 3.
  2. Recovery plan-vs-execution consistency.
  3. End-to-end runs with three simulated human policies.
* **Results.** See §16.
* **Key correction.** The earlier optimiser treated *all outstanding orders as certain arrivals*, including backlog at
  a supplier that had stopped producing. The simulator ships backlog only as capacity allows, so plans predicted no
  shortage and changed nothing (the Phase 6 gap). The recovery LP models this, together with the buyer's ordering
  rule, surge ramp-up, QC-release lag, transit timing, shared API capacity and terminal stock.
* Full report: [`docs/v2/PHASE7R_REPORT.md`](docs/v2/PHASE7R_REPORT.md). In the code and result folders the final
  version is labelled "7R" (`graph_v7r.py`, `results/v7r/`, tag `v2-phase7r`).

**Development note.** The architecture was built in two steps. A first version (tag `v2-phase7`) placed nine agents
in one LangGraph graph around the Phase 1–6 pipeline. It established the safety layer still used today: typed
messages with provenance, compliance rules R1–R4, safety checks with HMAC single-use authorisation, the execution
gateway and the audit trail. That version reproduced Phase 6 exactly (12/12 cases), rejected injected unsafe plans,
and fell back to rules in all 802 decisions when its LLM failed. However, it still prepared allocations against
*predicted* scenarios, and the plan–execution gap remained. The final design therefore separated prediction
(Workflow A) from recovery on confirmed disruptions (Workflow B). The first version's code and results are preserved
unchanged ([`docs/v2/PHASE7.md`](docs/v2/PHASE7.md)).

## 16. Experimental results

All numbers come from committed result files: `results/v7r/**/summary.json`, `results/v7r/fusion/test_table.csv`, and
`results/v2/**` for earlier phases. Results are simulated.

### 16.1 Workflow separation and agent behaviour

36 runs: 12 cases (test networks 0–5 × two start days, 26 weeks each) × 3 human policies. `results/v7r/workflows/`.

| Check | Result |
|---|---|
| Recovery actions before an observable confirmation | **0** |
| Probability source used | Phase 3 only |
| Reports with an LLM narrative | 0 (templates) |
| Specialist failures; cycles with all six specialists overlapping | 0; 99.7 % |
| Recovery plans / executed / safety rejections / compliance rejections (per policy) | 116 / 102 / 2 / 0 |
| Message provenance complete | 100 % |
| Mean latency per weekly cycle, Workflow A / B | 0.64–0.65 s / 0.39–0.40 s (by policy) |

### 16.2 Forecasting: exploratory fusion vs Phase 3 (negative result)

* **Protocol.** Specialist-group experts trained on train; meta-model cross-fitted and selected on validation; test
  used once. Bootstrap: B = 1000 for log loss, B = 200 for AUPRC. `results/v7r/fusion/`.

| H | Phase 3 log loss / AUPRC | Validation-selected fusion | Δ log loss [95 % CI] |
|---|---|---|---|
| 7 | 0.03706 / 0.1034 | 0.03707 / 0.1042 | [−0.00005, +0.00007] |
| 14 | 0.06678 / 0.1030 | 0.06674 / 0.1047 | [−0.00014, +0.00005] |
| 30 | 0.12437 / 0.1286 | 0.12418 / 0.1309 | [−0.00041, +0.00002] |
| 60 | 0.21208 / 0.1820 | Phase 3 selected | — |

* **No significant improvement**, so Phase 3 remains the probability source.
* Specialist experts alone were significantly worse.
* The additional information (the buyer's ledger, network propagation) added nothing measurable.

### 16.3 Early warning in the end-to-end system (not validated)

* **Method.** A warning (risk report *high* / *elevated*) counts only if issued within **60 days before the true
  onset**. The true onset is read from the simulator for evaluation only.

| Population | Already active at window start | Missed | Ambiguous* | Warned (lead) |
|---|---|---|---|---|
| 8 confirmed disruptions | 6 | 1 | 1 | 0 |
| All 9 true onsets in the windows | — | 4 | 2 | 3 (10, 14, 55 days) |

\* Every qualifying warning was issued while another disruption was already active at that node.

* **Warning precision:** 13 % (24 of 179 warnings were followed by an onset at that node within 60 days).
* **Early-warning performance is not validated:** 9 onsets is far too few. Phase 3's event-level analysis on 1,499
  test onsets (§15) remains the reference for forecasting skill.

### 16.4 Recovery: plan vs physical execution

* **Setup.** At the first day with an observable confirmed disruption, compare the planned unmet demand for the
  next 8 weeks with what the simulator executes.
* **Input types:**
  * *Realistic inputs*: what the system knows (diagnosed loss and duration, forecast demand).
  * *True conditions*: the planner is given the simulator's true events and demand (evaluation only). This isolates
    model and execution fidelity from estimation error.
* **Sample.** **Fresh test networks 30–59** (39 cases). These were not used in the final architecture's development; they were part
  of the earlier, unrelated Phase 5 evaluation. `results/v7r/gap/test_fresh_summary.json`.

| Method | Executed ÷ planned shortages | WAPE (8 weeks) | Correlation (cases) | Shortage vs doing nothing |
|---|---|---|---|---|
| Earlier optimiser, realistic inputs | 16.8× | 0.94 | 0.77 | −0.2 % |
| Earlier optimiser, true conditions | 5.5× | 0.82 | 0.76 | −0.3 % |
| Recovery optimiser, realistic inputs | **1.41×** | 0.57 | 0.76 | +0.3 % |
| Recovery optimiser, true conditions | **0.99×** | **0.13** | **0.99** | −0.4 % |

WAPE is the weighted absolute percentage error between planned and executed unmet demand across cases.

* **Consistency.** Under true conditions, plans now agree with physical execution: 31 of 39 cases within ±25 %. With
  realistic inputs a gap remains (1.41×). It comes from the inputs (diagnosed loss, duration, forecast demand),
  because the model is identical, but its exact decomposition is **not established**.
* **No outcome gain.** Recovery did **not** reduce shortages compared with the default buyer: +0.3 % with realistic
  inputs, −0.4 % under true conditions. Whether better feasible allocations exist physically has not been tested.

### 16.5 Simulated human preparedness (12 cases, 26 weeks; descriptive)

| Policy | Cost vs default buyer | Unmet demand vs default buyer | Recommended / accepted / completed / failed |
|---|---|---|---|
| Reject all | −0.6 % | −0.8 % | 1,008 / 0 / 0 / 0 |
| Accept high-risk | +35.1 % | −2.3 % | 286 / 188 / 160 / 19 |
| Accept all | +34.0 % | −2.3 % | 211 / 211 / 185 / 17 |

* The default buyer costs 36.12 M over the 12 cases.
* Cost increases are dominated by one network with expensive surge charges. Excluding it: 30.15 M (default) vs
  31.26 M (accept high-risk).
* Under *reject all*, recommendations are re-issued weekly while the risk persists.
* **Twelve cases cannot establish benefit.** The result shows a small shortage reduction at a large cost.

### 16.6 Summary of research claims

| Claim | Status |
|---|---|
| Disruptions can be predicted from as-of signals | Partially supported: modest skill (Phase 3) |
| Network-wide planning under uncertainty beats reactive and local decisions | Supported in simulation (Phase 5) |
| Prediction and recovery cleanly separated; recovery only on observable confirmation | Supported (tests + 36 runs) |
| Recovery plans are physically executable | Supported under true conditions; partial with realistic inputs |
| Specialist coordination improves prediction | Not demonstrated (fusion negative; coordination not tested) |
| End-to-end early warning is useful | Not validated |
| Recovery optimiser beats the default buyer | Not demonstrated |
| Human preparedness improves outcomes at acceptable cost | Not demonstrated |
| An LLM adds value | Not tested (no LLM invoked) |

## 17. Testing and reproducibility

* **Tests.** The recorded final run of `python -m pytest -q tests` gave **137 passed, 0 failed** (about 4 minutes on
  2 cores, in the development environment with the generated data and full git history). They cover every
  phase plus 22 tests for the final architecture: concurrency, failures and timeouts, contradictions, as-of
  invariance, probability source, LLM guard, ledger separation, workflow separation, confirmation rules, latest-state
  recovery, tamper and forgery resistance, compliance, plan–execution consistency, and preservation of earlier phases.
* **Integrity practices:**
  * design documents written before implementation;
  * earlier phases never modified;
  * train / validation / test discipline;
  * paired network-cluster bootstrap confidence intervals;
  * deterministic seeds;
  * content-hashed data.
* **Development disclosure.** Some recovery corrections were developed while inspecting cases from test networks
  0–29, which are also the workflow cases. Those results are therefore not clean held-out estimates. Networks 30–59
  were held back as a fresh evaluation set ([`docs/v2/PHASE7R_REPORT.md`](docs/v2/PHASE7R_REPORT.md) §7).

## 18. Repository structure

```
.
├── mapsc/
│   ├── sim/            # physics simulator + PharmaNet-Disrupt v1 generator (baseline, unchanged)
│   ├── sim2/           # v2 generator: latent supplier health, leading signals, as-of mechanism
│   ├── forecast/       # Phases 1, 3, 4: labels, features, RiskForecaster, impact models, scenario generator
│   ├── prescribe/      # Phase 5: two-stage stochastic LP (+ CVaR), evaluation
│   ├── closedloop/     # Phase 6: state, diagnosis (PIML + survival), re-optimisation, gating, World, execution
│   ├── agents_v2/      # Phase 7: LangGraph agents
│   │   ├── graph_v7r.py            # final Workflow A + B graphs, V7RRunner
│   │   ├── specialists.py          # six specialist agents, registry, aggregation
│   │   ├── risk_assessment_agent.py, preparedness.py, confirmation.py
│   │   ├── recovery_lp.py, recovery_exec.py, recovery_agent.py
│   │   ├── compliance_agent.py, safety_agent.py, messages.py, state.py, llm_config.py
│   │   ├── fusion.py               # exploratory fusion experiment (not used at runtime)
│   │   └── graph.py, runner.py, coordinator.py, ...   # first Phase 7 version (preserved; see development note)
│   ├── agents/, piml.py, ...       # baseline agents and PIML model
├── experiments/        # one script per experiment (v2_p*: Phases 2-7, v7r_*: final architecture)
├── tests/              # 137 tests
├── results/            # committed result files (v1: results/*.json, v2: results/v2/, final: results/v7r/)
├── figures/            # plots referenced by the reports
└── docs/               # this documentation; docs/v2: per-phase design + report; docs/v1: historical baseline
```

## 19. Installation

```bash
git clone https://github.com/tarubee19/multi-agent-pharma-supply-chain-disruption.git
cd multi-agent-pharma-supply-chain-disruption
pip install -r requirements.txt                    # Python ≥ 3.11
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2     # dataset, ~10 min, 2.7 GB (not in git)
python mapsc/sim/verify.py check data_v2 mapsc/sim2/MANIFEST_v2_content.json
python -m pytest -q tests
```

Trained Phase 3 models and the Phase 4 generator are committed (`results/v2/models/selected/`,
`results/v2/phase4/generator/`), so the final system needs no retraining.

## 20. Running the experiments

```bash
# final architecture: end-to-end workflows (12 cases x 3 human policies, ~15 min on 2 cores)
python experiments/v7r_workflows.py && python experiments/v7r_workflows_report.py
# recovery plan-vs-execution: validation, development test set, fresh test networks 30-59
python experiments/v7r_gap.py --split val --n 30 && python experiments/v7r_gap_report.py val
python experiments/v7r_gap.py --split test --n 30 && python experiments/v7r_gap_report.py test
python experiments/v7r_gap.py --split test --start 30 --n 30 --tag fresh && python experiments/v7r_gap_report.py test_fresh
# exploratory fusion experiment (needs the Phase 3 feature tables; built, not retrained)
python experiments/v2_p3_build_tables.py && python experiments/v7r_fusion.py
```

Using the final system in code:

```python
from mapsc.agents_v2.config import V7RConfig
from mapsc.agents_v2.graph_v7r import V7RRunner

runner = V7RRunner(world, twin, tables, forecaster, duration_model,
                   cfg=V7RConfig(human_policy="high_risk"),   # none | high_risk | all (simulated)
                   network_index=i)
result = runner.run(t0=180)   # result["out"]: simulated outcomes; result["ledger"]: preparedness ledger
```

`experiments/v7r_workflows.py` shows how `world`, `twin`, `tables` and the models are built. Earlier phases'
commands are listed in each phase report in [`docs/v2/`](docs/v2/). LLM configuration (environment variables only)
and Colab instructions are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 21. Limitations and current research status

* **Simulated data only.** No real-world data integration has been demonstrated; supplier, regulatory, weather and
  financial "sources" are fields in a synthetic dataset.
* **No LLM invocation** occurred in the final workflow experiments (templates). The LLM guard was tested with a mock.
* **Early-warning performance is not validated** end to end (9 onsets; 13 % warning precision).
* **Fusion did not improve** on Phase 3. Specialist coordination as a predictive input is untested.
* **Recovery did not outperform the default buyer policy.** The remaining realistic-input gap (1.41×) is not fully
  explained.
* **Not all results are clean held-out estimates.** Some development used test networks 0–29. The fresh recovery
  subset (networks 30–59) was not used in the final architecture's development, but it was part of the earlier Phase 5 evaluation
  with a different method.
* **Preparedness and human decisions are simulated.** The preparedness path has weaker validation than recovery (no
  signed authorisation) and is not production-ready.
* **Small samples** (12 workflow cases, 39 fresh recovery cases). No superiority is claimed.
* Real-world deployment would require real data, validation with industry partners, a real human interface and a
  security review.

## 22. Future research

The next phase (integrated evaluation, [`docs/ROADMAP.md`](docs/ROADMAP.md)) will:

* feed the Coordinator's aggregated evidence into forecasting and test whether coordination adds predictive value;
* run a large-scale early-warning evaluation (lead time and precision on many onsets);
* test whether recovery is limited by physical capacity or by the model and levers (e.g. a perfect-information
  physical oracle), and keep the default buyer's adaptive supplier switching;
* decompose the realistic-input gap, and run per-correction ablations of the recovery model;
* tune cost-aware preparedness thresholds on validation, and give preparedness the full compliance and authorisation
  path;
* run with a real LLM and evaluate report usefulness with practitioners;
* run robustness tests on the out-of-distribution splits; real-data adapters.

## 23. Research contribution

1. **A predictive–prescriptive architecture that separates prediction from recovery.**
   * Concurrent specialist investigation with provenance-tracked, contradiction-aware evidence aggregation.
   * Validated probabilities that are kept distinct from model uncertainty and evidence reliability.
   * Human-led preparedness with an auditable action ledger.
   * Recovery triggered only by observable confirmation.
2. **A diagnosis and correction of plan–execution inconsistency** in network optimisation for pharmaceutical supply.
   Treating outstanding orders as certain arrivals made plans systematically optimistic. A physically grounded
   recovery LP brings planned and executed shortages into agreement under true conditions (0.99×, WAPE 0.13, fresh
   networks).
3. **A reproducible synthetic benchmark (PharmaNet-Disrupt v1/v2)** with latent supplier health, leading signals and
   strict as-of discipline.
4. **Transparent negative and inconclusive results.** These cover fusion, early warning, recovery benefit and
   preparedness cost, and they define the next research steps.

---

*Background:* this work extends *"PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing Optimization"*.
The reproduction of that paper and the first agent system are documented in [`docs/v1/`](docs/v1/).
