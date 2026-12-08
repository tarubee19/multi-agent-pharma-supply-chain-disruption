# Research plan and roadmap

## 1. Research objective

Build an intelligent pharmaceutical supply-chain management system that:

1. **Predicts disruptions before they happen.** It estimates which supplier or site is at risk, how likely a
   disruption is, when it might happen, how severe it could be, and which APIs, medicines and downstream sites would be
   affected.
2. **Finds the best network-wide solution, not a locally attractive one.** It chooses sourcing, inventory and recovery
   decisions across the whole interconnected network, under uncertainty, instead of switching to whichever backup
   supplier looks best in isolation.

**Central research question.** Can we predict pharmaceutical supply-chain disruptions early enough, and coordinate
decisions across the entire network, to minimise disruption impact rather than making locally optimal but globally poor
decisions?

**Technical note on "optimal".** We aim for the optimum of the mathematical optimisation problem we formulate. We do not
claim the absolute best decision in the real world, because any model is an approximation of reality.

## 2. Why the phases are in this order

The agents need something substantial to coordinate. So we first built the intelligence they use, then the agents.

```mermaid
flowchart TB
  subgraph F["Foundation (Phases 1–6) ✅"]
    P1["1 · Define what a future disruption is"] --> P2["2 · Data in which disruptions can be predicted"]
    P2 --> P3["3 · Predict disruption probabilities"]
    P3 --> P4["4 · Estimate possible consequences (scenarios)"]
    P4 --> P5["5 · Optimise preparation across scenarios"]
    P5 --> P6["6 · Re-plan as new information arrives; execute physically"]
  end
  P6 --> P7["7 · Multi-agent architecture coordinating 1–6 ✅"]
  P7 --> P7R["7R · Two workflows: parallel risk intelligence + human preparedness,<br/>confirmed-disruption recovery ✅"]
  P7R --> UPD["Progress update (this repository)"]
  UPD --> P8["8 · Integration, experimental validation and research completion ⏳"]
```

| Phase | Contribution | Status |
|---|---|---|
| v1 | Reproduce the PIML paper; first reactive multi-agent system; audit showing v1 detects rather than predicts | ✅ |
| 1 | Defines what a future disruption means (cheat-proof labels) | ✅ |
| 2 | Provides observable warning signs from which disruptions can be predicted | ✅ |
| 3 | Trains models to estimate future disruption probabilities | ✅ |
| 4 | Estimates possible consequences of disruptions as weighted scenarios | ✅ |
| 5 | Uses those scenarios to optimise preparation and allocation network-wide | ✅ |
| 6 | Introduces changing observations, diagnosis, re-planning and physical execution | ✅ |
| 7 | Coordinates these capabilities through specialised agents with safety and audit | ✅ (architecture milestone) |
| 7R | Separates proactive risk intelligence (concurrent specialists, Phase 3 probabilities, guarded risk reports, simulated human preparedness) from recovery after a **confirmed** disruption (state-based network LP, physically executable schedule) | ✅ (architecture revision; see PHASE7R_REPORT) |
| 8 | Proves or disproves the research objective with the complete system | ⏳ next |

## 3. What Phase 7 is, and is not

Phase 7 builds the **coordination layer**: a LangGraph system of nine agents with tool calling, dynamic routing,
event-driven updates, feedback loops, compliance and safety gates, and deterministic fallbacks. It is **not** the final
proof that the research objective is achieved. Phase 5 and 6 results are component-level and preliminary system-level
evidence. The complete, dynamically coordinated system has not yet been evaluated as a whole.

## 4. Phase 8 (consolidated): integration, experimental validation and research completion

Earlier plans split this into five phases (8–12). They were combined into one phase so the architecture could be
completed and reported first.

**Planned work**

1. **Real-LLM configuration.** Run B3 with a real LLM (OpenAI or Gemini) and compare it with the rule-based
   coordinator (B2): decisions, routing, tokens, cost, fallbacks and outcomes.
2. **Close the plan-vs-execution gap** found in Phase 6 (executed unmet demand 5.5× planned): align the optimiser's
   model of lead times, surge and capacity with the simulator's physics.
3. **Reduce over-preparation in quiet periods**, e.g. better-calibrated risk, materiality thresholds chosen on
   validation, or cost-aware re-planning.
4. **Complete-system evaluation** against:
   * reactive supply-chain management;
   * conventional rule-based approaches;
   * greedy/local supplier selection;
   * deterministic optimisation;
   * stochastic optimisation without agents;
   * historical-risk forecasting;
   * the full predictive–prescriptive multi-agent system.
5. **Three non-negotiable measurements:**
   * **Global vs local:** does the network-wide optimiser find better feasible allocations, lower total cost and fewer
     critical shortages than greedy/local selection?
   * **Proactive value:** how much earlier is risk identified, and does preparing before a disruption beat reacting
     after it?
   * **Closed-loop effectiveness:** do new observations genuinely improve decisions, and are plans physically executed
     as intended?
6. **Robustness and generalisation:** many networks, disruption types, severities, supplier dependencies, demand
   conditions, and noisy or delayed observations.
7. **Deployment-oriented validation:** interfaces for real supplier data, regulatory information, inventory and ERP
   systems; monitoring, security, human approval and fallback behaviour.
8. **Final research outputs:** architecture, methodology, comparisons, ablations, results, limitations,
   reproducibility, and the paper.

**Principles that continue:** design before implementation; never modify earlier phases; choose settings on validation
only; report weak or negative results honestly; keep the historical-risk and reactive baselines.

## 5. Known open issues carried into Phase 8

| Issue | Where found | Planned response |
|---|---|---|
| Plan predicts far fewer unmet units than are executed | Phase 6 (5.5×), Phase 7 (monitored) | Model alignment; use the in-loop discrepancy signal |
| Weekly re-planning over-prepares in quiet windows | Phase 6 (+57% in quiet cases) | Calibrated triggers, cost-aware gating |
| Learned risk not better than historical risk for decisions | Phases 5–6 | Better forecasters; test where learned risk should matter (shifted networks) |
| LLM value not demonstrated | Phase 7 (mock only) | Real-LLM run; ambiguous-alert stress tests |
| Capacity reservation and new-site qualification not executable | Simulator limitation | Extend the simulator or treat as planning-only actions |
| Synthetic data only | All phases | Real or partner data for deployment validation |
