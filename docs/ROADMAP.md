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
| 7 | Coordinates these capabilities through specialised agents with safety and audit | ✅ (historical orchestration layer; safety components reused in 7R) |
| 7R | Separates proactive risk intelligence (concurrent specialists, Phase 3 probabilities, guarded risk reports, simulated human preparedness) from recovery after a **confirmed** disruption (state-based network LP, physically executable schedule) | ✅ (final architecture; see [PHASE7R_REPORT](v2/PHASE7R_REPORT.md)) |
| 8 | Proves or disproves the research objective with the complete system | ⏳ next |

## 3. Where the research stands

Phase 7R completed the architecture:

* **Workflow A (before disruption).** Concurrent specialists, Coordinator aggregation, Phase 3 probabilities, guarded
  reports and human preparedness.
* **Workflow B (after confirmed disruption).** Network-wide recovery with physically grounded constraints, compliance,
  safety and authorised execution.

It is **not** the final proof that the research objective is achieved. The architecture is tested, but several
claims are not demonstrated:

* specialist coordination improving prediction;
* end-to-end early warning;
* recovery benefit over the default buyer;
* preparedness benefit at acceptable cost;
* LLM value.

See [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md).

## 4. Phase 8: integrated evaluation and research completion

**Planned work**

1. **Coordination as a predictive input.** Feed the Coordinator's aggregated evidence (flags, contradictions,
   reliability, follow-up results) into forecasting; train, select and test it under the same protocol as Phase 3.
2. **Large-scale early-warning evaluation.** Lead time, warning precision and missed onsets on many test onsets, not
   the 9 seen in the workflow runs.
3. **Recovery headroom.** Test whether recovery is limited by physical capacity or by the model and levers (e.g. a
   perfect-information physical oracle). Keep the default buyer's adaptive supplier switching as a baseline.
4. **Realistic-input gap.** Decompose the remaining 1.41× gap into loss, duration and demand estimation error.
   Ablate each recovery correction (C1–C10).
5. **Cost-aware preparedness.** Choose recommendation thresholds on validation. Route preparedness actions through the
   full compliance, safety and signed-authorisation path.
6. **Real LLM.** Run the Risk Assessment narrative with a real provider and evaluate usefulness with practitioners;
   keep the numeric guard.
7. **Complete-system comparison** against reactive, rule-based, greedy/local, deterministic and stochastic
   optimisation without agents, and historical-risk baselines. Use more cases and the out-of-distribution splits.
8. **Deployment-oriented validation:** interfaces for real supplier, regulatory, inventory and ERP data; monitoring,
   security, human approval and fallback behaviour.
9. **Final research outputs:** methodology, comparisons, ablations, limitations, reproducibility and the paper.

**Principles that continue:**

* design before implementation;
* never modify earlier phases;
* choose settings on validation only;
* report weak or negative results honestly;
* keep the historical-risk and reactive baselines;
* evaluate on held-out networks not used in development.

## 5. Known open issues carried into Phase 8

| Issue | Where found | Planned response |
|---|---|---|
| Recovery does not beat the default buyer | Phase 7R (fresh networks: +0.3 % / −0.4 % unmet) | Headroom test; richer levers |
| Realistic-input plan-vs-execution gap remains (1.41×) | Phase 7R | Decompose by input; improve diagnosis and demand forecasts |
| Fusion of specialist evidence gave no significant gain | Phase 7R | Test coordination outputs, not just re-grouped features |
| Early warning not validated end to end | Phase 7R (9 onsets, 13 % precision) | Large-scale evaluation |
| Preparedness: −2.3 % unmet at +34–35 % cost | Phase 7R (12 cases) | Cost-aware thresholds chosen on validation |
| Preparedness gateway weaker than recovery path | Phase 7R | Full compliance + authorisation |
| Learned risk not better than historical risk for decisions | Phases 5–6 | Test where learned risk should matter (shifted networks) |
| LLM value not demonstrated | Phases 7 and 7R (mock / no LLM) | Real-LLM run |
| Some development used test networks 0–29 | Phase 7R | Final claims on untouched networks |
| Capacity reservation and new-site qualification not executable | Simulator limitation | Extend the simulator or treat as planning-only actions |
| Synthetic data only | All phases | Real or partner data for deployment validation |

## Historical note

* Phase 6's plan-vs-execution gap (executed unmet demand 5.5× planned) was traced to outstanding orders being treated
  as certain arrivals. Phase 7R corrected this in the recovery optimiser.
* An earlier plan to split Phase 8 into five phases (8–12) was consolidated into one phase.
