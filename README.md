# Predict, Prepare, Recover: an Intelligent Multi-Agent System for Pharmaceutical Supply-Chain Disruptions

> **In one sentence:** we are building a system that tries to **see a pharmaceutical supplier problem coming before it
> happens**, and then picks the **best plan for the whole supply network** (not just the cheapest-looking backup
> supplier), with specialised AI agents coordinating the work and strict safety checks before anything is executed.

**Status (December 2026):** Phases 1–7 and **Phase 7R** are complete. Phase 7R separates the system into two
workflows: **(A)** six specialist agents investigate risks concurrently *before* disruption, the validated Phase 3
model gives the probabilities, and (simulated) humans decide on preparation; **(B)** network-wide recovery runs *only
after a disruption is confirmed* by observable evidence. It is an architecture milestone with targeted **simulated**
experiments. It does **not** show that the agents improve outcomes; several research claims remain unproven (see
§4). That is the job of the final evaluation phase (see [Roadmap](#6-roadmap-what-comes-next)).

> **Latest:** [`docs/PROFESSOR_UPDATE_PHASE7R.md`](docs/PROFESSOR_UPDATE_PHASE7R.md) (2-page progress update) ·
> [`docs/v2/PHASE7R_REPORT.md`](docs/v2/PHASE7R_REPORT.md) (full report)

| Start here | For |
|---|---|
| [`docs/PLAIN_LANGUAGE_GUIDE.md`](docs/PLAIN_LANGUAGE_GUIDE.md) | A 10-minute non-technical explanation, with analogies |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The agents, how they talk, and the flow diagrams |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | All key results in tables, phase by phase |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | How to install, run, plug in an LLM, and what "deployable" means here |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | The research plan, the phases, and what is still to come |
| `docs/v2/PHASE*_REPORT.md`, `docs/v2/PHASE7.md` | Full technical reports for each phase |

---

## 1. The problem

Medicine shortages are often caused by an upstream supplier failing: a quality failure at a factory, a regulator
stopping production, a shortage of the active ingredient (API), a natural disaster or a shipping problem. Today these
are usually noticed **only after** deliveries stop. Then the response is often **local**: switch to whichever backup
supplier looks cheapest right now.

This research addresses two problems:

| | Problem | What we want the system to do |
|---|---|---|
| **1** | **Predictive**: disruptions are noticed too late | Estimate *which* supplier is at risk, *how likely*, *when*, *how severe*, and *which medicines* would be hit, before it happens |
| **2** | **Prescriptive**: decisions are locally attractive but globally poor | Choose sourcing, safety stock and recovery for the **whole network** at once, accounting for shared capacity, other medicines depending on the same supplier, and uncertainty |

**Why "local" decisions fail:** if supplier A is the cheapest backup, sending everything to A looks good. But A may
have limited capacity, other medicines may already depend on A, and a mix of three suppliers may be far better
overall. Our optimiser looks at all products, links and shared capacities together.

**The research question.** Can we predict pharmaceutical supply-chain disruptions early enough, and coordinate
decisions across the entire network, to reduce their impact, instead of making locally optimal but globally poor
decisions?

## 2. The approach in one picture

```mermaid
flowchart LR
  A["Signals<br/>supplier health, quality,<br/>finance, regulatory alerts,<br/>logistics, own orders/stock"] --> B["PREDICT<br/>Who is at risk, when,<br/>how likely? (Phase 3)"]
  B --> C["IMAGINE<br/>What could happen next?<br/>weighted scenarios (Phase 4)"]
  C --> D["DECIDE<br/>Best network-wide plan<br/>under uncertainty (Phase 5)"]
  D --> E["CHECK<br/>Compliance + safety<br/>(Phase 7)"]
  E --> F["ACT<br/>Execute in the<br/>supply-chain simulator"]
  F --> G["OBSERVE & ADAPT<br/>New information,<br/>diagnose, re-plan (Phase 6)"]
  G --> B
  H(("Multi-agent<br/>coordinator<br/>(Phase 7)")) -.decides what runs.-> B & C & D & G
```

Each box is a real, tested component. The **multi-agent layer** (Phase 7) decides *which* of them to run, *when*, and
*whether* a plan is safe to execute.

## 3. What we have built, phase by phase

| Phase | Name | In simple terms | Status |
|---|---|---|---|
| v1 | **Baseline study** | Reproduced the published PIML paper method and built a first (reactive) multi-agent system on a synthetic pharma network | Done (frozen) |
| 1 | **Future-disruption labels** | Defined exactly what "a supplier will be disrupted in the next 7/14/30/60 days" means, without cheating | Done |
| 2 | **Realistic data with warning signs** | Built a new dataset where suppliers have hidden "health" that slowly worsens and leaves observable clues before failing | Done |
| 3 | **Risk forecasting** | Trained models that estimate each supplier's probability of disruption 7–60 days ahead | Done |
| 4 | **Scenario generation** | Turned risk estimates into "what could happen" scenarios: type, severity, duration, and which medicines run short | Done |
| 5 | **Network-wide optimisation** | A stochastic optimiser that chooses safety stock and supplier mix for the whole network across all scenarios | Done |
| 6 | **Closed-loop recovery** | Re-plan every week as new information arrives; diagnose disruptions; execute in the simulator | Done |
| 7 | **Multi-agent architecture** | Nine specialised agents (LangGraph) coordinating Phases 1–6, with compliance, safety and audit | Done (baseline, preserved) |
| 7R | **Two workflows** | (A) six specialists investigate risk concurrently → Phase 3 probabilities → risk reports (template; optional guarded LLM) → simulated human preparedness; (B) recovery only after a *confirmed* disruption, from the actual state, executed through the simulator's physics | Done (architecture revision) |
| 8 | **Integration, evaluation and research completion** | Prove (or disprove) that the full system beats reactive and local approaches; robustness; deployment readiness; paper | **Next** |

## 4. Key results so far (honest summary)

Full tables: [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md).

| Phase | What we measured | Result |
|---|---|---|
| 3 | Can we predict a supplier disruption before it starts? | Yes, modestly. 7-day AUROC **0.73**, AUPRC **0.103** vs 0.009 by base rate (~11× better ranking of risky suppliers). Predictions get weaker for longer horizons (60-day AUROC 0.68). |
| 4 | Are the "what could happen" scenarios realistic? | Mostly. Predicted vs realised: 0.345 vs 0.305 new disruptions per network per 60 days; shortage-day tails match (q95: 147 vs 137). Extreme unmet demand is under-stated by ~27%. |
| 5 | Does planning over scenarios beat simpler methods? | **Yes.** Stochastic plan **−8.3% cost** [95% CI −12.4, −3.7] and **−4.6% critical-medicine unmet demand** vs reactive; **−5.7%** vs a deterministic plan. Learned risk ≈ historical risk (no significant difference). |
| 6 | Does weekly re-planning beat planning once? | **Not on total cost** (−0.05%, CI [−1.7, +2.3]). It does reduce shortages (−1.1% shortage cost, significant) but over-prepares in quiet periods. Still −6.1% vs reactive. Found a **plan-vs-reality gap** (executed unmet demand 5.5× planned). |
| 7 | Do the agents coordinate the components correctly and safely? | **Yes.** The fixed agent graph reproduces Phase 6 **exactly** (12/12 cases); 0 agent errors, 0 solver failures, 100% message provenance, unsafe plans rejected, LLM failure falls back to rules safely. **Not yet shown:** that agents or an LLM improve outcomes. |
| 7R | Does fusing specialist evidence improve prediction? | **No significant gain** over Phase 3 on held-out data, so the runtime uses Phase 3 only. Coordination itself was not tested as a forecasting input. |
| 7R | Is recovery separated from prediction, and does it use only observable confirmation? | **Yes** (tested; 0 recovery actions before confirmation in 36 runs). |
| 7R | Is the old plan-vs-execution gap fixed? | **Partially.** Root cause found: outstanding orders at failed suppliers had been treated as certain arrivals. On fresh test networks, executed shortage was 16.8× / 5.5× the old plan and is now 1.41× (realistic) / 0.99× (true conditions). Recovery did not reduce shortages versus the default buyer. |
| 7R | Early warning end to end? | **Not validated:** 3 of 9 true onsets warned within 60 days, 13 % warning precision, tiny sample. |

**What we do not claim:** that the system is globally optimal in the real world, that it is ready for real deployment,
or that the multi-agent layer or LLM already improves results. These are tested in the next phase.

## 5. The multi-agent architecture

### Phase 7R (current): two workflows

```mermaid
flowchart LR
  subgraph A["A · Before disruption (every week)"]
    S["6 specialists, concurrent<br/>weather · logistics · operations ·<br/>regulatory · financial · network"] --> C["Coordinator<br/>aggregate, contradictions,<br/>follow-up"] --> F["Validated forecast<br/>(Phase 3 only)"] --> R["Risk reports<br/>(template; optional guarded LLM)"] --> H(["Human decides<br/>preparation (simulated)"])
  end
  subgraph B["B · After CONFIRMED disruption"]
    K{"Confirmation<br/>observable evidence only"} --> O["Network-wide recovery LP<br/>from actual state"] --> G["Compliance · Safety ·<br/>authorised gateway"]
  end
  H -->|completed actions only| N[("Supply network")]
  G -->|week-by-week| N
  N --> S
  N --> K
```

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §0.

### Phase 7 (baseline, preserved)

```mermaid
flowchart TB
  OBS["New observations each week<br/>(only information available at that date)"] --> MON["B · Monitoring agent<br/>reads alerts, flags what is new/ambiguous"]
  MON --> COO{"A · Coordinator<br/>decides what is needed next"}
  COO -->|unclear entity / disruption| DIA["C · Diagnosis agent<br/>who is affected, how badly (physics-informed)"]
  COO -->|risk may have changed| FOR["D · Forecasting agent<br/>disruption probabilities (Phase 3)"]
  COO -->|risk changed materially| SCN["E · Scenario agent<br/>what could happen (Phase 4)"]
  COO -->|plan needed| PLN["F · Planning agent<br/>network-wide optimisation (Phase 5)"]
  DIA --> COO
  FOR --> COO
  SCN --> COO
  PLN --> CMP["G · Compliance agent<br/>approved suppliers, regulatory holds, feasibility"]
  CMP -->|rejected → re-plan| COO
  CMP -->|approved| SAF["H · Safety agent<br/>checks + one-time signed authorisation"]
  SAF -->|rejected| COO
  SAF -->|authorised| EXE["Execution gateway<br/>commits plan to simulator"]
  EXE --> AUD["I · Audit agent<br/>human-readable record"]
  COO -->|nothing to do| AUD
```

| Agent | Job | Who does the "thinking" |
|---|---|---|
| A Coordinator | Decides which specialist runs next | Fixed sequence (B1), rules (B2) or LLM with rule fallback (B3) |
| B Monitoring | Reads new alerts and observations | Deterministic parsing (optional LLM interpretation) |
| C Diagnosis | Identifies the affected supplier and estimates impact | Physics-informed ML (PIML); LLM may only rank candidates |
| D Forecasting | Supplier disruption probabilities | Phase 3 ML models |
| E Scenarios | Weighted "what-could-happen" scenarios | Phase 4 generator |
| F Planning | Network-wide stochastic optimisation | Phase 5 linear programme (HiGHS solver) |
| G Compliance | Pharmaceutical rules (approved sources, holds, tech transfer) | Deterministic rules |
| H Safety | Final checks + cryptographic single-use authorisation | Deterministic |
| I Audit | Explanation and decision record | Template or LLM, grounded in recorded facts only |

**Design principle:** LLMs only interpret text and choose routes. **Every number comes from a deterministic, tested
tool**, and nothing executes without passing compliance and safety. More in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 6. Roadmap: what comes next

```mermaid
flowchart LR
  P1["Phases 1–6<br/>Foundation<br/>✅ done"] --> P7["Phase 7<br/>Multi-agent architecture<br/>✅ done"]
  P7 --> U["Professor update<br/>(this repository)"]
  U --> P8["Phase 8 (consolidated)<br/>Integration, experimental validation<br/>and research completion<br/>⏳ next"]
```

Phase 8 will: run the real-LLM configuration; compare against reactive, rule-based, greedy/local, deterministic and
stochastic baselines; measure how much earlier risk is detected and whether early preparation pays off; test whether
network-wide decisions beat local ones; close the plan-vs-execution gap; test robustness across networks, disruption
types and noisy data; assess deployment readiness; and prepare the paper. Details: [`docs/ROADMAP.md`](docs/ROADMAP.md).

## 7. How to run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 115 tests
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2   # regenerate the dataset (~10 min, 2.7 GB)
python experiments/v2_p7_experiments.py        # Phase 7 preliminary experiment (B0–B3)
```

The multi-agent system's entry point is `mapsc/agents_v2/runner.py` (`MultiAgentRunner`). To use a real LLM, set
environment variables (never put keys in code):

```bash
export MAPSC_LLM_PROVIDER=openai          # or anthropic
export MAPSC_LLM_MODEL=gpt-4o-mini
export MAPSC_LLM_API_KEY=...              # your key, from the environment only
```

Full instructions, including Google Colab and Gemini: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 8. Repository layout

```
mapsc/
  sim/, sim2/        supply-chain simulator (v1, unchanged) and the v2 dataset with leading warning signs
  forecast/          Phases 1, 3, 4: labels, risk forecasting, impact models, scenario generator
  prescribe/         Phase 5: two-stage stochastic optimisation (LP + CVaR)
  closedloop/        Phase 6: state updates, diagnosis, re-optimisation, gating, execution
  agents_v2/         Phase 7: LangGraph multi-agent system (9 agents, tools, safety, LLM client)
  agents/, piml.py   v1 agents and the PIML diagnosis model (frozen baseline)
experiments/         one script per experiment;  tests/  115 tests
results/, figures/   numbers and plots behind every report
docs/                plain-language guide, architecture, results, deployment, roadmap, phase reports
```

## 9. Research integrity

* Every phase was **designed before it was implemented**, and earlier phases were never modified afterwards.
* Models are trained on *train*, choices are made on *validation*, and the *test* split is run once.
* Strict **"as-of" rule**: the system only uses information that was available on the decision date; hidden simulator
  truth is never visible to the agents (enforced by tests).
* Results are reported with **95% bootstrap confidence intervals**, including weak or negative results.
* Data is **synthetic** (calibrated to FDA/ASHP shortage statistics), not real company data.

## Background

This work extends *"PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing Optimization"*. The original v1
baseline study (paper reproduction vs. a first multi-agent system) is preserved in
[`docs/v1/README_v1.md`](docs/v1/README_v1.md).
