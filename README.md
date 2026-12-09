<h1 align="center">A Predictive–Prescriptive Multi-Agent Framework for Proactive Pharmaceutical Supply-Chain Disruption Management</h1>

<p align="center">
  <b>See disruptions coming. Prepare with humans in the loop. Recover with verified, network-wide plans.</b>
</p>

| | |
|---|---|
| **Version** | Implementation tag `v2-phase7r` (commit `40052e1`) |
| **Tests** | 137 passed, 0 failed (`python -m pytest -q tests`) |
| **Data** | PharmaNet-Disrupt v2: 3,600 simulated supply networks |
| **Stack** | Python · LangGraph · scikit-learn / LightGBM · HiGHS linear programming |
| **Status** | Architecture complete and tested in simulation. Integrated evaluation (Phase 8) is in progress |

**Contents:** [About](#about) · [The problem](#the-problem) · [Our approach](#our-approach) · [Architecture](#architecture) · [Components](#components) · [Dataset](#dataset) · [Project journey](#project-journey) · [Results](#results) · [Status and next steps](#status-and-next-steps) · [Getting started](#getting-started) · [Repository layout](#repository-layout) · [Documentation](#documentation)

---

## About

Pharmaceutical supply chains fail in ways that are hard to see early and expensive to fix late. This project builds a
research system with two jobs:

1. **Before a disruption:** estimate which suppliers are at risk in the next 7 to 60 days, gather supporting evidence
   with specialist software agents, and give human decision-makers clear, explained recommendations.
2. **After a disruption is confirmed:** plan a recovery for the **whole network** at once (every medicine, supplier and
   shared resource), check it against pharmaceutical compliance and safety rules, and execute it week by week.

Everything is developed and evaluated on **PharmaNet-Disrupt**, a calibrated synthetic supply-network environment with a
physics simulator. The work extends *"PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing
Optimization"*.

## The problem

<p align="center">
  <img src="docs/images/06_supply_network.png" alt="A pharmaceutical supply network" width="720">
</p>

A medicine depends on manufacturers, and manufacturers depend on active pharmaceutical ingredient (API) suppliers.
API production is geographically concentrated, so a single failure can hit several medicines at once, and a backup
supplier may already be serving other products. The buyer sees only its own orders and inventory plus noisy, delayed
public information (regulatory notices, news, credit reports, weather forecasts).

Reactive management struggles for two reasons:

- **Late detection.** Problems are usually noticed when deliveries stop. By then safety stock is already being used and
  alternative supply takes weeks to arrive.
- **Local decisions.** Switching to the backup that looks cheapest today ignores shared capacity and other critical
  medicines. Locally attractive choices can be poor for the network.

**Research question.** Can we anticipate disruptions early enough, and coordinate decisions across the whole network,
to reduce their impact?

## Our approach

The key design decision is to keep two questions separate.

| | Workflow A: before a disruption | Workflow B: after a confirmed disruption |
|---|---|---|
| **Question** | What might go wrong, how likely, and what should humans prepare? | What is the best feasible network-wide response to what *has* happened? |
| **Runs** | Every weekly cycle | Only when an observable confirmation exists |
| **Numbers come from** | Validated, calibrated forecasting models | A recovery linear programme on the latest observed state |
| **Who acts** | A human accepts or rejects recommendations | An execution gateway, after compliance, safety and signed authorisation |

A prediction never triggers recovery. Predictions are used for warning and preparation; optimisation is used for
recovery from confirmed facts. Each component uses the method best suited to its job:

| Job | Method |
|---|---|
| Disruption probabilities | Validated, calibrated machine-learning models |
| Evidence gathering | Six deterministic, rule-based specialist agents running concurrently |
| Network-wide allocation | Linear programme (HiGHS) with physical constraints |
| Pharmaceutical constraints | Deterministic compliance and safety rules |
| Explanations | Templates today; an optional LLM rewrite is implemented behind a guard that blocks any invented number |

## Architecture

<p align="center">
  <img src="docs/images/01_overall.png" alt="Complete system architecture" width="800">
</p>

The system is orchestrated with [LangGraph](https://github.com/langchain-ai/langgraph) (`mapsc/agents_v2/graph_v7r.py`).
Workflow A has two paths that meet only in the recommendations and risk reports: a **specialist evidence path** and an
**ML forecasting path**. The probabilities come from the forecasting models; the specialists supply the evidence context
shown beside them.

### Workflow A: proactive risk intelligence

<p align="center">
  <img src="docs/images/02_workflow_a.png" alt="Workflow A" width="100%">
</p>

Each week the system builds as-of features, dispatches six specialists concurrently, aggregates their findings
(with at most one bounded follow-up round), forecasts disruption probabilities, writes risk reports and
recommendations, and hands them to a human. Workflow A contains no planning or execution step; a test checks that even
a forecaster predicting 99% risk everywhere never starts recovery.

### Coordinator and concurrency

<p align="center">
  <img src="docs/images/03_coordinator.png" alt="Coordinator fan-out and fan-in" width="100%">
</p>

LangGraph `Send` fans out one task per specialist; a list reducer merges the findings so concurrent agents never
overwrite each other. Each specialist runs under a deadline, and a failure or timeout becomes a recorded finding rather
than a silent gap. All six investigations overlapped in time in 99.7% of cycles.

### Workflow B: confirmed-disruption recovery

<p align="center">
  <img src="docs/images/04_workflow_b.png" alt="Workflow B" width="100%">
</p>

A disruption is confirmed only by observable evidence: an authoritative report, two independent news reports within 30
days, or a supplier line observed as stopped in the buyer's own data. Rumours, forecasts and probabilities never
confirm. While the disruption is active the plan is recomputed every week from the newest state.

### Data flow

<p align="center">
  <img src="docs/images/05_dataflow.png" alt="Data flow between components" width="640">
</p>

More detail on every diagram is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Components

### Six specialist agents

Each specialist reads only information observable on the decision day and returns a structured finding for every
supply node (flag, evidence with observation times, reliability, staleness, missing signals, contradictions).

| Agent | Investigates | Example contradiction it detects |
|---|---|---|
| **Weather** | Storm and natural-hazard exposure | Forecast cancelled after issue |
| **Logistics** | Port and transport risk | Port forecast open while lead times improve |
| **Supplier operations** | On-time delivery, quality, batch rejects, the buyer's own order ledger | Deteriorating signals while receipts are normal |
| **Regulatory** | Warning letters, inspections, enforcement | Findings followed by a closed inspection |
| **Financial** | Credit stress, payment terms, discontinuation notices | Distress report while credit score improves |
| **Network** | Dependencies, critical and single-source medicines, shared API makers | Structural (none) |

Specialists are rule-based, not LLMs. New specialists are added by subclassing `Specialist` and registering it.

### Forecasting and uncertainty

The validated Phase 3 `RiskForecaster` is the only source of disruption probabilities, at horizons of 7, 14, 30 and 60
days, using about 150 as-of features per supplier. Three quantities are always kept separate:

| Quantity | Meaning |
|---|---|
| **Disruption probability** | Model estimate that a new disruption starts within H days |
| **Model uncertainty** | Interval from the empirical reliability of that probability bin |
| **Evidence reliability** | How trustworthy and complete the supporting evidence is (official, reputable, unverified; staleness; contradictions) |

### Risk reports and the LLM

| Capability | Status |
|---|---|
| Template-generated risk reports | **Implemented and used** in all reported experiments |
| Guarded LLM rewrite of report text | **Implemented and tested** with a mock LLM; it can never create or change a number |
| LLM reading of unstructured alerts inside specialists | **Planned extension** |

### Human-in-the-loop preparedness

Every recommendation moves through a ledger: *recommended → accepted or rejected → completed or failed → expired*.
Only completed actions change the network (for example, raising stock levels or shifting some order share to an approved
alternative supplier). Human decisions are simulated with three seeded policies (reject all, accept high-risk, accept
all); a real deployment would use real decisions.

### Recovery optimiser

A linear programme solved with HiGHS plans orders, shipments, backlog, inventory and unmet demand for all medicines
jointly over 12 weeks. It models the physics that matter: backlog ships only through available capacity, surge capacity
ramps up, quality release lags production, shared API makers share capacity, and the buyer's ordering rule is respected.
Every week of the plan is checked by compliance rules (approved suppliers, regulatory holds, inactive lines,
concentration), then by safety checks, and finally receives an HMAC-signed, single-use authorisation before the execution
gateway applies it to the simulator.

## Dataset

**PharmaNet-Disrupt v2** has 3,600 simulated supply networks with two years of daily data each (about 26.5k medicines
and 45k supplier–product links), calibrated to public FDA and ASHP shortage statistics. A hidden supplier-health process
drives failures and leaves leading signals (numeric indicators and timestamped alerts with decoys, delays and missing
data). Every record carries an observation time, and hidden fields never reach the agents.

| Split | Networks |
|---|---|
| Train / validation / test | 2,000 / 400 / 400 |
| Out-of-distribution: severe disruptions, new network structures, noisy observations, shifted signals | 200 each |
| **Total** | **3,600** |

The earlier v1 dataset (baseline study) has 3,400 networks. Details: [`docs/DATASET.md`](docs/DATASET.md).

## Project journey

<p align="center">
  <img src="docs/images/07_phases.png" alt="Project phases" width="100%">
</p>

| Phase | What was built | Outcome |
|---|---|---|
| Baseline | Reproduction of the PIML paper and a reactive agent system | 14.7% lower cost than the paper pipeline [95% CI −19.0, −11.0]; revealed that v1 data had almost no leading indicators |
| 1 | Leak-free future-disruption labels (7/14/30/60 days) | Prediction made well defined |
| 2 | Data with leading signals (v2) | All 10 acceptance criteria met |
| 3 | Risk forecasting | AUROC 0.68–0.73; 43.5% of disruptions warned before onset at 5 alerts per 100 suppliers |
| 4 | Probabilistic scenario generation | Predicted 0.345 vs realised 0.305 new disruptions per network per 60 days |
| 5 | Two-stage stochastic optimisation | 8.3% lower cost [−12.4, −3.7] and 4.6% less critical unmet demand than reactive |
| 6 | Closed-loop adaptive recovery | 6.1% lower cost than reactive; exposed a plan-versus-execution gap |
| 7 | Final two-workflow multi-agent architecture | Prediction separated from recovery; plans now match physical execution under true conditions |
| 8 | Integrated evaluation | **In progress** |

Each phase has its own design and report in [`docs/v2/`](docs/v2/). In code and result folders the final version is
labelled "7R" (`graph_v7r.py`, `results/v7r/`).

## Results

All results are from simulation. Sources: `results/v7r/**` and `results/v2/**`.

### Forecasting skill

<p align="center">
  <img src="docs/images/result_forecasting.png" alt="Forecasting skill by horizon" width="760">
</p>

The model ranks at-risk suppliers clearly better than chance at every horizon, and its precision is well above the
base-rate benchmark (for example 0.182 vs 0.079 AUPRC at 60 days).

### Recovery plans now match physical execution

<p align="center">
  <img src="docs/images/result_plan_vs_execution.png" alt="Planned versus executed shortages" width="640">
</p>

The earlier optimiser planned far fewer shortages than actually occurred (up to 16.8×). The recovery optimiser brings
planned and executed shortages into agreement under true conditions (0.99×, 31 of 39 cases within ±25%), and to 1.41×
with realistic inputs. Evaluated on 39 fresh test networks (30–59).

| Method | Executed ÷ planned | Weighted error (8 weeks) | Correlation |
|---|---|---|---|
| Earlier optimiser, realistic inputs | 16.8× | 0.94 | 0.77 |
| Earlier optimiser, true conditions | 5.48× | 0.82 | 0.76 |
| Recovery optimiser, realistic inputs | 1.41× | 0.57 | 0.76 |
| Recovery optimiser, true conditions | 0.99× | 0.13 | 0.99 |

### End-to-end workflow runs

36 runs (12 cases × 3 simulated human policies, 26 weeks each) confirmed the architecture behaves as designed:

| Check | Result |
|---|---|
| Recovery actions before an observable confirmation | 0 |
| Probability source | Phase 3 only |
| Specialist failures / cycles with all six overlapping | 0 / 99.7% |
| Recovery plans / executed / safety rejections / compliance rejections (per policy) | 116 / 102 / 2 / 0 |
| Message provenance complete | 100% |
| Mean latency per weekly cycle, Workflow A / B | 0.64–0.65 s / 0.39–0.40 s |

### Simulated preparedness policies

<p align="center">
  <img src="docs/images/result_preparedness.png" alt="Preparedness policies: cost and unmet demand" width="760">
</p>

| Policy | Cost vs default buyer | Unmet demand vs default buyer | Recommended / accepted / completed / failed |
|---|---|---|---|
| Reject all | −0.6% | −0.8% | 1,008 / 0 / 0 / 0 |
| Accept high-risk | +35.1% | −2.3% | 286 / 188 / 160 / 19 |
| Accept all | +34.0% | −2.3% | 211 / 211 / 185 / 17 |

The default buyer costs 36.12 M over the 12 cases. One network with expensive surge charges dominates the cost
increase; without it the totals are 30.15 M (default) and 31.26 M (accept high-risk). Cost-aware thresholds are part of
the next phase.

## Status and next steps

| Area | Status |
|---|---|
| Two-workflow architecture, safety layer, audit trail | Complete, 137 tests passing |
| Risk forecasting (Phase 3 models) | Complete: modest but real skill |
| Network-wide planning under uncertainty | Complete in simulation (Phase 5) |
| Physically consistent recovery plans | Complete under true conditions; realistic-input gap (1.41×) being decomposed |
| Specialist evidence as a forecasting input | In progress. A first test with re-grouped features found no significant change (log-loss differences within ±0.0004 at 7/14/30 days); feeding the Coordinator's aggregated findings in is the next experiment |
| End-to-end early warning at scale | In progress. A first 12-case run saw 3 of 9 onsets warned in advance (leads 55, 10, 14 days) with 13% precision; a large-scale evaluation is planned |
| Recovery benefit over the default buyer | In progress. Shortages were +0.3% (realistic inputs) and −0.4% (true conditions) vs doing nothing; physical-capacity limits are being tested |
| Preparedness cost-effectiveness | In progress. −2.3% unmet demand at about +34% cost; threshold tuning and a full compliance path for preparedness are planned |
| Real LLM narratives | In progress. Guard implemented and tested with a mock; template reports used in all experiments |
| Real-world data and deployment | Planned. Requires real data, industry validation, a real user interface and a security review |

**Scope notes.** All data is simulated. Some recovery corrections were developed while inspecting test networks 0–29,
which are also the workflow cases, so those numbers are not clean held-out estimates; networks 30–59 were held back as a
fresh set. Samples are small (12 workflow cases, 39 recovery cases), so results are descriptive.

**Phase 8 roadmap** ([`docs/ROADMAP.md`](docs/ROADMAP.md)):

- feed the Coordinator's aggregated evidence into forecasting and measure the gain;
- evaluate early warning (lead time and precision) over many onsets;
- test whether recovery is limited by physical capacity or by model and levers;
- decompose the realistic-input gap and ablate each recovery correction;
- tune cost-aware preparedness thresholds on validation data;
- run with a real LLM and assess report usefulness with practitioners;
- robustness tests on the out-of-distribution splits and real-data adapters.

## Getting started

```bash
git clone https://github.com/tarubee19/multi-agent-pharma-supply-chain-disruption.git
cd multi-agent-pharma-supply-chain-disruption
pip install -r requirements.txt                    # Python ≥ 3.11
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2     # ~10 min, 2.7 GB (not in git)
python mapsc/sim/verify.py check data_v2 mapsc/sim2/MANIFEST_v2_content.json
python -m pytest -q tests
```

Trained Phase 3 models and the Phase 4 generator are committed, so no retraining is needed.

Reproduce the final-architecture experiments:

```bash
python experiments/v7r_workflows.py && python experiments/v7r_workflows_report.py      # ~15 min on 2 cores
python experiments/v7r_gap.py --split test --start 30 --n 30 --tag fresh && python experiments/v7r_gap_report.py test_fresh
python experiments/v2_p3_build_tables.py && python experiments/v7r_fusion.py
python docs/images/src/make_result_figures.py                                          # regenerate result charts
```

Use the system in code:

```python
from mapsc.agents_v2.config import V7RConfig
from mapsc.agents_v2.graph_v7r import V7RRunner

runner = V7RRunner(world, twin, tables, forecaster, duration_model,
                   cfg=V7RConfig(human_policy="high_risk"),   # none | high_risk | all (simulated)
                   network_index=i)
result = runner.run(t0=180)   # result["out"]: outcomes; result["ledger"]: preparedness ledger
```

`experiments/v7r_workflows.py` shows how the inputs are built. LLM configuration uses environment variables only; see
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Repository layout

```
.
├── mapsc/
│   ├── sim/, sim2/      # physics simulator and PharmaNet-Disrupt v1 / v2 generators
│   ├── forecast/        # labels, features, risk forecaster, scenario generator (Phases 1, 3, 4)
│   ├── prescribe/       # two-stage stochastic optimisation (Phase 5)
│   ├── closedloop/      # state, diagnosis, re-optimisation, execution (Phase 6)
│   └── agents_v2/       # LangGraph agents: graph_v7r.py, specialists.py, recovery_lp.py,
│                        #   compliance_agent.py, safety_agent.py, preparedness.py, confirmation.py, ...
├── experiments/         # one script per experiment
├── tests/               # 137 tests
├── results/             # committed result files
├── figures/             # earlier-phase plots
└── docs/                # documentation; docs/images holds the diagrams (sources in docs/images/src)
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | All architecture diagrams and agent details |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Every result table, phase by phase |
| [`docs/v2/PHASE7R_REPORT.md`](docs/v2/PHASE7R_REPORT.md) | Full report on the final architecture |
| [`docs/PLAIN_LANGUAGE_GUIDE.md`](docs/PLAIN_LANGUAGE_GUIDE.md) | Non-technical explanation |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Installation, LLM configuration, deployment scope |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Research plan and next phase |
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset specification |

---

*This work extends "PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing Optimization". The baseline
reproduction is documented in [`docs/v1/`](docs/v1/).*
