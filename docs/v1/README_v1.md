> **Archived:** this was the repository README for the v1 baseline study. The current overview is the top-level [README](../../README.md).

# Multi-Agent Pharma Supply-Chain Disruption

**A physics-informed multi-agent system that warns early about pharmaceutical supply disruptions, diagnoses them, and
plans globally coordinated, pharma-feasible recovery - evaluated on a calibrated synthetic pharma network
(PIML paper baseline vs. agents, added one at a time).**

> New here? Read [`docs/LEARN.md`](../LEARN.md) first (15-minute plain-language guide), then
> [`docs/PAPER_DRAFT.md`](../PAPER_DRAFT.md). All numbers are in [`docs/RESULTS.md`](../RESULTS.md).

## The research question

Can a physics-informed, multi-agent decision system **predict pharmaceutical supply disruptions earlier**, **coordinate
alternative suppliers**, and reach **better global recovery decisions** than the existing PIML estimation + greedy
outsourcing method (*PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing Optimization*)?

## Headline results (test split: 400 unseen networks, 1,235 disruptions, scored against hidden ground truth)

| | Paper pipeline (PIML detect + PIML diagnosis + greedy) | **Full multi-agent system** | Oracle (perfect info) |
|---|---|---|---|
| Disruption cost removed vs. doing nothing | 2.2% | **16.6%** | 32.2% |
| Cost vs. paper pipeline [95% bootstrap CI] | - | **-14.7% [-19.0, -11.0]** | -30.6% |
| Service level on the supply gap | 22.3% | **41.8%** | 59.5% |
| Critical-medicine shortfall (x no action) | 0.97 | **0.73** | 0.50 |
| Supplier-disruption detection (AUROC / median delay / false alarms per supplier-year) | 0.68 / 26 d / 1.98 | **0.81 / 19 d / 1.06** | - |
| Shortage warning 15-60 d ahead (AUROC) | 0.68 | **0.90** | - |
| Retrospective diagnosis: median onset error / physical consistency (PIML vs. data-driven) | - | **13 d vs. 61 d / 0.83 vs. 0.45** | - |

Where the gain comes from (ablation, [`docs/RESULTS.md`](../RESULTS.md)): planning for **several possible disruption
durations at once** (stochastic optimisation fed by the alert-conditioned diagnosis) gives most of it; the **Pharma
Knowledge agent** keeps cost at that level while cutting infeasible orders 5x (11.0% -> 2.2% vs. assuming any plant can
make any medicine) and beats "approved sources only" by 6.5 points; the **Early Warning agent** detects earlier with half
the false alarms but adds only ~1 point of cost because replacement lead times (3-10 weeks) dominate. A deterministic
global MILP on a point forecast did **not** beat the paper's greedy - honest, and the reason the uncertainty-aware
optimiser matters.

![ablation](../../figures/fig_ablation.png)

## Architecture

```
            observable hospital data (orders, receipts, open orders, stock - noisy, with gaps) + text alerts
                                                  |
 Agent 0  ORCHESTRATOR  ------ typed messages, decision log, can switch any agent off (ablation) ------
   |
   |-> Agent 1  EARLY WARNING      gradient-boosted trees on rolling signals + alert counts
   |                               -> supplier risk now/14 d, medicine shortage risk 15-60 d
   |-> Agent 2  PIML DIAGNOSIS     paper's physics model (backlog balance + capacity ODE, hybrid loss)
   |                               + alert reader -> cause, severity, duration DISTRIBUTION -> gap scenarios
   |-> Agent 3  PHARMA KNOWLEDGE   approved source / same dosage-form line (tech transfer) / regulatory hold
   |-> Agent 4  SUPPLIER INTEL     dependency graph: shared API maker, shared region, site alerts -> availability
   |-> Agent 5  GLOBAL OPTIMISER   greedy (paper) | MILP | stochastic MILP over the diagnosis scenarios (HiGHS)
   '-> Agent 6  VALIDATOR          independent rule checks -> reject + re-plan (max 3 rounds)
                                                  |
                     recovery plan: who supplies what, when, how much + explanation + audit log
```

Not every agent is an LLM: here every agent is a transparent model or rule set, so results are reproducible and each
agent's contribution is measurable. An LLM can be plugged in at the Reader/explanation step; it is not needed for
the results.

## Dataset - PharmaNet-Disrupt (synthetic digital twin, calibrated)

3,400 independent hospital supply networks x 730 days (API makers -> manufacturers -> hospital): 25,099 medicines
(35 real generic drugs, 6 therapeutic classes, 3 dosage forms), 42,803 supplier links, 32,614 events of 8 types
(quality failure, regulatory action, API shortage, natural disaster, logistics, discontinuation + 2 decoys: demand
surge, planned maintenance), 35,219 shortages, 66,339 text alerts (~15% false). Calibrated to FDA shortage causes,
single-source shares, API geography (India ~50%, China ~32%) and QC release times. Splits: train 2,000 / val 400 /
test 400 + three OOD tests (severe, larger networks, noisier data) of 200 each. Agents only see `*_obs` columns and
alerts; `true_*` and `label_*` columns are ground truth. Details: [`docs/DATASET.md`](../DATASET.md).

The data (~2 GB) is not stored in git; it regenerates **deterministically** in ~4 minutes and is verified by content
hashes:

```bash
python -m mapsc.sim.generate --out data --scale full --workers 8
python mapsc/sim/verify.py check data mapsc/sim/MANIFEST_content.json   # must print "content mismatch 0"
```

## Reproduce everything

```bash
pip install -r requirements.txt
bash run_all.sh          # data -> features -> Exp 2 -> Exp 1 -> Exp 3-5 -> figures (about 2 h on 2 CPU cores)
python -m mapsc.cli --scenario test-00000 --event 0     # watch the agents handle one disruption
```

| Step | Script | What it answers |
|---|---|---|
| Stage 0 + Agent 2 | `experiments/exp2_piml_diagnosis.py` | Does PIML diagnose disruptions better and more physically consistently? |
| Agent 1 | `experiments/exp1_early_warning.py` | Does the Early Warning agent detect earlier / with fewer false alarms than PIML detection? |
| Agent 2 head | `experiments/train_diagnosis.py` | Learned decision-time diagnosis (used only in the selection study) |
| Agents 3-6 + 0 | `experiments/exp345_decisions.py` | Optimiser comparison, pharma knowledge, full ablation, oracle |
| Figures/tables | `experiments/make_figures.py`, `experiments/make_tables.py` | `figures/`, `docs/RESULTS.md` |

Protocol: models are trained on train, thresholds and design choices (e.g. Agent 2's decision-time mode) are chosen on
**validation**, and the test split is run once. Costs are compared on the same window for every method.

## Repository layout

```
mapsc/sim/        simulator + dataset generator (PharmaNet-Disrupt), economics, verification
mapsc/features.py observable rolling features (no hidden columns, no future data)
mapsc/piml.py     PIML disruption-window estimator (paper's formulation, batched in PyTorch)
mapsc/planning.py recovery-planning instances + ground-truth evaluation
mapsc/agents/     early_warning, diagnosis, pharma_knowledge, supplier_intel, optimizer, validator
mapsc/orchestrator.py  Agent 0 (typed messages, decision log, ablation switches)
mapsc/cli.py      run the system on one disruption
experiments/      one script per experiment;  results/  JSON results;  figures/;  docs/
```

## Limitations (stated in the paper)

Synthetic data (calibrated, not real operational data); one hospital buyer per network (no competition for scarce
supply); alternative capacity is the suppliers' declared spare capacity; affected supplier links are assumed identified
at the decision day (root-cause localisation is evaluated separately in the dataset tasks); event rates are higher
than real life by design; the cost weights are assumptions (shortage penalty 6-25x price). The medicine-level
sustained-warning metric is reported for the iid and OOD-severe splits only (the rerun for the other two OOD splits
ran out of memory; their supplier-level metrics are complete).

## Phase 7 (v2): hybrid multi-agent architecture

LangGraph orchestration of specialised agents over the Phase 1-6 components: see docs/v2/PHASE7.md and docs/v2/PHASE7_ARCHITECTURE.md (entry point mapsc/agents_v2/runner.py).
