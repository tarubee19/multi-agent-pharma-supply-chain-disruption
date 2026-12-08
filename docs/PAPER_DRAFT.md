# A Physics-Informed Multi-Agent Framework for Early Disruption Warning and Uncertainty-Aware Recovery in Pharmaceutical Supply Chains

> **Historical (v1 paper draft).** Written for the v1 study. Its early-warning claims were superseded by the audit
> ([`v2/AUDIT.md`](v2/AUDIT.md)), which showed v1 detected disruptions after onset. It does not describe the final
> architecture ([README](../README.md)).

*Draft. Numbers come from `docs/RESULTS.md` (generated from `results/*.json`). `[cite]` marks where references must be
added; do not submit with placeholders.*

## Abstract

Drug shortages are frequently caused by upstream manufacturing, quality, regulatory and ingredient disruptions that
the buying organisation cannot observe directly. A recent physics-informed machine learning (PIML) approach estimates
an upstream disruption window from transaction signals and allocates outsourcing greedily. We extend this to a
multi-agent system in which an early-warning agent, a PIML diagnosis agent, a pharmaceutical-knowledge agent, a
supplier-intelligence agent, a global optimisation agent and an independent validator cooperate through typed
messages under an orchestrator. We build PharmaNet-Disrupt, a calibrated synthetic pharmaceutical supply network with
3,400 networks, 32,614 disruption events and ground truth for every disruption. On 1,235 held-out disruptions, the full
system reduces disruption cost by 14.7% relative to the PIML + greedy pipeline (95% CI 11.0-19.0%), doubles the
service level on the supply gap (22% to 42%) and reduces critical-medicine shortfall from 0.97 to 0.73 of the
no-action level, against a perfect-information bound of 32%. Supplier disruptions are detected with AUROC 0.81 versus
0.68, a 7-day shorter median delay and half the false alarms. Ablations show that most of the decision gain comes from
optimising over the diagnosis agent's duration scenarios rather than from a more accurate point forecast, and that
pharmaceutical eligibility knowledge reduces infeasible orders five-fold.

## 1. Introduction

* Pharmaceutical shortages: causes (manufacturing/quality ~60%, regulatory, API concentration in India/China,
  discontinuation) [cite FDA 2019 report, ASHP, USP Medicine Supply Map].
* The visibility problem: buyers see only orders, deliveries, open orders and stock; plant failures reach them 30-40
  days later through finished-goods stock and batch release.
* The PIML baseline [cite paper]: physics-consistent estimation of a disruption window; greedy capacity-sharing.
  Two gaps: (i) it is a retrospective estimator, not an early warning; (ii) greedy allocation is myopic and ignores
  pharma eligibility, correlated supplier risk and uncertainty in the disruption duration.
* Contributions:
  1. A multi-agent architecture that keeps PIML and mathematical optimisation as the scientific engines and uses agents
     for coordination, with each agent independently switchable for ablation.
  2. PharmaNet-Disrupt: a calibrated, causal pharmaceutical supply-network digital twin with hidden ground truth,
     OOD splits and six benchmark tasks.
  3. An end-to-end evaluation on hidden truth with paired confidence intervals, an oracle bound and a validation-only
     selection protocol.
  4. Findings: earlier, more reliable detection; physics-consistent diagnosis; uncertainty-aware planning, not point
     accuracy, drives decision quality; pharma knowledge is mainly a feasibility safeguard.

## 2. Related work

PIML for operations [cite]; disruption prediction and supply-chain risk early warning [cite]; pharmaceutical supply
resilience and shortages [cite]; outsourcing/capacity sharing and stochastic programming [cite]; multi-agent systems
in supply chains and LLM-agent orchestration [cite].

## 3. Problem formulation

Network: API makers -> finished-dose manufacturers -> hospital buyer. For supplier link *i*:
backlog balance `db_i/dt = lambda_i(t) - r_i(t)`, capacity-limited receipts `r_i(t) = R_i(t) c_i(t)`, capacity dynamics
`dc/dt = -theta_d a(t)(c - c_floor) + theta_u (1 - a(t))(1 - c)` with a differentiable disruption window
`a(t) = sigma((t - t_s)/s) sigma((t_e - t)/s)`.

Recovery planning at decision day `t_d` over weekly periods `w`: choose `x_{p,m,w} >= 0` (units of medicine *p* from
site *m*) and `y_{p,m} in {0,1}` (technology transfer) to minimise
`sum price_{pm} a_{pm} x + sum F_{pm} y + E_k[ sum (pen_p + price_p) u_{p,w,k} + h_p inv_{p,w,k} ]`
s.t. stock flow `inv_{p,w,k} = inv_{p,w-1,k} + sum_m a_{pm} x_{p,m,w} - g_{p,w,k} + u_{p,w,k}`, shared site capacity
`sum_p x_{p,m,w} <= 7 S_m`, lead times `x_{p,m,w} = 0` for `w < L_{pm}` (transit + QC release + qualification), eligibility
`x_{p,m,.} = 0` if *m* is not qualified for *p*, and `x <= M y`. `g_k` are the gap scenarios from the diagnosis agent,
`a_{pm}` the availability from the supplier-intelligence agent.

## 4. Method: the agents

Table: Agent 0 Orchestrator, 1 Early Warning, 2 PIML Diagnosis (+ alert reader), 3 Pharma Knowledge, 4 Supplier
Intelligence, 5 Global Optimiser (greedy / MILP / stochastic MILP, HiGHS), 6 Validator. Message flow and fall-backs as
in the README. Describe each agent's inputs/outputs and why it is (not) an LLM.

## 5. Synthetic digital twin: PharmaNet-Disrupt

Generation mechanism, event catalogue and calibration (see `docs/DATASET.md`), observation layer (noise, gaps, delayed
and false alerts), labels, splits (whole networks held out; OOD severe / network / noise), economics (price by dosage
form and region, emergency premium, shortage penalty 6x/25x, holding 20%/yr, tech-transfer setup cost).

## 6. Experimental design

* Exp 1 early warning: rule, PIML residual (paper), LR, RF, GBT, GRU, Early Warning agent; thresholds at 5% false-alarm
  rate on validation; AUROC, PR-AUC, recall, detection delay, false alarms per supplier-year; medicine-level sustained
  warning 15-60 days ahead.
* Exp 2 PIML: retrospective episodes (330-day window containing one capacity event), onset/duration/severity error and
  physical consistency rate vs a data-driven change-point method; lag calibration on validation.
* Exp 3-5 decisions: 1,235 test disruptions; decision day = first alarm of the detecting agent; cost on a common window
  from 14 days before onset; paired bootstrap CI vs the paper pipeline; oracle with perfect information.
* Selection protocol: Agent 2's decision-time mode (prior / learned / PIML / oracle) chosen on validation only.

## 7. Results

Insert Tables 1-5 from `docs/RESULTS.md` and Figures `figures/fig_early_warning.png`, `fig_piml_diagnosis.png`,
`fig_ablation.png`. Key statements:
* Detection: AUROC 0.81 vs 0.68; median delay 19 vs 26 days; false alarms 1.06 vs 1.98 per supplier-year; gains hold on
  the OOD network and noise splits; on the severe split both detect almost immediately.
* Diagnosis (retrospective): median onset error 13 vs 61 days; physical consistency 0.83 vs 0.45.
* Decisions: full system -14.7% cost vs paper [11.0, 19.0]; service 22% -> 42%; critical shortfall 0.97 -> 0.73.
* Optimiser: stochastic MILP 16.6% cost removed vs greedy 9.7% and deterministic MILP 8.6% (all other agents on).
* Pharma knowledge: infeasible orders 11.0% -> 2.2%; +6.5 points vs approved-only sourcing.

## 8. Discussion

* Accuracy is not decision value: the learned diagnosis head is more accurate (duration MAE 75 vs 102 days) and even the
  true severity/duration point estimate does not beat planning over the cause-conditioned duration distribution.
* PIML excels retrospectively but has little to fit at early-warning time because the impact has not reached receipts.
* Early warning adds only ~1 point of cost because replacement lead times (3-10 weeks) dominate; its value grows if
  pre-emptive actions (safety-stock building) are allowed - future work.
* A multi-agent decomposition does not create value by itself: the gains come from specific components, which the
  architecture makes separately testable and auditable (decision log, validator vetoes).
* Gap to the oracle (32%): mostly knowledge of suppliers' true spare/surge capacity and exact gap timing.

## 9. Limitations and threats to validity

Synthetic data; single buyer; declared spare capacity; affected links assumed identified at decision time; boosted
event rates; assumed cost weights (sensitivity analysis to add); medicine-level sustained-warning metrics for two OOD
splits missing; no LLM agent evaluated.

## 10. Conclusion

Summary of contributions and numbers; future work: real-data validation with FDA/ASHP records, rolling-horizon (MPC)
re-planning, pre-emptive buffering, multiple competing buyers, LLM-based alert reading.
