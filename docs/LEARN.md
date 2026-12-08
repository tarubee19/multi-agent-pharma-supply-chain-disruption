# Understanding this project in 15 minutes

> **Historical (v1 baseline).** This guide explains the v1 system. For the final two-workflow architecture see the
> [README](../README.md) and [`PLAIN_LANGUAGE_GUIDE.md`](PLAIN_LANGUAGE_GUIDE.md).

This guide explains the project from zero, in plain words. Read it top to bottom once, and you should be able to
explain the whole paper to anyone.

---

## 1. The problem

A hospital buys each medicine from one to three manufacturers. Those manufacturers buy the active ingredient (the
"API") from ingredient makers, mostly in India and China. Sometimes something breaks upstream: a sterility failure,
an FDA warning letter, an ingredient shortage, a flood, a port closure, or a company that stops making the drug.

The hospital **cannot see inside its suppliers**. It only sees its own orders, the deliveries that arrive, the orders
that are still open, its own stock, and news/FDA notices. Because factories hold finished stock and every batch
waits 1-5 weeks for quality release, a breakdown at the plant only shows up at the hospital **30-40 days later** -
and by then it is often too late to buy elsewhere.

We want a system that

1. **notices early** that a supplier is in trouble (*early warning*),
2. **understands** what is happening: where, what kind, how bad, for how long (*diagnosis*),
3. **decides** where to buy the missing medicine, without making choices that look good for one medicine but
   hurt the others (*global recovery optimisation*), while respecting pharmaceutical rules
   (only qualified manufacturers can make a given medicine).

## 2. The paper we start from (the baseline)

*PIML-Driven Supply Chain Disruption Estimation and Capacity-Sharing Optimization.* Two ideas:

* **PIML (physics-informed machine learning).** Write down the "physics" of a supplier:
  open orders grow when orders arrive faster than deliveries (`db/dt = orders - deliveries`), and deliveries are
  limited by the supplier's capacity (`deliveries = expected x c(t)`), where the capacity `c(t)` drops to a floor
  during a disruption window and recovers afterwards. Fit this model to the observed data -> you get the start,
  end and depth of the disruption, and the estimate always obeys the physics.
* **Greedy outsourcing.** Repeatedly pick the (product, alternative supplier) pair that reduces loss the most,
  give it as much capacity as possible, and repeat.

Its two weaknesses (which our paper attacks): it **estimates a disruption after it is visible**, rather than warning
early, and the **greedy** choice can be globally worse.

## 3. The dataset: PharmaNet-Disrupt (a "digital twin")

Real supplier data is confidential, so we built a simulator of a pharmaceutical supply network and generated
**3,400 independent hospital networks x 2 years of daily data** (about 25,000 medicines, 43,000 supplier links,
32,600 disruption events). It is calibrated to public statistics (FDA shortage causes, the share of single-source
drugs, where API plants are, QC release times).

Why a simulator and not random rows? Because everything is *caused*: an API plant failure -> less API -> less
production -> fewer deliveries -> open orders grow -> stock falls -> shortage. So we know the **true** start, end,
severity and propagation of every disruption (ground truth for scoring), while the agents only get the **noisy
hospital view** (with data gaps) and text alerts (late, sometimes false).

Splits: 2,000 networks to train, 400 to tune (validation), 400 to test, plus three harder test sets (more severe
events, bigger networks, noisier data). Whole networks are held out, so models never see the test networks.

## 4. The agents (what each one does)

| # | Agent | Job | How (not every agent is an LLM!) |
|---|---|---|---|
| 0 | Orchestrator | runs the workflow, passes typed messages, keeps a decision log | deterministic Python workflow |
| 1 | Early Warning | "is this supplier in trouble?" and "will this medicine run short in 15-60 days?" | gradient-boosted trees on signals + alert counts |
| 2 | PIML Diagnosis | when did it start, how deep, how long | PIML model (paper's physics) + alert-reader that conditions duration/severity on the reported cause |
| 3 | Pharma Knowledge | which manufacturer may legally/technically make this medicine, and how long a tech transfer takes | rules: approved source / same dosage-form line / regulatory hold |
| 4 | Supplier Intelligence | will the alternative fail too? (same API maker, same region) | supplier dependency graph + alerts |
| 5 | Global Optimiser | how much to order from whom, week by week | mixed-integer program (MILP); stochastic version plans for several possible durations at once |
| 6 | Validator | check the plan before it is used | independent rule checks; rejects and asks for a re-plan |

The flow: Early Warning raises an alert -> Diagnosis estimates the gap -> Pharma Knowledge lists eligible sources ->
Supplier Intelligence scores their risk -> Optimiser makes the plan -> Validator checks it -> recovery plan +
explanation. Run `python -m mapsc.cli --scenario test-00003 --event 2` to watch the messages for one case.

## 5. How we score it (so the claims are fair)

* Everything is scored against the simulator's **hidden truth**, never against the agents' own estimates.
* Thresholds and design choices are picked on **validation**, then the test set is run once.
* Decisions are compared on the **same cost window** for every method: price premium for emergency buying,
  setup cost of a tech transfer, a shortage penalty (higher for critical medicines), and holding cost.
* We report confidence intervals (paired bootstrap) and an **oracle** (perfect information) to show the headroom.

## 6. The experiments in one line each

1. **Early warning** - does Agent 1 detect earlier and with fewer false alarms than the paper's detection?
2. **PIML diagnosis** - is the physics model more accurate and more physically consistent than a pure data method?
3. **Optimiser** - does the global (stochastic) MILP beat the paper's greedy outsourcing?
4. **Pharma knowledge** - does it stop infeasible orders (e.g. asking an oral-tablet plant for an injectable)?
5. **Ablation** - add the agents one at a time, from the paper's pipeline to the full system; which one helps?

The numbers are in the README and `docs/PAPER_DRAFT.md`.

## 7. Honest lessons (good material for the Discussion section)

* A more **accurate** point estimate of a disruption did not give **better decisions**; planning for several possible
  durations at once (stochastic optimisation) did. Decision value and prediction accuracy are not the same thing.
* PIML is very good at reconstructing a disruption **after** it shows up in the data (the paper's setting), but at
  the moment of an early warning the impact has not reached the hospital yet, so the physics has nothing to fit.
* Most of the cost improvement comes from the optimiser; pharma knowledge mostly prevents infeasible orders, and
  supplier intelligence rarely changes the plan in these small networks. Saying this is part of a credible paper.
* The oracle shows large remaining headroom - mainly from knowing suppliers' true spare capacity and the exact timing
  of the gap. That is the natural future work.
