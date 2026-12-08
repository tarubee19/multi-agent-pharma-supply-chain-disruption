# A plain-language guide to this research

This guide is for readers who are not specialists in machine learning or optimisation. It explains what we are
building, why, and what we have found so far, with everyday analogies. Technical details are in the other documents.

## 1. The everyday picture

Think of a hospital pharmacy that needs a steady supply of 30–40 medicines. Each medicine is made by one or more
factories, and each factory needs an **active ingredient (API)** from an ingredient maker, often in India or China.

Things go wrong upstream all the time:

* a factory fails a quality inspection and stops production;
* a regulator orders a site to halt;
* an ingredient maker runs short;
* a storm or a port closure blocks shipments;
* a company in financial trouble discontinues a product.

Usually the pharmacy finds out **when deliveries stop**. By then, stock is running out and the only options are
expensive or unavailable.

## 2. The two questions we ask

**Question 1: can we see it coming?**
Like a doctor who notices warning signs before a patient collapses, can we notice a supplier "getting sick" (quality
deviations, financial stress, inspection findings, regional storms) and estimate the chance it will fail in the next
week, month or two months?

**Question 2: can we respond sensibly for the whole system?**
When a supplier is at risk, the obvious move is to switch to the cheapest backup. But that backup may be small, and
other medicines may already depend on it. It is like moving all traffic from a closed motorway onto one side road: the
side road jams. We want a plan that looks at **every medicine, every supplier and every shared factory together**, and
that stays good across many possible futures, not just the most likely one.

## 3. How we built it, step by step (the phases)

We built the system in layers, each tested before the next was added.

| Phase | Analogy | What it really is |
|---|---|---|
| v1 | *Checking the old map* | We reproduced a published method (PIML) and found that it mostly **detects** problems after they start, rather than predicting them |
| 1 | *Deciding what counts as a correct forecast* | A precise, cheat-proof definition of "this supplier will be disrupted within 7/14/30/60 days" |
| 2 | *Building a realistic flight simulator* | A synthetic world (3,400 supply networks) where suppliers have hidden health that worsens gradually and leaves clues: alerts, inspection results, financial news, storm forecasts. Some failures have no warning, as in real life |
| 3 | *The weather forecast* | Machine-learning models that give each supplier a daily "chance of failure" for the coming weeks |
| 4 | *Imagining the possible futures* | From those chances, generate hundreds of "what could happen" stories: which supplier fails, what kind of failure, how bad, how long, and which medicines run short |
| 5 | *Packing for every weather* | An optimiser that chooses how much safety stock to hold and how to split orders across suppliers so that the plan is good **across all the imagined futures**, not just one |
| 6 | *Re-planning the journey as you drive* | Every week, take in new information, work out what has actually happened (diagnosis), update the futures and re-plan, then carry out the plan in the simulator |
| 7 | *A team with a manager* | Nine specialised "agents" (a manager, a news reader, a doctor, a forecaster, a scenario planner, a planner, a compliance officer, a safety officer and an auditor) who coordinate the steps above |

## 4. Why a team of agents?

Each task needs a different kind of intelligence and a different level of trust:

* reading messy text alerts suits a language model (LLM);
* estimating probabilities needs calibrated statistics;
* allocating supply needs exact mathematics;
* pharmaceutical rules (only approved suppliers, regulatory holds) must be **never** broken.

So we split the work. A **Coordinator** looks at what has changed each week and calls only the specialists that are
needed. A quiet week ends quickly. A warning letter triggers a risk re-check. A confirmed disruption triggers
diagnosis, new scenarios and a new plan. **Every plan must pass a compliance officer and a safety officer** before it
can be executed, and the safety officer signs each approved plan with a one-time digital key so that nothing else can
slip through.

The language model is deliberately kept on a short leash. It may interpret text and choose which specialist to call
next, from an approved list. It never produces numbers, never touches the optimiser, and never executes anything. If
the LLM fails or gives nonsense, the system falls back to fixed rules automatically. We tested this.

## 5. What we have found so far

* **Prediction works, modestly.** The forecasting models rank risky suppliers much better than chance (about 11 times
  better than knowing only typical failure rates at the 7-day horizon), but many failures remain hard to predict,
  especially far ahead. This is honest and expected: some real failures have no warning.
* **Planning for many possible futures clearly helps.** Compared with reacting after the fact, the optimiser that plans
  across scenarios cut total cost by about **8%** and unmet demand for critical medicines by about **4.6%**, with
  statistical confidence. A plan built on only one "expected" future did much worse.
* **Re-planning every week did not reduce total cost further.** It reduced shortages a little, but it also built extra
  stock in calm periods "just in case". We also found that what the plan *expects* to happen and what actually happens
  in the simulator differ substantially. Finding this gap is a useful result: it tells us exactly what to fix next.
* **The agent team works.** It reproduces the earlier pipeline exactly when run in fixed mode, reacts to new evidence
  when run dynamically, blocks unsafe plans, records every decision, and survives an LLM failure.

## 6. What we are *not* claiming yet

We have not yet shown that the agent team, or the LLM, **improves** results. Phase 7 was about building it correctly.
The next phase runs the complete system against alternatives (reactive, rule-based, greedy "cheapest backup", single
forecast planning) on many networks and conditions. Only that will tell us whether the system achieves the research
goal. The data is synthetic (carefully calibrated to public FDA and ASHP shortage statistics), so real-world use would
also need real data and validation with industry partners.

## 7. Why this matters

Drug shortages harm patients and cost health systems billions. Most tools today are reactive and local. This work
combines **early warning**, **network-wide planning under uncertainty**, **continuous adaptation** and **auditable,
rule-respecting AI agents** in one tested system. The goal is a system that a supply-chain team could trust because
every decision can be traced, checked and explained.
