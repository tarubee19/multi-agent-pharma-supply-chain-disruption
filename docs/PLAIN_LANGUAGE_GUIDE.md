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
| 2 | *Building a realistic flight simulator* | A synthetic world (3,600 supply networks; the first version had 3,400) where suppliers have hidden health that worsens gradually and leaves clues: alerts, inspection results, financial news, storm forecasts. Some failures have no warning, as in real life |
| 3 | *The weather forecast* | Machine-learning models that give each supplier a daily "chance of failure" for the coming weeks |
| 4 | *Imagining the possible futures* | From those chances, generate hundreds of "what could happen" stories: which supplier fails, what kind of failure, how bad, how long, and which medicines run short |
| 5 | *Packing for every weather* | An optimiser that chooses how much safety stock to hold and how to split orders across suppliers so that the plan is good **across all the imagined futures**, not just one |
| 6 | *Re-planning the journey as you drive* | Every week, take in new information, work out what has actually happened (diagnosis), update the futures and re-plan, then carry out the plan in the simulator |
| 7 | *Weather service and emergency team* | Two separate teams. A **watch team** of six specialists (weather, transport, factory operations, regulators, finances, network links) looks for warning signs every week; a forecaster gives the chances from the measured warning signals (the specialists' findings are shown next to those chances as evidence, not fed into them); a writer explains them; a **human** decides what to prepare. An **emergency team** acts only once a disruption is **confirmed** by real evidence, and plans the recovery for the whole network |

## 4. Why two teams of agents?

Each task needs a different kind of intelligence and a different level of trust:

* explaining risk in readable language suits a language model (LLM). In the current system this is an optional,
  safeguarded step that was not used in our experiments. Using an LLM to read messy text alerts is a possible future
  extension: today the specialists are fixed rules;
* estimating probabilities needs calibrated statistics;
* allocating supply needs exact mathematics;
* pharmaceutical rules (only approved suppliers, regulatory holds) must be **never** broken.

So we split the work into two teams, like a weather service and an emergency team.

* **The watch team (before anything goes wrong).**
  * Every week, six specialists look at the same suppliers at the same time, each from its own angle.
  * A **Coordinator** collects what they found. It notes where they disagree, where information is old or missing,
    and where a specialist failed, and asks for one second look if needed.
  * Separately, a forecaster gives the chance of a problem in the next 7, 14, 30 and 60 days, computed from the
    measured warning signals. The specialists' findings do not change these numbers; they are shown next to them as
    evidence.
  * A writer combines both into a short report for a human, who decides whether to prepare (for example, order extra
    stock).
  * The watch team **never** changes orders by itself.
* **The emergency team (after a disruption is confirmed).**
  * It wakes up only when there is real evidence, such as an official notice, two independent news reports, or
    deliveries visibly stopping. A forecast alone is never enough.
  * It then plans how to split orders across the whole network.
  * **Every plan must pass a compliance officer and a safety officer**, and the safety officer signs each approved
    plan with a one-time digital key so that nothing else can slip through.

The specialists are fixed rules, not language models. A language model is kept on a short leash: its intended role
is to rephrase the human-readable report. It never produces numbers: if its text contains a number that is not in the facts, its text is thrown away.
In our experiments no language model was actually used; the reports were written from templates.

## 5. What we have found so far

* **Prediction works, modestly.** At the 7-day horizon, the model achieves an AUPRC of 0.103 compared with a base-rate
  benchmark of 0.009, with an AUROC of 0.731. (AUROC is the chance that a supplier that will fail is ranked above one
  that will not; 0.5 is a coin flip. AUPRC measures how well the rare failures are picked out.) Many failures remain
  hard to predict, especially far ahead. This is honest and expected: some real failures have no warning.
* **Planning for many possible futures clearly helps.** Compared with reacting after the fact, the optimiser that plans
  across scenarios cut total cost by about **8%** and unmet demand for critical medicines by about **4.6%**, with
  statistical confidence. A plan built on only one "expected" future did much worse.
* **Re-planning every week did not reduce total cost further.** It reduced shortages a little, but it also built extra
  stock in calm periods "just in case". We also found that what the plan *expects* to happen and what actually happens
  in the simulator differ substantially. Finding this gap is a useful result: it tells us exactly what to fix next.
* **The agent teams work as designed (in simulation).** A forecast alone never triggers recovery. Unsafe plans are
  blocked. Every decision is recorded with its evidence. A failed specialist does not stop the system.
* **We found why plans and reality differed, and fixed the plan's maths.** The old planner assumed every order
  already placed would arrive, even from a factory that had stopped. With that corrected, and when the planner is told
  the true situation, its predicted shortages match what actually happens (on networks not used while building it).
* **But the final system does not yet beat simpler behaviour.**
  * The recovery plans did not reduce shortages compared with an ordinary buyer.
  * Letting specialists' evidence feed the forecaster did not improve it.
  * Too few disruptions occurred in our end-to-end runs to judge early warning.
  * Following the preparation advice cut shortages by about 2 % but raised cost by about a third.

## 6. What we are *not* claiming yet

We have not yet shown that the agent teams, or a language model, **improve** results. Phase 7 was about
building the system correctly and finding out where it stands. The next phase runs the complete system against alternatives (reactive, rule-based, greedy "cheapest backup", single
forecast planning) on many networks and conditions. Only that will tell us whether the system achieves the research
goal. The data is synthetic (carefully calibrated to public FDA and ASHP shortage statistics), so real-world use would
also need real data and validation with industry partners.

## 7. Why this matters

Drug shortages harm patients and cost health systems billions. Most tools today are reactive and local. This work
combines **early warning**, **network-wide planning under uncertainty**, **continuous adaptation** and **auditable,
rule-respecting AI agents** in one tested system. The goal is a system that a supply-chain team could trust because
every decision can be traced, checked and explained.
