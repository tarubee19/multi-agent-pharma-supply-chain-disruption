# Technical progress update: Phase 7R (two-workflow architecture)

All results are from **simulation**: synthetic pharmaceutical networks and a physics simulator. No real data, no
real-world APIs and no LLM were used in the reported experiments, and human decisions were simulated by seeded rules.
Full report: `docs/v2/PHASE7R_REPORT.md`.

## 1. Implemented architecture and tested functionality

The system is split into two workflows:

* **A. Before disruption (weekly)**
  * Six specialist agents investigate risk **concurrently** in one LangGraph step: weather, logistics, supplier
    operations, regulatory, financial and network dependencies. They run as threads.
  * A Coordinator aggregates their findings. It records failed or timed-out agents and stale, missing and
    contradictory evidence, and runs at most one follow-up round.
  * **Disruption probabilities (7/14/30/60 days) and their uncertainty intervals come only from the validated
    Phase 3 model.**
  * Per-supplier risk reports and a network summary are generated from templates. An optional LLM may rewrite the
    narrative, but any number not in the facts makes it fall back to the template.
  * Recommendations go to a human (simulated here). The ledger records recommended, accepted, rejected, completed,
    failed and expired actions separately. Only completed actions that the simulator can execute change the network.
* **B. After a confirmed disruption**
  * Recovery starts only on **observable** evidence: an authoritative report, two independent reports, or an
    observed line stop.
  * A network-wide recovery optimiser plans from the latest observed state. It reuses the Phase 5 cost model with
    ten documented physical corrections.
  * The plan passes deterministic compliance, per-week safety checks and a signed single-use authorisation, and is
    then executed week by week through the simulator's two buyer levers: how orders are split across suppliers, and
    the stock level.

**Tests:** 22 new; full suite **137 passed, 0 failed**. Phases 1–6 and the original Phase 7 are unchanged (verified
by git diff and a regression test).

## 2. Results demonstrated in simulation

| Result | Evidence |
|---|---|
| Prediction cannot trigger recovery | Test with 99 % predicted risk everywhere; 0 recovery actions before observable confirmation in 36 end-to-end runs |
| Old plan–execution gap found and largely corrected | Root cause: the old optimiser treated all outstanding orders as certain to arrive, even from a stopped supplier. On **fresh** test networks never used in development, executed ÷ planned shortage fell from 16.8× (old) to **1.41×** with realistic inputs, and from 5.5× to **0.99×** under true conditions (weighted error 0.13, correlation 0.99) |
| Agents run concurrently and degrade safely | All six overlapped in 99.7 % of 936 cycles; injected failures and timeouts are recorded and forecasting continues |
| Safety mechanisms hold | Tampered, forged or reused authorisations are refused; a share increase at a site under regulatory hold is rejected (tests) |

## 3. Negative or inconclusive findings

| Finding | Detail |
|---|---|
| Specialist evidence fusion did **not** improve forecasting | On held-out test data the validation-selected fusion model was not significantly better than Phase 3 at any horizon, so the runtime keeps Phase 3. The experiment tested re-grouping of features, not coordination: coordinator outputs never fed the probabilities. Specialists alone were worse |
| Early warning **not validated** | Counting warnings only within 60 days before a true onset: of 9 onsets in the 12 cases, 3 were warned (10–55 days ahead), 2 ambiguous and 4 missed. 6 of 8 confirmed disruptions were already active at the start. Only 13 % of warnings were followed by an onset within 60 days. The sample is too small for a claim. An earlier "1 of 8, 161 days" figure was wrong and is withdrawn |
| Recovery did **not** reduce shortages versus the default buyer | Fresh networks: −0.4 % (true conditions), +0.3 % (realistic); 12 workflow cases: −0.8 % |
| Preparedness: small shortage reduction at high cost | Accepting recommendations: −2.3 % unmet demand, **+35 % cost** on 12 cases (mostly one network's surge charges) |

## 4. Hypotheses that remain unverified

* **Why recovery equals the default buyer.** Under true conditions the optimiser's best plan predicts about the
  shortage the default buyer achieves. Whether no better allocation exists (capacity limits) or the model and
  levers are too limited has not been tested.
* **Remaining plan–execution error.** Suspected sources are batch-release timing, the simulator's surge trigger, API
  allocation and buyer hoarding. With realistic inputs, the error comes from diagnosis and forecast inputs; their
  individual shares are not measured.
* **Why the additional data did not help.** The hypothesised reason is that the buyer's own receipt data reacts
  only after onset.
* **Whether risk reports and specialist findings help human decisions.** This has not been measured.

## 5. Transparency notes

* **Test-set development history.** Several recovery corrections were developed by inspecting development test
  cases (networks 0–29). The full history is in report §7. No model or parameter was selected on test data. The
  fresh networks 30–59 give the clean estimate.
* **Preparedness gate.** Preparedness actions pass a simpler deterministic gate than recovery, with no signed
  authorisation and no capacity check. They are simulated and not production-ready.

## 6. Future research (Phase 8)

* Feed coordinator findings into forecasting and test whether coordination itself adds predictive value.
* Run a larger early-warning evaluation (many onsets; precision and lead time).
* Test whether recovery limits are physical capacity or optimiser and lever limits (e.g. a perfect-information
  physical oracle).
* Run per-correction ablations.
* Develop cost-aware preparedness thresholds chosen on validation.
* Give preparedness the full compliance and authorisation path.
* Run with a real LLM, and evaluate report usefulness with users.
