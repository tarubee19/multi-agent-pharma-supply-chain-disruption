# Research progress update: final multi-agent architecture (Phase 7)

**Scope of the evidence.**

* All results come from **simulation**: synthetic pharmaceutical networks (PharmaNet-Disrupt) and a physics
  simulator.
* No real data and no real-world APIs were used.
* **No LLM was invoked** in the reported experiments.
* Human decisions were simulated by seeded rules.

Full report: [`v2/PHASE7R_REPORT.md`](v2/PHASE7R_REPORT.md). Diagrams:
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## 1. Research objective

Can pharmaceutical supply disruptions be anticipated early enough, and decisions be coordinated across the whole
network, to reduce their impact, instead of reacting late with locally attractive but globally poor decisions?

## 2. Final architecture

The system separates **prediction** from **recovery**:

* **Workflow A: before disruption (weekly).**
  1. Six specialist agents investigate risk **concurrently** in one LangGraph step (threads): weather, logistics,
     supplier operations, regulatory, financial and network dependencies.
  2. A Coordinator aggregates their findings. It records failed or timed-out agents and stale, missing and
     contradictory evidence, and runs at most one follow-up round.
  3. **Disruption probabilities (7/14/30/60 days) and their uncertainty intervals come only from the validated
     Phase 3 model**, computed from as-of features. The specialist findings are a separate evidence path: they
     inform the reports and recommendations, not the probabilities.
  4. The system writes per-supplier risk reports and a network summary from templates. A guarded LLM rewrite of the
     narrative is implemented (any number not in the facts makes it fall back to the template), but it was not
     invoked in the experiments. The specialists are deterministic rules, not LLMs.
  5. Recommendations go to a human (simulated here). The ledger records recommended, accepted, rejected, completed,
     failed and expired actions separately. Only completed actions that the simulator can execute change the
     network.
* **Workflow B: after a confirmed disruption.**
  1. Recovery starts only on **observable** evidence: an authoritative report, two independent reports, or an
     observed line stop.
  2. A network-wide recovery linear programme plans from the latest observed state. It reuses the Phase 5 cost model
     with ten documented physical constraints: outstanding orders split into in-transit and capacity-limited
     backlog, buyer ordering rule, surge ramp-up, transit time, residual-duration branches, QC/batch lag, shared API
     capacity, terminal stock, a late-shortage tie-break, and capacity-bounded order shares.
  3. The plan passes deterministic compliance, per-week safety checks and a signed single-use authorisation.
  4. It is executed week by week through the simulator's two buyer levers: how orders are split across suppliers,
     and the stock level.

## 3. What was tested

* **Test suite.** 22 tests for this architecture; full suite **137 passed, 0 failed**.
* **Earlier phases unchanged.** Phases 1–6 and the first Phase 7 version are unchanged, verified by git diff and a
  regression test. The recorded final run of the full suite gave 137 passed.

| Property | Evidence |
|---|---|
| Prediction cannot trigger recovery | Test with 99 % predicted risk everywhere; 0 recovery actions before observable confirmation in 36 end-to-end runs |
| Agents run concurrently and degrade safely | All six overlapped in 99.7 % of cycles; injected failures and timeouts are recorded and forecasting continues |
| As-of discipline | Perturbing all future records leaves predictions and findings unchanged |
| LLM cannot alter numbers | A mock LLM claiming "95 %" is rejected; probabilities unchanged |
| Safety mechanisms | Tampered, forged or reused authorisations are refused; a share increase at a site under regulatory hold is rejected |

## 4. Key findings

| Finding | Detail |
|---|---|
| Plan–execution inconsistency diagnosed and corrected under true conditions | Root cause: the earlier optimiser treated all outstanding orders as certain to arrive, even from a stopped supplier. On test networks 30–59 (39 cases, not used in the final architecture's development), executed ÷ planned shortage moved from 16.8× to **1.41×** with realistic inputs, and from 5.5× to **0.99×** under true conditions (weighted error 0.13, correlation 0.99) |
| Specialist evidence fusion did **not** improve forecasting | The validation-selected fusion model was not significantly better than Phase 3 on test at any horizon, so the runtime keeps Phase 3. Only feature re-grouping and two additional sources were tested, not coordination. Specialists alone were worse |
| Early warning **not validated** | Warnings counted only within 60 days before a true onset. Of 9 onsets in the 12 cases: 3 warned (10–55 days ahead), 2 ambiguous, 4 missed. 6 of 8 confirmed disruptions were already active at the start. 13 % of warnings were followed by an onset within 60 days |
| Recovery did **not** reduce shortages versus the default buyer | Test networks 30–59: +0.3 % (realistic inputs), −0.4 % (true conditions). 12 workflow cases: −0.8 % |
| Preparedness: small shortage reduction at high cost | Accepting recommendations: −2.3 % unmet demand at **+34–35 % cost** on 12 cases, mostly one network's surge charges |

## 5. Limitations

* **Simulated data only.** No LLM invoked; human decisions simulated.
* **Small samples:** 12 workflow cases, 39 recovery-consistency cases.
* **Development history.** Several recovery corrections were developed by inspecting cases from test networks 0–29,
  so results on those networks are not clean held-out estimates. No model or parameter was selected on test data.
  Networks 30–59 were not used in this development, but they were part of the earlier Phase 5 evaluation (different
  method).
* **Remaining realistic-input gap (1.41×).** It comes from the diagnosis and forecast inputs; their individual shares
  are not measured.
* **Preparedness gateway is weaker than recovery:** no signed authorisation and no capacity check. Not
  production-ready.
* **Open questions:**
  * whether recovery is limited by physical capacity or by the model and levers;
  * whether risk reports help real decision-makers.

## 6. Next steps (Phase 8)

* Feed Coordinator findings into forecasting and test whether coordination itself adds predictive value.
* Run a large-scale early-warning evaluation (many onsets; precision and lead time).
* Run a recovery headroom test (perfect-information physical oracle) and per-correction ablations.
* Develop cost-aware preparedness thresholds chosen on validation, and give preparedness the full compliance and
  authorisation path.
* Run with a real LLM and evaluate report usefulness with practitioners.
* Run a complete-system comparison against reactive, greedy/local and optimisation-only baselines on more networks,
  including the out-of-distribution splits.
