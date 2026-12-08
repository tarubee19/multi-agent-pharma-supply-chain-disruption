# Phase 7R report: proactive risk intelligence + human preparedness + confirmed-disruption recovery

Design: [`PHASE7R_DESIGN.md`](PHASE7R_DESIGN.md) (written before the code; §5 records the gap diagnosis, §10 the final
audit addendum). Code: `mapsc/agents_v2/` (new modules in §4). Tests: `tests/test_v7r.py`. Experiments:
`experiments/v7r_workflows.py`, `v7r_gap.py`, `v7r_fusion.py`, each with a report script. Results: `results/v7r/`.

This version supersedes the draft of commit `acc7251` (tag `v2-phase7r-draft`). That draft used the fusion model at
runtime, reported an invalid early-warning metric, and contained claims the final audit found unsupported (§9).

**All evidence is simulated.** It comes from the PharmaNet-Disrupt v2 synthetic networks and the v1 physics
simulator. No real supplier, regulatory, weather, logistics or ERP data was used, and no real-world API was called.
**No LLM was used in any reported experiment**: reports were generated from templates. The LLM narrative path,
including its number guard, is exercised only in a unit test with a deterministic mock. Human decisions are
**simulated** with seeded rules.

## 1. Summary

**Implemented and tested** (code + 22 Phase 7R tests; full suite 137 passed):

* Six specialist agents run **concurrently** in one LangGraph step (fan-out / fan-in; threads, not separate processes).
  A Coordinator aggregates their findings and handles failed, timed-out, stale, missing and contradictory evidence,
  with one bounded follow-up round.
* **Phase 3 is the only source of disruption probabilities and intervals** at runtime.
* Risk reports (per supplier + network summary) copy the numbers. An optional LLM narrative is rejected if it contains
  any number not in the facts.
* The preparedness ledger separates recommended, accepted, rejected, completed, failed and expired actions. Only
  completed, simulator-executable actions change the network.
* **Workflow A has no planning or execution node.** Recovery (Workflow B) starts only from observable confirmation.
  It runs a network-wide recovery LP from the latest observed state, then compliance, safety, signed single-use
  authorisation, and week-by-week execution through the simulator's own levers.

**Demonstrated in simulation:**

* The two workflows are separated: 0 recovery actions before an observable confirmation in 36 runs. A forecaster stub
  at 99 % risk never started recovery (test).
* The old optimiser's systematic optimism is removed. On **fresh** test networks 30–59 (never used in Phase 7R
  development), executed unmet demand was 16.8× (realistic) / 5.5× (controlled) the old plan's figure, and 1.41× /
  **0.99×** the new plan's figure. The controlled 8-week weighted error is 0.13 and the case correlation 0.99.

**Negative or inconclusive:**

* **Fusion of specialist evidence did not significantly improve on Phase 3** at any horizon (§6.1).
* **Early warning was not validated** (§6.3). Of 9 true onsets inside the windows, 3 were warned 10–55 days ahead,
  2 were ambiguous and 4 were missed. Of 8 confirmed disruptions, 6 were already active when the window started.
  Only 13 % of warnings were followed by an onset within 60 days.
* **Recovery decisions did not reduce shortages versus the default buyer.** The change ranged from −0.4 % to +0.3 %
  on fresh networks and was about 0 % in the workflow runs.
* **Accepting preparedness recommendations cut unmet demand by 2.3 %, but cost +35 %** on 12 cases. Most of the cost
  came from one network's surge charges.

**Unverified hypotheses:**

* why recovery matches the default buyer (§7);
* the sources of the remaining plan–execution error (§7);
* why the additional information did not help forecasting (§6.1);
* whether specialist findings help human decisions (not measured).

## 2. Architecture (final)

See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §0 for the diagram and agent tables.

**Workflow A (every week):**

1. Intake: complete due human actions and build the as-of feature table.
2. **Concurrent** investigation by six specialists (`graph_v7r.build_proactive_graph`: `dispatch` → `Send` →
   `aggregate`).
3. Coordinator aggregation (`specialists.aggregate`). Follow-ups are triggered by specialist flags with
   contradictory, stale or failed evidence; the model probability is not an input to this decision.
4. Forecast: the Phase 3 `RiskForecaster` probabilities and reliability-bin intervals (`graph_v7r.forecast`;
   `V7RConfig.use_fusion=False`).
5. Preparedness recommendations, risk reports (template), then the human decision (simulated).

**Workflow B (only after confirmation):**

1. Confirmation (`confirmation.ConfirmationAgent`, observable evidence only).
2. State and diagnosis of confirmed events (Phase 6).
3. Recovery LP (`recovery_lp.plan`).
4. Compliance (Phase 7 rules applied to every week), then safety (`RecoverySafetyAgent.validate_recovery`, per
   week), then signed authorisation, then the gateway (`RecoveryGateway.commit_recovery`).
5. `RecoveryPolicy`: week-by-week order split and stock level.
6. Audit.

## 3. What was reused (unchanged)

| Component | Role in Phase 7R |
|---|---|
| Phase 1 labels and horizons | fusion experiment targets |
| Phase 2 dataset and as-of filters (`observable_tables`) | all agent inputs; no data regenerated |
| Phase 3 `build_features`, `RiskForecaster` (+ intervals) | the runtime probability source; cached feature tables for the fusion experiment |
| Phase 4 generator | kept for Phase 7 baselines; not used for recovery |
| Phase 5 cost model, availability physics, regulatory holds | recovery LP objective and capacity paths |
| Phase 6 `build_state`, `diagnose`, `make_pdata`, `World`, reject adapter | latest state and diagnosis in Workflow B |
| Phase 7 `ComplianceAgent`, `SafetyAgent.authorise`, `ExecutionGateway.commit`, messages, `RunContext` | Workflow B compliance, authorisation and gateway; message infrastructure |

## 4. Files and modifications

**New code (all in `mapsc/agents_v2/`):**

| File | Purpose |
|---|---|
| `specialists.py` | agents, registry, aggregation |
| `fusion.py` | exploratory; not used at runtime |
| `risk_assessment_agent.py` | risk reports and number guard |
| `preparedness.py` | recommendations, ledger, preparedness gateway |
| `confirmation.py` | observable-only confirmation |
| `recovery_lp.py` | recovery LP |
| `recovery_exec.py` | week-by-week execution policy |
| `recovery_agent.py` | recovery planning, per-week safety, recovery gateway |
| `graph_v7r.py` | Workflow A and B graphs, `V7RRunner` |

**Tests:** `tests/test_v7r.py` (22).

**Experiments:** `experiments/v7r_workflows.py`, `v7r_workflows_report.py`, `v7r_gap.py`, `v7r_gap_report.py`,
`v7r_fusion.py`.

**Changed (additive):** `messages.py` (new types), `config.py` (`V7RConfig`), `requirements.txt` (joblib,
lightgbm), docs.

**Unchanged:** `mapsc/sim`, `sim2`, `forecast`, `prescribe`, `closedloop`, v1 `agents`, the Phase 7 graph, runner,
agents, `tools.py` and `state.py`, and `results/v2`. Verified by `git diff v2-phase7 HEAD` and a regression test.

**Recovery LP corrections:**

| Fix | Correction |
|---|---|
| C1 | Outstanding orders = in transit + supplier backlog; the backlog ships only through capacity |
| C2 | The buyer's ordering rule as constraints (`S_base ≤ IP ≤ max(3·S_base, IP0)`, lower bound only for products with an active line) |
| C3 | Surge capacity ramp |
| C4 | Transit-time arrivals |
| C5 | Confirmed events × residual-duration branches only |
| C6 | Shortage timing tie-break |
| C7 | Production / QC-release lag for extra output |
| C8 | Shared API-maker capacity |
| C9 | Terminal safety stock |
| C10 | Order shares respect the Phase 7 capacity safety rule |

## 5. Tests

* `python -m pytest -q tests`: **137 passed, 0 failed** (115 earlier + 22 Phase 7R; final run in §10).
* Phase 7R tests cover:
  * concurrency;
  * collection of findings;
  * failure and timeout recording;
  * contradictions and bounded follow-up;
  * stale and missing evidence;
  * timestamps and provenance;
  * invariance to future information;
  * **Phase 3 as the only probability source**;
  * the LLM guard (mock);
  * reports and summary;
  * ledger separation;
  * reproducible seeds;
  * prediction cannot start recovery;
  * confirmation rules;
  * hidden columns ignored;
  * latest-state recovery;
  * confirmed preparedness enters the physical state;
  * tamper, forged and reused authorisations;
  * held-site compliance;
  * controlled plan–execution consistency (2 cases);
  * Phase 1–7 code unchanged.

## 6. Experiments

### 6.1 Fusion vs Phase 3: exploratory, negative (`v7r_fusion.py`, `results/v7r/fusion/`)

**Protocol:**

* experts (one logistic regression per specialist group and horizon) fitted on **train**;
* meta-models fitted on **validation** with 2-fold network cross-fitting, and the variant **selected** on
  validation log loss;
* the **test** set used once.
* Bootstrap: paired network-cluster, **B = 1000 for log loss and Brier, B = 200 for AUROC and AUPRC**.
* Two earlier runs were stopped during the bootstrap step only. Training and selection are deterministic and did not
  change.

| H | Phase 3 log loss / AUPRC | Validation-selected variant | Its log loss / AUPRC | Δ log loss [95 % CI] |
|---|---|---|---|---|
| 7 | 0.03706 / 0.1034 | Phase 3 + reorganised + additional | 0.03707 / 0.1042 | [−0.00005, +0.00007] |
| 14 | 0.06678 / 0.1030 | same | 0.06674 / 0.1047 | [−0.00014, +0.00005] |
| 30 | 0.12437 / 0.1286 | same | 0.12418 / 0.1309 | [−0.00041, +0.00002] |
| 60 | 0.21208 / 0.1820 | Phase 3 | — | — |

* **Specialist experts alone** were significantly worse (e.g. H = 30: Δ log loss [+0.00035, +0.00134]).
* **Phase 3 + reorganised experts** (not selected on validation) was marginally better at H = 30 (Δ log loss
  [−0.00047, −0.00005]).
* **Phase 3 + additional information** was indistinguishable from Phase 3.

Full table: `results/v7r/fusion/test_table.csv`.

**Why no improvement** (evidence vs hypothesis):

1. *Verified.* The reorganised experts use **only** columns Phase 3 already uses. This is asserted in
   `v7r_fusion.py`: every Phase 3 column belongs to exactly one group. Stacking can only re-weight that information.
   The meta-model gives Phase 3 the dominant weight (0.68–0.85 on the logit scale) and the experts small weights
   (`metrics.json`, `meta_coef`).
2. *Verified.* What was tested is **re-grouping of features**, not coordination. The Coordinator's contradiction and
   follow-up outputs never feed the probabilities. "Specialist coordination improves prediction" was therefore
   **not tested**.
3. *Hypothesis, not verified.* The buyer's own ledger reacts mainly after onset, which the forecasting risk set
   excludes (consistent with the v1 audit, `AUDIT.md` §1.5). Partner, sister and region evidence may already be
   partly captured by Phase 3's region, trade-risk and network features. The additional experts receive negative
   meta-weights.

**Decision:** the final runtime uses Phase 3 only. The fusion code and model files are kept as documented exploratory
research.

### 6.2 Plan–execution consistency of recovery decisions (`v7r_gap.py`, `results/v7r/gap/`)

* **Cases:** the first weekly day with an observable confirmed disruption, for 30 networks × t0 ∈ {180, 450}.
* **Measure:** planned vs executed unmet units over the next 8 weeks (12-week plans).
* **Inputs.** *Controlled* gives the planner the true events and demand (evaluation only). *Realistic* uses the
  Phase 6 diagnosis and forecast demand.

| Set | Optimiser | Executed ÷ planned | WAPE 8 w | WAPE 4 w | Correlation (cases) | Cases within 25 % | Unmet vs no decision | Cost vs no decision |
|---|---|---|---|---|---|---|---|---|
| **Fresh test 30–59** (39 cases) | old, realistic | 16.80 | 0.94 | 0.94 | 0.77 | 14/39 | −0.2 % | −0.3 % |
| | old, controlled | 5.48 | 0.82 | 0.90 | 0.76 | 15/39 | −0.3 % | −0.3 % |
| | **new, realistic** | **1.41** | 0.57 | 0.41 | 0.76 | 17/39 | +0.3 % | +0.1 % |
| | **new, controlled** | **0.99** | **0.13** | 0.14 | **0.99** | 31/39 | −0.4 % | +0.0 % |
| Development test 0–29 (38 cases) | old, realistic | 3.46 | 0.75 | 0.72 | 0.66 | 14/38 | +0.5 % | −0.1 % |
| | new, realistic | 1.23 | 0.62 | 0.41 | 0.80 | 15/38 | +1.0 % | −0.1 % |
| | new, controlled | 0.86 | 0.36 | 0.19 | 0.94 | 24/38 | −0.0 % | −0.2 % |
| Validation 0–29 (35 cases) | new, realistic | 1.49 | 0.52 | 0.37 | 0.92 | 13/35 | −0.0 % | −0.1 % |
| | new, controlled | 1.01 | 0.21 | 0.14 | 0.98 | 20/35 | −0.5 % | −0.1 % |

**The fresh set is the clean estimate.**

* *Verified before the run:* Phase 7R development used test networks 0–29 (gap runs), 0–5 (diagnosis and workflow
  runs) and 19 (solver inspection), plus validation 0–29. No Phase 7R script, log or test touched test networks 30–59.
* *Earlier phases:* those networks were part of the Phase 5 test evaluation (100 networks), which used a different
  optimiser and played no part in Phase 7R decisions.
* *After the run:* no code or parameter was changed.
* *Loss source:* the PIML loss source was chosen on validation before any test run. The observed-loss option is
  reported in `*_summary.json` for transparency.

### 6.3 End-to-end workflows, final runtime (`v7r_workflows.py`, `results/v7r/workflows/`)

12 Phase 7 cases (test networks 0–5 × t0 ∈ {180, 450}), 26 weeks, Phase 3 probabilities, template reports, no LLM.
Descriptive only.

| Configuration | 26-week cost | vs default buyer | Unmet units | vs default | Critical unmet |
|---|---|---|---|---|---|
| M0 default buyer (no decisions) | 36.12 M | — | 149,944 | — | 149,277 |
| Phase 7R, human rejects all | 35.89 M | −0.6 % | 148,812 | −0.8 % | 148,145 |
| Phase 7R, human accepts high-risk | 48.81 M | +35.1 % | 146,477 | −2.3 % | 145,810 |
| Phase 7R, human accepts all | 48.39 M | +34.0 % | 146,477 | −2.3 % | 145,810 |
| Phase 7 B0 (from Phase 7 results, not rerun) | 51.90 M | +43.7 % | 142,376 | −5.0 % | 141,777 |
| Phase 7 B2 (from Phase 7 results, not rerun) | 52.41 M | +45.1 % | 142,376 | −5.0 % | 141,777 |

* **Excluding network 2** (whose stock builds trigger large surge charges), costs are:

| Configuration | Cost (10 cases) |
|---|---|
| default buyer | 30.15 M |
| rejects all | 29.92 M |
| accepts high-risk | 31.26 M |
| accepts all | 31.24 M |
| Phase 7 B0 | 30.60 M |

* Per-case table: `results/v7r/workflows/per_case.csv` (written by `v7r_workflows_report.py`).

| Workflow metric (36 runs: 3 human policies × 12 cases) | Value |
|---|---|
| Cycles; round-1 specialist findings; follow-up findings | 312 per policy; 1,872; 475–479 |
| Specialist failures; cycles with all six overlapping in time | 0; 99.7 % |
| Mean latency, Workflow A / B per cycle | 0.64 s / 0.40 s |
| Probability source in every RiskEstimate | `phase3` only |
| Reports with an LLM narrative | **0** (template only) |
| Recommendations / accepted / completed / failed / expired / executed network changes | none: 1,008 / 0 / 0 / 0 / 0 / 0. high-risk: 286 / 188 / 160 / 19 / 60 / 82. all: 211 / 211 / 185 / 17 / 62 / 85 |
| Confirmations (nodes); recovery plans / executed / safety rejections / compliance rejections | 8; 116 / 102 / 2 / 0 per policy |
| Recovery actions before observable confirmation | **0** |
| In-loop planned vs executed unmet, next 4 weeks (executed plans) | 0.35–0.36 M vs 0.39–0.40 M (ratio about 1.12, WAPE 0.44–0.45, correlation 0.63–0.67). Phase 7: 0 planned vs 0.17 M (B0) and 0.31 M (B2) |
| Message provenance complete | 100 % |

Under policy `none`, a rejected recommendation is issued again each week while the risk persists, which explains the
1,008 recommendations.

**Early-warning evaluation (corrected).**

* **Method.** A warning is a risk report at level *high* or *elevated*: Phase 3 F_30 ≥ 0.10 or ≥ 0.066. An onset
  counts as **warned** only if a warning for its node was issued in **[onset − 60 d, onset)**. Onsets are the true
  simulated events, read for evaluation only (`v7r_workflows.true_onsets`, `early_warning_eval`).
* **Classes:**
  * *already active*: onset before the first cycle, so no warning was possible;
  * *missed*;
  * *ambiguous*: every qualifying warning was issued while another true event was active at the node;
  * *warned*.
* The draft's "1 of 8, 161-day lead" used no 60-day bound and the confirmation day instead of the onset. **It is
  withdrawn.**

| Population | Already active | Missed | Ambiguous | Warned (lead, days) |
|---|---|---|---|---|
| 8 confirmed disruptions | 6 | 1 (API-EU-03, onset day 272, F_30 ≈ 0.018 throughout) | 1 (MFR-US-01, onset 598; warnings from day 555 while an earlier quality failure, onset 460, was active) | 0 |
| All 9 true onsets inside the 12 windows | — | 4 | 2 | 3 (55, 10, 14) |

* **Warning precision.** Of 179 node-cycle warnings, 24 (13 %) were followed by an onset at that node within 60 days.
  55 (31 %) were issued while the node was already disrupted.
* **Limitations.** 9 onsets are far too few for any statistical claim. The warning threshold is the frozen Phase 3
  30-day alert threshold, applied over a 60-day window. The results are identical across human policies because
  forecasts do not depend on preparedness. **Early warning is not validated by this experiment.** Phase 3's
  event-level lead-time evaluation (1,499 test onsets; `PHASE3_REPORT.md` §11) remains the reference.

## 7. Unmet-demand mismatch: verdict and development history

**Root cause (verified).** The Phase 5 LP adds all outstanding orders as certain arrivals spread over the lead time
(`prescribe/milp.py`, the `pipe` term), including the backlog at a supplier that has stopped. The simulator ships
backlog only as capacity allows (`sim/pharmasim.py`: shipments = min(finished goods, backlog); production capped by
capacity). The plan therefore saw no shortage and changed nothing. Example: test-00001, day 184, product 3. About
115k outstanding units were assumed to arrive; suppliers shipped about 2.4k a week; 0 shortages were planned and about
16k units were short in 4 weeks.

**Verdict: partially resolved.** Under true conditions on fresh networks, the plan predicts executed shortages almost
exactly in aggregate: ratio 0.99, WAPE 0.13, 31 of 39 cases within ±25 %. With realistic estimates the ratio is 1.41
(fresh) / 1.23 (development): executed shortages exceed the plan.

**Why realistic plans still miss** (evidence vs hypothesis):

* *Verified:* the gap between controlled and realistic runs is caused by the inputs, because the model and execution
  are identical. Those inputs are the diagnosis of current loss (PIML) and residual duration (KM branches), and the
  forecast demand.
* *Not decomposed:* which of these inputs contributes most.

**Which corrections mattered** (from sequential validation runs during development; no formal ablation):

* C1–C6 brought validation executed ÷ planned from about 5.7 (old, controlled) to about 1.07.
* C9 and limiting recovery changes to affected products removed the cases where the recovery plan made shortages
  worse.
* The C2 bound fixes and C10 removed solver failures (3 test cases) and most safety rejections (33 → 2).

The intermediate outputs were overwritten, so **per-correction contributions cannot be reproduced from the repository**.

**Execution respects simulator constraints (verified).**

* `recovery_exec.RecoveryPolicy` sets only the order split and the stock level. The simulator clips the stock level
  to [1, 3], renormalises the split and zeroes inactive lines (`pharmasim.simulate`, hook block). Capacity, surge,
  API supply, rejects, batch release, transit and ordering are untouched.
* Test `test_confirmed_preparedness_enters_physical_state` shows the physics deciding: extra orders to a supplier with
  no spare capacity add no inventory.

**Why recovery ≈ doing nothing: unverified.** Under true conditions, the LP's best plan predicts about the same
shortage as the default buyer actually achieves (fresh: 2.85 M planned vs 2.82 M executed by the default buyer). The
LP therefore does not find a better feasible allocation *within its own model*. Whether this is because no better
allocation exists physically (capacity limits), or because of the model and levers, has **not been tested**. Possible
model and lever reasons:

* the LP is a linear, weekly approximation;
* only two levers exist;
* the plan replaces the default buyer's reliability-based supplier switching for affected products.

The draft's "mostly capacity-bound" explanation is withdrawn.

**Remaining plan–execution error.** Under true conditions the remaining error is small on fresh networks (WAPE 0.13)
and larger on development networks (0.36). Suspected sources are hypotheses only: batch-release lumpiness, the
simulator's surge trigger rule, API allocation dynamics and the buyer's hoarding response.

**Test-set development history (full disclosure).**

1. The gap diagnosis and corrections C1–C6 were developed by inspecting **test networks 1, 3 and 4** (the Phase 7
   cases). These are inside the development test set (0–29) and the workflow cases (0–5).
2. C7, C8, C9 and the execution scope were developed on **validation** networks.
3. The two C2 bound changes were made after a solver failure on **test-00019, t0 450**.
4. C10 was added after Phase 7 safety rejected 33 recovery plans in a workflow run on **test networks 0–5**.
5. The development-test gap experiment was run four times as the code changed.

No model parameter or setting was selected on test data: the loss source was chosen on validation, and the
forecasting models were not retrained. However, the development-test and workflow results are **not clean held-out
estimates**. The fresh networks 30–59 (§6.2) provide the clean estimate.

## 8. Preparedness safeguards (important limitation)

* **What reaches the network.** Preparedness actions are **simulated, human-accepted** actions. Only completed,
  executable ones (stock level 1.5 or 2.0; a 0.25 share shift to an active, non-held approved link, capped at 0.5)
  reach the network, through `preparedness.PreparednessGateway.commit`.
* **Its checks.** That gate checks only that the recommendation was accepted, the line is active and the site is not
  under a reported hold; it clips stock levels to [1, 3].
* **What it does not have.** It does **not** pass through the Phase 7 compliance agent, the per-week safety checks,
  the capacity rule (C10) or the signed single-use authorisation that protect Workflow B. It is therefore weaker than
  the recovery path and **not production-ready**.
* **Real deployment would need:**
  * a real human interface;
  * the same compliance, safety and authorisation for preparedness;
  * verification that a completed action actually happened.

## 9. Corrections to the draft report (audit of 8 Dec 2026)

| Draft claim | Correction |
|---|---|
| "The LLM was the deterministic mock" in the experiments | No LLM ran; reports were templates |
| "Keeps Phase 3 as the probability source" while fusion was used at runtime | The final runtime uses Phase 3 only; workflows rerun |
| Early warning "1 of 8, lead 161 days"; "the other 7 were already disrupted" | Invalid metric; corrected in §6.3 |
| Shortages "mostly capacity-bound" | Unverified; withdrawn (§7) |
| "Corrections developed on validation networks" | Full history in §7 |
| Specialists' value is "explanation and evidence quality" | Not measured; removed |
| Bootstrap B = 1000 for all metrics | 1000 for log loss / Brier, 200 for AUROC / AUPRC |
| Follow-up for "high-risk nodes" | Triggered by specialist flags only (design §2, §10) |
| `per_case_costs.json` produced by an uncommitted script | Removed; `per_case.csv` now comes from `v7r_workflows_report.py` |

## 10. Reproduce (from a clean checkout)

```bash
pip install -r requirements.txt
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2          # if data_v2 is absent (~10 min)
python -m pytest -q tests                                                          # 137 tests
python experiments/v7r_workflows.py && python experiments/v7r_workflows_report.py  # ~15 min, 2 cores
python experiments/v7r_gap.py --split val  --n 30 && python experiments/v7r_gap_report.py val
python experiments/v7r_gap.py --split test --n 30 && python experiments/v7r_gap_report.py test
python experiments/v7r_gap.py --split test --start 30 --n 30 --tag fresh && python experiments/v7r_gap_report.py test_fresh
python experiments/v2_p3_build_tables.py && python experiments/v7r_fusion.py      # exploratory; Phase 3 tables, ~20 min
```
