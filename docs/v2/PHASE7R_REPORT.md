# Phase 7R report: proactive risk intelligence + human preparedness + confirmed-disruption recovery

Design: [`PHASE7R_DESIGN.md`](PHASE7R_DESIGN.md) (written before the code; §5 records the gap diagnosis made before
any fix). Code: `mapsc/agents_v2/` (new modules listed in §4). Tests: `tests/test_v7r.py`. Experiments:
`experiments/v7r_fusion.py`, `v7r_gap.py` (+ `_report`), `v7r_workflows.py` (+ `_report`). Results: `results/v7r/`.

**All evidence in this report is simulated** (PharmaNet-Disrupt v2 synthetic networks and the v1 physics simulator).
No real supplier, regulatory, weather, logistics or ERP data was used, and no real-world API was called. The LLM was
the deterministic mock, because this environment has no access to LLM providers.

## 1. Summary

| Question | Answer (with evidence) |
|---|---|
| Do the specialist agents really run in parallel? | **Yes.** The six specialists run in one LangGraph superstep. In 99 % of 936 cycles every specialist's run overlapped every other's in wall-clock time. A test with 0.8 s injected work per agent finishes far below the 4.8 s that sequential execution would take. |
| Are failures, late, missing and contradictory evidence handled? | **Yes.** Failures and timeouts become recorded findings, never silent gaps (tested). In the workflow runs the Coordinator flagged about 470–490 contradictions in reports and launched about 517 follow-up investigations (bounded to one round). |
| Does specialist coordination improve the probabilities? | **No significant improvement.** On the held-out test set, the validation-selected fusion variant was not significantly better than Phase 3 at any horizon. Reorganising the same signals by specialist gave a tiny, significant gain only at 30 days, in a variant that validation did not select. The genuinely *additional* information (the buyer's own ledger, network propagation) added nothing measurable. The specialists alone were significantly *worse* than Phase 3. |
| Can the LLM invent or change probabilities? | **No.** Report probabilities are copied from the model. An LLM narrative containing any number not in the facts is rejected and replaced by the template (tested with a lying mock). |
| Is recovery separated from prediction? | **Yes.** Workflow A contains no planning or execution node. A forecaster stub that predicts 99 % risk for every supplier never started recovery (tested). In all 36 workflow runs, 0 recovery actions occurred before an observable confirmation. |
| Does confirmation use only observable evidence? | **Yes.** Poisoning the hidden alert columns does not change any confirmation; rumours, single news items and future reports do not confirm (tested). |
| Is the old unmet-demand mismatch fixed? | **Partially resolved** (§7). The systematic optimism is removed: on test, executed unmet was 3.4× the planned value with the old optimiser and 0.86× with the new one when the planner knows the true conditions (1.23× with realistic estimates). Case-level error remains: weighted absolute error over 8 weeks is 0.36 under controlled conditions and 0.62 under realistic ones. |
| Does recovery or preparedness improve outcomes? | **Not demonstrated.** Recovery decisions on confirmed disruptions left unmet demand essentially unchanged versus the default buyer (−0.0 % to +1.0 % on test). Accepting preparedness recommendations reduced unmet demand by 2.4 % but raised cost by 23 % on 12 cases, mostly in one network with expensive surge pricing. |

## 2. Revised architecture

See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §0 (diagram and agent tables).

* **Workflow A (every week).**
  * Intake: completes due human actions and builds the as-of feature table.
  * Six specialists investigate **in parallel** (weather, logistics, supplier operations, regulatory, financial,
    network).
  * Coordinator aggregation: corroboration, contradictions, missing, stale, failed and timed-out evidence, with one
    bounded follow-up round.
  * Forecast: Phase 3 probabilities, with fusion only where validation selected it.
  * Preparedness recommendations, then the LLM Risk Assessment Agent (per-supplier reports and a network summary).
  * The human decides. **No planning or execution.**
* **Workflow B (only after confirmation).** Confirmation (observable evidence) → latest observed state + diagnosis of
  confirmed events → recovery LP (network-wide) → compliance → safety + single-use authorisation → gateway →
  week-by-week execution through the simulator's two buyer levers → audit. Re-planned weekly while the disruption is
  active; ended when it is no longer active.

## 3. What was already present and reused

| Reused (unchanged) | Role in Phase 7R |
|---|---|
| Phase 1 labels and horizons | targets for the fusion experts |
| Phase 2 dataset, as-of filters (`observable_tables`) | all agent inputs; no data regenerated |
| Phase 3 `build_features`, `RiskForecaster` (+ reliability-bin intervals), cached feature tables | baseline probabilities, model uncertainty, fusion training data |
| Phase 4 scenario generator | kept for impact assessment and Phase 7 baselines. Not used for recovery allocation (by design) |
| Phase 5 cost model, availability physics (`scenario_availability`), `regulatory_holds` | recovery LP objective and capacity paths |
| Phase 6 `build_state`, `diagnose` (PIML + KM residual duration), `make_pdata`, `World`, quality-reject adapter | latest state and diagnosis for Workflow B |
| Phase 7 `ComplianceAgent` (R1–R4), `SafetyAgent.authorise`, `ExecutionGateway.commit` (HMAC checks), messages, `RunContext`, LLM client | compliance, authorisation and gateway of Workflow B; message infrastructure |

## 4. Modifications and files

**New files:**

| File | Purpose |
|---|---|
| `mapsc/agents_v2/specialists.py` | 6 specialist agents + registry + Coordinator aggregation |
| `mapsc/agents_v2/fusion.py` | specialist expert models, buyer-ledger and propagation features, fusion meta-model |
| `mapsc/agents_v2/risk_assessment_agent.py` | per-supplier reports, network summary, LLM number guard |
| `mapsc/agents_v2/preparedness.py` | recommendations, ledger, simulated decision-makers, preparedness gateway |
| `mapsc/agents_v2/confirmation.py` | observable-only disruption confirmation |
| `mapsc/agents_v2/recovery_lp.py` | recovery LP with physical corrections C1–C10 |
| `mapsc/agents_v2/recovery_exec.py` | week-by-week execution policy (two levers) |
| `mapsc/agents_v2/recovery_agent.py` | recovery planning, per-week safety checks, recovery gateway |
| `mapsc/agents_v2/graph_v7r.py` | Workflow A and B graphs and `V7RRunner` |
| `tests/test_v7r.py` | 22 tests |
| `experiments/v7r_fusion.py` | fusion experiment |
| `experiments/v7r_gap.py`, `v7r_gap_report.py` | plan-vs-execution experiment and summary |
| `experiments/v7r_workflows.py`, `v7r_workflows_report.py` | workflow experiment and summary |
| `docs/v2/PHASE7R_DESIGN.md`, this report, `docs/PROFESSOR_UPDATE_PHASE7R.md` | documentation |

**Changed (additive only; Phase 7 behaviour unchanged):**

* `mapsc/agents_v2/messages.py`: new producers and message types.
* `mapsc/agents_v2/config.py`: new `V7RConfig` class; `OrchestrationConfig` untouched.
* Documentation (README, ARCHITECTURE, RESULTS_SUMMARY, ROADMAP, DEPLOYMENT).

**Untouched:**
* `mapsc/sim`, `sim2`, `forecast`, `prescribe`, `closedloop`.
* Phase 7 `graph.py`, `runner.py`, `coordinator.py`, the Phase 7 agents, `tools.py`, `state.py`.
* All Phase 1–7 results.

A regression test checks the git diff against the `v2-phase7` tag.

**Recovery LP corrections** (each found in the gap diagnosis, see §7):

| Fix | Correction |
|---|---|
| C1 | Outstanding orders are not free arrivals: they are in-transit plus supplier backlog, and the backlog ships only through capacity |
| C2 | The buyer's ordering rule is a constraint |
| C3 | Surge capacity ramps up |
| C4 | Arrivals come after the transit time |
| C5 | Confirmed events only, with the Phase 6 duration branches |
| C6 | Shortage timing: as late as physically possible |
| C7 | Production-response lag (QC + batch release) for extra output |
| C8 | Shared API-maker capacity |
| C9 | Terminal safety stock |
| C10 | Order shares respect the Phase 7 capacity safety rule |

## 5. Tests

`tests/test_v7r.py`: **22 passed**. Coverage:

* true parallelism;
* collection of findings;
* failure and timeout recording;
* contradiction detection and bounded follow-up;
* stale and missing evidence;
* timestamps and provenance;
* invariance to future information;
* probabilities equal to the validated model;
* the LLM cannot alter probabilities;
* reports and summary;
* recommendations, acceptances and completed actions tracked separately;
* policy `none` changes nothing, and seeded runs are reproducible;
* predicted risk cannot start recovery;
* only reliable observable evidence confirms;
* hidden columns are ignored;
* recovery uses the latest observed state;
* confirmed preparedness enters the physical state;
* safety and authorisation cannot be bypassed (tamper, forged token, reuse);
* compliance rejects a share increase at a held site;
* controlled plan-vs-execution consistency (2 cases, pre-set 25 % tolerance);
* Phase 1–7 code unchanged.

Full suite (Phases 1–7 + 7R): **137 passed, 0 failed** (115 earlier tests + 22 new), 3 min on 2 cores.

## 6. Targeted experiments

### 6.1 Fusion vs Phase 3 (test; experts fitted on train, meta-models selected on cross-fitted validation)

| H | Variant | Selected on validation? | AUROC | AUPRC | Log loss | Δ log loss vs Phase 3 [95 % CI] | Δ AUPRC [95 % CI] |
|---|---|---|---|---|---|---|---|
| 7 | Phase 3 | | 0.7312 | 0.1034 | 0.03706 | — | — |
| 7 | specialists alone (reorganised) | | 0.7225 | 0.1029 | 0.03728 | +0.00010, +0.00033 (worse) | −0.0038, +0.0027 |
| 7 | Phase 3 + reorganised + additional | ✔ | 0.7314 | 0.1042 | 0.03707 | −0.00005, +0.00007 | −0.0021, +0.0030 |
| 14 | Phase 3 | | 0.7132 | 0.1030 | 0.06678 | — | — |
| 14 | Phase 3 + reorganised + additional | ✔ | 0.7131 | 0.1047 | 0.06674 | −0.00014, +0.00005 | −0.0004, +0.0038 |
| 30 | Phase 3 | | 0.6895 | 0.1286 | 0.12437 | — | — |
| 30 | specialists alone | | 0.6809 | 0.1225 | 0.12521 | +0.00035, +0.00134 (worse) | −0.0115, −0.0005 (worse) |
| 30 | Phase 3 + reorganised | | 0.6919 | 0.1314 | 0.12411 | **−0.00047, −0.00005** | **+0.0003, +0.0058** |
| 30 | Phase 3 + additional | | 0.6890 | 0.1285 | 0.12441 | −0.00007, +0.00014 | −0.0004, +0.0002 |
| 30 | Phase 3 + reorganised + additional | ✔ | 0.6907 | 0.1309 | 0.12418 | −0.00041, +0.00002 | −0.0003, +0.0049 |
| 60 | Phase 3 | ✔ | 0.6780 | 0.1820 | 0.21208 | — | — |

(Full table for all variants and horizons: `results/v7r/fusion/test_table.csv`.)

**Interpretation:**

* **Reorganising** the same information by specialist and stacking it on Phase 3 gives at most a tiny improvement:
  significant only at 30 days, for a variant validation did not choose.
* **Additional information** (the buyer's own ledger, partner, sister and region propagation) adds nothing
  measurable.
* **Specialists alone** are significantly worse than Phase 3.

The system therefore keeps Phase 3 as the probability source. The validation-selected fusion is used at 7/14/30 days,
but it is statistically indistinguishable from Phase 3 there, and Phase 3 is used at 60 days. **We cannot claim that
specialist coordination improves prediction.** The specialists' value shown here is explanatory: evidence, sources,
timestamps, contradictions and reliability for humans.

### 6.2 Plan-vs-execution consistency of recovery decisions (`v7r_gap.py`)

* **Cases:** the first day with an observable confirmed disruption, for 30 networks × 2 start days (38 test cases, 35
  validation cases).
* **Measure:** planned vs executed unmet units over the next 8 weeks.
* **Inputs.** *Controlled* gives the planner the true events and demand (evaluation only), which isolates model and
  execution fidelity. *Realistic* uses the Phase 6 diagnosis and forecast demand.

| Test (38 cases) | Executed ÷ planned unmet | WAPE 8 w | WAPE 4 w | Correlation (cases) | Cases within 25 % | Unmet vs no decision | Cost vs no decision |
|---|---|---|---|---|---|---|---|
| Old optimiser (Phase 5/6), realistic | **3.46** | 0.75 | 0.72 | 0.66 | 14/38 | +0.5 % | −0.1 % |
| Old optimiser, controlled | **3.35** | 0.77 | 0.74 | 0.63 | 13/38 | +0.0 % | −0.2 % |
| New recovery LP, realistic (PIML loss) | **1.23** | 0.62 | 0.41 | 0.80 | 15/38 | +1.0 % | −0.1 % |
| New recovery LP, realistic (observed loss) | 1.28 | 0.58 | 0.40 | 0.81 | 15/38 | +0.5 % | −0.1 % |
| New recovery LP, controlled | **0.86** | 0.36 | 0.19 | 0.94 | 24/38 | −0.0 % | −0.2 % |

* **Validation (35 cases):**
  * new controlled: ratio 1.01, WAPE 0.21, correlation 0.98;
  * new realistic: ratio 1.49;
  * old: ratio 10.9 (realistic) and 5.7 (controlled).
* **Loss-source choice.** It was made on validation before the test run: PIML (executed unmet −0.0 % vs +0.3 %; WAPE
  0.52 vs 0.53). The observed-loss option is reported for transparency.

### 6.3 End-to-end workflows (12 Phase 7 cases, 26 weeks; descriptive)

| Configuration | 26-week cost | vs default buyer | Unmet units | Critical unmet |
|---|---|---|---|---|
| M0 default buyer (no decisions) | 36.12 M | — | 149,944 | 149,277 |
| Phase 7R, human rejects all (A + B) | 35.89 M | −0.6 % | 148,812 | 148,145 |
| Phase 7R, human accepts high-risk | 44.57 M | +23.4 % | 146,302 | 145,634 |
| Phase 7R, human accepts all | 44.15 M | +22.2 % | 146,302 | 145,634 |
| Phase 7 B0 (Phase 6 closed loop), from Phase 7 results | 51.90 M | +43.7 % | 142,376 | 141,777 |
| Phase 7 B2 (dynamic agents), from Phase 7 results | 52.41 M | +45.1 % | 142,376 | 141,777 |

* **Network 2 dominates the cost differences.** Stock building there triggers large surge charges: Phase 7 B0 costs
  11.1 M and 10.2 M against 3.2 M and 2.7 M for the default buyer.
* **Without network 2:**

| Configuration | Cost (10 cases) |
|---|---|
| default buyer | 30.15 M |
| Phase 7R, reject all | 29.92 M |
| Phase 7R, accept high-risk | 31.22 M |
| Phase 7 B0 | 30.60 M |

* Phase 7 B0's speculative preparation achieved the lowest unmet demand (−5.0 %) at the highest cost.
* Per-case table: `results/v7r/workflows/per_case.csv`.

| Workflow metric (per human policy: none / high-risk / all) | Value |
|---|---|
| Cycles; specialist findings; follow-up findings | 312; 1,872; ≈517 per policy |
| Specialist failures | 0 |
| Share of cycles with full parallel overlap | 0.99 – 1.00 |
| Mean latency, Workflow A / B per cycle | 0.69 s / 0.36 s |
| Risk reports; contradictions flagged | ≈465; ≈470 – 490 |
| Recommendations / accepted / completed / failed / expired / executed network changes | none: 926 / 0 / 0 / 0 / 0 / 0. high-risk: 260 / 154 / 138 / 14 / 56 / 79. all: 176 / 176 / 158 / 16 / 55 / 77 |
| Confirmed disruptions (nodes) | 8 per policy |
| Recovery plans / executed / safety rejections / compliance rejections | 116 / 102 / 2 / 0 |
| Recovery actions before an observable confirmation | **0** |
| In-loop planned vs executed unmet over 4 weeks (sum of executed plans) | 0.35 – 0.36 M planned vs 0.39 – 0.40 M executed (ratio 1.11 – 1.12, WAPE 0.45, correlation 0.63 – 0.65). Phase 7: 0 planned vs 0.17 M (B0) and 0.31 M (B2) executed |
| Confirmed nodes warned (high / elevated report) before confirmation | 1 of 8 (lead 161 days). The other 7 were already disrupted when the window started, so no warning was possible |
| Message provenance complete | 100 % |

* **Re-recommendation.** Under policy `none` a rejected recommendation is issued again the next week while the risk
  persists, which explains the 926 recommendations.
* **Wall time:** about 31 s per 26-week run.

## 7. Unmet-demand mismatch: verdict

**Partially resolved, with evidence.** The root causes of the old gap were confirmed and corrected:

| Cause | Correction |
|---|---|
| G1 outstanding orders counted as certain arrivals (the main cause) | C1 |
| G3 buyer ordering rule | C2 |
| G4 surge timing | C3, C7 |
| G5 lead times | C4 |
| Unmodelled shared API capacity | C8 |
| End-of-horizon effect | C9 |

The executed-to-planned ratio on test fell from 3.4 to 0.86 (controlled) and 1.23 (realistic). In the full loop, plans
now predict 0.35 M against 0.40 M executed, where Phase 7 predicted 0.

**What remains:**

1. **Model error under true conditions.** WAPE is 0.36 over 8 weeks (0.19 over 4 weeks), and 14 of 38 test cases are
   outside ±25 %. Unmodelled physics remains: batch lumpiness, the simulator's surge trigger rule, API allocation
   dynamics and the buyer's hoarding response.
2. **Estimation error.** Realistic plans are worse than controlled ones (ratio 1.23 vs 0.86, WAPE 0.62 vs 0.36),
   because the diagnosis of loss and residual duration is uncertain.
3. **No outcome gain.** Recovery decisions did not reduce executed unmet demand versus the default buyer in these
   cases. Shortages after a confirmed disruption are mostly capacity-bound (no feasible allocation avoids them), and
   the default v1 buyer already moves orders away from unreliable suppliers. As the brief anticipated, zero unmet
   demand is not achievable here, and the optimiser's value has not been shown yet.

**Process disclosure.** The corrections were developed on validation networks. Two later changes were prompted by
test-split observations and are disclosed:
* a feasibility bug (an inventory-position bound that was impossible when all lines of a product were inactive) was
  found while inspecting test cases;
* C10 was added after Phase 7 safety rejected 33 recovery plans in the first workflow run.

Both are consistency fixes (solvability, agreement with the pre-existing safety rule), not outcome tuning. The final
test numbers above are from a single run after them.

## 8. Remaining limitations and dependencies

* **Simulated evidence only.** The specialists read simulated alerts and signals. Weather, logistics, regulatory and
  financial "sources" are labels inside the synthetic dataset, not connections to real services.
* **Probabilities.** No significant gain over Phase 3 was found. The probabilities are well calibrated only in the
  in-distribution regime (Phase 3).
* **Early warning.** It could be assessed on only 1 newly arising confirmed disruption in the 12 workflow cases. A
  larger evaluation is needed (Phase 8).
* **Preparedness:**
  * The executable actions are limited to stock levels and order shares. Supplier qualification and capacity
    commitments are not executable in the v1 simulator (tracked only).
  * The simulated human policies are simple rules.
  * Over-preparation costs dominate on these cases.
* **Recovery:**
  * Recovery is planned from the diagnosed loss and residual-duration branches, so diagnosis errors propagate.
  * Unconfirmed disruptions elsewhere are unknown to the recovery LP by design. The execution scope is limited to
    products linked to confirmed nodes or their API makers.
* **LLM.** The LLM was a deterministic mock, so a real-LLM run is still pending. The LLM is never a source of numbers.
* **Small samples.** The sample sizes are small (12 workflow cases, 38 test gap cases), so no claim of superiority is
  made.

## 9. Simulated vs real evidence

| Element | Status |
|---|---|
| Alerts, signals, supplier health, events, demand | **Simulated** (PharmaNet-Disrupt v2) |
| Physical execution (inventory, capacity, lead times, quality) | **Simulated** (v1 simulator, unchanged) |
| Human decisions | **Simulated** (seeded rule policies) |
| LLM narratives | **Mock** (deterministic) |
| Calibration of rates to FDA / ASHP statistics | Real-world statistics were used only to calibrate the synthetic generator (Phase 2/4) |
| Real-world API integrations | **None** |

## 10. Reproduce

```bash
python -m pytest -q tests/test_v7r.py
python experiments/v7r_fusion.py                                   # ~20 min, 2 cores
python experiments/v7r_gap.py --split val --n 30 && python experiments/v7r_gap_report.py val
python experiments/v7r_gap.py --split test --n 30 && python experiments/v7r_gap_report.py test
python experiments/v7r_workflows.py && python experiments/v7r_workflows_report.py   # ~15 min, 2 cores
```
