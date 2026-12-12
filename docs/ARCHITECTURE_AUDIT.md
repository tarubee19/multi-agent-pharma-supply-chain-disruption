# MAPSC Phase 7R architecture audit

Benchmarking stage, Step 2. Audit date: 11 Dec 2026.

| | |
|---|---|
| Frozen reference | tag `v2-phase7r`, commit `40052e10cb73a20ab19cc9aacd52fa9d04bfd7b3` |
| Audited tree | `HEAD` `9e350e1`. `git diff v2-phase7r HEAD -- mapsc tests experiments results` shows only two deleted v1 result files (`results/exp345_test_summary_dev.json`, `..._v0_windowbug.json`); no code or test differs |
| Test result (reported by the user, not re-run) | 133 passed, 4 skipped (documents say 137 passed) |
| Code changes made by this audit | none |

## Method and limits

* Source inspection of `mapsc/agents_v2/`, `mapsc/sim`, `mapsc/sim2`, `mapsc/forecast`, `mapsc/closedloop`,
  `mapsc/prescribe` (relevant parts), `tests/test_v7r.py`, README and `docs/v2/PHASE7R_*`, and committed result files.
* Targeted probes on **validation** networks only (`val-00000` to `val-00005`, t0 in {180, 450}, one weekly cycle each,
  12 cycles). They were run from a temporary script outside the repository. They are defect checks, not performance
  estimates.
* The full test suite was **not** re-run. "Verified by test" means the test exists, was read, and belongs to the suite
  the user reports as passing. Which four tests skipped was not observed (see §5).

Verdict scale: **Implemented and verified** / **Partially implemented** / **Designed but not implemented** /
**Not implemented** / **Cannot verify**.

## 1. Verdicts

| # | Audit point | Verdict |
|---|---|---|
| 1 | Specialists independent | Implemented and verified (execution independence only) |
| 2 | Parallel fan-out / fan-in | Implemented and verified (thread concurrency) |
| 3 | Coordinator aggregation and shared state | **Partially implemented** (defect D1) |
| 4 | Evidence ids, provenance, timestamps | **Partially implemented** (defect D2) |
| 5 | Missing / delayed / contradictory evidence | **Partially implemented** (D1, D3) |
| 6 | Phase 3 is the source of probabilities | Implemented and verified |
| 7 | Reporting cannot change or invent probabilities | Implemented for structured fields; **narrative guard partial** (D4) |
| 8 | Proactive and recovery workflows separate | Implemented and verified |
| 9 | Predicted risk alone cannot trigger recovery | Implemented and verified |
| 10 | Recommendation / accepted / completed tracked distinctly | Implemented and verified (humans are simulated) |
| 11 | Recovery uses observable state, respects execution limits | Implemented and verified |
| 12 | Compliance, safety, quality release, authorisation gates | Implemented and verified for Workflow B; **not applied to preparedness** |
| 13 | Audit trails | **Partially implemented** |
| 14 | Implementation matches README / design | Largely matches; discrepancies in §4 |

## 2. Verified architecture

```mermaid
flowchart TD
  subgraph A["Workflow A - weekly (graph_v7r.build_proactive_graph)"]
    I[intake: complete due human actions,<br/>build as-of feature table] --> D[dispatch]
    D -->|Send| S["weather | logistics | operations |<br/>regulatory | financial | network"]
    S --> G[aggregate]
    G -.at most one follow-up round.-> D
    G --> F[forecast: Phase 3 RiskForecaster only]
    F --> R[recommend] --> K[risk_assessment: template reports] --> H[human: simulated policy]
  end
  H -->|completed executable action only| PG[PreparednessGateway<br/>no compliance / safety / HMAC]
  subgraph B["Workflow B (graph_v7r.build_recovery_graph)"]
    C{confirm: observable evidence} -->|nothing| X[END]
    C -->|confirmed| P[recovery LP] --> CO[compliance] --> SA[safety + HMAC authorisation] --> E[execute] --> AU[audit]
    CO -->|rejected| AU
    SA -->|rejected| AU
  end
  PG --> SIM[(v1 simulator: shares and stock multiplier)]
  E --> SIM
```

`V7RRunner.cycle` invokes graph A then graph B each week (`graph_v7r.py:379-390`). The only data from A that B reads is
the Phase 3 estimate, used by compliance rule R4 (a warning, not a rejection).

## 3. Findings by item

### 1. Specialist independence
* Six classes registered in `specialists.REGISTRY` (`specialists.py:305-315`); one LangGraph node each
  (`graph_v7r.py:269-271`). No specialist reads another's finding; there is no peer channel.
* Limits: they share one `SpecialistTools` input object type and the same as-of feature table. Their information is
  **not** independent of Phase 3: all but the buyer-ledger and propagation columns are regrouped Phase 3 features
  (`fusion.py` module docstring; `PHASE7R_REPORT.md` §6.1).
* All six are deterministic rule / statistics code. No LLM.

### 2. Parallel fan-out / fan-in
* `fan_out` returns `Send` objects; `findings` uses an `operator.add` reducer (`graph_v7r.py:68-75, 152-153`).
* `test_specialists_execute_in_parallel` injects 0.8 s sleeps and asserts overlapping intervals.
* This is thread concurrency in one process. The injected-sleep test does not show CPU speed-up. A timed-out thread is
  abandoned, not killed (`graph_v7r.py:170-178`).
* Committed workflow runs report all six overlapping in 99.7 % of cycles (`results/v7r/workflows/`).

### 3. Coordinator aggregation and shared state
* `specialists.aggregate` (`specialists.py:318-345`) and the `agg` node (`graph_v7r.py:192-210`). Messages are typed
  (`messages.py`) and writes are locked (`V7RContext.put`).
* **D1 (defect, verified on val).** After a follow-up round, the summary of each followed-up node is built from the
  round-2 findings only. Round-1 findings of specialists that were not re-dispatched are dropped from `elevated_by`,
  `n_corroborating`, `contradictions` and `missing`. Cause: `graph_v7r.py:199-205` replaces a node only when it was
  *not* in the round-2 tasks. Probe: 9 of 20 followed-up nodes lost at least one `elevated_by` entry (example:
  `val-00000`, day 184, `MFR-EU-01`: `[financial, logistics, operations]` became `[financial, operations]`).
  * Downstream effect (from code): `preparedness.recommend` uses `n_corroborating >= 2`; risk level uses `elevated_by`;
    reports list `contradictions` and `missing`. Phase 3 probabilities are unaffected.
  * `assess` merges findings correctly (`graph_v7r.py:251-257`), so report *drivers* keep round-1 evidence while the
    summary fields do not.
* The follow-up trigger ignores model probability (`aggregate(..., p3=None)`, `graph_v7r.py:196-198`), as the design
  document states.

### 4. Evidence identifiers, provenance, timestamps
* Alert evidence keeps `alert_id`, source, reliability and `observation_time` (`specialists.py:83-86`). Every message
  has `MessageMeta` with `available_at <= cycle` enforced by a validator (`messages.py:33-39`);
  `test_timestamps_and_provenance`.
* **D2 (defect, verified on val).** For numeric-signal evidence the field `observation_time` is actually the record's
  **event time**: `_sig_ev` computes `t - <signal>__age` (`specialists.py:89-94`), and `__age` is `days - event_time`
  (`forecast/features.py:105`). Probe: 31 of 35 signal evidence items reported an `observation_time` earlier than the
  true one. This is **not** look-ahead leakage (the record was observed by `t`), but the timestamp provenance is wrong
  and staleness is measured from event time.
* Signal evidence ids are `sig:<name>`, not record ids. Network propagation evidence is stamped with the current day,
  not the underlying record's time (`specialists.py:291-296`).

### 5. Missing, delayed, contradictory evidence
* Implemented: `missing`, `stale`, `staleness_days`, `contradictions`, failure / timeout recording, one bounded
  follow-up. Tests: `test_failed_and_late_specialists_are_recorded_not_silent`,
  `test_contradictory_evidence_detected_and_triggers_follow_up`, `test_stale_and_missing_evidence_flagged`.
* Weakened by D1 and D2.
* **D3 (defect, verified on val).** `LogisticsSpecialist` appends port-congestion alerts *after* `_finish` has set the
  flag and staleness (`specialists.py:191-205`), so an open port forecast cannot raise the flag. Probe: 4 of 4 node
  findings with an open port alert were not `elevated`.

### 6. Phase 3 is the source of calibrated probabilities
* `graph_v7r.forecast` (`:215-240`) uses `RiskForecaster.predict_features`; `V7RConfig.use_fusion=False` and
  `fusion_dir=""` (`config.py:48-49`). `test_probabilities_come_from_validated_model`.
* Calibration is fitted and chosen on validation (`forecast/calibration.py`).
* The "Phase 3 forecaster" is a per-horizon mix: **H7 logistic, H14 HistGradientBoosting, H30 LightGBM, H60 logistic**
  (version string in `results/v2/models/selected/forecaster.json`). This matters for the baseline comparison.
* Runtime forecasts every node, including nodes already in a disruption, which are outside the model's risk set.
  Reports mark confirmed nodes (`risk_assessment_agent.py:104-106`); unconfirmed active nodes cannot be marked.

### 7. Reporting layer and probability values
* `RiskReport.probs` and `.interval` are copied from `RiskEstimate` (`risk_assessment_agent.py:153-171`). The runtime
  default is the template narrative. Structured numbers cannot be altered by an LLM.
* **D4 (guard weakness, verified).** `validate_narrative` only checks that each number occurs *somewhere* in the facts.
  Probe: `"model probability at 7 days is 40.0%"` passes when 40.0 % belongs to the 60-day horizon;
  `"model probability range 10-97%"` passes (97 % is not a fact: the hyphen look-behind makes only the trailing `7`
  checked). An enabled LLM could therefore misstate a probability in prose. No reported experiment used an LLM.

### 8-9. Workflow separation; predicted risk cannot trigger recovery
* Graph A has no planning or execution node. `ConfirmationAgent.run` reads event reports and line status only
  (`confirmation.py:53-100`). `test_predicted_risk_cannot_activate_recovery` (all nodes at 99 %),
  `test_only_reliable_observable_evidence_confirms`, `test_confirmation_ignores_hidden_columns`.
* Note: a single `regulatory news` item confirms a disruption (`confirmation.AUTHORITATIVE`), although the specialists
  grade that source only "medium" (`specialists.REPUTABLE`). This is a design inconsistency to disclose.
* Predicted risk **can** change the network through preparedness (a simulated human accepting a recommendation). That
  is intended and is not recovery execution.

### 10. Recommendation lifecycle
* `PreparednessLedger` and `RecommendationUpdate` (`preparedness.py:33-155`); only completed executable actions create a
  log entry. `test_recommendations_accepted_completed_tracked_separately`, `test_policy_none_changes_nothing_and_is_reproducible`.
* Human decisions are seeded rules (`none`, `high_risk`, `all`), not people.

### 11. Recovery on observable state, within execution limits
* `build_state(ctx.obs, ...)` then diagnosis restricted to confirmed nodes (`recovery_agent.py:57-71`).
  `test_recovery_uses_latest_observed_state`.
* `RecoveryPolicy` sets only order shares and the stock multiplier (`recovery_exec.py:40-73`); the simulator clips and
  renormalises (`sim/pharmasim.py:535-546`). Capacity, lead time, batch release and quality rejects stay simulator
  physics. `test_confirmed_preparedness_enters_physical_state`.
* Assumption to disclose: the planner's digital twin contains supplier physical parameters (headroom, surge, ramp,
  finished-goods days, QC days) that a real buyer might not know.
* Latent exposure (not exploited): the twin dictionary also carries the scenario `risk` multiplier and `seed`. No
  planning module reads `risk`.

### 12. Compliance, safety, quality release, authorisation
* Workflow B: `ComplianceAgent` R1-R4 (`compliance_agent.py`), `RecoverySafetyAgent.validate_recovery`, HMAC single-use
  authorisation (`safety_agent.py:36-61`). `test_recovery_execution_cannot_bypass_safety`,
  `test_recovery_compliance_rejects_share_increase_at_held_site`.
* Quality release is enforced by simulator physics, not by a separate gate. Compliance is simulator rules only.
* R1 (unapproved source) is not exercised by recovery: `extra_allocations` is always empty there.
* Compliance sees the maximum share per link over all weeks (`RecoveryAgent.compliance_view`).
* The graph has a test hook (`sys_.tamper`) in the safety node (`graph_v7r.py:312`).
* **Preparedness actions bypass compliance, safety, capacity check and authorisation** (`preparedness.py:157-187`).
  Documented in `PHASE7R_REPORT.md` §8.

### 13. Audit trails
* Every message is kept with provenance in `ctx.messages` / `ctx.cycle_msgs`, and gateway logs record executed changes.
* Gaps: the store is **in memory only** (the runner and `v7r_workflows.py` persist summaries, not the message trail);
  Workflow A has no audit node and `RunContext.log_audit` is never called by `graph_v7r`; Workflow B writes no
  `DecisionReport` on the `confirm -> END` path, including when it ends a recovery.

### 14. Documentation match
See §4.

## 4. Discrepancies between documents and code

| Document statement | Code / evidence |
|---|---|
| `specialists.py` docstring: "Hidden simulator columns are not reachable" | Enforced by convention: specialists use `observable_tables`, but `tools.ctx.tables` holds the raw tables, including `true_event_id` and `true_is_false_alarm` |
| Finding evidence carries `observation_time` | Event time for numeric signals (D2) |
| README: Coordinator "handles failed, timed-out, stale, missing and contradictory evidence" with a follow-up | Follow-up can discard other specialists' findings for the node (D1) |
| README: LLM rewrite "can never create or change a number" in text | Guard is membership-only (D4). Structured fields are safe |
| README / report: "137 passed" | User's local run: 133 passed, 4 skipped |
| Report §4: "Unchanged ... verified by `git diff v2-phase7 HEAD` and a regression test" | Tags `v2-phase5`, `v2-phase6`, `v2-phase7` do not exist locally, so the three preservation tests that need them skip |

## 5. Test integrity and test-split use

* Several existing tests load **test-split** data: `test_v7r.py`, `test_v2_phase7.py`, `test_v2_phase6.py`,
  `test_v2_prescribe.py`, `test_v2_impact.py`, and `test_v2_generator.py` (regenerates `test` networks in memory);
  `test_v2_forecasting.py` reads the test table for integrity checks. These are **software-integrity tests**, not
  benchmark evaluation. Their outputs are not used for any modelling decision in this stage.
* Preservation tests: `test_v7r.py:437-444`, `test_v2_phase6.py:~301`, `test_v2_phase7.py:~456` skip when the
  reference tag is absent. By inspection these are very likely three of the four skips; the fourth was not identified.
  Until the tags exist, frozen-code preservation must be checked by `git diff v2-phase7r -- mapsc tests`.
* **The test split is not pristine** for the final evaluation: Phase 3 has already been scored on it
  (`results/v2/phase3_metrics.json`), and Phase 7R recovery corrections were developed partly on test networks 0-29
  (`PHASE7R_REPORT.md` §7).

## 6. Proposed change requests (not applied)

Phase 7R stays frozen. Each item needs separate authorisation.

| Id | Defect | Proposed change | Effect if left |
|---|---|---|---|
| CR-1 | D1 follow-up drops findings | Aggregate round-2 findings merged over round-1 per specialist and node | Evidence-quality metrics for the "full Coordinator workflow" will be understated |
| CR-2 | D2 timestamp mislabel | Carry true `observation_time` per signal record | Provenance-completeness metric must count signal timestamps as wrong |
| CR-3 | D3 logistics flag | Append port alerts before `_finish` | Logistics under-flags port risk |
| CR-4 | D4 narrative guard | Match numbers to (field, horizon) positions | Keep LLM disabled in all benchmarks |
| CR-5 | Missing tags | Create `v2-phase5/6/7` tags on their commits (`856cc09`, `8459e9f`, `b4dcc24`; confirm first) | Preservation tests keep skipping |

Benchmarks will run Phase 7R **as is** and report these defects next to the affected metrics.

## Addendum, 11 Dec 2026: found by the validation evidence checks (not fixed, frozen code)

* **D5. The narrative number guard misreads ranges.** `risk_assessment_agent._NUM` rejects a match preceded by `-`, so
  in `11.2%-12.2%` it reads the upper bound as `2.2%`. All 8 of 28 template narratives that failed the guard failed for
  this reason. Effect: an LLM rewrite that keeps the template's range would be rejected. Proposed change request: do not
  treat a `-` that follows `%` or a digit as part of an identifier.
* **D6. "model interval" wording.** The reported interval is a Wilson interval of the observed event frequency in the
  validation calibration bin (`mapsc/forecast/predict.py`), not an interval around the node's probability. 63 of 112
  reported probabilities on 30 val networks lie outside their own interval. Proposed change request: rename it in the
  narrative ("observed frequency for similar predictions").
