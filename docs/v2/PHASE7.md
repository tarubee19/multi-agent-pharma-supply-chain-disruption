# Phase 7: dynamic hybrid multi-agent architecture (implementation report and user guide)

> **Historical (Phase 7 orchestration layer).** Preserved unchanged. The final architecture is Phase 7R
> ([`PHASE7R_REPORT.md`](PHASE7R_REPORT.md)), which reuses Phase 7 compliance, safety, authorisation, gateway and audit.

Design: `docs/v2/PHASE7_DESIGN.md` (written before implementation). Architecture and diagram:
`docs/v2/PHASE7_ARCHITECTURE.md`. Code: `mapsc/agents_v2/`. Tests: `tests/test_v2_phase7.py`. Experiment:
`experiments/v2_p7_experiments.py`. Traces: `experiments/v2_p7_traces.py` → `results/v2/phase7/traces.md`.

**What Phase 7 is.** An architecture and implementation milestone. It shows that specialised agents can coordinate the
existing prediction, diagnosis, scenario, optimisation and closed-loop components through stateful, conditional,
auditable orchestration with non-bypassable safety.

**What it is not.** It does not show that the hypothesis is proven, that the agents improve supply-chain outcomes, or
that the system is network-wide globally optimal or ready for real-world deployment. The optimiser finds the best
feasible solution of the Phase 5 LP under its stated assumptions and nothing more.

## 1. What the architecture does

On each weekly simulator decision day, newly observable information (alerts with `observation_time ≤ t`, the buyer's
own books, observed operational series) enters a LangGraph cycle. A Coordinator decides, from the shared state, which
specialists are needed:
* information extraction;
* entity resolution and diagnosis;
* a risk reassessment;
* a scenario update;
* a network-wide re-optimisation;
* or nothing.

Any proposed plan must pass deterministic compliance and safety checks before an execution gateway commits it to the
unchanged physical simulator. Every step is a typed, traceable message.

## 2. Why multiple agents for this problem

The research objective is to predict disruptions early and coordinate network-wide decisions. That involves
heterogeneous capabilities with different information needs, failure modes and trust levels:
* text interpretation;
* calibrated ML forecasts;
* physics-based diagnosis;
* probabilistic scenarios;
* mathematical optimisation;
* hard pharmaceutical and physical rules.

Making them separate agents with separate tool permissions:
1. lets evidence decide what runs (a warning letter warrants a risk reassessment, not necessarily a re-plan);
2. confines LLMs to interpretation and routing, while every number stays tied to its deterministic tool;
3. makes compliance and safety a structural gate rather than a convention;
4. leaves a decision record a human can audit.

The optimisation itself remains a single network-wide LP over all products, links and shared capacities. The agents
decide *when* to run it and *whether its output may execute*.

## 3–5. Agents, LLM/deterministic separation, communication and delegation

See `PHASE7_ARCHITECTURE.md` §2–§4. In summary:

| Agent | Implementation | Uses |
|---|---|---|
| A Coordinator | LLM, rules or fixed sequence | routing only |
| B Monitoring | deterministic, optional LLM | alerts as of t, resolver |
| C Diagnosis | hybrid | Phase 6 state and PIML diagnosis; LLM may only rank resolver candidates |
| D Forecasting | deterministic | Phase 3 RiskForecaster |
| E Scenarios | deterministic | Phase 4 generator and Phase 6 branches |
| F Planning | deterministic | Phase 5 LP from the Phase 6 current state |
| G Compliance | deterministic | rules |
| H Safety and gateway | deterministic | checks and authorisation |
| I Audit | template or LLM | grounded in recorded facts |

**Communication** is by Pydantic messages with full provenance (`MessageMeta`). **Delegation**: the Coordinator emits a
`CoordinatorDecision` (action, allowed set, reason, source), and LangGraph conditional edges route to the specialist,
which returns its typed message and control to the Coordinator.

## 6. Event-driven updates and conditional routing

* One graph invocation per hook day.
* The Monitoring agent processes only alerts not yet processed (duplicates and reposts are dropped and cannot
  trigger actions).
* The routing rules and materiality thresholds are explicit (`config.py`); see `PHASE7_ARCHITECTURE.md` §4.
* Feedback loops: a compliance rejection causes a bounded re-plan, and specialists return to the Coordinator.
* Termination is guaranteed by per-cycle budgets and the LangGraph recursion limit.
* Example routes from real runs:

| Cycle type | Route |
|---|---|
| quiet weeks | `monitor → coordinator → END` (11.3 of 26 cycles per run) |
| early warnings | `→ forecast → audit` (immaterial) |
| disruption reports | `→ diagnose → forecast → scenarios → plan → compliance → safety → execute → audit` |

## 7. Reuse of Phases 1–6 (no numerical logic duplicated)

| Phase | Reused component |
|---|---|
| 3 | `build_features` + `RiskForecaster.predict_features` (forecasting agent; equality with Phase 4 `node_risk` tested), `resolve`, `observable_tables` |
| 4 | `ScenarioGenerator.generate` with diagnosed-active nodes excluded |
| 5 | `milp.solve` (through Phase 6 `reopt.solve`), `data.build`, `regulatory_holds` |
| 6 | `build_state`, `observed_events`, `diagnose` (v1 online PIML), `refresh_risk`, `attach`, `make_pdata`, `decompose`, `LogPolicy`, `World` (evaluation only) |

* **Baseline:** Phase 6 `run_closed_loop` is unchanged and remains callable (baseline B0, tested).
* **Adapters, all inside `agents_v2`:**
  * `build_cycle_state` (adds LLM-resolved events, labelled uncertain);
  * the planning horizon is separated from the run window (`horizon_weeks`).

## 8. Safety and pharmaceutical constraints

* Compliance rules G (R1–R4) and the safety checks H are deterministic. The gateway refuses any commit without a
  single-use authorisation bound to the plan hash, decision day and current state digest.
* LLM outputs are schema-validated choices among enumerated options. They cannot alter numbers or override a rejection.
* **The simulator's pharmaceutical rules are simplified:**
  * eligibility = approved link set;
  * dosage-form and cold-chain capability is derived from what a site already makes;
  * holds come from reported alerts;
  * there is no GMP, filing or inspection model, and qualification and capacity reservation are not executable.

  This is not real-world regulatory compliance.

## 9. Deterministic fallback

* `MAPSC_LLM_PROVIDER=none` (the default), an unavailable provider, a timeout, invalid JSON or an out-of-set answer:
  the Coordinator uses the B2 rules (decision source `fallback`).
* The monitoring interpretation becomes `unknown` and the audit narrative uses the template.
* In the experiment, B3f (an LLM that always fails) fell back on all 802 routing decisions, completed every run, and
  produced exactly the B2 decisions and costs.

## 10. Configure and run

```bash
pip install -r requirements.txt          # adds langgraph, pydantic
# optional LLM (keys ONLY via environment variables; never in code or files):
export MAPSC_LLM_PROVIDER=openai         # or anthropic | mock | none (default)
export MAPSC_LLM_MODEL=<model name>
export MAPSC_LLM_API_KEY=<key>           # read from the environment only
# optional: MAPSC_LLM_BASE_URL, MAPSC_LLM_TIMEOUT, MAPSC_LLM_MAX_TOKENS, MAPSC_LLM_PRICE_IN/OUT (USD per 1k tokens)
```

```python
from mapsc.agents_v2.runner import MultiAgentRunner
from mapsc.agents_v2.config import OrchestrationConfig
from mapsc.agents_v2.llm_config import LLMClient
runner = MultiAgentRunner(world, twin, tables, forecaster, generator, duration_model, kcap,
                          cfg=OrchestrationConfig(mode="dynamic"),     # fixed | dynamic | hybrid
                          llm=LLMClient.from_env(), seed=1000 * i)
result = runner.run(t0)      # result["trace"], result["log"], runner.ctx.messages, runner.ctx.audit
```

* A complete runnable example is `experiments/v2_p7_traces.py` (`runner()` builds a test network).
* The model, provider and configuration are recorded in `CoordinatorDecision.meta.model_version` and in
  `llm.describe()`.

## 11. Tests and experiments

```bash
python -m pytest -q tests/test_v2_phase7.py      # Phase 7 (29 tests)
python -m pytest -q tests                        # full suite incl. Phases 1-6 regression
python experiments/v2_p7_experiments.py          # preliminary architecture experiment (checkpointed; --budget SECONDS)
python experiments/v2_p7_traces.py               # example execution traces
```

## 12. Preliminary architecture experiment (test networks 0–5 × t0 ∈ {180, 450}, 12 cases, 26 weeks)

Identical worlds, observation streams and seeds for every configuration.

* B0: Phase 6 `run_closed_loop` (M4 configuration).
* B1: fixed orchestration through the agent graph on Phase 6 trigger cycles.
* B2: dynamic rules, invoked every week.
* B3: hybrid LLM coordination and interpretation. **No LLM API key exists in this environment**, so B3 used the
  deterministic **mock** LLM (`provider=mock`). This tests the LLM plumbing, validation and logging, *not* LLM
  reasoning.
* B3f: hybrid with an LLM that always fails.

Means per case:

| Metric | B0 | B1 | B2 | B3 (mock) | B3f (LLM down) |
|---|---|---|---|---|---|
| runs completed | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| graph cycles invoked | (7.6 replans) | 7.6 | 26 | 26 | 26 |
| cycles ended at the coordinator (no action) | — | 0 | 11.3 | 11.3 | 11.3 |
| diagnose / forecast / scenario calls | 7.6 / 7.6 / 7.6 | 7.6 / 7.6 / 7.6 | 13.4 / 14.6 / 12.8 | same as B2 | same as B2 |
| plan calls = executed commits | 7.6 | 7.6 | 11.3 | 11.3 | 11.3 |
| commits changing the decision < 1 % (unnecessary) | 0 | 0 | 0.08 | 0.08 | 0.08 |
| tool calls (failures) | — | 69.8 (0) | 125.6 (0) | 125.6 (0) | 125.6 (0) |
| agent errors / solver failures | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| compliance / safety rejections | — | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| evidence cycles not routed to diagnosis | — | 0 | 0 | 0 | 0 |
| re-plans without a new alert, line signal or schedule | — | 0 | 2.25 | 2.25 | 2.25 |
| planned-vs-observed inventory discrepancy warnings | — | 3.2 | 5.4 | 5.4 | 5.4 |
| provenance-complete messages | — | 100 % | 100 % | 100 % | 100 % |
| wall time per run (s) | 40.3 | 41.4 | 70.4 | 70.6 | 72.7 |
| mean latency per invoked cycle (s) | — | 4.65 | 2.50 | 2.52 | 2.59 |
| LLM calls (ok / failed) | — | — | — | 989 / 0 | 0 / 989 |
| LLM tokens in / out (estimated, chars ÷ 4) | — | — | — | 245,930 / 43,915 | 0 |
| routing decisions (source) | — | fixed 364 | rule 802 | llm 802 | fallback 802 |
| 26-week simulator cost, sum over 12 cases | 51.90M | 51.90M | 52.41M | 52.41M | 52.41M |
| critical unmet units, sum | 141,777 | 141,777 | 141,777 | 141,777 | 141,777 |

**Interpretation (no superiority is claimed):**

1. **The architecture coordinates the existing components faithfully.** B1 reproduces the direct Phase 6 loop
   (B0) **exactly** in all 12 cases: the same commits and identical costs.
2. **Conditional routing works and is traceable.**
   * No evidence cycle bypassed diagnosis.
   * Quiet weeks ended at the Coordinator.
   * Early warnings caused risk reassessment only, unless the risk change was material.
   * All messages carried complete provenance.
3. **Dynamic routing reacted to more observations, not better.** B2 re-planned more often than B0 (11.3 vs 7.6 per
   case). On average 2.25 of these re-plans per case were triggered *only* by planned-vs-observed inventory
   discrepancy warnings (checked on traces). Over these 12 cases B2's simulator cost was 1.0 % higher in total:
   * mixed per case, from −7.8 % to +29.9 %; one case (network 5, day 180) dominates;
   * critical unmet units identical.

   With 12 cases this is not evidence either way. It does show that more frequent re-optimisation does not
   automatically help, consistent with Phase 6.
4. **LLM value is not established.** B3 ran only with the mock LLM, which follows the rule suggestion, so its
   decisions and costs equal B2 by construction. No ambiguous in-network alert in these runs needed the LLM: 33
   ambiguous alerts, all handled by deterministic elimination or left unresolved, and 0 LLM resolutions. The real-LLM
   comparison needs `MAPSC_LLM_*` and is incomplete.
5. **Fallback works.** With a failing LLM every decision fell back to the rules, with no unsafe action and identical
   outcomes.
6. **Plan-vs-execution discrepancy persists; it is monitored, not fixed.**
   * In B0 and B1, plans predicted 0 unmet units over the next 4 weeks against 166,292 executed.
   * In B2 and B3, 0 planned against 313,216 executed (sums over the commits).
   * The in-loop monitor raised 3–5 warnings per run.
   * Planned values are never reported as achieved.

## 13. Example execution traces (from real B2 runs; rendered from recorded messages)

Full text: `results/v2/phase7/traces.md` (JSON: `traces.json`).

| # | Network, day | What happened |
|---|---|---|
| 1. Early warning before a disruption | test-00031, day 233 | An allocation notice at MFR-IN-02 led to `forecast` only. Max \|ΔF_30\| was 0.012 < 0.02, so the Coordinator ended without a scenario update or re-plan. |
| 2. High-risk supplier requiring preparation | test-00000, day 233 | A vague "EU-based manufacturer" allocation notice was resolved by elimination to MFR-EU-01. The Phase 3 F_30 for MFR-EU-01 rose to 0.127 (high risk), triggering scenarios and the LP. Stock multipliers were raised (up to 1.95), the plan passed compliance and safety, and it was committed. |
| 3. Reported disruption requiring recovery | test-00031, day 184 | A MFR-IN-02 regulatory-action report led to diagnosis (PIML-estimated loss 0.21, residual duration q50 246 d, uncertain), 63 scenarios with 3 diagnosis branches, and a recovery LP (shares shifted, stock raised), then executed. |
| 4. New observation that changes the plan | test-00031, day 240 | New evidence; diagnosis now shows observed losses of 0.79 / 0.83. The scenario availability loss rose by 0.029 against the plan in force, so a re-plan was executed (stock up to 1.81). |
| 5. Ambiguous alert requiring investigation | test-00031, day 282 | "EU plant #3" was flagged ambiguous, so `diagnose` ran entity resolution (MFR-EU-03, deterministic, confidence 0.9). The risk change was immaterial, so the plan in force continued. |
| 6. Invalid plan rejected | test-00031, day 184 | An out-of-network allocation (product 0 at unapproved MFR-US-01) was **injected** into the first proposal; the LP itself only allocates on approved links. Compliance R1 rejected it ("capable sterile_injectable line, tech transfer ~60 d, but qualification is not executable in the v1 simulator"), the Coordinator re-planned, and the compliant plan passed safety and was executed. Separately, tests show the gateway refusing tampered, forged, reused and stale authorisations. |

## 14. What is implemented

**Implemented:**
* All nine agents with distinct responsibilities and tools.
* LangGraph orchestration with conditional routing, feedback loops, budgets and termination.
* Typed messages with provenance and run isolation.
* Permissioned tools with an audit trail.
* As-of and hidden-truth protections.
* Compliance, safety and a non-bypassable gateway.
* Planned-vs-observed monitoring.
* A configurable LLM interface (OpenAI and Anthropic over HTTPS, mock, none) with deterministic fallback.
* Phase 6 baseline preserved.
* Preliminary experiment B0–B3 (+ B3f) and six example traces.

**Incomplete or not demonstrated:**
* **A real-LLM run of B3** (no API key here, and I did not ask for one in chat). The LLM HTTP paths are implemented
  but untested against a live provider.
* **Any evidence that LLM coordination or interpretation adds value.**
* **Executable capacity reservation and new-site qualification:** not supported by the v1 simulator, so compliance
  rejects them.
* **Fixing the plan-vs-execution discrepancy:** it is only monitored.
* **Live data sources:** the system responds to simulator observations only and is not connected to any real
  pharmaceutical systems.

## 15. Limitations and assumptions

* **B2 versus B0:** B2's extra replans (discrepancy-triggered) did not reduce cost on 12 cases, and B2 costs about
  1.7× the wall time of B0. The materiality thresholds were set a priori, not tuned.
* **The mock LLM is not a reasoning model.** B3 results say nothing about LLM quality. Token counts for the mock are
  estimated.
* **Entity resolution** relies on the Phase 3 resolver. Vague reports with several in-network candidates stay
  unresolved unless an LLM picks one of the candidates. Such picks enter diagnosis only as uncertain (confidence 0.5).
* **Diagnosis quality is that of Phase 6** (recall and precision about 0.5).
* **Simplified compliance rules** (§8).
* **Small preliminary experiment:** 12 cases, no statistical testing, by design. The consolidated evaluation is a
  later phase.

## 16. Acceptance criteria

| # | Criterion | Status |
|---|---|---|
| 1 | Repository inspected; design written first | met (`PHASE7_DESIGN.md` §0) |
| 2 | Genuine LangGraph multi-agent orchestration | met (`graph.py`) |
| 3 | Distinct responsibilities and authorised tools | met (permission tests) |
| 4 | LLM and deterministic agents separated | met |
| 5 | Conditional routing and dynamic delegation | met (routing tests, traces) |
| 6 | New observations trigger investigation and reassessment | met |
| 7 | Phase 3 forecasting reused | met (equality test) |
| 8 | Phase 4 scenario generation reused | met |
| 9 | Phase 5/6 planning and recovery reused | met (B1 = B0 exactly) |
| 10 | Compliance and safety cannot be bypassed | met (gateway tests) |
| 11 | Structured, traceable messages | met (traceability test; 100 % provenance) |
| 12 | As-of and hidden-truth protections | met (tests) |
| 13 | Bounded feedback and re-planning | met |
| 14 | Deterministic fallback | met (B3f; test) |
| 15 | Phase 6 baseline available | met |
| 16 | Plan-vs-execution discrepancies monitored | met (monitoring; not fixed) |
| 17 | Tests pass, including Phase 1–6 regression | met (115 passed, 0 failed) |
| 18 | Preliminary experiments run and documented honestly | met with mock LLM; **real-LLM B3 incomplete** |
| 19 | Documented entry point | met (`MultiAgentRunner`) |
| 20 | Limitations reported | met |

## 17. Files, tests and preservation

* **New:**
  * `mapsc/agents_v2/`: `__init__`, `config`, `llm_config`, `messages`, `state`, `tools`, `monitoring_agent`,
    `diagnosis_agent`, `forecasting_agent`, `scenario_agent`, `planning_agent`, `compliance_agent`, `safety_agent`,
    `coordinator`, `fallback`, `audit_agent`, `graph`, `runner`;
  * `tests/test_v2_phase7.py`;
  * `experiments/v2_p7_experiments.py`, `experiments/v2_p7_traces.py`;
  * `results/v2/phase7/`;
  * `docs/v2/PHASE7_DESIGN.md`, `PHASE7.md`, `PHASE7_ARCHITECTURE.md`.
* **Modified:** `requirements.txt` (+ `langgraph`, `pydantic`).
* **Tests:** full suite 115 passed, 0 failed (Phase 7: 29; Phases 1–6: 86).
* **Phases 1–6 unchanged:** `git diff v2-phase6` is empty for every Phase 1–6 package, report and result (tested).
