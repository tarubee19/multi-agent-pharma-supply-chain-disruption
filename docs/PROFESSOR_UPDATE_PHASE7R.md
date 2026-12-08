# Technical progress update: Phase 7R (two-workflow architecture)

## 1. What changed in the research direction

The system is now split into two workflows that are never confused.

1. **Before disruption: proactive risk intelligence.** Six specialist agents run in parallel: weather, logistics,
   supplier operations, regulatory, financial and network dependencies. A Coordinator combines their findings and
   handles missing, late or contradictory evidence. A validated statistical model (Phase 3) produces the disruption
   probabilities for 7, 14, 30 and 60 days. An LLM Risk Assessment agent writes per-supplier reports and a
   network-level summary; it explains the numbers but cannot create or change them. The system **recommends**
   preparedness actions to humans, and only human-accepted and actually completed actions change the network.
2. **After a confirmed disruption: recovery.** Recovery starts only when reliable **observable** evidence confirms a
   disruption: an authoritative report, two independent reports, or an observed line stop. It optimises network-wide
   recovery from the latest observed state, passes deterministic compliance and safety checks with an authorised
   gateway, and is executed week by week through the simulator's physics.

Phases 1–6 and the original Phase 7 architecture are preserved unchanged and remain reproducible baselines. No data was
regenerated and no forecaster was retrained.

## 2. What was implemented

* **Workflow A:** parallel specialist agents (LangGraph fan-out / fan-in) with a modular registry, an evidence
  aggregator with one bounded follow-up round, a forecasting step (Phase 3 + validated fusion), the LLM Risk
  Assessment agent with a guard on numbers, and a preparedness ledger (recommended → accepted / rejected →
  completed / failed / expired).
* **Workflow B:** an observable-only confirmation agent, a recovery optimiser rebuilt from the Phase 5 formulation
  with ten documented physical corrections, a week-by-week execution policy that uses only the simulator's real
  levers, and the Phase 7 compliance, safety and authorisation mechanisms.
* **Testing:** 22 new tests; full suite 137 passed, 0 failed.

## 3. Key results (all simulated; small samples; no superiority claimed)

| Topic | Result |
|---|---|
| Parallel specialist investigation | Works: about 99 % of cycles show full time overlap; failures and timeouts are recorded, never silent |
| Does specialist coordination improve probabilities? | **No significant improvement** over Phase 3 on held-out test data at any horizon for the validation-selected model. Reorganising the same signals gave a tiny gain at 30 days (not the selected variant); genuinely additional information (the buyer's own ledger, network propagation) added nothing; specialists alone were worse. The specialists' demonstrated value is explanation and evidence quality, not accuracy |
| Separation of prediction and recovery | Verified: a 99 % predicted risk never triggered recovery; 0 recovery actions before observable confirmation in 36 end-to-end runs |
| Plan vs physical execution (the old unmet-demand problem) | **Partially resolved.** Main root cause found: the old optimiser treated all outstanding orders as certain to arrive, even from failed suppliers. On test, executed shortage went from 3.4× the plan (old) to 0.86× (new, true conditions) and 1.23× (new, realistic estimates). Case-level error remains (WAPE 0.36 controlled, 0.62 realistic) |
| Does recovery reduce shortages? | Not demonstrated: about unchanged versus the default buyer, because post-disruption shortages were mostly capacity-bound |
| Human preparedness | Accepting recommendations reduced unmet demand by 2.4 % but raised cost by 23 % on 12 cases (over-preparation, dominated by one network) |
| Early warning before confirmation | Assessable for only 1 of 8 confirmed disruptions in the 12 cases (lead 161 days); the others were already ongoing at the start |

## 4. Honest assessment

The architecture now matches the research objective. Prediction, human preparation and confirmed-disruption recovery
are separated, traceable and safe. The plan-vs-execution consistency is substantially better and explained. However,
three of the central research claims are **not yet supported**:

1. specialist coordination improving prediction;
2. preparedness improving outcomes at acceptable cost;
3. the recovery optimiser beating the default buyer.

These are the questions for the consolidated evaluation phase (Phase 8), together with:
* a real-LLM run (pending API access);
* larger case sets for early-warning lead time;
* cost-aware preparedness thresholds chosen on validation;
* the remaining physics gaps in the recovery model.

## 5. Where to look

* `docs/v2/PHASE7R_REPORT.md`: full report, all tables and limitations.
* `docs/v2/PHASE7R_DESIGN.md`: design and gap diagnosis.
* `docs/ARCHITECTURE.md` §0: diagram.
* `results/v7r/`: raw results.
