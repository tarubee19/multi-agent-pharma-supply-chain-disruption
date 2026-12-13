# Architecture

Information equivalence: all architectures consume the same 150 as-of features. Six specialists partition them (disjoint,
complete; test `test_partition_complete_disjoint`): weather 6 (storm forecasts, regional event reports), logistics 17
(port forecasts, trade index, lead-time deviation), operations 80 (OTIF/fulfilment/responsiveness/utilisation **and** the four
quality signals, as in Phase 7R's operations group, plus quality/allocation/planned alerts and event-report counts),
regulatory 13 (warning letters, Form 483, CAPA, closures, rumours/duplicates/resolution confidence), financial 22, network 12
(static topology, tier/region, source-diversity, vague regional alerts). The operations group is large because the
data generator's quality and operational signals are 9 statistics each; this imbalance is a design property.

```
 observable records (as-of t) ──► 6 specialist agents (own columns only; ML models, 3-fold OOF on train)
                                      │ finding: p_basic, p_deep, staleness, missing share, evidence count, availability
                                      ▼
                              Coordinator (no probabilities)
          corroboration · contradiction rules · staleness · missingness · bounded follow-up (deep view) · failure masking
                                      ▼ coordination features
                              fitted GBM meta-model  ──► calibrated probability  (+ provenance record / explain_row)
```
Architectures: A centralised model; B independent specialists; C1 mean-logit, C2 logistic stacker, C3 GBM stacker (late fusion
of full independent outputs); **D** = C3 + coordination features + follow-up budget; E one all-information agent (basic/deep
views of all columns + global coordination features + same meta family); F LLM coordinator (interface only; not run).
Probabilities: only fitted ML models emit probabilities; the Coordinator emits features. An LLM never produces numbers.
Follow-up: a specialist's *basic* view uses cheap summary columns; the Coordinator may request the *deep* view (full group)
from at most `b` specialists per (node, day), chosen from observable basic findings, staleness and contradictions. `b` is
selected on validation log loss. Communication overhead = queried specialists per row.
Hospital adapter design: see docs/deployment_design.md.
