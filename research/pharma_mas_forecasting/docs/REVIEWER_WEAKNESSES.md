# Skeptical-reviewer list of remaining weaknesses (Phase 7)

**Fatal-for-claims (the paper must not claim these)**
1. Synthetic benchmark only, built by the authors; two generators from the same authors share schema and specialist partition. Nothing here transfers to real pharmaceutical data without evidence.
2. No novelty or positioning claim can be supported: primary literature could not be read (arXiv/DOI/Crossref unreachable). `docs/LITERATURE_VERIFICATION_STATUS.md`.
3. G1 equivalence is retrospective: margin chosen after test contrasts were seen (first 0.5% margin, then a 3x wider validation-derived margin). Only the fresh-G2 equivalence is pre-registered.
4. 'Operational value' is not measured for humans: no auditability study, no decision outcomes, no privacy/latency measurement.

**Design weaknesses**
5. Equal-information but not equal-capacity: LightGBM with shared untuned settings; centralised and decomposed models were not independently tuned (both families).
6. D is evaluated with a failure-training schedule (q in {0,.2,.4}); only persistent per-network failures; structured/temporal failure not covered.
7. The practical margin is tied to one alert rate (5%) and one exchange-rate rule; a different alert budget changes it; 'equivalent' means 'within this margin'.
8. Fair GRU: 3 seeds, untuned beyond epochs/hidden size, evaluated on the reused G1 test split; the statistically detectable D advantage cannot be attributed (A_aug is slightly worse than A).
9. Test split reuse: G1 test used throughout Phases 2-7 for reporting (design choices on validation only). The final holdout was evaluated once (Phase 1) and not reused, so the later G1 analyses are not independent confirmation.
10. Per-type and corruption analyses are exploratory; provenance reference map is an author assumption; corroboration measured only for D.
11. Seeds: 5 (G1), 3 (G2, GRU) vary training randomness only; network variance is bootstrapped; generator-level variance is two generators.
12. Fault-localisation experiment: a single injected feed per network with three synthetic mechanisms; diagnostic statistics were chosen by us; the model-free input baseline shows what a trivial detector achieves; reused G1 test split.

**Presentation**
13. Many tables and phases; a reader without the repository needs the consolidated evidence table (5.10) first. Abstract must report negative findings first.
14. Reported effect sizes are tiny (<=0.002 log loss); statistical significance in the GRU results should not be read as value.

15. Fault localisation follow-up: centralised native diagnostics (group TreeSHAP) were defined after the first result; E_aug attribution covers only its all-feature agent booster; other centralised diagnostics (e.g. per-feed leave-out retraining, learned feed-detectors) were not tried; a model-free cross-feed consistency detector for shuffles was not built; residual D advantage on shuffles may reflect specialist isolation, untested.
