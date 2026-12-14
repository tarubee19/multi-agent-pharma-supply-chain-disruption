# MASTER PROGRESS (2026-12-13)
| Stage | Status |
|---|---|
| Repository audit | done (RESEARCH_AUDIT.md) |
| Literature | PARTIAL: 3 anchor papers via search snippets only (arxiv.org unreachable; paper 3 id unverified); broader review not done |
| Dataset regeneration + verification | done: 257/257 hashes, counts, overlap, timestamps, as-of invariance |
| Fresh holdout (400 networks) | generated and evaluated once (final_holdout.py) |
| E1 baselines (LR, RF, XGB, LGBM, GRU) | done |
| E2–E5 architectures A–E | done (test, 4 OOD, holdout) |
| E6 LLM coordinator | NOT RUN (no API access) |
| E7 availability, E8/E8b noise-delay-contradiction, E9 OOD, E10 budget, E11 ablations | done |
| E12 early warning | done (test, holdout) |
| E13 operational simulation | NOT RUN |
| Statistics | paired network bootstrap, Holm on test family; holdout reported uncorrected |
| Manuscript draft | written from results (paper/manuscript.md); literature section incomplete |
| Tests | 10 research tests pass; full suite (original + research): 166 passed, 5 skipped, 0 failed after regenerating the gitignored Phase 4 cache (EXPERIMENT_LOG, Phase 3) |
| Open | broader literature review; stronger/other learners; real LLM comparison; multi-seed learner variability; operational simulation |


## Status after Phase 3 (final consolidation)
- Done: 5-seed validation; E_aug (failure-trained single agent) implemented with the D/A_aug protocol; consolidated table (7 variants × 4 H × 4 availabilities); Holm-corrected primary contrasts (D vs A_aug/E_aug: 0/32 significant, 31/32 equivalent within 0.5%); architecture-property analyses P1–P4b over 5 seeds with identical attribution definitions; seed-budget decision (5 seeds adequate); original test suite green (166 passed, 5 skipped); architecture diagram (figures/architecture.png); manuscript updated with the matched-training section, limitations and appendix table.
- Central answer: decomposition gives no demonstrated predictive advantage beyond failure-aware training.
- Open before submission: (1) original-source literature verification (needs arxiv.org, doi.org, api.crossref.org access) and a novelty statement; (2) replicate silent-corruption analysis over multiple corruption draws/network bootstrap; (3) larger test set or second generator seed lineage; (4) optional: second learner family, failure models matching deployment; (5) copy-edit manuscript, regenerate figures with the final table, decide venue framing.
- Not started by design: E6, extra agents, E13.

## Phase 5 status
- G2 retrain (3 seeds) done; G2 per-type done; GRU seed 0 done (confounded baseline; seed 1 not run); manuscript sections 5.4-5.9 added. Pending: literature (blocked), PAPER_CLAIMS update, optional GRU val-selected-budget rerun.

## Phase 6: fair-budget GRU (3 seeds) and evidence audit
See docs/PHASE6_FINAL_SUMMARY.md, docs/EQUIVALENCE_AUDIT.md, results/final/grufair_*.csv, results/final/equivalence_audit*.csv, manuscript 5.7b. Fair GRU: D vs A_aug 15/16 superior-negligible, vs E_aug 14/16 equivalent; no practically meaningful difference; reused G1 test split.
