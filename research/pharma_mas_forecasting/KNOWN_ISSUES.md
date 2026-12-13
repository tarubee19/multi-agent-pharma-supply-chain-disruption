# Known issues / limitations
1. arxiv.org unreachable: anchor papers unverified beyond search snippets; paper 3's arXiv id looks anomalous.
2. All data synthetic; hazard coefficients expert-set; no real-world claim possible.
3. `operations` specialist holds 80/150 columns (quality+operational signals), so "six agents" are unequal.
4. Earlier-phase `test`/OOD splits are not untouched; the holdout is.
5. Specialist and centralised models share one learner class; conclusions may differ for other learners.
6. No LLM experiment (no API access); no operational simulation (E13).
7. Original MAPSC test suite needs the gitignored `cache/v2p3/` tables; absent in a fresh checkout. We supplied copies of our identical val/test tables there to run it.
8. Learner randomness: only seed 0 for learners (availability seeds 0–2 only for E7); no multi-seed variance for model training.
9. Holdout paired statistics are not multiplicity-corrected; test-split family is Holm-corrected within horizon only for log loss.
10. A_aug was added post hoc (before holdout evaluation) — see D10.

## Phase 3 status
- Literature original-source verification remains INCOMPLETE (hosts blocked). Needed: allow `arxiv.org`, `doi.org`, `api.crossref.org` (+ publisher hosts), then re-run the verification pass in docs/literature_review.md.
- Original test-suite failure: RESOLVED (166 passed, 5 skipped; caches regenerated).
- P1 reference map (event type→specialist) is an author assumption.
- 5 seeds only; 400 test networks dominate uncertainty.
