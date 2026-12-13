# Research decisions log
| # | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-12-13 | New code under `research/pharma_mas_forecasting`; existing mapsc imported, not modified | brief |
| D2 | 2026-12-13 | Regenerate gitignored `data_v2` with documented command; verify vs `MANIFEST_v2_content.json` | data absent in checkout |
| D3 | 2026-12-13 | Create untouched `holdout_iid` (400 fresh-seed networks, separately versioned "v2x"), used once at the end | earlier test networks used in development/reporting |
| D4 | 2026-12-13 | Equal information: all architectures see the same 150 as-of Phase-3 columns, partitioned among six specialists | fair comparison; extra buyer-books/propagation excluded from primary |
| D5 | 2026-12-13 | Same learner class (LightGBM-small) for centralised model and specialists; others as baselines | avoid model-class confound |
| D6 | 2026-12-13 | Meta-learners trained on out-of-fold (network-grouped, 3-fold) train predictions; val for early stopping/selection; test/holdout untouched for tuning | no leakage in stacking |
| D7 | 2026-12-13 | LLM coordinator (E6) not executed: no API access in sandbox | honest scope |
| D8 | 2026-12-13 | E13 operational simulation not executed; existing Phase 5/7R pipelines unchanged | scope/compute; documented |
| D9 | 2026-12-13 | arxiv.org unreachable → literature verification limited to search snippets; flagged | network allowlist |
