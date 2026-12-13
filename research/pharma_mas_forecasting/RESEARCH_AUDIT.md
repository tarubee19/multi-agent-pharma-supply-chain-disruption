# Research audit of the existing MAPSC repository

Scope read: README, docs/DATASET.md, docs/RESULTS_SUMMARY.md, docs/v2/PHASE2, PHASE3_REPORT, PHASE7R_REPORT, and code in
`mapsc/forecast`, `mapsc/sim2`, `mapsc/agents_v2/{specialists,fusion}.py`, `mapsc/benchmarks/stats.py`. Remaining phase
docs (PHASE4–6, PHASE7R_DESIGN, ARCHITECTURE*) were not read line-by-line; they concern recovery/optimisation, which this
study does not repeat. Nothing in the existing project was modified.

## What exists (verified in code or reports)
* **Dataset**: PharmaNet-Disrupt v2 generator (`mapsc.sim2`), hidden latent supplier health, timestamped signals/alerts
  (event/publication/ingestion/observation times), as-of filtering. `data_v2/` is **gitignored and was absent**; it was
  regenerated here with the documented command (see DATA_LEAKAGE_AUDIT.md for verification).
* **Phase 1/3**: labels `y7,y14,y30,y60` (new onset in (t,t+H], active nodes excluded, right-censored masked);
  150 as-of features; logistic/HGB/RF/LightGBM; Phase 3 AUROC 0.68–0.73, AUPRC 0.10–0.18 on test.
* **Phase 7R**: six *deterministic* specialists + Coordinator (`specialists.py`), LangGraph fan-out; probabilities only from the
  Phase 3 model; fusion experiment (stacking on feature groups) was null.
* **Phase 5/6/7**: recovery/stochastic optimisation experiments (not repeated).

## Reuse map
| Item | Decision |
|---|---|
| `sim2` generator, `forecast.labels`, `forecast.features`, `forecast.dataset.build_table`, `forecast.evaluate` | reuse **unchanged** via `src/adapters/mapsc_adapter.py` |
| `agents_v2.fusion.group_of` (feature→specialist) | reuse via adapter; the "corroboration" group is re-assigned (documented) so six specialists partition all 150 columns |
| `agents_v2.specialists` (rule-based evidence agents) | **not reused for probabilities**; its contradiction/stale logic is re-implemented in vectorised form for training-scale coordination features |
| `mapsc.benchmarks.stats` | concepts reused; paired network bootstrap re-implemented for speed |
| Buyer-books / propagation extra info | not used in the primary protocol (information-equivalence); possible sensitivity analysis |
| LLM narrative path | not used; no LLM API reachable/credentialed |

## Needs new implementation
Per-specialist learned agents with basic/deep views and availability; structured coordination features; follow-up budget;
late-fusion and stacking baselines; all-information agent; availability/noise/contradiction perturbations; LightGBM/XGB/GRU
baselines under one protocol; early-warning event metrics; fresh holdout; paired statistics; tests.

## Already answered (not repeated)
Forecasting skill of Phase 3 models; OOD calibration degradation (severity/noise); fusion of regrouped features adds
nothing significant; recovery planning results.

## Scientifically open (this study)
1. Does *coordination* (corroboration, contradiction, staleness, missingness, follow-up) improve calibrated forecasts, vs
   centralised ML and vs plain late fusion, when all models see the same information?
2. Does decomposition into agents help **when information is partially unavailable** (agent failure / non-sharing)?
3. Robustness to delayed/noisy/contradictory signals and OOD.
4. Early-warning lead time and false-alert burden.

## Existing results that CANNOT support our claims
* Phase 3 test results: test networks 0–399 were used for reporting in earlier phases; test networks 0–29 were used in Phase 7R
  development → not a clean holdout (hence the new `holdout_iid`).
* Fusion null result tested regrouping, not coordination (PHASE7R_REPORT §6.1) → says nothing for or against our hypothesis.
* Phase 5/7R operational results used different tasks.
* Phase 7R early-warning evaluation (9 events) is too small.
* Everything is synthetic; no real-world claim is supported.
