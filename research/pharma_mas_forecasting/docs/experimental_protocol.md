# Experimental protocol (written before the architecture results were inspected)

**Common design.** Task: P(new disruption onset at supplier node i in (t, t+H] | information observed by t), H∈{7,14,30,60}.
Risk set and labels: Phase 1 definition, unchanged. Unit: (node, prediction day). Statistical unit: **network**.
Information: every architecture uses the identical 150 as-of features (partitioned among six specialists, disjoint and complete;
verified by test). Splits: train (2000 networks, biweekly rows) → agents/meta-models; val (400) → budget selection and calibration;
`test` (400) and four OOD splits → reported (already seen in earlier phases for *other* models, never used for tuning here);
`holdout_iid` (400 fresh networks) → evaluated **once**, after all design decisions are frozen.
Statistics: paired network-cluster bootstrap (B=1000 for log loss/Brier exact; B=200 for AUROC/AUPRC), 95% percentile CIs,
effect size = diff / bootstrap SD, bootstrap two-sided p, Holm correction within each experiment family. Learner seeds: 0
(point estimates); availability seeds 0–2 for E7/E10; see EXPERIMENT_LOG for what was actually run.
Primary metric: **log loss** (proper score, probabilities are used for decisions), secondary AUPRC, AUROC, Brier, ECE.
Headline claim threshold (pre-registered): an architecture "improves" on another only if the paired 95% CI of the log-loss
difference excludes 0 at the horizon AND Holm-adjusted p<0.05 across the family; practical relevance is judged by effect size.

| Exp | Hypothesis | Independent vars | Baselines | Acceptance / how to read |
|---|---|---|---|---|
| E1 | GBMs ≈ LR; all beat base rate (Phase 3 finding) | learner | LR, RF, XGB, LGBM, GRU | all beat base rate in CI; document ranking |
| E2 | Single specialists are weaker than the centralised model; specialist value differs | specialist | A | per-specialist AUROC/AUPRC vs A |
| E3 | Late fusion of independent agents ≈ A; learned stacker > mean | fusion rule | A, B | paired diff vs A |
| E4 | **Coordination features improve over plain late fusion (D vs C3)** | coordination features, follow-up budget | C2, C3, A | D−C3 log loss CI excludes 0 |
| E5 | Decomposition costs nothing vs one all-information agent (D vs E) | decomposition | E, A | paired diff |
| E6 | LLM coordinator vs deterministic | — | — | **NOT RUN** (no API access) |
| E7 | Agents degrade more gracefully than clean-trained centralised models when specialists are unavailable; dropout-trained A_aug is the fair rival | availability q∈{0,.1,.25,.5}, per-network persistent | A, A_aug, E, C*, D | D vs A_aug at each q |
| E8 | Coordination helps under noisy/delayed/contradictory signals | drop-rate, delay, injected decoy alerts | same | see results |
| E9 | OOD: topology/severity/signal shifts | 4 OOD splits | same | calibration slope/intercept reported |
| E10 | Failure tolerance and communication budget | follow-up budget b, failures | D_b* | log loss vs b; messages per row |
| E11 | Each Coordinator function matters | removal of corroboration, contradiction, staleness, missing, follow-up; per-specialist removal | D | paired diff vs D |
| E12 | Early warning: recall/lead at fixed alert budget | architecture | A | event recall, lead, FA per supplier-month |
| E13 | Operational (hospital) simulation | — | — | **NOT RUN** (scope; existing Phase 5/7R pipeline unchanged) |

**Negative results are reported.** If D does not beat C3/A, that is the finding; PAPER_CLAIMS.md is written from results only.
