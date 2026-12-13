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
| D10 | 2026-12-13 | Added A_aug (failure-augmented centralised model) as a fair rival after seeing that D beat clean-trained A under unavailability | otherwise the robustness comparison would be confounded by training distribution; added BEFORE the holdout was evaluated; reported as a post-hoc control |
| D11 | 2026-12-13 | Follow-up budget selected on validation (b*=6 everywhere) | pre-specified rule; the result shows budgets <6 never pay off |
| D12 | 2026-12-13 | First decoy-injection test judged too weak (no effect); added E8b (100/300%) | documented; both reported |
| D13 | 2026-12-13 | Holdout design frozen before evaluation; no changes after | protocol |
| D14 | 2026-12-13 | stats_compare.py restructured (full metrics only for headline pairs) after a 30+ min run | compute only; no result-dependent change |

## D15 — Multi-seed design (5 seeds, test only)
Seeds vary only model randomness and OOF fold assignment; splits/hyperparameters/budget fixed; holdout not re-evaluated. Seed SD and network CI reported separately plus two-way bootstrap. 10 seeds not run (compute); CIs conservative enough that conclusions (all hinge on effects ≥ ~3 seed SDs) are unlikely to change; revisit if a claim sits within 1–2 seed SDs.
## D16 — API-shortage: pooled per-type AUROC must not be reported
Per-type AUROC is reported tier-matched (positives vs same-tier negatives); pooled values retained only as a labelled artefact. No benchmark/label/holdout change.
## D17 — E6 (LLM coordinator): DEFERRED
Reasons: (1) the programme's own evidence says the coordinator's rule-based layer adds ≤0.3% log loss beyond failure-aware training, so an LLM layer has no demonstrated headroom to exploit on this benchmark; (2) an LLM must not emit numbers, so it could only re-weight/select already-computed evidence — that is the same function the learned meta-model performs, and an uncontrolled LLM comparison would confound model, prompt and information; (3) literature verification is incomplete (blocked hosts), so the novelty/baseline context for E6 is unverified. A justified future E6 would be a *pre-registered, controlled* design: identical structured evidence packets as D; LLM restricted to choosing follow-up requests/contradiction labels from a closed schema (JSON-validated, no probabilities); pinned model version, temperature 0, fixed prompts; ≥5 repeated trials per packet; compare against D's rule-based coordinator on the val-selected metric, paired on networks; report cost, latency and schema-failure rate; run first on val, test once, holdout once. Trigger to run it: a scenario where D's rules demonstrably leave headroom (e.g. an oracle-coordinator gap) — not yet shown.

## D18 — E_aug protocol (single agent trained under failures)
Matched to D/A_aug: same availability matrices, folds, meta family; only the agent's inputs differ. Result in EXPERIMENT_LOG (Phase 3). No new agent types added.
## D19 — Seeds: stay at 5 (see seed_budget analysis); revisit only if a headline contrast sits within 1 seed-SD of its CI boundary.
## D20 — Architecture-property claims limited to "native auditability / interface", not accuracy or isolation, because P1–P4 found no measurable advantage.
## D21 — Literature verification still blocked (arxiv.org / doi.org / api.crossref.org return proxy 403); one connectivity check was made in Phase 3 (blocked); no workaround attempted. No E6 justification emerged: E_aug removes the last asymmetry between decomposed and monolithic training, leaving ≤0.25% gap — E6 stays deferred (D17).

## D22 — Primary family and equivalence margin (declared at final analysis)
Primary family = D−A_aug and D−E_aug over 4 availabilities × 4 horizons (32), Holm-corrected, two-way bootstrap. Equivalence margin δ = 0.5% of the cell's A_aug log loss (our choice, exploratory). No claim of superiority is made from clean-trained comparators alone.
## D23 — P1 definitional equivalence
Attribution comparisons must use one definition and a common row set; native (specialist lift vs TreeSHAP) kept only as secondary and labelled non-equivalent.
## D24 — Silent-corruption results are hypothesis-generating
Single corruption draw/fixed test set; to be replicated over several corruption draws and network bootstrap before any isolation claim.
## D25 — Contribution framing
Strongest defensible contribution: a controlled, matched-training negative/conditional result — "the apparent benefit of multi-agent decomposition under partial observability is explained by failure-aware training" — plus the reproducible benchmark/leakage-audited protocol. Not: superiority, novelty, deployment readiness.

## D26 — Prespecified practical equivalence margin (Phase 4; supersedes the exploratory 0.5% margin of D22)
Rule (frozen in `results/final/margin.json` BEFORE the corruption replication, generator-2 and GRU results were examined; derived on VALIDATION only): delta_H = log-loss change that corresponds to 1 percentage point of sensitivity (share of positive node-days captured) at a 5% alert rate, using the empirical exchange rate between the centralised clean-trained and failure-trained models under persistent feed failures (q = .25/.5/.75, 5 seeds). Values: H=7 0.00064; H=14 0.00135; H=30 0.00179; H=60 0.00316 log loss. Disclosure: Phase 3 test-split contrasts had been inspected before this rule was written; the rule uses only validation data and an operational anchor, and sensitivity analyses at half the margin and at the old 0.5% margin are reported.
Verdict vocabulary (src/evaluation/equivalence.py): superior / inferior (Holm-corrected two-sided test against 0), EQUIVALENT (bootstrap TOST, Holm), non-inferior only, inconclusive; statistically detectable differences inside the margin are flagged 'practically negligible'. Non-significant ≠ equal: only TOST-supported cells are called equivalent.
## D27 — Second generator (G2) design and use
G2 is a separate implementation (src/generator2/gen2.py) with different network structure, precursor-scheduled event mechanism, lognormal lead/duration, heavy-tailed signal noise, partial operations visibility for API nodes; schema identical (150 columns) so frozen models can be scored. Base hazards were set once to give ~5% H=30 onset rate; no architecture result was used to tune G2. G2 test networks are used for frozen evaluation and one retraining protocol only; no tuning on them.
## D28 — Second model family = GRU over K=4 biweekly snapshots; hyper-parameters fixed and untuned for every GRU architecture; same meta family; 2 seeds (compute).
## D29 — Corruption replication: 3 mechanisms (shuffle, noise, stuck-at-median) × 5 severities/conditions × 6 feeds × 2 independent draws × 40% network subsamples, H=30/60, raw probabilities, up to 5 seeds (as completed).
