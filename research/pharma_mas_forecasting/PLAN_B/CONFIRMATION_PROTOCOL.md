# CONFIRMATION_PROTOCOL — Plan B, frozen BEFORE `planb_confirm` is opened

Status at freeze: `planb_confirm.parquet` (generator seed 20260707, 400 networks) has never been read by any model or analysis script (grep of repository code: only documentation mentions it; its byte hashes were recorded below without reading contents analytically). Authorised by the user ("Proceed with option (b)"). This is the final confirmatory test of the current Plan B hypothesis. After it: STOP (no option (c), no new architectures).

## 1. Frozen inputs (from the pilot; nothing here may change after confirmation outcomes are seen)
| Item | Frozen value / file (sha256) |
|---|---|
| Specialist selections (S-fixed / S-random) | `results/pilot/selection.json` b43a81b4…5e |
| Team selection | `results/pilot/team_selection.json` 96c8333a…8c; candidate list `team_candidates.json` 8755a5d7…ba |
| Arm M profile (p of outage in meta training) | weather .75, logistics .5, operations 0, regulatory .25, financial .75, network 0 (`armM_selection.json` 0a74a40c…01) — fixed, not re-selected |
| Plan A follow-up budgets b* | re-derived by Plan A's own validation rule inside `train_arch.py` per seed (unchanged Plan A code; validation only) |
| planb_confirm bytes | parquet 2e8ab241…f8; meta d916e317…98 |
Teams scored: `clean` (= Plan A D), `fixed_individual` (S-fixed individual), `random_individual` (S-random individual), `fixed_common_f50` and `random_common_R2` (the best common-level teams on VALIDATION), Arm M. Centralised: `A_S_aug`, `E_S_aug` (matched; definition in `baselines/central_s.py`, frozen), original `A_aug`, `E_aug`. Configurations of the five teams: `fixed_individual`={weather clean, logistics fixed_nh1, operations fixed_nh6, regulatory fixed_nh4, financial fixed_nh2, network fixed_nh3}; `random_individual`={weather clean, logistics R1, operations R2, regulatory R2, financial R1, network R1}; `fixed_common_f50`={nh1,nh2,nh6,nh4,nh2,nh6 in specialist order}; `random_common_R2`={R2 for all}.

## 2. Training protocol (every model retrained; no pilot model is reused)
* Data: G2 `train` split only (1000 networks, days 6..729 step 14), identical for every model. Validation (G2 `val`) is used only by Plan A's unchanged b* rule. `test`, `confirm`, `confirm2`, `planb_pilot`, G1 test, `holdout_iid` are not used.
* **Confirmation seeds: 2, 3, 4, 5** (pilot/selection used 0, 1 only). Seed 2 reuses Plan A's already-trained deterministic G2 clean specialists / A_aug / E_aug bundles (`g2_arch_bundle_seed2`, `g2_e_aug_seed2`: same code, same train data, never touched by Plan B selection); seeds 3–5 are trained fresh by the unchanged Plan A scripts. All Plan B models (masked specialists, meta-models, A_S_aug, E_S_aug, Arm M team) are trained fresh per seed with the frozen recipes (`train_candidates.py NEEDED=1`, `team_compare.py PHASE=confirm`, `central_s.py`). Seed controls LightGBM seeds, fold assignment, hidden-unit draws (10000+17·seed+specialist index) and availability copies (100+k+1000·seed; degradation copies 7000+k+1000·seed).
* Same hyper-parameters as pilot (LightGBM 200 trees, 15 leaves; GBM meta). No tuning of any kind on confirmation data.

## 3. Evaluation scenarios (identical rows for all models; masks identical across models within a seed)
Feed outages avail100/75/50/25 (persistent per network, seed 5000+seed); within-feed degradation deg25/50/75 (every specialist's own signal units hidden, persistent per network, seed 9000+seed+100·specialist+f·100); compound outages down_external, down_compliance, down_internal. Horizons 7/14/30/60. Raw (uncalibrated) probabilities. Scenario groups are reported separately.

## 4. Metrics
Primary endpoint: **mean log loss over the 4 horizons and all 10 scenarios (equal weights)**, per model and seed. Secondary: the same restricted to feed-outage (4), within-feed degradation (3), compound (3) groups; AUROC and ECE (10 bins) at H30; per-horizon losses.

## 5. Primary comparison and decision rules (declared before any confirmation outcome)
Contrast d = loss(multi-agent team) − loss(matched centralised model); negative favours the team.
* **Primary family (4 contrasts):** {fixed_individual, random_individual} × {A_S_aug, E_S_aug} on the primary endpoint. Holm over these 4.
* **Practical margin δ = 0.00173**, the mean over horizons of Plan A's frozen exchange-rate margins (`results/final/margin.json`: .00064, .00135, .00179, .00316; log-loss change equal to 1 pp sensitivity at a 5% alert rate). The G1 margin was set after Plan A G1 results (retrospective); it is reused here unchanged, not retuned, and G2-native `margin_g2.json` (mean .0057) is reported as a sensitivity (larger margin).
* **Uncertainty:** two-way bootstrap, 4000 replicates, resampling the 4 seeds with replacement and the 400 evaluation networks with replacement (same network resample for all models: paired); 95% percentile CI. Bootstrap p-values: p_sup = P*(d ≥ −δ); p_inf = P*(d ≤ δ); p_eq = max(P*(d ≥ δ), P*(d ≤ −δ)). With 4 seeds the seed-resampling is coarse; this is stated as a limitation, and per-seed differences are always shown.
* **Classification of each contrast (Holm-adjusted within its family at α=.05):** *superior* if Holm-adjusted p_sup<.05 (CI entirely below −δ); *equivalent* if Holm-adjusted p_eq<.05 (CI within ±δ); *inferior (meaningful)* if Holm-adjusted p_inf<.05 (CI entirely above +δ); otherwise *inconclusive*. A nominally significant difference inside ±δ is reported as "statistically detectable but practically negligible" and is never described as an advantage.
* **Outcome A** (supports continuing the multi-agent direction): at least one of the two individual teams is *superior* to BOTH A_S_aug and E_S_aug on the primary endpoint. **Outcome B**: no team is superior to either matched model, every primary contrast is equivalent/inferior (no inconclusive), AND the masking effect is present (both individual teams beat the clean team under within-feed degradation by more than δ, CI entirely below −δ): a finding about training-time missingness augmentation, not a multi-agent advantage. **Outcome C**: anything else (state exactly which contrasts are inconclusive and what evidence is needed).
* **Secondary family (12 contrasts):** the same 4 team×matched-baseline pairs on each of the 3 scenario groups, Holm over 12 (exploratory support only; cannot create outcome A).
* **Descriptive contrasts (no outcome decisions; same CI method, Holm over the family reported):** each individual team vs clean team, vs best common-level team, vs original A_aug/E_aug, vs Arm M; matched vs original centralised; random vs fixed individual.
* Missing seeds: if a seed fails, the analysis uses the completed seeds and says so; no re-selection.

## 6. Pilot-based expectation (recorded to avoid hindsight)
The pilot suggested outcome B (equivalent or inferior; ±0.0013 within δ for the primary contrast on degradation, +0.0004 overall). That expectation does not alter any rule above.

## 7. Reproducibility
Script: `PLAN_B/run_confirmation.sh 2 3 4 5` → `results/confirmation/confirm_scores_seeds*.csv/joblib`; analysis `PLAN_B/evaluation/confirmation_analysis.py` (written to implement §5 exactly; committed before outcomes are read); logs `logs/q_pbc_*.log`.
