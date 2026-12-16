# PILOT_RESULTS — Plan B (G2, 2 seeds, validation selection + planb_pilot comparison)

## 1. What ran (all on G2; seeds 0, 1)
| Step | Status | Cost (4 cores) |
|---|---|---|
| Masking utilities + tests (17 tests incl. clean-OOF equality with Plan A, Plan A manifest unchanged) | pass | seconds |
| Candidate specialists: 6 specialists x (fixed levels + R1/R2/R3), 2 seeds | complete | ~33 min / seed |
| Validation-only specialist selection (S-fixed, S-random) | complete | minutes |
| Arm M pilot (coordinator-level control) | complete | ~2 h incl. 2 seeds x 24 team fits |
| Matched centralised A_S_aug, E_S_aug | complete | A: ~5 min, E: ~15 min per seed |
| Team search on val: 14 teams x 2 seeds | complete | ~30 min scoring / seed |
| Pilot scoring on `planb_pilot` (all teams + 8 baselines, 10 scenarios) | complete | ~47 min / seed |
Interruptions: the container restarted once (~09:44–11:47 on 2026-12-16), killing the first candidate-training and Arm M runs; neither had saved output and both were rerun from scratch (logs of the interrupted runs: `logs/interrupted_*`). Running two LightGBM jobs concurrently slowed one 12x, so jobs were run serially afterwards. No failed or duplicated results remain.

## 2. Selected configurations
See `SELECTION_REPORT.md`. Summary (n_hide = hidden signal units): weather clean (no clear winner); logistics fixed_nh1 / R1; operations fixed_nh6 / R2; regulatory fixed_nh4 / R2; financial fixed_nh2 / R1; network fixed_nh3 / R1. Specialists prefer different levels (hidden share 0–0.5). Arm M profile (p of outage in meta training): weather .75, logistics .5, operations 0, regulatory .25, financial .75, network 0.
Validation gain over clean (J, log loss): 0 (weather), .0017, .0082, .0045, .0066, .0014 (S-fixed); .0018, .0083, .0048, .0067, .0012 (S-random for the five that changed). The complete-information cost of the selected levels is ≤0.0017 per specialist.

## 3. Team results
See `TEAM_COMPARISON.md` and `results/pilot/pilot_tables.md` (per-scenario loss, AUROC, 36 paired contrasts per scenario group).

## 4. Feed outages, within-feed degradation, compound outages (separate)
- Feed outages (4 availabilities): masked-trained teams 0.0002–0.0005 worse than clean; matched centralised models equal to clean/D within 0.0001.
- Within-feed degradation: masked teams −0.007 (S-fixed) / −0.009 (S-random) vs clean; matched centralised −0.0011 to −0.0013 better still than S-random, i.e. centralised wins.
- Compound outages (held out of all selection): masked teams 0.0003–0.0007 worse than clean; no advantage over any centralised model.

## 5. Clean-data trade-off
Complete information: S-fixed +0.00056, S-random +0.00019 vs clean (CIs exclude 0, both seeds). Small but systematic.

## 6. Specific hypotheses (pilot evidence only)
| Question | Pilot answer |
|---|---|
| Does masking-trained specialist training improve robustness under within-feed degradation vs clean specialists? | Yes, large relative to other effects (−0.007 to −0.009), in-distribution masks |
| Does individual selection beat a common masking level? | Marginally at best (≤0.0003; S-random individual vs R1 common: CI includes 0). Not practically meaningful |
| Does the individually selected team beat A_aug / E_aug? | In degradation yes, but those never saw within-feed masking (unfair) |
| Does it beat matched centralised A_S_aug / E_S_aug? | **No**: worse by 0.0011–0.0013 under degradation, 0.0003–0.0005 overall; roughly tied or slightly worse elsewhere |
| Arm M? | Not helpful; hurts at 25% availability |

## 7. Caveats
Two seeds (seed variation unresampled); synthetic G2 only; degradation masks are the training mask family (in-distribution); raw probabilities; clean-trained Plan A coordinator reused unchanged (by design); Arm M's selection can be unstable; selection and pilot splits are both G2 and share a generator, so this is not an independent confirmation (`planb_confirm` is still unopened). No claim of real-world or hospital applicability.

## 8. Reproduction
`logs/` (repo root) holds `q_pb_*.log`; scripts: `PLAN_B/training/{train_candidates,select_configs}.py`, `PLAN_B/coordination/{arm_m,team_compare}.py`, `PLAN_B/baselines/central_s.py`, `PLAN_B/evaluation/pilot_analysis.py`. Plan A modules used unchanged (read-only): `src/adapters/mapsc_adapter`, `src/architecture/system`, `src/agents/specialist`, `src/coordination/coordinator`, `src/fusion/meta`, `src/forecasting/learners`, `src/evaluation/metrics`; frozen G2 bundles `g2_arch_bundle*.joblib`, `g2_e_aug_seed*.joblib`. Plan A manifest hash test passes. Code revision: see git log on `claude/exciting-cannon-vxx4hb`.

---
## Update after the pre-registered confirmation (`planb_confirm`, seeds 2–5)
The confirmation resolved to **outcome B** (see `CONFIRMATION_RESULTS.md`). Specialist-level masking improves the team under within-feed degradation (random_individual −.0082, fixed_individual −.0068 vs the clean team; beyond the practical margin δ=.00173), but the equally masking-trained centralised models `A_S_aug` (.15939) and `E_S_aug` (.15928) are slightly better than random_individual (.15993) and fixed_individual (.16056) overall; differences (+.0005 to +.0013) are within δ in the primary family and consistently signed across seeds. Individual vs common masking gains are ≤.0002 (negligible). Arm M is worse. The pilot's expectation (B) was confirmed; no multi-agent architectural advantage is claimed. Decision: do not continue to the reliability-aware coordinator on this hypothesis; any further step requires your approval.
