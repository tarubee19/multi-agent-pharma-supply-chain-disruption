# Phase 5 report: predictive–prescriptive two-stage stochastic optimisation

Design: `docs/v2/PHASE5_DESIGN.md` (§0–6 as agreed, §7 = revision 1 fidelity notes made before the full run).
Code: `mapsc/prescribe/{data,milp,planner,policies,oracle,evaluation}.py`. Experiments: `experiments/v2_p5_experiments.py`
(checkpointed per case) and `experiments/v2_p5_report.py`. Outputs: `results/v2/phase5/` (CSV tables, figures, `summary.txt`).
v1 and Phases 1–4 were not modified; Phase 5 only reads their artefacts (Phase 3 selected forecaster, Phase 4 generator).

## 1. What was built

* **First stage (executable through the unchanged v1 simulator hook):** safety-stock level m_p per product (continuous
  pre-order, phased in over 4 weeks) and order shares σ_l per supplier link (phased in over 4 weeks).
  Capacity reservation and new-site qualification cannot be executed by v1 (capacity path clipped ≤ 1, static headroom),
  so those variables are fixed to 0 and documented as extensions (design §0, R5).
* **Second stage (per scenario):** after detection (τ_s = first onset week + 3) orders, normal and surge production,
  backlog, inventory and unmet demand are re-optimised. Constraints: link eligibility (API/product compatibility via the
  network's link set), cold-chain/dosage-form links fixed by the network, regulatory holds (no extra volume to a held
  site), down lines (no volume), normal and surge capacity, inventory conservation with lead-indexed arrivals, order caps,
  and critical-product penalties.
* **Objective:** (1−λ)·E[cost] + λ·CVaR_α (Rockafellar–Uryasev), α ∈ {0.90, 0.95}; LP solved by HiGHS
  (60 s, 0.5 % gap; every main-run solve was proven optimal, 0 failures).
* **Scenarios:** Phase 4 generator, Monte Carlo n = 200 with the explicit no-disruption scenario S_NONE kept;
  probability modes nominal, ×0.7, ×1.5, severe, noisy and historical; a separate severity stress (planner severity ×1.3,
  duration ×1.5).
* **Execution:** every method, including the reactive baseline, runs through the same policy hook, so trajectories before
  t are bit-identical across methods. After t the executed recourse is the simple observable rule RR.

## 2. Evaluation set-up

* 100 IID test networks × 2 decision days (t = 180, 450); 26-week window. Total cost = price-mix premium + surge +
  holding + shortage penalty.
* Two truth worlds: the stored v2 truth, and a **stress world** (future events' severity floor × 0.5, duration × 1.5).
* OOD: 4 splits (severe, network, noise, signal) × 30 networks × 2 days.
* Ablations: 20 networks × 2 days, 13 variants.
* Paired cluster bootstrap over networks, B = 1000, 95 % CIs. Both days of a network are resampled together.

## 3. Main results (IID, truth world, 200 network-days)

![main](../../results/v2/phase5/fig_main_truth.png)

| Method | mean cost vs M0 | 95 % CI | critical unmet vs M0 | critical fill | mean runtime (max) |
|---|---|---|---|---|---|
| M0 reactive (simulator default) | — | — | — | 0.897 | — |
| M1 reactive, fast recourse | −2.5 % | [−4.4, −0.6] | −2.5 % | 0.900 | — |
| M2 v1 paper-style greedy recourse | +0.0 % | [−0.5, +0.5] | −0.0 % | 0.897 | — |
| M3 greedy proactive | −1.9 % | [−3.8, +0.2] | −0.9 % | 0.897 | 1.2 s (3.7) |
| M4 deterministic (expected-value scenario) | −2.7 % | [−5.2, −0.8] | −0.1 % | 0.898 | 0.2 s (0.5) |
| M5 SP, historical risk | −8.2 % | [−12.5, −3.4] | −4.7 % | 0.902 | 2.1 s (5.1) |
| **M6 SP, learned risk** | **−8.3 %** | **[−12.4, −3.7]** | **−4.6 %** | 0.902 | 1.5 s (8.6) |
| M7 SP learned, CVaR90 | −8.3 % | — | — | 0.902 | 1.7 s (11.8) |
| M8 SP learned, CVaR95 | −8.3 % | — | — | 0.902 | 1.7 s (10.9) |
| ORACLE (evaluation only) | −3.7 % | [−7.8, −2.0] | −3.3 % | 0.900 | — |

Stress world: the picture is the same (M6 −8.6 % [−12.8, −3.5] vs M0; M6 vs M5 −0.1 %).

**Findings**

1. **The stochastic programme beats every non-stochastic method.** Planning over scenarios cut mean cost by ~8 % and
   critical unmet units by ~4.6 % against the reactive default. Against the deterministic expected-value plan, M6 was
   −5.7 % [−8.9, −1.7] and cut critical unmet by −4.5 % [−6.8, −2.7]. The v1 paper-style greedy recourse alone adds
   nothing over the simulator default.
2. **Learned vs historical risk under identical conditions: no meaningful difference.** M6 − M5 = −0.12 %, CI [−0.41,
   +0.02], 99 wins / 82 losses. Critical unmet difference +0.06 % [−0.19, +0.31]. The same holds in the stress world and
   for CVaR90 (historical vs learned +0.07 % [−0.08, +0.35]). Most of the benefit therefore comes from *planning against a
   scenario set at all*, not from the learned forecaster. This matches Phase 3, where the learned models only modestly
   beat the base rates.
3. **Risk aversion buys a small, insignificant tail improvement.** CVaR90 vs risk-neutral: cost −0.06 % [−0.46, +0.28],
   critical unmet −0.28 % [−0.73, +0.01]. It carries more stock (mean m 1.36 vs 1.26) and more surge spend.
4. **Probability sensitivity is flat except when risk is under-stated.**
   * Scaling learned probabilities ×0.7 is the only setting that is significantly worse than nominal (+0.39 % [+0.02, +1.52]).
   * ×1.5, severe and the planner severity stress are all within ±0.1 % of nominal.
   * Noisy probabilities: +1.1 % [−0.1, +2.2].
5. **The gain is concentrated and comes with a premium in quiet periods.** The median per-case change for M6 is only
   −0.9 %, and M6 costs more than M0 in 42 % of network-days.
   * On the 142 network-days where M0 had any shortage, M6 is −8.4 %.
   * On the 58 quiet ones it is **+41 %**, because it pays for buffer stock and surge that were not needed. Small
     absolute costs make this percentage large.
   * One network-day (test-00031, t = 180) contributes about 40 % of the total saving. Excluding it, M6 is still −5.1 %
     and M5 −5.0 %, against M4 −2.8 % and the oracle −3.8 %.
6. **The oracle is not a lower bound here; this is a property of the oracle, not a tuning artefact.** It plans with perfect
   knowledge of future *supply* events, but:
   * it does not know about demand surges;
   * it uses one scenario with the same idealised plan model, so it builds no hedge against plan/physics mismatch.

   It has the best median case (−5.4 %) and the fewest losses to M0 (26 %), but a worse mean than the SP (+5.0 %,
   CI [−0.5, +8.7]). In test-00031 the oracle saw no reason to build stock, while the SP's diversified scenarios did.
   We report it as "perfect supply-event information" rather than as a bound.

## 4. Out-of-distribution (30 networks × 2 days per split, truth world)

| Split | M6 vs M0 | M6 vs M5 (learned − historical) | ORACLE vs M0 |
|---|---|---|---|
| severe | −10.5 % [−19.9, −3.1] | −0.10 % [−0.54, +0.35] | −7.5 % |
| network | −10.5 % [−16.1, −4.1] | −0.48 % [−1.90, +0.19] | −9.8 % |
| noise | −7.1 % [−12.9, +2.8] | −0.05 % [−0.20, +0.03] | −6.4 % |
| signal | −3.1 % [−16.7, +0.3] | **+0.33 %** [−0.15, +2.30] | −3.9 % |

The SP keeps its advantage under severe events and unseen network structures. The advantage shrinks, and its CI
crosses 0, under observation noise and shifted signals. When the signals shift, learned risk is (insignificantly) worse
than historical risk, as expected for a forecaster whose inputs have changed.

## 5. Ablations (20 networks × 2 days, relative to the full SP)

| Variant | Δ cost | Reading |
|---|---|---|
| no second-stage recourse (RR off) | +13.2 % | the recourse rule matters most |
| shares only (no stock build) | +2.6 % | stock build is the main first-stage lever |
| stock only (no share shift) | +1.6 % | share shifting adds a little |
| no shared-root correlation | +0.0 % | correlation does not change decisions |
| K = 25 / 50 scenarios (unbiased subsample) | −0.0 % | 25 scenarios suffice; runtime 0.6 s |
| detection 1 wk / 5 wk | −0.1 % / −0.3 % | insensitive |
| holding ×2, penalty ×0.5 | −0.0 % / −0.2 % | insensitive |
| n = 100 / 400 Monte-Carlo draws | −0.6 % / −0.4 % | within noise of n = 200 |

## 6. Acceptance criteria (Phase 5 brief) and evidence

| Requirement | Status | Evidence |
|---|---|---|
| Two-stage SP using Phase 3 forecasts + Phase 4 weighted scenarios | met | `planner.py`, `milp.py`; M6 uses `RiskForecaster.predict` → `ScenarioGenerator` |
| First-stage prep: inventory, alternative supplier, capacity reservation, procurement adjustments | met where executable | stock m_p and shares σ_l executed; reservation and qualification not executable in v1 (design §0, R5) |
| Second-stage recourse | met | per-scenario LP after τ_s; executed rule RR (ablation: +13 % without it) |
| Pharma constraints (eligibility, compatibility, dosage/cold chain, holds, qualification delays, capacity, conservation, lead times, critical priority) | met | constraints in `milp.solve`; residual tests `test_feasibility_residuals`, `test_held_and_down_links_respected`, `test_down_plus_held_is_still_solvable` |
| No-disruption scenario kept; CVaR 90/95 | met | S_NONE in generator; M7, M8 |
| Settings nominal, ×0.7, ×1.5, severe, noisy, historical; separate severity stress | met | S_* rows, M5; planner stress + stress-world truth |
| Methods M0–M8 + oracle (evaluation only) | met | §3; `test_oracle_only_used_by_experiments` |
| Learned vs historical risk under identical conditions | met (finding: no significant difference) | §3 finding 2; OOD table |
| Cost, shortages, critical protection, feasibility, solver/runtime | met | `main_summary_truth.csv`: runtimes ≤ 12 s; 0 solver failures in 3,400 main plans |
| IID and OOD; network bootstrap CIs | met | §3, §4; B = 1000 |
| Ablations and sensitivity | met | §5 and S_* settings |
| Tests: non-anticipativity, expected cost, CVaR, no future leakage, feasibility, reproducibility, simulator integration, oracle isolation | met | `tests/test_v2_prescribe.py` (19 tests); full suite 65 passed |

**Plan-level feasibility flags (reported, not hidden).** The physical simulator enforces capacity, zeroes inactive lines
and renormalises shares, so every *executed* plan is physically feasible. At the plan level:

* SP methods mark 4.5 % of plans with a hold "violation". These are cases where a held supplier absorbs volume from a down
  one because the remaining unheld capacity cannot cover demand; this is the intended admissibility repair (R10).
* The M3 greedy baseline (82 plans) and the oracle (80) assign share to lines that are down at t:
  * the greedy heuristic does not apply the down restriction (a baseline limitation);
  * the oracle knows the true restart date and plans with `down = False` by design.

## 7. Limitations (honest)

* The plan model has no API-supplier stage and no batch release. Its recourse after detection is an ideal reallocation,
  whereas the executed recourse is the simple rule RR. The plan therefore over-states how fast stock reaches a backlogged
  supplier.
* The benefit of the learned forecaster over historical frequencies is not significant in any setting. The value of
  Phase 5 lies in the stochastic planning itself.
* The SP over-prepares in quiet periods (+41 % on non-disrupted network-days, small absolute amounts). A decision-
  dependent "prepare only above a risk threshold" rule is a natural Phase 6 (closed-loop) item.
* Results rely on a synthetic v2 world, and the mean is sensitive to a few severe cases. Medians and per-case
  win/loss counts are reported alongside the means.
