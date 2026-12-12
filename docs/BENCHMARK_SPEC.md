# MAPSC benchmark specification

Written before any baseline is implemented (11 Dec 2026). Scope: validation only. Companion:
[`ARCHITECTURE_AUDIT.md`](ARCHITECTURE_AUDIT.md). Choices marked **[A]** are our assumptions; changing one after
results are seen must be recorded as a deviation.

**Headline limitations, stated up front**

1. Hao et al. **cannot be reproduced faithfully** on our simulator. Only an adapted / partial reproduction is possible (§7).
2. The simulator has **no expiry or shelf life**, so `epsilon_W` cannot be estimated and, under the locked rule,
   **no recovery adjustment may be selected** (§10-11).
3. At three horizons the "classical" forecasting baselines are the same model family as Phase 3 itself (§6).

---

## 1. Frozen reference and configuration

| Item | Value |
|---|---|
| Commit | `40052e10cb73a20ab19cc9aacd52fa9d04bfd7b3` (tag `v2-phase7r`) |
| Python / key packages | 3.13.4; numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, lightgbm 4.7.0, scipy 1.18.1, torch 2.15.0, langgraph 1.3.2. `ruptures` is **not** installed |
| Forecaster | `results/v2/models/selected`, version `pharmanet-v2-phase3-H7logistic-H14hgb-H30lightgbm-H60logistic` |
| Runtime config (`V7RConfig`) | W=26 weeks; 6 specialists; max_rounds=2; stale_days=30; high_risk=0.10; report_min_p30=0.066; use_fusion=False; recovery_horizon_weeks=12; loss_source=piml; prep_expiry_weeks=8; LLM off |
| Rule | `mapsc/sim2/`, `mapsc/agents_v2/graph_v7r.py` and all Phase 1-7R code are read-only. New code only under `mapsc/benchmarks/`, `experiments/`, `tests/`, `docs/`, `results/benchmark/` |

## 2. Architecture summary and integration points

Summary: the two workflows are separated and recovery cannot be triggered by predictions. Four defects (follow-up
drops findings; signal timestamps mislabelled; port alerts never raise the logistics flag; weak narrative guard) are
documented, not fixed.

| Benchmark need | Frozen component called (unchanged) |
|---|---|
| Phase 3 probabilities | `forecast.features.build_features`, `forecast.predict.RiskForecaster.predict_features` |
| Specialist evidence | `agents_v2.specialists.REGISTRY` through `V7RRunner.graph_a` |
| Confirmation (post-onset detection) | `agents_v2.confirmation.ConfirmationAgent` |
| Recovery | `V7RRunner.graph_b`, `recovery_lp.plan`, `recovery_exec.RecoveryPolicy` |
| World and costs | `closedloop.world.World`, `prescribe.evaluation.window_cost`, `sim.economics.cost_breakdown` |

New interfaces (Step 5): `BaseForecaster.fit / predict_proba`; `BaseEventDetector.fit / detect_and_localize` returning
alert days, status, ranked supplier scores, ranked edge scores, evidence ids and observation days;
`BaseRecoveryPolicy.act(obs_asof)`.

## 3. Observation schemas and cut-offs

| Table | Observable columns | Cut-off at decision day t |
|---|---|---|
| `signals` | scenario_id, entity, entity_type, family, signal, event_time, publication_time, ingestion_time, observation_time, value (`asof.SIGNAL_COLS`) | `observation_time <= t` |
| `alerts_v2` | `asof.ALERT_COLS` (id, source, family, entity_type, entity_text, category, status, text, 4 times, forecast_prob, duplicate_of). `entity` is dropped by specialists and confirmation; adapters must **not** use it (it is the true node id before text aliasing) **[A]** | `observation_time <= t` |
| `link_daily` | `orders_obs, receipts_obs, damaged_obs, cancelled_obs, outstanding_obs, share, data_gap` | day `< t` |
| `product_daily` | `demand_obs, dispensed_obs, unmet_obs, inventory_obs, data_gap` | day `< t` |
| Hook snapshot | outstanding, inventory, share, active, stock_mult | at t |
| Static | `nodes_v2`, `links`, `products`, `mfr_molecule`, `nodes` (identity, tier, region, headroom) | known |

**Never an input:** `events`, `shortages`, `node_health`, `node_daily`, `api_daily`, any `true_*` / `label_*` column,
`v2_pathway`, `decision_day`.

Notes:
* `asof.py` provides `HIDDEN_TABLES`, `is_hidden`, `observable`, `available`, `asof_series`, `expanding_z`, `snapshot`.
  The runtime features use `forecast.features.build_features`, not `asof.snapshot`.
* `asof.ALERT_COLS` includes `entity`, so filtering through `asof.observable` alone does not remove it.
* **One observation stream per purpose.** Dataset parquet and `World.observe` add *different* noise and gap draws to the
  same physics. Detection and forecasting use the dataset parquet `*_obs` series; recovery uses `World.observe`. All
  methods within a comparison use the same one. Confirmation's line-status snapshot comes from the default-buyer
  `World` run of the same network.

## 4. Targets

**Forecasting** (`forecast.labels`): unit = (supply node, weekly day t). `y_H = 1` iff the next disruption episode
starts in `(t, t+H]`, H in {7, 14, 30, 60}. Node-days inside an active episode are ineligible; right-censored labels are
masked. Disruption types: quality_failure, regulatory_action, api_shortage, natural_disaster, logistics_disruption,
discontinuation. Planned maintenance and demand surges are not disruptions.

**Detection and localisation** (new, truth used for scoring only):

* **Event** = one onset episode at a node, as in `labels.node_episodes`. A regional event hitting several nodes with the
  same root id is one event with several true edges.
* **Eligible event:** onset day in [180, 669] (warm-up before, 60-day window after) **[A]**. The same list for every method.
* **Graph:** V = API suppliers, manufacturers, one BUYER node. E = (API, MFR) from `mfr_molecule`, and (MFR, BUYER)
  aggregated over products. Tiers: API 0, manufacturer 1, buyer 2.
* **True edges [A]** (our events are mostly node events, the paper's are edge events):

| Event | True edge set |
|---|---|
| quality_failure, regulatory_action, logistics_disruption, discontinuation at manufacturer m | (m, BUYER) |
| api_shortage at API node a | (a, m) for every m sourcing from a |
| natural_disaster in region r | all outgoing edges of every node in r |

* **True supplier set** = source nodes of the true edges.

## 5. Splits

| Split | Networks | Use in this stage |
|---|---|---|
| train | 2,000 | fit models, imputers, scalers; duration model |
| val-A | `val-00000`..`val-00199` | thresholds and configuration selection for detectors and new policies **[A]** |
| val-B | `val-00200`..`val-00399` | diagnostic reporting for detectors |
| val (all 400) | | forecasting selection and reporting, same protocol for all models |
| val 30..129 | 100 networks x t0 {180, 450} | recovery diagnostics (val 0-29 were used to develop Phase 7R corrections) |
| test, test_ood_* | | **locked**: not loaded by any benchmark code (the loader raises) |

Bias to disclose: Phase 3 was selected and calibrated on all of val, so every val number for it is optimistic. Val-B
does not remove that.

Before the final evaluation: the existing test split has already been used (audit §5). We recommend generating a fresh
held-out set under a new seed namespace; this needs separate authorisation.

## 6. Forecasting comparison

| Model | Definition |
|---|---|
| Phase 3 | frozen artefacts, wrapped; not refitted |
| L2 logistic | `forecast.train.logistic`, C in {0.01, 0.1, 1} |
| GBDT | LightGBM (available), the two Phase 3 configurations (31 leaves; 63 leaves with lr 0.03) |
| Temporal GRU | sequence of as-of feature rows at t-7k, k = L..0, L = 12 weeks; hidden in {32, 64}, 1 layer, early stopping on val log loss, 3 seeds (0, 1, 2) **[A]** |

* **Non-independence:** Phase 3 *is* logistic at H7 / H60, HistGradientBoosting at H14 and LightGBM at H30. Refitted
  baselines therefore mostly re-test the same model. The GRU is the only new model family. Report this beside every table.
* Same 150 features and same training rows as Phase 3 (biweekly days, t mod 14 = 6; 588,440 rows) **[A]**.
* Calibration and calibrator choice: `forecast.calibration.select` (cross-fitted over val networks) for every model.
* Warning threshold: top 5 % of eligible val node-days (5 alerts per 100), frozen per model and horizon.
* **GRU causality:** each sequence row is rebuilt with `build_features` at its own day (`observation_time <= t-7k`).
  Do **not** build sequences from `cache/v2p3`: it drops node-days inside active disruptions, so the gaps would encode
  hidden truth. Sequences are left-padded with a mask before day 6.

**Metrics:** AUROC, AUPRC, Brier, log loss, ECE (15 quantile bins), calibration slope and intercept
(`forecast.evaluate.core`); warning precision and recall at the frozen threshold; event-level lead time with 60-day
lookback (`forecast.evaluate.lead_times`).

Class balance on val (eligible, usable): base rate 0.75 % (H7), 1.49 % (H14), 3.18 % (H30), 6.41 % (H60).

## 7. Hao et al. (2026), arXiv:2611.41315v1

Source: `BEAT.pdf`, read in full (text extraction; equations and algorithms legible; figures not inspected).

### 7.1 Method as published

| Topic | Paper |
|---|---|
| Information | Each firm sees its own series x_v(1:t), its parents, children and same-tier peers. Shares only compressed summaries; no central coordinator |
| Data | One series per firm: **total on-hand inventory** summed over products, x_f(t) = sum_p I_fp(t) |
| Simulator | 4 tiers, 10-20 firms per tier (40-80), DAG, T = 100 steps, disruption injected at step 40, Poisson consumer demand, no exogenous shocks; edge disruption = zero (or reduced, severity alpha) transactions on edge (s,b) |
| Step 1 | Sliding window of length L; delay embedding (m, tau), N = L-(m-1)tau; R_ij = Θ(ε - ‖y_i - y_j‖), i≠j, ε chosen to give recurrence rate ρ; degree distribution p_v(k;t) |
| Step 2 | Share p_v with same-tier peers; I_vu = 1 - D_JS(p_v,p_u)/log 2; node statistic = mean over peers |
| Step 3 | First significant upward changepoint of the mean-similarity series, PELT with CROPS |
| Step 4 | Peer similarity graph, edges kept if I > η; Laplacian L = D - A; Fiedler-vector sign split; affected set = group containing v; send to parents |
| Step 5 | At parent p: C_down = union of children's sets; overlap = \|C_down ∩ C_p\| / \|C_down ∪ C_p\|; below θ_overlap mark p's outgoing edge(s), else merge and forward upstream |
| System | Aggregate tier by tier, de-duplicate; confirm "if the persistence criterion is satisfied" |
| Baseline | Alert when the downstream buyer's inventory falls below the 5th percentile of its pre-disruption distribution |
| Metrics | Precision, recall, accuracy, exact and partial detection rate, delay = t_detect - t0 |
| Reported | Single edge: detection 0.80±0.14, accuracy 0.73±0.06, delay 11.00±9.73. Baseline: 0.21, 0.47, 1.00 |
| Stated limits | Synthetic data only; acyclic networks; participation needed; cross-tier links hurt |

### 7.2 Gaps and inconsistencies in the paper

| # | Gap | Reproduction assumption **[A]** |
|---|---|---|
| H1 | L, m, τ, ρ values not given | Grid on val-A: L {20, 30, 40}; m {1, 2, 3}; τ {1, 2}; ρ {0.05, 0.10, 0.15} |
| H2 | Distance norm not given | Euclidean |
| H3 | η and θ_overlap not given | η {0.7, 0.8, 0.9}; θ {0.1, 0.3, 0.5} |
| H4 | PELT cost, minimum segment, CROPS penalty range, choice within the penalty path, meaning of "significant upward" | l2 mean-shift cost; min segment 5; penalties [0.5, 50]·σ² log n; elbow of the CROPS path; segment mean must rise. Run causally on I(1:t) each day |
| H5 | Persistence criterion not given | Alert must hold 3 consecutive days |
| H6 | No code URL | Own implementation; PELT/CROPS written in `mapsc/benchmarks/` or `ruptures` added as a dependency |
| H7 | **Overlap is identically zero as written**: C_down holds tier ℓ(p)+1 nodes and C_p holds tier ℓ(p) peers, so the sets are disjoint in a hierarchical network; yet text says high overlap means "merge" | Primary: compare C_down with ch(C_p), the children of p's group. Sensitivity: literal formula |
| H8 | Text says p "remains relatively normal" for low overlap, but Algorithm 2 requires C_p non-empty (p must have triggered) | An untriggered p has C_p = empty, overlap 0, so its edges to affected children are marked |
| H9 | "Accuracy" never defined; baseline's edge output unspecified although its accuracy is reported | Report precision, recall, F1; do not compare with the paper's accuracy values |
| H10 | "±" and trial grouping not defined | Not reproduced |

### 7.3 Compatibility with `sim2` observable data

| Requirement | Our data | Status |
|---|---|---|
| Inventory series per firm | Only the **buyer** has observable inventory. Manufacturer finished-goods and API stocks exist only as hidden truth (`true_fg_stock`, `api_daily`). **API suppliers have no inventory state at all** | **Not met** |
| 4 tiers, 40-80 firms | 3 tiers; val has 2-5 manufacturers, 2-4 API suppliers, 1 buyer | **Not met** |
| Same-tier peers | 1-4 peers; the buyer has none | Degenerate (a spectral split of 2 nodes isolates v) |
| Edge disruptions | Mostly node events; mapping in §4 | Adapted |
| One persistent disruption per sample | Many overlapping finite events over 730 days | Adapted |
| Supplier-buyer graph, tiers, timestamps | Available | Met |
| Planned maintenance / demand surges | Present as confounders (paper has none) | Adapted |

**Structural consequence.** The method localises an edge by comparing peers *below* it. An edge (manufacturer, BUYER)
has only the buyer below it, which has no peers, so the adapted method has no designed way to localise the most common
event class. A weak result would reflect this mismatch as much as the method.

**Not permitted:** feeding hidden supplier stocks to the method as if they were observable, creating inventory series
for API suppliers, or replacing the pipeline with a generic anomaly detector.

### 7.4 What will be built

| Name | Input | Label |
|---|---|---|
| `HaoBrintrupRecurrenceMAS` | Per manufacturer: daily `outstanding_obs` summed over its links (buyer's open orders, causal forward-fill of gaps) **[A]**. `receipts_obs` as sensitivity. API nodes have no series: they receive child reports only | **Adapted / partial reproduction.** Full recurrence, JSD, PELT, spectral and tracing steps; substitute signal |
| `LocalThresholdDetector` | Buyer `inventory_obs` per product (the paper's own baseline input, genuinely observable). Alert if the value is below the 5th percentile of **past** values (expanding, min 90 days). A product alert implicates every (m, BUYER) edge of that product | Adapted: causal percentile (the paper's "pre-disruption" needs the unknown onset) and our edge mapping |

Optional, **off unless separately authorised**:
* *Privileged-information variant:* manufacturers' own true stock (FG + API on hand), which matches the paper's
  "each firm sees its own state" but gives it information MAPSC never has. Would be reported separately, never as a
  paired result.
* *Fidelity check:* re-implement the paper's own simulator (4 tiers) and test whether our implementation approaches its
  Table I / II values. Without it, a poor result on our data cannot separate implementation error from method mismatch.

## 8. Shared detection and localisation protocol

**Same** networks, edges, events, observation series, eligible list, decision grid and seeds for every method.

| Arm | Alert source |
|---|---|
| B0 Local threshold | §7.4 |
| B1 Hao adapted | §7.4 |
| M1 Phase 3 alone | node F_30 >= threshold; node score propagated to its outgoing edges |
| M2 Phase 3 + specialist evidence | M1 plus specialist flags / corroboration (rule fixed on val-A) |
| M3 Full Phase 7R | M2 with Coordinator follow-up, plus `ConfirmationAgent` for post-onset detection |

Information differs by design (MAPSC reads alerts and supplier signals; Hao reads only the substitute series), so the
result compares two *systems*, not two algorithms on one input.

* **Grid:** weekly simulator hook days; daily detectors register an alert at the next grid day. Daily delay is also
  reported for B0 / B1 as a secondary column.
* **Window per event:** [onset-60, onset+60]. Signed delay = first alert - onset; negative is early warning. Report
  pre-onset warning rate, post-onset detection rate, overall detection rate and delay distribution. An alert already
  raised while another event is active at the node is classed *ambiguous*, not a hit.
* **False alarms:** alert on a node / edge outside [onset-60, end] of every true event there; reported per network-year,
  with precision. Alerts attributable to maintenance or demand surges are also listed separately.
* **Matched operating point:** primary comparison at a common false-alarm budget calibrated on val-A (1 per
  node-year **[A]**), plus detection-vs-false-alarm curves. Methods with no tunable threshold (confirmation) are plotted
  as points.
* **Localisation:** supplier hit@1 and hit@3; edge precision, recall, F1, exact and partial detection; coverage (share
  of events with any localisation).
* **Probability metrics are "not applicable"** for B0 / B1. Detection rates are never compared with AUROC / AUPRC.
* **Recovery:** Hao has none and is not a recovery baseline.

**Evidence quality (M2, M3 only):** evidence coverage (share of detected events with at least one evidence item about
the true node, observed by alert time); traceability (items with a resolvable record id and correct observation time);
missing / late detection and contradiction detection (against injected cases); explanation grounding (report numbers and
evidence ids resolve to messages). Predictive and evidence metrics are reported as two separate groups. No specialist
output is fed into Phase 3 and no fusion model is trained.

## 9. Recovery comparison

Cases: val 30..129 x t0 {180, 450}; decision from the first confirmed disruption; identical worlds, demand, capacity and
events (common random numbers).

| Policy | Definition |
|---|---|
| Default Buyer | simulator's built-in buyer, no decision |
| Recovery LP | frozen Phase 7R Workflow B |
| (s,S) + dual sourcing | **Adapted [A]:** the simulator exposes only shares and a stock multiplier in [1,3]. Weekly: if inventory position < s, multiplier = S / S_base (clipped); share moves to the second source when the primary's outstanding cover is abnormal. s, S tuned on val-A. A true reorder point cannot be imposed on the daily ordering rule |
| Myopic deterministic LP | **[A]** `recovery_lp` with a single branch (median residual duration), 4-week horizon. The existing LP already uses a point loss estimate; only duration is branched, so a small difference is plausible |
| Reference (not competing) | Recovery LP given true events and demand. Label "perfect-information reference": it is a linear approximation with two levers, **not a guaranteed upper bound** |

All new policies pass the same compliance rules (held sites, inactive lines).

**Reactive-only vs MAPSC:** Workflow B alone (human policy `none`) vs A+B (`high_risk`, `all`), 26-week runs. Note that
preparedness bypasses compliance and safety gates.

**Metrics:** critical and total unmet units; cost = procurement (purchase and surge premium) + holding, with shortage
penalty reported separately; **production, transportation and expiry costs do not exist in the simulator**; expired
units = not modelled (reported as "n/a", not 0); physical infeasibility count; planned and executed shortages.

**Planned / executed ratio:** `sum over cases of executed unmet units (8 weeks after decision) / sum over cases of
planned unmet units (same 8 weeks)`, as in `experiments/v7r_gap_report.py`. Plans are 12 weeks. Historical references
(not targets): test 30-59, 1.41 realistic and 0.99 true-condition; committed val 0-29, 1.49 and 1.01. Also report WAPE,
per-case correlation and an input decomposition: replace diagnosis loss, residual duration and demand forecast by truth
one at a time (evaluation only).

## 10. Lexicographic selection rule (locked)

1. **Feasibility:** reject any candidate with a violation of capacity, inventory / material, lead time, quality release,
   eligibility, compliance or safety (solver status, safety and compliance results, non-negativity, mass balance). Zero
   tolerance.
2. **Expiry guardrail:** reject if `W_candidate > W_baseline + epsilon_W`.
3. Among survivors, minimise critical unmet demand, then total unmet demand.
4. Among candidates within 1 % of the best total unmet demand, lowest total economic cost (§9 components).

No survivor means "no acceptable candidate"; nothing is relaxed. **[A]** Stage 3-4 interplay: the 1 % band is taken
over candidates tied-best on critical unmet demand (within 1 %), so cost cannot override the critical-medicine priority.

## 11. `epsilon_W`: cannot be calculated

* `sim/pharmasim.py` keeps buyer inventory as one quantity per product: no lot ages, shelf life, expiry or disposal.
  Batch rejects are quality failures at production, **not** expiry, and will not be substituted.
* `W` therefore does not exist for any policy. Default Buyer variability cannot be estimated.
* **Consequence:** Stage 2 cannot be evaluated, so **no recovery adjustment is selected under this rule**. Recovery
  experiments report diagnostics and Stage 1 / 3 / 4 quantities as information only.
* Procedure predeclared for a future simulator that models expiry: run Default Buyer on each val network under 10
  demand seeds; `epsilon_W` = 95th percentile of the absolute difference in per-network expired units between replicate
  pairs, frozen before any candidate is run.
* Test 11 must check that the selector refuses to select when `W` is unavailable.

## 12. Synthetic validation and external references

`experiments/validate_synthetic.py` (train and val only): duration, severity, criticality, persistence / resolution,
recurrence, correlated outages (same parent / region), product-category differences, shortage episode statistics.

| Comparison with FDA / HHS / ASHP figures | Status |
|---|---|
| Cause mix, sterile-injectable share, single-manufacturer share | Comparable only descriptively; these figures were **used to calibrate** the simulator (`docs/DATASET.md` §12), so agreement is not independent validation |
| Shortage duration | Only roughly: public statistics are market-level, ours are buyer-level stockout episodes and supplier events |
| Shelf life, expiry | **Not modelled**; nothing to validate |
| Warning signals, reporting delays, rumour rates, correlation structure | No public calibration; unvalidated assumptions |

Public statistics describe market-level medicine shortages; the simulator's labels are supplier-level disruptions. No
empirical or clinical validation will be claimed.

## 13. Statistics

* Unit of resampling: the **network** (cluster), never the node-day. Paired bootstrap, B = 2,000 (1,000 for
  AUROC / AUPRC), seed 0, 95 % percentile intervals.
* Means, standard deviations and paired differences per network; Wilcoxon signed-rank on per-network differences, not
  used when fewer than 10 non-zero pairs or mostly ties (state this instead).
* Primary endpoints **[A]**: forecasting, log loss and AUPRC at H30; detection, event detection rate at matched false
  alarms; localisation, edge F1; recovery, critical unmet units. Holm correction within the primary family; everything
  else is exploratory.
* Report negative and inconclusive results. No result from val is called held-out.

## 14. Seeds

| Source | Seed |
|---|---|
| Network | `sha256("pharmanet-v1/{split}/{i}")[:8]` |
| v2 events and signals | `sha256("pharmanet-v2/{split}/{i}")[:8]` (signals: +31337) |
| World observation noise | v2 seed + 60601 |
| Human decisions | `[1000, network, day, k]` |
| Models, bootstrap | 0 (GRU additionally 1, 2) |

Scenario id = `{split}-{index:05d}`.

## 15. Causality and leakage checks (Step 7)

For Phase 3, logistic, GBDT, GRU, Hao windows, threshold detector, specialist aggregation and recovery adapters:
1. **Future-perturbation test:** change all records after t; outputs at t must be identical.
2. **Truncation test:** delete records after t; same result.
3. **Hidden-column poisoning:** randomise `true_*`, `label_*`, `entity` and hidden tables; outputs unchanged.
4. **Source and post-processing timestamps:** maximum input observation time <= t after every join, window and cache.
5. **Loader guard:** benchmark loaders raise on `test*` splits.
6. **Fit scope:** imputers, scalers and encoders fitted on train rows only.

A passing suite is not proof of no leakage; the report will list what each check covers.

## 16. Reproduction commands

Existing (data already built; do not regenerate):

```powershell
git diff --stat v2-phase7r -- mapsc tests          # must be empty apart from mapsc/benchmarks and new tests
```

Steps 5-10 (run from the repository root; `diagnose_val.py` runs any experiment whose output is missing, then
writes the CSV and report, and `--report-only` rebuilds them from saved results):

```powershell
.\.venv\Scripts\python.exe experiments\validate_synthetic.py
.\.venv\Scripts\python.exe experiments\bench_hao_fidelity.py
.\.venv\Scripts\python.exe experiments\bench_forecasting.py --stage sklearn   # then --stage gru, --stage report
.\.venv\Scripts\python.exe experiments\bench_evidence.py --start 0 --n 20 --workers 3
.\.venv\Scripts\python.exe experiments\bench_evidence.py --start 200 --n 60 --workers 3
.\.venv\Scripts\python.exe experiments\bench_detection.py
.\.venv\Scripts\python.exe experiments\bench_evidence_quality.py
.\.venv\Scripts\python.exe experiments\bench_recovery.py --stage gap        # then --stage tune, --stage closed
.\.venv\Scripts\python.exe experiments\diagnose_val.py --report-only
.\.venv\Scripts\python.exe -m pytest -q tests\test_benchmark_harness.py
.\.venv\Scripts\python.exe -m pytest -q tests
```

Outputs go to `results/benchmark/`. No historical result file is overwritten.

## 17. Known limitations and open decisions

**Limitations:** synthetic data only; simplified compliance; simulated humans; no expiry, production or transport cost;
Hao comparison is adapted and structurally disadvantageous to Hao; Phase 3 selected on val; buyer-centric twin assumes
supplier physical parameters are known; a single `regulatory news` item confirms a disruption.

**Decisions for the project owner** (defaults apply if none is given):

| # | Decision | Default |
|---|---|---|
| 1 | Run the privileged-information Hao variant? | No |
| 2 | Build the paper-simulator fidelity check? | No (recommended: yes) |
| 3 | Apply change requests CR-1 to CR-5 (audit §6)? | No; benchmark Phase 7R as is |
| 4 | PELT: add `ruptures` or implement | Implement |
| 5 | Fresh held-out set for the final evaluation? | Decide before final evaluation |
| 6 | Add expiry to a future simulator version so the selection rule can operate? | Not in this stage |

## 18. Owner decisions and pre-run amendments (11 Dec 2026)

Written after Steps 2-4 and **before any benchmark result was produced**. Where this section differs from §1-17, it
applies. Later departures are listed in `results/benchmark/val_diagnosis_report.md`.

### 18.1 Owner decisions (replace the §17 defaults)

| # | Decision |
|---|---|
| 1 | Build the paper-style 4-tier simulator and use it as a **deterministic verification test** of the Hao implementation |
| 2 | Do **not** fix D1-D4; Phase 7R stays frozen and affected metrics carry the limitation |
| 3 | Report two Hao variants: `beat_adapted` (buyer-observable state only, the fair comparison) and `beat_oracle_inv` (**privileged diagnostic**: true manufacturer stock, days < t, no labels). The latter is intended as an upper bound but is not guaranteed to be one, and is never a paired fair result. API suppliers have no stock state, so neither variant has an API series |

### 18.2 Sample sizes (set by compute: about 1.4 s per proactive cycle, up to 180 s per 26-week run)

| Experiment | Selection set | Reporting set |
|---|---|---|
| Detection / localisation (all arms, same networks) | val 0-39 | val 200-299 (100 networks) |
| Forecasting | val 0-399 | val 0-399 (unchanged) |
| Recovery gap diagnosis (single decision) | - | val 30-129 x t0 {180, 450} |
| Recovery closed loop, 26 weeks (all policies) | (s,S): val 130-149 | val 30-59 x t0 {180, 450} |

### 18.3 Implementation choices **[A]**

* **Hao, long horizon.** PELT/CROPS runs on the last 120 days of mean similarity, once per weekly decision day. A node
  is triggered if the last changepoint is an upward mean shift no older than 28 days. (The paper has one disruption per
  100-step sample and "first changepoint"; over 730 days that would fire once.) PELT and CROPS are our own code.
* **Hao, persistence.** An edge candidate must appear on K consecutive weekly evaluations, K in {1, 2} (replaces the
  3-day rule of §7.2 H5).
* **Hao, grid.** L {20,30,40}, m {1,3}, tau 1, rho {0.05,0.10,0.15}, eta {0.7,0.9}, theta {0.1,0.5}, K {1,2};
  selected per variant on the selection set: highest event detection rate with at most 1 false-alarm episode per
  node-year, otherwise the configuration with the fewest false alarms.
* **Hao, spectral step.** If the thresholded peer graph is disconnected, the affected set is the connected component
  of v; otherwise the Fiedler-sign group containing v.
* **Alert episodes.** False alarms are counted as episodes (runs of consecutive weekly alerts), not weeks.
* **M2 / M3 score.** `p30 * (1 + w * n_corroborating)`, w in {0, 0.5, 1} and threshold selected on the selection set.
  w = 0 means the evidence adds nothing. M3 also alerts on confirmation.
* **GRU.** One network with four horizon heads and a masked loss, rather than one per horizon.
* **Recovery harness.** All policies act through the frozen `RecoveryPolicy` lever log. Heuristic and LP-variant
  policies act only from the first confirmed disruption.

### 18.4 Amendment, 11 Dec 2026 (compute; made before any detection result was read)

The evidence recorder ran at about 3 minutes per network under load. Detection / localisation sets are reduced to
**val 0-19 (selection)** and **val 200-259 (report, 60 networks)**, identical for every arm.

### 18.5 Amendment, 11 Dec 2026 (unit-test finding; made before any detection result was read)

H4's CROPS penalty range is **[2, 50] σ² log n** (was [0.5, 50]). With the lower floor the elbow rule returned noise
changepoints on a clean single step (`test_hao_building_blocks`). A partial fidelity run made with the old range was
discarded.

### 18.6 Amendment, 11 Dec 2026 (made after the first fidelity and val results were read)

The paper-style simulator follows Hao et al. §V.A for replenishment (order the residual requirement of unfinished
downstream orders, net of stock and pending receipts) and fulfilment (make to order; an order is made only if inputs
cover it). Unspecified and assumed: unlimited exogenous supply, oldest order first, empty start with 30 unrecorded
warm-up steps. On 100-step samples a node stays in localisation mode after its first upward changepoint; the 28-day
recency rule of §18.3 still applies to the 730-day pharma data.

### 18.7 Owner decisions, 11 Dec 2026 (recorded before any full closed-loop result was produced)

* `beat_adapted` and `beat_oracle_inv` are **secondary reference rows**, labelled an unreproduced adaptation. They are
  excluded from the primary family and from any superiority claim.
* The closed loop of §18.2 (val 30-59 x t0 {180, 450}, all seven policies) is run as specified. No policy is selected or
  tuned from it; (s,S) keeps the setting chosen earlier on val 130-149.
* Primary recovery comparisons, critical unmet units per network, Wilcoxon, Holm: `recovery_lp` - `default_buyer`,
  `mapsc_prep_high_risk` - `recovery_lp`, `mapsc_prep_all` - `recovery_lp`.

### 18.8 Spend-matched non-predictive buffer control (pre-registered, 11 Dec 2026)

Written **before any control code or run**, but **after** the §18.7 closed-loop results were read: the question and the
spend target come from them. Question: is the MAPSC reduction in unmet units more than extra stock would give?

**Definition [A].**

* `buffer_uniform` (primary control) = frozen reactive Workflow B (`recovery_lp`, unchanged, same confirmation rule,
  compliance, safety and authorisation gates) **plus** one constant stock-multiplier floor `k` on **every** product,
  active from the start day t0 to the end of the 26-week window. One `k` for all networks, start days and weeks.
* The floor is the lever MAPSC stock preparedness uses (a `kind="preparedness"` entry with `m`, applied by the frozen
  `RecoveryPolicy` as `max(m, floor)`), with the same limit as the preparedness gate: `1 <= k <= 3`. No share is changed,
  so the hold and inactive-line rules on shares are unaffected.
* Inputs: the product list only. No forecast, alert, signal, specialist finding or recommendation reaches `k`.
* `buffer_critical` (secondary control) = the same, with the floor on critical medicines only (static product attribute).

**Calibration on val.** Cases: the §18.2 closed-loop cases (val 30-59 x t0 {180, 450}), paired worlds.

* Spend = mean over the 60 cases of `economic_cost` (purchase + surge premium + holding; shortage penalty excluded).
* Target T = that mean for `mapsc_prep_high_risk` (21,696,267). `mapsc_prep_all` differs from it by 0.03 %.
* Matched when `|spend(k) - T| / T <= 0.5 %`. Search: spend(1) = spend of `recovery_lp`; probe k = 1.2; then linear
  interpolation / secant steps on spend alone, clipped to [1, 3], at most 6 probes per control. The first matched probe
  is taken. If T cannot be reached with `k <= 3`, `k = 3` is used and the control is reported as **under-spending**.
* **Only spend is read during calibration.** Unmet units are not printed or inspected until `k` is fixed.

**Analysis.**

* Primary (added to the Holm family): critical unmet units per network, `mapsc_prep_high_risk - buffer_uniform` and
  `mapsc_prep_all - buffer_uniform`, Wilcoxon (§13 suitability rule), paired network bootstrap.
* Secondary / exploratory: total unmet, spend, shortage penalty, the same against `buffer_critical`, each control
  against `recovery_lp`.
* Reading rule: the MAPSC gain is called **more than extra stock** only if MAPSC has fewer critical unmet units than
  `buffer_uniform` with Holm p < 0.05. Otherwise it is reported as **not distinguished from extra stock**; if the control
  is significantly better, that is reported. A positive result would credit MAPSC's preparedness policy (timing,
  targeting and share actions together), not forecasting alone.
* No policy is selected (§11) and nothing in Phase 7R changes.

### 18.9 Final `test` evaluation: unlock and pre-registered rules (owner decision, 12 Dec 2026)

Written **before any code was run on `test`** and before any `test` file was read by benchmark code. It replaces the
"`test` locked" rows of §5 and §13 for the single evaluation described here and for nothing else.

**Authorisation and status of the split.** The owner authorised one final evaluation on the in-distribution `test` split
(`test_ood_*` stay locked). `test` is **semi-held-out**: it was used for Phase 3 to 7R development reports (audit §5), so
it is not a fresh set. Access is opened only by the environment variable `BENCH_UNLOCK_TEST=final-2026-12-12`; without
it the loader still raises. The evaluation is run once. A crash fix that changes no number is allowed; any change made
after a `test` number has been seen is logged in `deviations.md` as post-hoc, with both versions kept.

**Frozen from `val`, no tuning or re-selection on `test`.**

* Forecasting: Phase 3 (frozen); logistic L2, LightGBM and GRU use the configurations and seeds chosen on `val`
  (`cache/benchmark/chosen_*.json`, GRU `h32/h64 x s0-s2` as selected); refitting them on `train` with those settings is
  allowed, nothing is fitted on `test`.
* Detection and localisation: thresholds and settings chosen on val 0-19 (`detection.json`); Hao arms
  (`beat_adapted`, `beat_oracle_inv`) are secondary, labelled "unreproduced adaptation (failed 4-tier synthetic fidelity
  0.53 vs 0.55 chance)", and excluded from headline claims.
* Recovery: `(s,S)` = s 1.1, S 3.0, kappa 3.0 (val 130-149); no policy is selected (`epsilon_W` is still not calculable).
* Buffer: `buffer_uniform` floor **k = 1.147** and `buffer_critical` floor **k = 1.170**, both from `val` (§18.8).

**Samples (same indices as the val reports).** Forecasting: every `test` network. Detection and localisation: `test`
200-259. Evidence quality and warning gates: the same networks and procedure as on val. Closed loop, 26 weeks:
`test` 30-59 x t0 {180, 450}. The single-decision gap diagnosis and the 15-network gate check are not repeated.

**Closed-loop policies on `test`.** Primary: `mapsc_prep_all` against the `val`-fixed `buffer_uniform`.
Secondary baselines: `recovery_lp` (reactive recovery), `default_buyer`. Required comparators: `sS_dual`, `myopic_lp`,
`perfect_info_reference`. Labelled **post-hoc diagnostics**: `buffer_uniform_matched` (floor re-matched on `test` spend to
the `mapsc_prep_all` mean `economic_cost`, same spend-only rule and tolerance as §18.8; the target arm is
`mapsc_prep_all` because `mapsc_prep_high_risk` is not re-run) and `buffer_critical` (k = 1.170). On `val` the two MAPSC
arms differed by 0.03 % in spend and equalled each other on critical unmet units.

**Headline claim and primary family (Holm on `test`).**

1. Closed loop, **critical unmet units per network, `mapsc_prep_all - buffer_uniform`** (val-fixed floor), Wilcoxon (§13
   suitability rule) plus paired network bootstrap.
2. Forecasting H30 log loss and AUPRC, Phase 3 against logistic L2, LightGBM and GRU (six pairs, as on val).
3. Detection, M3 - M1 edge F1.

The headline is that MAPSC reduces critical unmet demand **more than the val-fixed non-predictive buffer**, read with the
§18.8 rule: "more than extra stock" only if MAPSC has fewer critical unmet units with Holm p < 0.05; if not, "not
distinguished from extra stock", and if the buffer is significantly better, that is reported. Reactive recovery
(`recovery_lp`, `mapsc_prep_all - recovery_lp`, `recovery_lp - default_buyer`) is a secondary baseline and exploratory.
If the closed loop does not beat the buffer, the detection and localisation results stand on their own and are described
only as far as their own Holm-adjusted tests support (on `val` M3 - M1 edge F1 was not significant after Holm).
Everything not listed above, including all matched-buffer and critical-buffer comparisons, is exploratory.

**Rule-violation counts (correction).** The frozen reactive and MAPSC cycle never records rule violations. For those
policies the count is reported as **not measured**; no zero is claimed. Only the `(s,S)` orders are audited directly by
our own compliance filter. Compliance and safety rejections are the gate counts the frozen cycle does record.

**Annotation of Phase 7R defects.** The report marks every metric touched by D1-D4 (audit) and D5-D6 (addendum); none is
repaired. A zero-modification check of tracked files (`git diff --stat HEAD`) is part of the report.

**Commands.** Same scripts as §16 with the split taken from `BENCH_SPLIT=test`; outputs are written as `test_*` files in
`results/benchmark/` (`test_report.md`, `test_comparison.csv`).

### 18.10 Record of the final `test` run (12 Dec 2026)

The evaluation of §18.9 was run once as pre-registered. Outputs: `results/benchmark/test_report.md`,
`test_comparison.csv`, `test_forecasting.json`, `test_detection.json`, `test_detection_events.csv`,
`test_evidence_quality.json`, `test_recovery_closed_rows.csv`, `test_recovery_buffer_calibration.json`; scripts
`experiments/bench_final_forecasting.py`, `bench_evidence.py`, `bench_detection.py`, `bench_evidence_quality.py`,
`bench_final_recovery.py`, `diagnose_final.py` with `BENCH_UNLOCK_TEST=final-2026-12-12 BENCH_SPLIT=test`. Departures are
listed in the report. The `test` split is now spent for this benchmark: any further evaluation on it would no longer be a
held-out result.
