# Phase 5 design: predictive–prescriptive two-stage stochastic optimisation

This design was written before implementation and checked against the code on 2026-12-04.
v1 and Phases 1–4 are read-only. Phase 5 lives in `mapsc/prescribe/`, `experiments/v2_p5_*`,
`tests/test_v2_prescribe.py` and `results/v2/phase5/`.

## 0. What the unchanged v1 simulator can execute (verified)

`pharmasim.simulate(sc, policy)` calls `policy(obs)` weekly from the start of the horizon. The `obs`
dictionary holds t, outstanding orders per link, inventory per product, current shares, active lines
and the current stock multiplier. The policy may return:
* `share` — sourcing shares per link (renormalised per product; inactive or discontinued lines are
  forced to 0)
* `stock_mult` — per-product multiplier on the buyer's order-up-to level S = forecast · (lead + review
  + safety) · stock_mult; orders are capped by the wholesaler limit forecast · (review + 21)

Capacity paths are clipped to ≤ 1 and site headroom is a **static** parameter. A time-limited capacity
reservation therefore cannot be executed without changing v1 code or leaking benefit into the period
before the decision. **Qualifying a new site** cannot be executed either, because a new line's capacity
is tied to its baseline share. Both appear in the formulation as documented extensions with their
variables fixed to 0. The executable action set is:

| Stage | Action | Simulator mapping |
|---|---|---|
| 1 (now, every scenario) | targeted safety stock m_p ∈ M = {1, 1.25, 1.5, 2, 3} | `stock_mult[p] = m_p` for days [t, t + 7W) |
| 1 | proactive order shifting σ_l ≥ 0, Σ_{l∈L(p)} σ_l = 1 over approved sources | `share[l] = σ_l` from t until recourse triggers |
| 2 (per scenario, after detection) | re-sourcing among approved, eligible, active sources, surge use (premium), emergency stock | recourse rule RR (§4) executed weekly from observable state |

## 1. Sets, data and information at decision day t

* **P:** products. **L(p):** approved links of p (the existing sources; pharma eligibility =
  approved). **m(l):** site. **a(l):** API maker of (m(l), molecule(p)).
* **Weeks** w = 0 … W − 1, with **W = 26** (182 days).
* **Scenarios** s ∈ S from Phase 4 (`ScenarioGenerator.generate`, N = 200 draws), with weights π_s.
  `S_NONE` (no disruption) is always kept.
* **Observable at t only:**
  * inventory I0_p and outstanding orders per link (`*_obs`)
  * the 28-day mean of observed demand (scale), with the seasonal and trend shape from the twin
    (deterministic, no noise draws)
  * prices (`economics.economics`)
  * twin parameters: Kcap_l, surge_max_m, transit and QC days, fg_days and api_stock_days
  * current regulatory holds: a node with a warning letter, Form 483, corrective-action or regulatory
    event report observed in (t − 180, t]
  * nodes in an ongoing disruption (`active_nodes`, the Phase 4 convention)
* **Scenario capacity:** for each scenario, the link availability A_{l,w,s} ∈ [0, 1] comes from the
  scenario events via the v1 `_capacity_path` ODE:
  * site and API paths
  * the API path shifted by `api_stock_days` (site API buffer)
  * the site path shifted by `fg_days` (finished-goods buffer)
  * discontinuation sets the line to 0
  * logistics multiplies by (1 − loss · cold factor), and the lead becomes L_l · lt_mult (rounded)

  Ongoing (observed) disruptions enter every scenario as a known capacity factor of 0.3 for the first
  8 weeks. This is a stated heuristic, identical for all methods.
* **Detection week** τ_s = first onset week in s + 3 (the v1 median detection delay is about 19 days);
  τ_s = W for `S_NONE`.

**Parameters:**
* demand d_{p,w}, lead L_l = ⌈(QC + transit + 3) / 7⌉ weeks
* weekly capacity K_l = 7 · Kcap_l, surge capacity K^s_l = 7 · Kcap_l · surge_max_{m(l)}
* prices c_l (unit price of link l), surge premium ρ_l, product price v_p, shortage penalty
  π^u_p = 25 v_p (critical) or 6 v_p (otherwise) — the v1 economics
* holding h_p = 0.20 · v_p / 52 per unit-week
* base stock B_p = d_p / 7 · (Lhat_p + Rv_p + safety_p)

## 2. Two-stage stochastic programme (SP)

**First stage**, identical in every scenario (non-anticipative by construction):
* z_{p,k} ∈ {0, 1}, with Σ_k z_{p,k} = 1, selects the stock multiplier m_p = Σ_k M_k z_{p,k}
* σ_l ∈ [0, 1], Σ_{l∈L(p)} σ_l = 1
* σ_l ≤ σ0_l if a(l) or m(l) is on regulatory hold (no increase towards a held source)
* σ_l = 0 if m(l) is disrupted now (observed)
* extra stock build E_p = (m_p − 1) · B_p = Σ_k (M_k − 1) B_p z_{p,k}

**Second stage** per scenario s (all ≥ 0):
* orders o_{l,w,s}, normal shipments y_{l,w,s}, surge shipments g_{l,w,s}
* backlog b_{l,w,s}, inventory I_{p,w,s}, unmet demand u_{p,w,s}

**Non-anticipativity (information constraint).** For w < τ_s, orders follow the first-stage rule:
* o_{l,w,s} = σ_l (d_{p,w} + E_p · 1[w = 0]) — the stock build is ordered at once and split by σ
* τ_s depends only on what is observable in s by week w, and every scenario has the same history
  before its first onset, so all pre-detection decisions coincide across scenarios
* for w ≥ τ_s, o_{l,w,s} is free (recourse) but capped at o ≤ d_{p,w} · (Rv + 21) / 7 · 7 (the
  wholesaler cap)

**Constraints:**
* backlog: b_{l,w,s} = b_{l,w−1,s} + o_{l,w,s} − y_{l,w,s} − g_{l,w,s}, with b_{l,−1,s} =
  outstanding_l(t)
* capacity: y_{l,w,s} ≤ A_{l,w,s} K_l and g_{l,w,s} ≤ A_{l,w,s} K^s_l
* inventory balance: I_{p,w,s} = I_{p,w−1,s} + Σ_{l∈L(p)} (y + g)_{l, w − L_{l,s}, s} + u_{p,w,s} −
  d_{p,w}, with I_{p,−1,s} = I0_p
* arrivals before w = 0 (the pipeline) = in-transit orders: outstanding_l spread uniformly over L_l weeks

**Cost of scenario s:**

C_s = Σ_{l,w} c_l (y + g) + Σ_{l,w} ρ_l c_l g + Σ_{p,w} h_p I + Σ_{p,w} π^u_p u

**Objective** (risk-averse form, CVaR in Rockafellar–Uryasev linearisation):

min_{z, σ, o, y, g, b, I, u, η, ξ}  (1 − λ) Σ_s π_s C_s + λ [ η + 1/(1 − α) Σ_s π_s ξ_s ]

subject to ξ_s ≥ C_s − η and ξ_s ≥ 0.

* λ = 0: risk-neutral (expected cost).
* Risk-averse variants: (α, λ) ∈ {(0.90, 0.5), (0.95, 0.5)}.

**Solver:** HiGHS via `scipy.optimize.milp`, with a 60 s time limit and 0.5% relative gap. The solver
records status, MIP gap, runtime, objective and the number of variables and constraints. A solution is
called "optimal" **only** if HiGHS reports status 0 within the gap; otherwise it is reported as
"feasible (time limit)" or "infeasible", and the method falls back to the no-preparation plan.

**Documented extensions, not executable here (variables fixed to 0):**
* capacity reservation r_m: K_l(1 + r_{m(l)}) with fee φ v_p r K_l
* new-site qualification q_{p,m}: available after qualification days (30 / 60 / 90 by dosage form),
  only if the dosage form matches, the site is not on hold, and the API is compatible

**Pharmaceutical constraints:**

| Constraint | How it is enforced |
|---|---|
| eligibility | only approved links L(p) carry orders |
| dosage form / API compatibility | implicit in approved links; API maker capacity is shared through A_{l,w,s} |
| regulatory holds | σ cap |
| qualification delays | new sites excluded, since they cannot be executed |
| capacity and surge | capacity constraint |
| inventory conservation | inventory balance |
| procurement lead times | lead L_l |
| critical priority | penalty π^u_p = 25 v_p (critical) or 6 v_p, plus reporting of critical fill and CVaR |

## 3. Methods compared

All methods are evaluated on the same truth worlds.

| ID | Method | First stage | Recourse in the simulator |
|---|---|---|---|
| M0 | reactive (no preparation) | none | default v1 buyer |
| M1 | reactive + fast recourse | none | RR |
| M2 | v1 paper-style pipeline | none | greedy recourse: on detection, the affected product's orders go to the best-priced active alternative with spare capacity (v1 greedy rule) |
| M3 | greedy proactive | greedy: raise m_p one level at a time for the product with the largest expected-cost reduction under the probability-weighted gap, stop when ≤ 0 | RR |
| M4 | deterministic MILP | SP with one expected-value scenario (A averaged over S with weights) | RR |
| M5 | stochastic, historical risk | SP, Phase 4 `probability_mode="historical"` | RR |
| M6 | **stochastic, learned risk** | SP, Phase 4 nominal | RR |
| M7 / M8 | risk-averse learned | SP + CVaR90 / CVaR95, λ = 0.5 | RR |
| ORACLE | evaluation only | SP with one scenario = the true events in (t, t + 60] (`prescribe/oracle.py`, never imported by operational code) | RR |

**Settings for M6:** nominal, 0.7×, 1.5×, severe, noisy, historical (= M5).

**Severity stress:**
* (a) *planner-side*: Phase 4 scenarios with severity → min(1, 1.3 · s) and duration × 1.5
* (b) *truth-side*: the evaluation world's future events (start > t) have floor × 0.5 and duration × 1.5

All methods are tested in both.

## 4. Recourse rule RR (non-anticipative, observable state only)

Each week, for every product p:
* a link is **suspect** if its outstanding cover (outstanding / normal volume) is above 21 days, or
  its line is inactive
* suspect links get share 0; the share moves to non-suspect, non-held active links in proportion to
  K_l
* if all of p's links are suspect, stock_mult_p rises to max(m_p, 2) to pre-order across lead times
  (emergency stock)

RR uses only `obs` at the current week. The first-stage σ and m apply whenever no link of p is suspect.

## 5. Evaluation (truth)

* **Truth world:** the v2 network with its **actual** v2 events (`generate_v2` path:
  `sample_scenario` → `sample_v2` → v1 `simulate`, deterministic), executed with each method's policy
  from day t.
* **Window costs** over (t, t + 182], following `economics.cost_breakdown`: purchase, surge premium,
  holding, shortage penalty, unmet units, critical unmet and critical fill rate. The primary metric is
  **total window cost**; avoidable cost (surge + holding + shortage) is also reported.
* **Design:** test 100 networks × t ∈ {180, 450} (200 network-days, the Phase 4 set). OOD: 30 networks
  × 2 days per OOD split.
* **Uncertainty:** paired network-cluster bootstrap (B = 1,000, seed 0) on cost differences vs M0 and
  vs M5.
* **Key comparison:** learned (M6) vs historical risk (M5): identical scenario count, seeds, solver,
  recourse and truth worlds; only the probability source differs.
* **Ablations (test subset of 40 network-days):**
  * first stage: stock only, shift only
  * no recourse (default buyer)
  * no correlation in the scenarios
  * K = 25 / 50 / all scenarios
  * detection delay 1 / 3 / 5 weeks
  * holding cost × 2
  * penalty × 0.5
* **Feasibility checks** on every plan:
  * Σσ = 1, with holds respected
  * the plan's inventory balance residual ≤ 1e-6
  * capacity use ≤ capacity
  * simulator shares and stock_mult within bounds

## 6. Tests (`tests/test_v2_prescribe.py`)

| Test | What it checks |
|---|---|
| non-anticipativity | before τ_s, orders are equal across scenarios and match the first-stage rule |
| scenario-weighted expected cost | the solver objective equals Σ π_s C_s recomputed from the solution |
| CVaR | the LP value equals the empirical CVaR of the scenario costs at the optimum, and CVaR ≥ expectation |
| no future-information leakage | perturbing records observed after t leaves plans unchanged; the truth world is never read by operational code |
| inventory / capacity feasibility | balance and capacity residuals |
| reproducibility | same seed gives the same plan and the same truth cost |
| simulator integration | a policy's stock_mult and shares reach the simulator; the no-preparation policy reproduces the default buyer exactly |
| oracle isolation | `prescribe/oracle.py` is imported only by evaluation scripts |
| truth-world equivalence | the reconstructed truth world reproduces the stored v2 `link_daily` true receipts |

## 7. Revision 1 (implementation notes, made during prototype → pilot; objective, methods, settings and evaluation unchanged)

These are fidelity corrections that make the plan model describe what the unchanged v1 simulator actually executes.
None of them uses truth data; all were fixed before the full run and apply identically to every SP-based method
(M3–M8, settings S_*, ablations and the oracle).

| # | Change | Why (evidence from prototype / pilot) |
|---|---|---|
| R1 | Stock level is a continuous pre-order e_p ∈ [0, (3B_p − IP_p)⁺], m_p = max(1, (IP_p+e_p)/B_p); the problem is a pure LP. Discrete levels M_LEVELS kept as `discrete=True` for comparison. | CVaR MILP hit the 60 s limit with 0.5–3 % gap; LP solves in 1–2 s to proven optimality with an equal-or-better objective. |
| R2 | Order-up-to correction: the build is share0_l·max(0, M·B_p − IP_p), as the v1 buyer orders, not M·B_p. | Without it plan inventory drifted to zero. |
| R3 | Price-mix premium is charged on orders; backlog costs surge premium + 2× holding per unit-week. | Otherwise the plan delayed shipments to defer cost, which the physical supplier never does. |
| R4 | All methods (including M0) run through the same policy hook; M0 returns the simulator's own shares unchanged. | Pre-t trajectories are then bit-identical across methods; neutral hook ≈ raw default to 1e-6 (test). |
| R5 | Capacity reservation and new-site qualification are not executable through the v1 hook (capacity path is clipped ≤ 1, headroom static), so those variables are fixed to 0 and reported as extensions. | Verified in §0. |
| R6 | Effective lead per link = ceil(mean observed outstanding over the last 28 days / observed order flow) (Little's law), capped by the structural qc+transit lead. | Suppliers often ship from finished-goods stock; the structural lead overstated the pipeline (e.g. 4 weeks vs 0.5 observed) and the plan's inventory fell 35 % below truth. Observed data only. |
| R7 | First-stage share σ_l ≤ max(share0_l, 7·Kcap_l / max_w d_p,w) (normal capacity only, no surge assumed). | The plan otherwise moved whole products onto small suppliers that can only serve them by surging, which in the simulator surges late and causes stock-outs. |
| R8 | Share changes and stock builds are phased in over 4 weeks, identically in the plan constraints and in `PlanPolicy`. | Physical suppliers smooth orders over 28 days and work off backlog over ~10 days; a step change created transient stock-outs not seen by the plan. |
| R10 | Admissibility repair: if a product's allowed shares cannot sum to 1 (e.g. one supplier down, the other under regulatory hold), a held supplier may absorb the down one's volume, and as a last resort any active link may take up to 1. | 948 plans in the first full run were infeasible and silently fell back to no preparation; that run was discarded and rerun. |
| R9 | All generated scenarios are kept (no subsampling); the unbiased subsampler remains for the scenario-count ablation. | Subsampling added noise between methods that should differ only in risk input. |

Known remaining plan/physics gaps (reported, not tuned): the plan has no API-supplier stage and no batch release, and
its second-stage recourse after detection is an ideal reallocation, whereas the executed recourse is the simple rule RR
(§4). The plan therefore overstates how quickly a stock build arrives at an already backlogged supplier.
