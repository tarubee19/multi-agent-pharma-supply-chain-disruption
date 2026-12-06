"""
Phase 6 - closed-loop execution engine (design §2, §9).

    rec = run_closed_loop(world_iface, twin, tables, fc, gen, dur, cfg, t0)

Weekly: the unchanged v1 simulator executes the committed decision log (LogPolicy) -> observe days < t + hook snapshot
-> trigger? (scheduled every `interval` weeks, or new event report / resolution / line stop) -> state -> diagnosis ->
risk + scenario refresh -> re-optimisation from the current state -> gating -> commit from day t. Earlier log entries
are never edited. The final outcome is the simulator's execution of the complete log.

`world_iface` must provide run(policy) and observe(out, t, snapshot); the engine never reads anything else from it,
except through `scenario_override` (evaluation-only oracle hook, injected by experiments).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..forecast.features import observable_tables
from . import gating as GT
from . import reopt as RO
from . import scenarios as SC
from .diagnosis import diagnose
from .execution import LogPolicy
from .state import build_state
from ..sim.pharmasim import BURN_IN

HOOK_PHASE = (-BURN_IN) % 7                                           # the v1 hook runs when (t + burn) % 7 == 0


@dataclass
class ClosedLoopConfig:
    name: str = "closed_loop"
    W: int = 26
    interval: int = 4                 # weeks between scheduled replans
    event_trigger: bool = True
    reoptimise: bool = True           # False -> single decision at t0 (static, Phase 6 machinery)
    risk: str = "nominal"             # Phase 4 probability mode: 'nominal' (learned) | 'historical' | ...
    gating: str = "none"              # none | never | prob | conseq
    theta: float = 0.1
    kappa: float = 2.0
    diagnosis: str = "piml"           # piml | prior | heuristic (Phase 5 'down' heuristic)
    state_update: bool = True
    scenario_refresh: bool = True
    n: int = 200
    lam: float = 0.0
    alpha: float = 0.9
    cost_mult: dict = field(default_factory=dict)
    seed: int = 0
    reject_fix: bool = True           # Phase 6 availability adapter (quality-failure rejection); False = Phase 5 physics


def _new_reports(tables, lo, hi):
    a = observable_tables(tables)["alerts_v2"]
    a = a[(a.observation_time > lo) & (a.observation_time <= hi) & a.duplicate_of.isna()]
    return int(((a.family == "event_report") | a.reported_category.isin(["investigation_closed", "inspection_closed"])).sum())


def run_closed_loop(world, twin, tables, fc, gen, dur, cfg: ClosedLoopConfig, t0, kcap, scenario_override=None):
    log, recs = [], []
    prev_t, prev_active = t0 - 1, None
    st0, res0 = None, None
    t_start = time.time()
    d0 = t0 + ((HOOK_PHASE - t0) % 7)                              # first simulator hook day >= t0
    for k in range(cfg.W):
        t = d0 + 7 * k
        if t >= t0 + 7 * cfg.W:
            break
        pol = LogPolicy(twin, t0, cfg.W, log, kcap)
        out = world.run(pol)
        obs = world.observe(out, t, pol.snap[t])
        act = np.asarray(pol.snap[t]["active"], bool)
        n_new = _new_reports(tables, prev_t, t)
        line_change = prev_active is not None and bool((act != prev_active).any())
        prev_active = act
        sched = k == 0 or (cfg.reoptimise and k % cfg.interval == 0)
        event = cfg.reoptimise and cfg.event_trigger and k > 0 and (n_new > 0 or line_change)
        prev_t = t
        if not (sched or event):
            continue
        tr0 = time.time()
        state = build_state(obs, tables, twin, committed=log)
        if not cfg.state_update and st0 is not None:              # ablation: plans keep using the t0 picture
            state.known.update({k_: st0.known[k_] for k_ in ("inventory", "outstanding", "share", "active", "held",
                                                            "inventory_d", "outstanding_d")})
            state.events = st0.events
        if st0 is None:
            st0 = state
        pdata = RO.make_pdata(state, twin, None, W=cfg.W)
        if cfg.cost_mult:
            pdata.price = pdata.price * cfg.cost_mult.get("holding", 1.0)
        if cfg.diagnosis == "heuristic":
            dg = diagnose(state, pdata.links, twin, dur, mode="prior")
            down_h = dg["active_nodes"]
            dg = dict(dg, branches=[[]], branch_w=[1.0], res_min=None)
        else:
            dg = diagnose(state, pdata.links, twin, dur, mode=cfg.diagnosis); down_h = ()
        t_diag = time.time() - tr0
        seed = cfg.seed + t
        if scenario_override is not None:
            pd_, ssum = scenario_override(pdata, state, dg)
            risk_eff, risk_raw = {}, {}
        else:
            if cfg.scenario_refresh or res0 is None:
                res = SC.refresh_risk(tables, t, twin, fc, gen, dg["active_nodes"] if cfg.diagnosis != "heuristic" else down_h,
                                      mode=cfg.risk, n=cfg.n, seed=seed)
                if res0 is None:
                    res0 = res
            else:
                res = res0
            pd_, ssum = SC.attach(pdata, twin, res, dg, seed=seed, down_heuristic=down_h, reject=cfg.reject_fix)
            risk_eff, risk_raw = SC.node_probs(res)
        t_scen = time.time() - tr0 - t_diag
        sp = RO.solve(pd_, cfg.lam, cfg.alpha)
        ok = sp.status == 0 and np.isfinite(sp.objective)
        prep = np.ones(len(pd_.products), bool); gdet = {}
        noprep_obj = None
        if ok:
            m, sig = sp.m, sp.sigma
            if cfg.gating == "conseq":
                fx = RO.solve(pd_, cfg.lam, cfg.alpha, fixed=dict(m=np.ones(len(pd_.products)), sigma=pd_.links.share0.to_numpy()))
                noprep_obj = fx.objective
                prep, gdet = GT.gate("conseq", pd_, sp, fx, kappa=cfg.kappa)
            elif cfg.gating in ("prob", "never"):
                prep, gdet = GT.gate(cfg.gating, pd_, sp, risk=risk_eff, active_nodes=dg["active_nodes"], theta=cfg.theta)
            m, sig = GT.combine(prep, pd_, m, sig)
            entry = dict(day=t, m=np.asarray(m, float), sigma=np.asarray(sig, float), held=pd_.links.held.to_numpy(bool))
            log.append(entry)
        # planned shortage over the next interval (for the planned-vs-executed comparison)
        nxt = min(cfg.interval, cfg.W)
        planned_u = float(np.einsum("s,spw->", pd_.weights, sp.sol["u"][:, :, :nxt])) if ok else np.nan
        planned_I = float(np.einsum("s,sp->", pd_.weights, sp.sol["I"][:, :, nxt - 1])) if ok else np.nan
        recs.append(dict(t=t, trigger="scheduled" if sched else "event", n_new_reports=n_new, line_change=line_change,
                         info_cutoff=t, state_digest=state.digest(),
                         inventory=np.round(state.known["inventory"], 1).tolist(), held=state.known["held"],
                         observed_events=[dict(node=e["node"], type=e["type"], onset_reported=e["onset_reported"], observed_at=e["observed_at"],
                                               closed=e["closed_reported"]) for e in state.events],
                         unresolved_reports=len(state.unresolved_reports),
                         diagnosis=[{k_: v for k_, v in d.items() if k_ != "links"} for d in dg["events"]],
                         active_nodes=list(dg["active_nodes"]), inactive_links=dg["inactive_links"],
                         risk_F30=risk_eff, risk_raw30=risk_raw, scen=ssum, n_scen=len(pd_.weights),
                         solver_status=int(sp.status), objective=float(sp.objective) if ok else None,
                         expected_cost=float(sp.expected_cost) if ok else None, noprep_objective=noprep_obj,
                         m=np.round(m, 4).tolist() if ok else None, sigma=np.round(sig, 4).tolist() if ok else None,
                         prepare=prep.tolist(), gating=gdet, solve_time=float(sp.runtime),
                         t_diag=t_diag, t_scen=t_scen, t_total=time.time() - tr0, kept_previous=not ok,
                         planned_unmet_next=planned_u, planned_inventory_next=planned_I))
    pol = LogPolicy(twin, t0, cfg.W, log, kcap)
    out = world.run(pol)
    return dict(out=out, log=log, recs=recs, policy=pol, runtime=time.time() - t_start)
