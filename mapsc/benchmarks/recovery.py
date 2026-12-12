"""Recovery policies (spec §9, §18.3). All run closed-loop in the same worlds through the frozen lever log.

LP-type policies go through the frozen Workflow B graph (compliance, safety, HMAC authorisation, gateway); only the
diagnosis input differs. The (s,S) heuristic applies the same hold / inactive-line rules before writing to the log.
"""
from __future__ import annotations

import numpy as np

from ..agents_v2 import recovery_lp as RL
from ..agents_v2.config import V7RConfig
from ..agents_v2.graph_v7r import V7RRunner
from ..agents_v2.recovery_agent import RecoveryAgent
from ..closedloop import reopt as RO
from ..closedloop.state import build_state
from ..prescribe import data as PD
from .interfaces import BaseRecoveryPolicy


class DefaultBuyer(BaseRecoveryPolicy):
    name = "default_buyer"

    def act(self, obs_asof):
        return None


class SsDualSourcing(BaseRecoveryPolicy):
    """(s, S) on the inventory position expressed in the simulator's two levers, plus a backup-source switch.
    If IP < s x S_base the stock multiplier is S (clipped to [1, 3]); if the primary link's open orders exceed `kappa`
    times its normal pipeline, `shift` of its share moves to the other sources."""
    name = "sS_dual"

    def __init__(self, s=1.0, S=2.0, kappa=2.0, shift=0.5):
        self.s, self.S, self.kappa, self.shift = s, S, kappa, shift

    def act(self, obs_asof):
        state, pdata, twin = obs_asof["state"], obs_asof["pdata"], obs_asof["twin"]
        L = pdata.links
        prod = L["product"].to_numpy()
        share = L.share0.to_numpy().copy()
        nP = len(pdata.products)
        out = np.asarray(state.known["outstanding"], float)
        S_base, _, drate = RL.buyer_levels(state, twin, pdata)
        ip = pdata.I0.copy()
        np.add.at(ip, prod, out)
        m = np.where(ip < self.s * S_base, np.clip(self.S, 1.0, 3.0), 1.0)
        transit = L.transit.to_numpy(float)
        for p in range(nP):
            ls = np.where(prod == p)[0]
            if len(ls) < 2:
                continue
            j = ls[np.argmax(share[ls])]
            normal = max(drate[p] * share[j] * (transit[j] + 3.0), 1e-9)
            if out[j] > self.kappa * normal:
                move = self.shift * share[j]
                share[j] -= move
                others = ls[ls != j]
                share[others] += move * share[others] / max(share[others].sum(), 1e-9)
        return dict(shares=share[:, None], m=m[:, None])


def comply(schedule, pdata, held, active):
    """Same hard rules as compliance R2 / R3: no share on inactive lines, no increase at held sites."""
    L = pdata.links
    prod = L["product"].to_numpy()
    cur = L.share0.to_numpy()
    sh = schedule["shares"].copy()
    for w in range(sh.shape[1]):
        s = np.where(active, np.clip(sh[:, w], 0.0, None), 0.0)
        for p in range(len(pdata.products)):
            ls = np.where(prod == p)[0]
            held_l = np.array([L.mfr.iat[l] in held or L.api.iat[l] in held for l in ls])
            fixed = np.where(held_l, np.minimum(s[ls], cur[ls]), s[ls])
            free = ~held_l & active[ls]
            rest = 1.0 - fixed[~free].sum()
            if free.any() and fixed[free].sum() > 1e-9:
                fixed[free] = fixed[free] / fixed[free].sum() * max(rest, 0.0)
            elif free.any():
                fixed[free] = max(rest, 0.0) / free.sum()
            elif fixed.sum() < 1 - 1e-9:
                # every usable source is held: rescaling to 100 % would raise a held share, so do not override
                fixed = np.full(len(ls), np.nan)
            s[ls] = fixed
        sh[:, w] = s
    return dict(shares=sh, m=np.clip(schedule["m"], 1.0, 3.0))


def violations(entry, pdata, held, active):
    """Count of hard-rule breaches in an executed lever schedule (NaN = no override)."""
    L = pdata.links
    prod = L["product"].to_numpy()
    cur = L.share0.to_numpy()
    sh, m = np.asarray(entry["shares"], float), np.asarray(entry["m"], float)
    n = int(((m < 1 - 1e-9) | (m > 3 + 1e-9)).sum())
    held_l = np.array([L.mfr.iat[l] in held or L.api.iat[l] in held for l in range(len(L))])
    for w in range(sh.shape[1]):
        s = sh[:, w]
        ok = np.isfinite(s)
        n += int((s[ok] < -1e-9).sum()) + int((s[ok & ~active] > 1e-9).sum())
        n += int((s[ok & held_l] > cur[ok & held_l] + 1e-6).sum())
        for p in range(len(pdata.products)):
            ls = np.where(prod == p)[0]
            if ok[ls].all() and active[ls].any() and abs(s[ls].sum() - 1) > 1e-5:
                n += 1
    return n


class ReactiveRunner(V7RRunner):
    """Frozen Workflow B only (no proactive graph): the reactive-only system."""

    def cycle(self, t, obs):
        ctx = self.ctx
        ctx.new_cycle(t, obs)
        ctx.state_held = sorted(PD.regulatory_holds(ctx.tables, t))
        b = self.graph_b.invoke(dict(t=t, path=[], flags={}), config={"recursion_limit": ctx.cfg.recursion_limit})
        rec = dict(t=t, path_b=b.get("path", []), executed=bool(b.get("flags", {}).get("executed")),
                   flags=dict(b.get("flags", {})))
        self.trace.append(rec)
        return rec


class HeuristicRunner(ReactiveRunner):
    """Same confirmation rule; the decision comes from a BaseRecoveryPolicy instead of the LP."""

    def __init__(self, *a, policy: BaseRecoveryPolicy, **kw):
        super().__init__(*a, **kw)
        self.policy = policy

    def cycle(self, t, obs):
        ctx = self.ctx
        ctx.new_cycle(t, obs)
        ctx.state_held = sorted(PD.regulatory_holds(ctx.tables, t))
        self.confirmation.run()
        confirmed = self.confirmation.active()
        executed = False
        if confirmed:
            state = build_state(obs, ctx.tables, ctx.twin, committed=[])
            pdata = RO.make_pdata(state, ctx.twin, None, W=1)
            sch = self.policy.act(dict(state=state, pdata=pdata, twin=ctx.twin))
            if sch is not None:
                active = np.asarray(obs["snapshot"]["active"], bool)
                sch = comply(sch, pdata, set(state.known["held"]), active)
                bad = violations(sch, pdata, set(state.known["held"]), active)
                ctx.gateway.log.append(dict(kind="recovery", day=t, plan_hash="heuristic", **sch))
                self.trace.append(dict(t=t, executed=True, violations=bad))
                return
        else:
            ctx.gateway.end_recovery("no confirmed disruption active")
        self.trace.append(dict(t=t, executed=executed, violations=0))


class BufferRunner(ReactiveRunner):
    """Non-predictive control (spec §18.8): the frozen reactive workflow plus one constant stock-multiplier floor `k`.

    The floor uses the lever and the [1, 3] limit of MAPSC's stock preparedness. Nothing observed or predicted reaches it:
    it is built from the product list alone and never changes.
    """

    def __init__(self, *a, k: float, critical_only: bool = False, **kw):
        if not 1.0 <= k <= 3.0:
            raise ValueError(f"buffer multiplier {k} outside [1, 3]")
        super().__init__(*a, **kw)
        products = self.ctx.twin["products"]
        self.buffer = dict(kind="preparedness", day=0, until=10 ** 9, rec_id="buffer-control",
                           m={p: float(k) for p in range(len(products)) if not critical_only or products[p]["critical"]})

    def log(self):
        return super().log() + [self.buffer]


class MyopicRecoveryAgent(RecoveryAgent):
    """Point estimate (median residual duration only), 4-week horizon (V7RConfig.recovery_horizon_weeks = 4)."""

    def state_and_diagnosis(self, confirmed_nodes):
        st, pdx, dg = super().state_and_diagnosis(confirmed_nodes)
        if len(dg["branches"]) > 1:
            dg = dict(dg, branches=[dg["branches"][len(dg["branches"]) // 2]], branch_w=[1.0])
        return st, pdx, dg


class PerfectInfoRecoveryAgent(RecoveryAgent):
    """REFERENCE ONLY, evaluation side: true supply events and true demand. Not a competing policy, not a proven bound."""

    def __init__(self, ctx, true_events, true_demand_daily):
        super().__init__(ctx)
        self.true_events, self.true_demand = true_events, true_demand_daily

    def state_and_diagnosis(self, confirmed_nodes):
        st, pdx, dg = super().state_and_diagnosis(confirmed_nodes)
        W, t = pdx.W, st.t
        d = self.true_demand[:, t:t + 7 * W]
        d = np.pad(d, ((0, 0), (0, 7 * W - d.shape[1])), mode="edge")
        pdx.demand = d.reshape(len(d), W, 7).sum(2)
        dg = dict(dg, branches=[self.true_events], branch_w=[1.0], res_min=None)
        return st, pdx, dg


POLICIES = ("default_buyer", "recovery_lp", "mapsc_prep_high_risk", "mapsc_prep_all", "sS_dual", "myopic_lp",
            "perfect_info_reference")


def run_policy(name, world, twin, tables, fc, dur, t0, network_index, ss_params=None, W=26):
    """-> (simulator output, runner or None)."""
    if name == "default_buyer":
        return world.run(None), None
    cfg = V7RConfig(W=W)
    if name.startswith("mapsc_prep_"):
        cfg = V7RConfig(W=W, human_policy=name.removeprefix("mapsc_prep_"))
    if name == "myopic_lp":
        cfg = V7RConfig(W=W, recovery_horizon_weeks=4)
    kw = dict(cfg=cfg, network_index=network_index)
    args = (world, twin, tables, fc, dur)
    if name.startswith("mapsc_prep_"):
        runner = V7RRunner(*args, **kw)
    elif name in ("buffer_uniform", "buffer_critical"):
        runner = BufferRunner(*args, k=ss_params["k"], critical_only=name == "buffer_critical", **kw)
    elif name == "sS_dual":
        runner = HeuristicRunner(*args, policy=SsDualSourcing(**(ss_params or {})), **kw)
    else:
        runner = ReactiveRunner(*args, **kw)
        if name == "myopic_lp":
            runner.recovery = MyopicRecoveryAgent(runner.ctx)
        if name == "perfect_info_reference":
            true_ev = [e for e in world.sc["events"] if e.get("category") == "supply"]
            runner.recovery = PerfectInfoRecoveryAgent(runner.ctx, true_ev, world.run(None)["product"]["demand"])
    return runner.run(t0)["out"], runner


def outcome(world, out, twin, t0, W=26):
    """Units and cost over the decision window (spec §9). Expired units are not modelled."""
    wc = world.window_cost(out, t0 - 1, W)
    return dict(unmet_total=wc["unmet_units"], unmet_critical=wc["unmet_critical"], procurement=wc["purchase"],
                surge=wc["surge"], holding=wc["holding"], shortage_penalty=wc["shortage"],
                economic_cost=wc["purchase"] + wc["surge"] + wc["holding"], fill_rate=wc["fill_rate"], expired_units=None)
