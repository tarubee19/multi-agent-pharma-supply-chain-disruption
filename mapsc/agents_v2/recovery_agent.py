"""
Phase 7R - Workflow B agents: confirmed-disruption recovery planning, recovery safety checks and the recovery gateway.

RecoveryAgent      latest observed state (Phase 6 build_state) + Phase 6 diagnosis restricted to CONFIRMED nodes ->
                   recovery LP (recovery_lp.py) -> executable lever schedule (recovery_exec.schedule) ->
                   RecoveryPlanProposal (numbers copied from the solver; schedule flattened into m / sigma so the Phase 7
                   plan hash, compliance, authorisation and gateway checks apply unchanged).
RecoverySafetyAgent Phase 7 SafetyAgent checks, applied to EVERY week of the schedule.
RecoveryGateway    Phase 7 ExecutionGateway verification (HMAC single-use token bound to plan hash, day and state
                   digest) - unchanged - then a kind='recovery' log entry for RecoveryPolicy.
"""
from __future__ import annotations

import copy

import numpy as np

from ..closedloop import reopt as RO
from ..closedloop.diagnosis import BRANCH_Q, BRANCH_W, CAP_TYPES, diagnose
from ..closedloop.state import build_state
from . import recovery_lp as RL
from .messages import PlanProposal, RecoveryPlanProposal, SafetyResult
from .recovery_exec import schedule
from .safety_agent import ExecutionGateway, PlanHash, SafetyAgent


def _branches(events, dur, t):
    """Phase 6 `diagnose` branch construction (comonotone short / median / long residual durations), applied to the
    diagnosed events after an optional loss-source override. Same formulas as closedloop.diagnosis.diagnose."""
    act = [d for d in events if d["active"]]
    out = []
    for b in range(len(BRANCH_Q)):
        evs = []
        for d in act:
            end = t + int(round(d["residual_q"][b]))
            if d["type"] == "discontinuation":
                for l in d["links"]:
                    evs.append(dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{int(l)}", start=d["onset_reported"], end=None))
            elif d["type"] == "logistics_disruption":
                evs.append(dict(type="logistics_disruption", category="supply", tier="lane", node=d["node"], start=d["onset_reported"],
                                end=end, loss=float(np.clip(d["est_loss"], 0, 1)), lt_mult=dur.lt_mult))
            else:
                td, tu = dur.theta.get(d["type"], dur.theta["unknown"])
                evs.append(dict(type=d["type"] if d["type"] in CAP_TYPES else "quality_failure", category="supply", tier="node",
                                node=d["node"], start=d["onset_reported"], end=end, floor=float(np.clip(1 - d["est_loss"], 0, 1)),
                                theta_down=td, theta_up=tu, **({"reject": dur.reject} if d["type"] == "quality_failure" else {})))
        out.append(evs)
    return (out, list(BRANCH_W)) if act else ([[]], [1.0])


class RecoveryAgent:
    name = "recovery"

    def __init__(self, ctx):
        self.ctx = ctx

    def state_and_diagnosis(self, confirmed_nodes):
        ctx, tw = self.ctx, self.ctx.twin
        st = build_state(ctx.obs, ctx.tables, tw, committed=[])
        st.events = [e for e in st.events if e["node"] in set(confirmed_nodes)]          # confirmed only (no predictions)
        W = ctx.cfg.recovery_horizon_weeks
        pdx = RO.make_pdata(st, tw, None, W=W)
        dg = diagnose(st, pdx.links, tw, ctx.dur, mode="piml")
        if ctx.cfg.loss_source == "observed":
            fg = {m["node_id"]: m["fg_days"] for m in tw["manufacturers"]}
            for d in dg["events"]:
                vis = max([fg.get(pdx.links.mfr.iat[l], 0) + pdx.links.transit.iat[l] for l in d["links"]] + [0]) + 14
                if d["elapsed"] >= vis and d["type"] not in ("discontinuation",):
                    d["est_loss"] = float(d["observed_loss"])
            dg["branches"], dg["branch_w"] = _branches(dg["events"], ctx.dur, st.t)
        return st, pdx, dg

    def plan(self, confirmed_msgs):
        ctx = self.ctx
        nodes = [m.node for m in confirmed_msgs]
        st, pdx, dg = self.state_and_diagnosis(nodes)
        ctx.state = st
        w_na = max(1, int(np.ceil((dg["res_min"] or 7 * pdx.W) / 7)))
        rp = RL.plan(pdx, ctx.twin, st, dg["branches"], dg["branch_w"], dg["inactive_links"], w_na=w_na)
        prod = pdx.links["product"].to_numpy()
        scope = RL.scope_products(pdx, nodes)
        sh, m = schedule(rp, (prod, pdx.links.share0.to_numpy()), scope)
        digest = st.digest()
        mf, sf = [round(float(x), 6) for x in m.T.reshape(-1)], [round(float(x), 6) for x in sh.T.reshape(-1)]   # week-major (NaN = no override)
        u_w = rp.expected("unmet").sum(0) if rp.ok else np.full(pdx.W, np.nan)
        crit = np.asarray(pdx.critical, bool)
        p = RecoveryPlanProposal(meta=ctx.meta(self.name, evidence=[c.meta.msg_id for c in confirmed_msgs] + [f"obs:{ctx.t}"],
                                               tool="recovery_lp(HiGHS LP; Phase 5 costs, corrections C1-C6)", model_version="phase7r-recovery-v1",
                                               status="predicted"),
                                 plan_hash=PlanProposal.hash_of(mf, sf, [], ctx.t, digest), decision_day=ctx.t, state_digest=digest,
                                 scenario_msg="confirmed-events x residual-duration branches", m=mf, sigma=sf,
                                 objective=float(rp.objective), expected_cost=float(rp.objective), cvar=None, solver_status=int(rp.status),
                                 solver_message=rp.message[:120], runtime_s=float(rp.runtime),
                                 planned_unmet_next=float(np.nansum(u_w[:4])), planned_inventory_next=[float(x) for x in rp.expected("inventory")[:, min(3, pdx.W - 1)]],
                                 weeks=int(pdx.W), planned_unmet_by_week=[float(x) for x in u_w],
                                 planned_unmet_critical=float(rp.expected("unmet")[crit].sum()) if rp.ok else float("nan"),
                                 w_na=int(w_na), branch_weights=[float(x) for x in dg["branch_w"]], confirmed=nodes)
        ctx.put(p)
        ctx.pending_plan, ctx.pending_pdata, ctx.pending_recovery = p.meta.msg_id, pdx, dict(plan=rp, shares=sh, m=m, diag=dg, scope=scope)
        return p

    @staticmethod
    def compliance_view(p, nL):
        """Phase 7 ComplianceAgent reads one share per link: give it the MAXIMUM share of each link over all weeks (an
        increase in any week at a held site, or any share on an inactive line, is then caught) - same plan hash."""
        s = np.nan_to_num(np.asarray(p.sigma, float), nan=0.0).reshape(-1, nL).max(0)
        return p.model_copy(update=dict(sigma=[float(x) for x in s]))


class RecoverySafetyAgent(SafetyAgent):
    def validate_recovery(self, plan, compliance, pdata, rec):
        ctx = self.ctx
        L = pdata.links; prod = L["product"].to_numpy(); nP, nL, W = len(pdata.products), len(L), int(plan.weeks)
        m = np.asarray(plan.m, float).reshape(W, nP).T; s = np.asarray(plan.sigma, float).reshape(W, nL).T
        chk, fail = {}, []

        def c(name, ok, why=""):
            chk[name] = bool(ok)
            if not ok:
                fail.append(f"{name}: {why}")
        sc = np.zeros(nP, bool); sc[list(rec.get("scope", range(nP)))] = True
        inl = sc[prod]
        c("scope_consistent", np.isnan(m[~sc]).all() and np.isnan(s[~inl]).all(), "override outside the recovery scope")
        m, s = m[sc], s[inl]
        c("finite", np.isfinite(m).all() and np.isfinite(s).all(), "non-finite numbers")
        c("stock_mult_range", ((m >= 1 - 1e-9) & (m <= 3 + 1e-9)).all(), "m outside [1, 3]")
        act = ~L.down.to_numpy(bool)[inl]; prs = prod[inl]
        has = np.bincount(prs, weights=act.astype(float), minlength=nP) > 0
        tot = np.stack([np.bincount(prs, weights=s[:, w], minlength=nP) for w in range(W)], 1)
        c("shares_valid", (s >= -1e-9).all() and np.allclose(tot[has & sc], 1.0, atol=1e-6), "weekly share sums != 1")
        c("no_share_on_inactive", (s[~act] <= 1e-9).all(), "share on an inactive line")
        capw = (7 * L.Kcap.to_numpy() * (1 + L.surge_max.to_numpy()))[inl]
        dmax = pdata.demand.max(1)[prs]
        over = (s.max(1) * dmax > capw * (1 + 1e-6)) & (s.max(1) > L.share0.to_numpy()[inl] + 1e-6)
        c("capacity", not over.any(), f"links {np.where(over)[0].tolist()} above normal+surge capacity")
        c("solver_optimal", plan.solver_status == 0, plan.solver_message)
        sh2, m2 = schedule(rec["plan"], (prod, L.share0.to_numpy()), rec.get("scope"))
        c("provenance_consistent", np.allclose(sh2[inl], s, atol=1e-5) and np.allclose(m2[sc], m, atol=1e-5),
          "proposal schedule differs from the solver's schedule")
        w = np.asarray(plan.branch_weights)
        c("scenario_weights", abs(w.sum() - 1) < 1e-9 and (w >= 0).all(), "invalid branch weights")
        c("fresh_day", plan.decision_day == ctx.t, "stale day")
        c("fresh_state", ctx.state is not None and plan.state_digest == ctx.state.digest(), "plan built on a different state")
        c("plan_hash", PlanHash.of(plan) == plan.plan_hash, "plan modified after hashing")
        c("compliance_approved", compliance is not None and compliance.approved and compliance.plan_hash == plan.plan_hash,
          "compliance not approved for this plan")
        res = SafetyResult(meta=ctx.meta(self.name, evidence=[plan.meta.msg_id] + ([compliance.meta.msg_id] if compliance else []),
                                         tool="recovery_safety_checks_v1", status="approved" if not fail else "rejected"),
                           plan_hash=plan.plan_hash, approved=not fail, checks=chk, failures=fail)
        ctx.put(res)
        return res


class RecoveryGateway(ExecutionGateway):
    def commit_recovery(self, auth, plan, pdata, rec):
        out = self.commit(auth, plan, pdata)                    # Phase 7 verification, unchanged (raises if invalid)
        self.log.pop()                                          # replace the Phase 6 LogPolicy entry by the schedule
        self.log.append(dict(kind="recovery", day=self.ctx.t, shares=np.asarray(rec["shares"]), m=np.asarray(rec["m"]),
                             plan_hash=plan.plan_hash))
        return out

    def end_recovery(self, reason):
        if self.log and self.log[-1]["kind"] == "recovery":
            self.log.append(dict(kind="recovery_end", day=self.ctx.t, reason=reason))
            return True
        return False
