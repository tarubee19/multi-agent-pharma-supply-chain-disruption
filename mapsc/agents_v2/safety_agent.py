"""
Agent H - Validation and execution safety (deterministic) + the execution gateway.

SafetyAgent.validate  numerical feasibility (finite, m in [1,3], shares >= 0 summing to 1 per product, per-link volume
                      within normal + surge capacity unless not increased), solver optimal, provenance consistency
                      (expected cost = sum_s w_s cost_s), valid scenario weights, freshness (plan day == current cycle,
                      plan state digest == current state digest), compliance approved for the SAME plan hash.
SafetyAgent.authorise single-use authorisation bound to (plan hash, day, state digest) with an HMAC token.
ExecutionGateway      the ONLY path to the simulator: commit() verifies the authorisation and appends the decision to the
                      log that Phase 6 LogPolicy executes on the unchanged v1 simulator. Anything else raises.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets

import numpy as np

from .messages import ExecutionAuthorisation, ExecutionOutcome, SafetyResult


class UnauthorisedExecution(RuntimeError):
    pass


class ExecutionGateway:
    def __init__(self, ctx):
        self.ctx = ctx
        self._key = secrets.token_bytes(32)                      # per run: authorisations cannot cross runs
        self.log, self.used, self.records = [], set(), []

    def _sign(self, plan_hash, day, digest):
        return hmac.new(self._key, f"{plan_hash}|{day}|{digest}".encode(), hashlib.sha256).hexdigest()

    def commit(self, auth, plan, pdata):
        ctx = self.ctx
        if not isinstance(auth, ExecutionAuthorisation):
            raise UnauthorisedExecution("no execution authorisation")
        if auth.meta.run_id != ctx.run_id or auth.meta.producer != "safety":
            raise UnauthorisedExecution("authorisation not issued by this run's safety agent")
        if not hmac.compare_digest(auth.token, self._sign(auth.plan_hash, auth.decision_day, auth.state_digest)):
            raise UnauthorisedExecution("invalid authorisation token")
        if auth.token in self.used:
            raise UnauthorisedExecution("authorisation already used")
        if plan.plan_hash != auth.plan_hash or PlanHash.of(plan) != plan.plan_hash:
            raise UnauthorisedExecution("plan does not match the authorised plan")
        if auth.decision_day != ctx.t or plan.decision_day != ctx.t:
            raise UnauthorisedExecution("stale authorisation (decision day != current cycle)")
        if ctx.state is None or auth.state_digest != ctx.state.digest():
            raise UnauthorisedExecution("stale authorisation (state changed)")
        self.used.add(auth.token)
        entry = dict(day=ctx.t, m=np.asarray(plan.m, float), sigma=np.asarray(plan.sigma, float), held=pdata.links.held.to_numpy(bool),
                     plan_hash=plan.plan_hash)
        self.log.append(entry)
        out = ExecutionOutcome(meta=ctx.meta("execution", evidence=[auth.meta.msg_id, plan.meta.msg_id], tool="ExecutionGateway.commit->LogPolicy",
                                             status="confirmed"),
                               plan_hash=plan.plan_hash, committed_day=ctx.t, executed_actions=dict(status="committed; executed by the simulator from this day"))
        ctx.put(out); self.records.append(out)
        return out


class PlanHash:
    @staticmethod
    def of(plan):
        from .messages import PlanProposal
        return PlanProposal.hash_of(plan.m, plan.sigma, plan.extra_allocations, plan.decision_day, plan.state_digest)


class SafetyAgent:
    name = "safety"

    def __init__(self, ctx):
        self.ctx = ctx

    def validate(self, plan, compliance, pdata):
        ctx = self.ctx
        L = pdata.links; prod = L["product"].to_numpy(); nP = len(pdata.products)
        m = np.asarray(plan.m, float); s = np.asarray(plan.sigma, float)
        chk, fail = {}, []

        def c(name, ok, why=""):
            chk[name] = bool(ok)
            if not ok:
                fail.append(f"{name}: {why}")
        c("finite", np.isfinite(m).all() and np.isfinite(s).all(), "non-finite numbers")
        c("stock_mult_range", ((m >= 1 - 1e-9) & (m <= 3 + 1e-9)).all(), f"m outside [1,3]: {np.round(m, 3).tolist()}")
        tot = np.bincount(prod, weights=s, minlength=nP)
        c("shares_valid", (s >= -1e-9).all() and np.allclose(tot, 1.0, atol=1e-6), f"share sums {np.round(tot, 4).tolist()}")
        dmax = pdata.demand.max(1)[prod]
        capw = 7 * L.Kcap.to_numpy() * (1 + L.surge_max.to_numpy())
        over = (s * dmax > capw * (1 + 1e-6)) & (s > L.share0.to_numpy() + 1e-6)
        c("capacity", not over.any(), f"links {np.where(over)[0].tolist()} planned above normal+surge capacity")
        c("solver_optimal", plan.solver_status == 0, plan.solver_message)
        wc = getattr(plan, "_weights_check", None)
        c("provenance_consistent", wc is not None and abs(wc - plan.expected_cost) <= 1e-6 * max(1.0, abs(wc)),
          "expected cost differs from scenario-weighted cost")
        w = pdata.weights
        c("scenario_weights", abs(w.sum() - 1) < 1e-9 and (w >= 0).all(), "invalid scenario weights")
        c("fresh_day", plan.decision_day == ctx.t, f"plan day {plan.decision_day} != cycle {ctx.t}")
        c("fresh_state", ctx.state is not None and plan.state_digest == ctx.state.digest(), "plan built on a different state")
        c("plan_hash", PlanHash.of(plan) == plan.plan_hash, "plan modified after hashing")
        c("compliance_approved", compliance is not None and compliance.approved and compliance.plan_hash == plan.plan_hash,
          "compliance not approved for this plan")
        res = SafetyResult(meta=ctx.meta(self.name, evidence=[plan.meta.msg_id] + ([compliance.meta.msg_id] if compliance else []),
                                         tool="safety_checks_v1", status="approved" if not fail else "rejected"),
                           plan_hash=plan.plan_hash, approved=not fail, checks=chk, failures=fail)
        ctx.put(res)
        return res

    def authorise(self, plan, safety):
        ctx = self.ctx
        if not safety.approved or safety.plan_hash != plan.plan_hash:
            raise UnauthorisedExecution("cannot authorise a plan that failed validation")
        tok = ctx.gateway._sign(plan.plan_hash, plan.decision_day, plan.state_digest)
        a = ExecutionAuthorisation(meta=ctx.meta(self.name, evidence=[plan.meta.msg_id, safety.meta.msg_id], tool="authorise", status="approved"),
                                   plan_hash=plan.plan_hash, decision_day=plan.decision_day, state_digest=plan.state_digest, token=tok)
        ctx.put(a)
        return a
