"""
Phase 7R - human-led preparedness: recommendations, decisions, completion and the (only) path from a confirmed action
to the actual network state.

Lifecycle per recommendation (each step is a separate, timestamped message; nothing is overwritten):
    Recommendation(recommended) -> RecommendationUpdate(accepted | rejected) -> RecommendationUpdate(completed | failed)
                                                                              -> RecommendationUpdate(expired)
Only a COMPLETED action that is EXECUTABLE in the simulator changes the network, and only through
`PreparednessGateway.commit` (deterministic checks: approved active link, not under a regulatory hold, stock
multiplier within [1, 3]). Recommended or accepted-but-not-completed actions never create inventory, capacity or
supplier commitments.

Simulated decision-makers (for experiments; a real human would call `decide()` / `complete()` with their own input):
    none       rejects every recommendation
    high_risk  accepts if the node's F_30 >= cfg.high_risk, or a critical medicine is exposed with F_30 >= report threshold
    all        accepts every recommendation
Completion: executable stock actions succeed with prob. 0.95 after 2-7 days; supplier commitments with prob. 0.70 after
3-10 days; information actions complete at once (no network change). Random draws use
default_rng([seed_base, network, decision day, recommendation index]) -> reproducible.
"""
from __future__ import annotations

import numpy as np

from .messages import Recommendation, RecommendationUpdate

STOCK_LEVEL = dict(review_safety_stock=1.5, order_extra_inventory=2.0)
COMPLETE = dict(review_safety_stock=(0.95, 2, 7), order_extra_inventory=(0.95, 2, 7), confirm_additional_supply=(0.70, 3, 10),
                contact_supplier=(1.0, 0, 0), increase_monitoring=(1.0, 0, 0), qualify_alternative_supplier=(1.0, 0, 0))
EXECUTABLE = {"review_safety_stock", "order_extra_inventory", "confirm_additional_supply"}


class PreparednessLedger:
    def __init__(self):
        self.recs, self.status, self.pending, self.history = {}, {}, [], []

    def counts(self):
        c = {}
        for s in self.status.values():
            c[s] = c.get(s, 0) + 1
        return dict(recommended=len(self.recs), accepted=sum(1 for h in self.history if h[1] == "accepted"),
                    rejected=sum(1 for h in self.history if h[1] == "rejected"), completed=sum(1 for h in self.history if h[1] == "completed"),
                    failed=sum(1 for h in self.history if h[1] == "failed"), expired=sum(1 for h in self.history if h[1] == "expired"),
                    executed_changes=sum(1 for h in self.history if h[1] == "completed" and h[3]))


class PreparednessAgent:
    name = "preparedness"

    def __init__(self, ctx, policy="none", network_index=0):
        self.ctx, self.policy, self.net = ctx, policy, int(network_index)
        self.ledger = PreparednessLedger()
        self.gateway = PreparednessGateway(ctx)
        self._n = 0

    # ------------------------------------------------------------------ recommendations (system side)
    def recommend(self, est, findings, summary):
        ctx, cfg, tw = self.ctx, self.ctx.cfg, self.ctx.twin
        net = {}
        for f in findings:
            if f.specialist == "network" and f.status == "ok":
                net = f.nodes
        out = {}
        open_ = {(r.node, r.action) for rid, r in self.ledger.recs.items() if self.ledger.status[rid] in ("recommended", "accepted", "completed")}
        held = set(ctx.state_held) if getattr(ctx, "state_held", None) is not None else set()
        active = np.asarray(ctx.obs["snapshot"]["active"], bool)
        for n, ph in est.probs.items():
            p30 = ph.get(30, 0.0)
            ev = summary.nodes.get(n, {})
            if p30 < cfg.report_min_p30 and not (ev.get("n_corroborating", 0) >= 2):
                continue
            det = net.get(n, {}).get("details", {})
            prods = [d["id"] for d in det.get("products", [])]
            links = det.get("links", [])
            acts = [("increase_monitoring", [], []), ("contact_supplier", prods, links)]
            if p30 >= cfg.report_min_p30 and prods:
                acts.append(("review_safety_stock", prods, []))
            if p30 >= cfg.high_risk and prods:
                acts.append(("order_extra_inventory", prods, []))
                for p in prods:
                    alt = [L["link_id"] for L in tw["links"] if L["product"] == p and L["link_id"] not in links and active[L["link_id"]]
                           and tw["manufacturers"][L["mfr"]]["node_id"] not in held]
                    if alt:
                        acts.append(("confirm_additional_supply", [p], alt[:1]))
                    else:
                        acts.append(("qualify_alternative_supplier", [p], []))
            for a, ps, ls in acts:
                if (n, a) in open_:
                    continue
                self._n += 1
                rid = f"R{ctx.t}-{self._n}"
                r = Recommendation(meta=ctx.meta(self.name, evidence=[est.meta.msg_id, summary.meta.msg_id], tool="preparedness_rules_v1",
                                                 status="predicted"),
                                   rec_id=rid, node=n, action=a, products=[int(x) for x in ps], links=[int(x) for x in ls],
                                   executable=a in EXECUTABLE, rationale=f"F_30 {p30:.3f}; corroborating specialists {ev.get('n_corroborating', 0)}")
                ctx.put(r)
                self.ledger.recs[rid] = r; self.ledger.status[rid] = "recommended"
                self.ledger.history.append((ctx.t, "recommended", rid, False))
                out.setdefault(n, []).append(r)
        return out

    # ------------------------------------------------------------------ human side (simulated here)
    def _rng(self, rid):
        k = int(rid.split("-")[-1])
        return np.random.default_rng([int(self.ctx.cfg.seed_base), self.net, int(self.ctx.t), k])

    def decide(self, est, recs_by_node):
        ctx, cfg = self.ctx, self.ctx.cfg
        for n, recs in recs_by_node.items():
            p30 = est.probs.get(n, {}).get(30, 0.0)
            crit = any(ctx.twin["products"][p]["critical"] for r in recs for p in r.products)
            for r in recs:
                if self.policy == "all":
                    acc = True
                elif self.policy == "high_risk":
                    acc = p30 >= cfg.high_risk or (crit and p30 >= cfg.report_min_p30)
                else:
                    acc = False
                self._update(r.rec_id, "accepted" if acc else "rejected", note=f"policy={self.policy}")
                if acc:
                    pr, lo, hi = COMPLETE[r.action]
                    g = self._rng(r.rec_id)
                    ok = g.random() < pr
                    due = ctx.t + (int(g.integers(lo, hi + 1)) if hi > 0 else 0)
                    self.ledger.pending.append(dict(rec_id=r.rec_id, due=due, ok=ok))

    def process_due(self):
        """Complete / fail accepted actions whose time has come (as of the current cycle)."""
        ctx = self.ctx
        keep = []
        for p in self.ledger.pending:
            if p["due"] > ctx.t:
                keep.append(p); continue
            r = self.ledger.recs[p["rec_id"]]
            if not p["ok"]:
                self._update(r.rec_id, "failed", note="action could not be completed (e.g. supplier declined)")
                continue
            change = self.gateway.commit(r) if r.executable else {}
            self._update(r.rec_id, "completed", change=change,
                         note="executed network change" if change else ("not executable in the simulator" if r.action == "qualify_alternative_supplier"
                                                                       else "information action / no executable change"))
        self.ledger.pending = keep
        self.gateway.expire(self)

    def _update(self, rid, status, change=None, note=""):
        ctx = self.ctx
        u = RecommendationUpdate(meta=ctx.meta("human" if status in ("accepted", "rejected", "completed", "failed") else self.name,
                                               evidence=[self.ledger.recs[rid].meta.msg_id], tool=f"human_policy:{self.policy}",
                                               status="confirmed" if status == "completed" else "info"),
                                 rec_id=rid, status=status, change=change or {}, note=note)
        ctx.put(u)
        self.ledger.status[rid] = status
        self.ledger.history.append((ctx.t, status, rid, bool(change)))
        return u


class PreparednessGateway:
    """The only path from a completed human action to the simulator (log entries kind='preparedness')."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.log = []                                   # shared with the run's execution log (set by the runner)

    def commit(self, rec):
        ctx, tw = self.ctx, self.ctx.twin
        if ctx.ledger_status(rec.rec_id) != "accepted":
            raise PermissionError("only accepted recommendations can be completed")
        held = set(ctx.state_held or [])
        active = np.asarray(ctx.obs["snapshot"]["active"], bool)
        exp = ctx.t + 7 * ctx.cfg.prep_expiry_weeks
        if rec.action in STOCK_LEVEL:
            lvl = float(np.clip(STOCK_LEVEL[rec.action], 1.0, 3.0))
            e = dict(kind="preparedness", day=ctx.t, until=exp, rec_id=rec.rec_id, m={int(p): lvl for p in rec.products})
        elif rec.action == "confirm_additional_supply":
            l = int(rec.links[0]); L = tw["links"][l]
            site = tw["manufacturers"][L["mfr"]]["node_id"]
            if not active[l] or site in held:
                return {}
            p = L["product"]; ls = [x["link_id"] for x in tw["links"] if x["product"] == p]
            cur = np.asarray(ctx.obs["snapshot"]["share"], float)
            new = min(0.5, cur[l] + 0.25)
            e = dict(kind="preparedness", day=ctx.t, until=exp, rec_id=rec.rec_id, share={l: new},
                     share_product=int(p), share_links=ls)
        else:
            return {}
        self.log.append(e)
        return {k: v for k, v in e.items() if k in ("m", "share", "until")}

    def expire(self, agent):
        for e in self.log:
            if e.get("until") is not None and e["until"] <= self.ctx.t and not e.get("expired"):
                e["expired"] = True
                agent._update(e["rec_id"], "expired", note="preparedness effect ended")
