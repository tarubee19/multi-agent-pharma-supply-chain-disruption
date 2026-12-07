"""
Agent G - Pharmaceutical compliance (deterministic rules; an LLM can never override a rejection).

Rules (the SIMULATOR's simplified rules - NOT real-world regulatory compliance):
  R1 approved source  : volume only on (product, site) pairs in the network's approved link set. A non-approved pair is
                        rejected as 'qualification not executable in the v1 simulator'; the reason says whether the site
                        has the dosage-form / cold-chain capability (tech transfer ~QUAL_DAYS_TYPICAL days) or not.
  R2 regulatory hold  : a site under a hold reported in alerts (Phase 5 regulatory_holds, as of t) may not get more
                        share than it currently has.
  R3 line status      : an inactive / discontinued line gets no share.
  R4 concentration    : critical product with > 80 % on one site whose F_30 >= high-risk -> WARNING (single-sourced
                        products have no alternative, so it is not a rejection).
"""
from __future__ import annotations

import numpy as np

from ..planning import QUAL_DAYS_TYPICAL
from .messages import ComplianceResult, Violation


def site_capabilities(twin):
    forms = {}
    for L in twin["links"]:
        p = twin["products"][L["product"]]; m = twin["manufacturers"][L["mfr"]]["node_id"]
        forms.setdefault(m, set()).add((p["dosage_form"], bool(p["cold_chain"])))
    return forms


class ComplianceAgent:
    name = "compliance"

    def __init__(self, ctx):
        self.ctx = ctx

    def check(self, plan, pdata):
        ctx, tw = self.ctx, self.ctx.twin
        L = pdata.links
        sig = np.asarray(plan.sigma, float); cur = L.share0.to_numpy()
        prod = L["product"].to_numpy()
        held_sites = set(ctx.state.known["held"]) if ctx.state is not None else set()
        active = np.asarray(ctx.obs["snapshot"]["active"], bool)
        viol, warn = [], []
        for l in range(len(L)):
            site = L.mfr.iat[l]; api = L.api.iat[l]
            if (site in held_sites or api in held_sites) and sig[l] > cur[l] + 1e-6:
                viol.append(Violation(rule="R2_regulatory_hold", product=int(prod[l]), site=site, link=l,
                                      reason=f"share {sig[l]:.3f} > current {cur[l]:.3f} at a site under a reported regulatory hold"))
            if not active[l] and sig[l] > 1e-6:
                viol.append(Violation(rule="R3_inactive_line", product=int(prod[l]), site=site, link=l, reason="line inactive / discontinued"))
        caps = site_capabilities(tw)
        approved = {(int(Lk["product"]), tw["manufacturers"][Lk["mfr"]]["node_id"]) for Lk in tw["links"]}
        for e in plan.extra_allocations:
            p, site = int(e["product"]), str(e["site"])
            if (p, site) in approved:
                continue
            form = tw["products"][p]["dosage_form"]; cold = bool(tw["products"][p]["cold_chain"])
            capable = (form, cold) in caps.get(site, set())
            viol.append(Violation(rule="R1_approved_source", product=p, site=site,
                                  reason=(f"not an approved source; capable {form} line (tech transfer ~{QUAL_DAYS_TYPICAL.get(form, '?')} d) but "
                                          if capable else f"not an approved source and no {form}{' cold-chain' if cold else ''} capability; ")
                                  + "qualification is not executable in the v1 simulator"))
        fc = ctx.get(ctx.forecast_msg)
        if fc is not None:
            for p in range(len(tw["products"])):
                if not tw["products"][p]["critical"]:
                    continue
                ls = np.where(prod == p)[0]
                if len(ls) > 1:
                    j = ls[np.argmax(sig[ls])]
                    f30 = fc.probs.get(L.mfr.iat[j], {}).get(30, 0.0)
                    if sig[j] > ctx.cfg.concentration_share and f30 >= ctx.cfg.high_risk:
                        warn.append(Violation(rule="R4_concentration", product=int(p), site=L.mfr.iat[j], link=int(j), severity="warning",
                                              reason=f"critical product {sig[j]:.0%} on a site with F_30={f30:.2f}"))
        res = ComplianceResult(meta=ctx.meta(self.name, evidence=[plan.meta.msg_id, ctx.diag_msg or ""], tool="compliance_rules_v1",
                                             status="approved" if not viol else "rejected"),
                               plan_hash=plan.plan_hash, approved=not viol, violations=[v.model_dump() for v in viol],
                               warnings=[w.model_dump() for w in warn])
        ctx.put(res)
        return res
