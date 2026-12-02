"""
Agent 6 - Validation and Risk Agent (deterministic rules, independent of the optimiser).

Checks a proposed plan against the hard rules it knows:
  - qualification: every (medicine, site) pair must be eligible in the Pharma Knowledge Agent's list
  - lead time    : nothing may be scheduled to arrive before transit + QC release + qualification
  - capacity     : weekly volume per site <= declared spare capacity
  - concentration: >80% of a critical medicine's replacement volume on one alternative with a shared-dependency risk
On violation it returns the reasons and a repaired knowledge/capacity set so the optimiser can re-plan (max 3 rounds).
"""
from __future__ import annotations

import numpy as np

from ..planning import H_WEEKS


class ValidatorAgent:
    def check(self, inst, plan, knowledge_rules, avail=None):
        o = inst.obs
        bad = []
        for (p, m), q in plan.items():
            q = np.asarray(q)
            if q.sum() <= 1e-9:
                continue
            e = knowledge_rules["eligible"].get((p, m))
            if e is None:
                bad.append(((p, m), "not a qualified source for this medicine")); continue
            lead_w = int(np.ceil((o["dec_days"] + o["transit"][m] + o["qc"][p] + e["qual_days"]) / 7))
            if q[:lead_w].sum() > 1e-6:
                bad.append(((p, m), f"arrives before the {lead_w}-week lead time"))
        for m in inst.sites:
            tot = sum(np.asarray(q) for (p, mm), q in plan.items() if mm == m) if any(k[1] == m for k in plan) else np.zeros(H_WEEKS)
            if np.any(tot > 7 * o["declared_spare"][m] * 1.001):
                bad.append(((None, m), "exceeds the site's spare capacity"))
        if avail:
            for p in inst.products:
                vol = {k: np.asarray(q).sum() for k, q in plan.items() if k[0] == p}
                tot = sum(vol.values())
                for k, v in vol.items():
                    if o["critical"][p] and tot > 0 and v / tot > 0.8 and avail.get(k, 1.0) < 0.5:
                        bad.append((k, "critical medicine concentrated on a high-risk alternative"))
        return bad

    def repair(self, knowledge_rules, bad):
        """drop violating pairs from the eligible set (the optimiser then re-plans)"""
        el = dict(knowledge_rules["eligible"])
        for k, why in bad:
            if k[0] is not None:
                el[k] = None
        return dict(knowledge_rules, eligible=el)
