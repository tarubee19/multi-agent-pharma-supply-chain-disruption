"""
Agent 4 - Supplier Intelligence Agent (dependency graph + risk).

For each candidate (medicine, site) it estimates the probability that the alternative will ALSO be impaired:
  - common API source: the site would use the same API supplier as the disrupted link, and the disruption looks
    API-driven (alerts name the API supplier, or several sites sharing that API are hit)       -> high risk
  - common region: a regional event is reported (natural disaster / region alerts) in the site's region -> high risk
  - recent supply alerts naming the site itself                                                -> medium risk
Output: expected availability factor a[p, m] = 1 - 0.8 * risk (used by the optimiser) + human-readable reasons.
Without this agent the optimiser assumes alternatives fail independently of the disruption (a = 1), as in the paper.
"""
from __future__ import annotations

SUPPLY = ("quality_failure", "regulatory_action", "api_shortage", "natural_disaster", "logistics_disruption")


class SupplierIntelAgent:
    def assess(self, inst):
        o = inst.obs
        a = o["alerts"]; recent = a[a.day >= o["t_d"] - 45]
        apis = set(v for v in o["link_api"].values() if v)
        api_named = set(recent[recent.entity.isin(apis) & recent.reported_cause.isin(SUPPLY)].entity)
        shared_api = {x for x in apis if list(o["link_api"].values()).count(x) >= 2 and len(set(o["disrupted_sites_obs"])) >= 2}
        bad_api = api_named | shared_api
        regions = set(recent[(recent.entity_type == "region") | (recent.reported_cause == "natural_disaster")].entity)
        regions = {r.replace("REGION-", "") for r in regions}
        dis_regions = {o["site_region"][m] for m in o["disrupted_sites_obs"]}
        regional = regions & (dis_regions | set(o["site_region"].values()))
        site_alerts = set(recent[recent.reported_cause.isin(SUPPLY)].entity)
        avail, reasons = {}, {}
        for p in inst.products:
            for m in inst.sites:
                risk, why = 0.0, []
                if o["api_of"].get((m, o["molecule"][p])) in bad_api:
                    risk = max(risk, 0.9); why.append("shares the implicated API supplier")
                if o["site_region"][m] in regional:
                    risk = max(risk, 0.7); why.append(f"regional event in {o['site_region'][m]}")
                if m in site_alerts:
                    risk = max(risk, 0.5); why.append("recent supply alerts about this site")
                avail[(p, m)] = 1.0 - 0.8 * risk
                reasons[(p, m)] = "; ".join(why) or "independent"
        return dict(avail=avail, reasons=reasons)
