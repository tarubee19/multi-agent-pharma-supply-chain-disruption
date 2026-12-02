"""
Agent 3 - Pharmaceutical Knowledge Agent.

Decides which (medicine, manufacturer) pairs are eligible replacement sources and how long qualification takes:
  - approved   : the site already supplies this medicine to us (approved source)           -> eligible, no transfer
  - capable    : the site makes the same dosage form (sterile line / oral line / biologic cold-chain line)
                 -> eligible after a technology transfer + regulatory filing (typical lead by dosage form), setup cost
  - incapable  : different dosage-form technology (e.g. oral-solid plant for a sterile injectable) -> not eligible
  - on hold    : FDA warning letter / import alert / regulatory action reported in alerts in the last 90 days -> not eligible
  - disrupted  : the site currently disrupted -> not eligible
Knowledge levels used in the experiments:  'approved_only' (conservative baseline), 'generic' (any plant can make any
medicine immediately - the generic-manufacturing assumption), 'pharma' (this agent).
"""
from __future__ import annotations

from ..planning import QUAL_DAYS_TYPICAL


class PharmaKnowledgeAgent:
    def __init__(self, level="pharma"):
        self.level = level

    def assess(self, inst):
        o = inst.obs
        a = o["alerts"]
        held = set(a[(a.day >= o["t_d"] - 90) & (a.reported_cause == "regulatory_action")].entity) if self.level == "pharma" else set()
        out, reasons = {}, {}
        for p in inst.products:
            form = o["dosage_form"][p]
            for m in inst.sites:
                if m in o["disrupted_sites_obs"]:
                    out[(p, m)] = None; reasons[(p, m)] = "site disrupted"; continue
                appr = (p, m) in o["approved"]
                if self.level == "approved_only":
                    ok, qual = appr, 0
                elif self.level == "generic":
                    ok, qual = True, 0
                else:
                    capable = form in o["forms_by_site"][m]
                    ok = (appr or capable) and m not in held
                    qual = 0 if appr else QUAL_DAYS_TYPICAL[form]
                    reasons[(p, m)] = ("approved source" if appr else f"capable {form} line, tech transfer ~{qual} d" if capable
                                       else f"no {form} capability") + (" | regulatory hold in alerts" if m in held else "")
                out[(p, m)] = dict(qual_days=qual, setup=not appr) if ok else None
        return dict(eligible=out, reasons=reasons)
