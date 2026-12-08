"""
Phase 7R - final Risk Assessment / Early-Warning Agent (Workflow A). LLM for the narrative only.

Inputs (structured facts): the RiskEstimate (validated model probabilities + model intervals), the specialists'
findings and the Coordinator's EvidenceSummary (evidence ids, timestamps, reliability, contradictions, missing),
network dependencies (affected products, APIs, critical medicines, downstream sites), an optional Phase 4 impact
indication, and the preparedness recommendations.

Outputs: one RiskReport per node of concern and one NetworkRiskSummary.

Guarantees:
* every probability / interval field is COPIED from the RiskEstimate - never parsed from text;
* the narrative is a template; an LLM may rewrite it, but the rewrite is rejected (template kept,
  narrative_source='llm_rejected_fallback') if it contains any number that is not in the facts, or omits the
  'model probability' wording;
* predicted probability, model uncertainty (interval) and evidence reliability are separate fields.
"""
from __future__ import annotations

import json
import re

from .messages import NetworkRiskSummary, RiskReport

LEVELS = ("high", "elevated", "watch", "low")
_NUM = re.compile(r"(?<![A-Za-z_-])\d+(?:\.\d+)?%?")


def level(p30, cfg, flagged):
    if p30 >= cfg.high_risk:
        return "high"
    if p30 >= cfg.report_min_p30:
        return "elevated"
    if flagged:
        return "watch"
    return "low"


def _fmt_p(p):
    return f"{100 * p:.1f}%"


def allowed_numbers(facts):
    s = json.dumps(facts, default=str)
    nums = set()
    for m in _NUM.findall(s):
        nums.add(m.rstrip("%"))
    for k in ("probs", "interval"):
        for v in _walk(facts.get(k, {})):
            nums.add(f"{100 * v:.1f}"); nums.add(f"{100 * v:.0f}"); nums.add(f"{v:.2f}"); nums.add(f"{v:.3f}")
    nums |= {"7", "14", "30", "60"}
    return nums


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)
    elif isinstance(x, (int, float)):
        yield float(x)


def validate_narrative(text, facts):
    """True if every number in `text` appears in the facts (formatted as in the template / facts)."""
    ok = allowed_numbers(facts)
    for m in _NUM.findall(text or ""):
        v = m.rstrip("%")
        if v not in ok and str(float(v)) not in ok and v.lstrip("0") not in ok:
            return False, f"number {m} not in facts"
    if "model" not in (text or "").lower():
        return False, "narrative must attribute probabilities to the model"
    return True, ""


class RiskAssessmentAgent:
    name = "risk_assessment"

    def __init__(self, ctx, use_llm=False):
        self.ctx, self.use_llm = ctx, use_llm

    def _template(self, f):
        p = f["probs"]
        lines = [f"{f['node']} ({f['tier']}): {f['risk_level'].upper()} predicted risk.",
                 "Model probability of a new disruption: " + ", ".join(f"{h} d {_fmt_p(p[h])}" for h in ("7", "14", "30", "60") if h in p)
                 + f" (source: {f['source30']}; model interval at 30 d {_fmt_p(f['interval']['30'][0])}-{_fmt_p(f['interval']['30'][1])})."]
        lines.append(f"Evidence reliability: {f['evidence_reliability']}.")
        if f["drivers"]:
            lines.append("Drivers: " + "; ".join(d["summary"] for d in f["drivers"][:5]) + ".")
        if f["contradictions"]:
            lines.append("Contradictions: " + "; ".join(f["contradictions"][:4]) + ".")
        if f["missing"]:
            lines.append("Missing or stale evidence: " + "; ".join(f["missing"][:4]) + ".")
        a = f["affected"]
        if a.get("products"):
            lines.append("Potentially affected medicines: " + ", ".join(
                f"{x['name']}{' (critical)' if x['critical'] else ''}{' [single source]' if x['single_source'] else ''}" for x in a["products"]) + ".")
        if a.get("downstream_sites"):
            lines.append("Downstream sites: " + ", ".join(a["downstream_sites"]) + ".")
        if f.get("recommended_actions"):
            lines.append("Recommended human actions: " + "; ".join(f["recommended_actions"]) + ".")
        if f.get("confirmed_disruption"):
            lines.append("Note: this node already has a CONFIRMED disruption handled by the recovery workflow; the probabilities above "
                         "concern a further new disruption.")
        else:
            lines.append("This is a prediction, not a confirmed disruption; no recovery allocation is made on it.")
        return " ".join(lines)

    def _llm(self, template, facts):
        llm = self.ctx.llm
        if not self.use_llm or llm is None or not llm.available:
            return template, "template"
        try:
            txt = llm.complete(self.name, "risk_report", "Rewrite this supplier risk report for a supply-chain manager. Use ONLY "
                               "the facts given; do not add, change or round any number; keep the words 'model probability'.",
                               json.dumps(dict(template=template, facts=facts), default=str)[:6000])
        except Exception:                                                  # noqa: BLE001
            return template, "llm_rejected_fallback"
        ok, _ = validate_narrative(txt, facts)
        return (txt, "llm") if ok else (template, "llm_rejected_fallback")

    def run(self, est, summary, findings, recs_by_node, impact=None):
        ctx, cfg = self.ctx, self.ctx.cfg
        fin = {}
        for fd in findings:
            if fd.status == "ok":
                for n, d in fd.nodes.items():
                    fin.setdefault(n, {})[fd.specialist] = d
        reports, levels = [], {k: 0 for k in LEVELS}
        crit = []
        for n, ph in est.probs.items():
            ev = summary.nodes.get(n, {})
            p30 = ph.get(30, ph.get("30", 0.0))
            lv = level(p30, cfg, bool(ev.get("elevated_by")))
            levels[lv] += 1
            net = fin.get(n, {}).get("network", {}).get("details", {})
            prods = net.get("products", [])
            if lv in ("high", "elevated"):
                crit += [dict(node=n, product=x["name"], p30=p30) for x in prods if x["critical"]]
            if lv == "low" or (lv == "watch" and p30 < cfg.report_min_p30 / 2):
                continue
            drivers = []
            for sp, d in fin.get(n, {}).items():
                if d.get("flag") in ("elevated", "watch") and sp != "network":
                    top = [e for e in d.get("evidence", []) if e["kind"] == "alert"][:2] + [e for e in d.get("evidence", []) if e["kind"] == "signal"][:2]
                    drivers.append(dict(specialist=sp, flag=d["flag"], reliability=d["reliability"], expert_score=d.get("score"),
                                        evidence_ids=[e["id"] for e in d.get("evidence", [])][:10],
                                        latest_observation=max([e["observation_time"] for e in d.get("evidence", []) if e.get("observation_time") is not None], default=None),
                                        summary=f"{sp}: " + ", ".join(f"{e['name']} ({e['source']}, day {e['observation_time']})" for e in top)))
            recs = recs_by_node.get(n, [])
            facts = dict(node=n, tier="api_supplier" if n.startswith("API") else "manufacturer",
                         probs={str(h): float(v) for h, v in ph.items()},
                         interval={str(h): [float(a), float(b)] for h, (a, b) in est.interval.get(n, {}).items()},
                         source30=est.source.get(30, est.source.get("30", "phase3")), risk_level=lv,
                         evidence_reliability=ev.get("reliability", "none"), drivers=drivers,
                         contradictions=ev.get("contradictions", []), missing=ev.get("missing", []) + [f"{s}: stale evidence" for s in ev.get("stale_specialists", [])],
                         affected=dict(products=prods, apis=net.get("apis", []), downstream_sites=net.get("downstream_sites", []),
                                       critical=[x["name"] for x in prods if x["critical"]]),
                         recommended_actions=[r.action.replace("_", " ") for r in recs],
                         confirmed_disruption=n in set(getattr(ctx, "confirmed_nodes", []) or []))
            tmpl = self._template(facts)
            narr, src = self._llm(tmpl, facts)
            rep = RiskReport(meta=ctx.meta(self.name, evidence=[est.meta.msg_id, summary.meta.msg_id] + [r.meta.msg_id for r in recs],
                                           tool="risk_report_template" + ("+llm" if src == "llm" else ""), status="predicted"),
                             node=n, tier=facts["tier"], probs={int(k): v for k, v in facts["probs"].items()},
                             interval={int(k): v for k, v in facts["interval"].items()}, risk_level=lv,
                             evidence_reliability=facts["evidence_reliability"], drivers=drivers, contradictions=facts["contradictions"],
                             missing=facts["missing"], affected=facts["affected"], impact=(impact or {}).get(n, {}),
                             recommendations=[r.rec_id for r in recs], narrative=narr, narrative_source=src)
            ctx.put(rep); reports.append(rep)
        top = sorted(([n, est.probs[n].get(30, 0.0)] for n in est.probs), key=lambda x: -x[1])[:5]
        failed = list(summary.failed)
        sfacts = dict(levels=levels, top=[dict(node=n, p30=p) for n, p in top], critical=crit, failed=failed,
                      contradictions=sum(len(v.get("contradictions", [])) for v in summary.nodes.values()))
        tmpl = (f"Network risk summary (day {ctx.t}): {levels['high']} high, {levels['elevated']} elevated, {levels['watch']} watch, "
                f"{levels['low']} low-risk nodes by model probability. Highest 30-day model probability: "
                + ", ".join(f"{n} {_fmt_p(p)}" for n, p in top[:3]) + ". "
                + (f"Critical medicines exposed to high or elevated risk: {', '.join(sorted({c['product'] for c in crit}))}. " if crit else "")
                + (f"Specialists unavailable this cycle: {', '.join(failed)}. " if failed else "")
                + f"{sfacts['contradictions']} contradictory evidence items were flagged for review.")
        narr, src = self._llm(tmpl, sfacts | dict(probs={n: p for n, p in top}))
        s = NetworkRiskSummary(meta=ctx.meta(self.name, evidence=[est.meta.msg_id, summary.meta.msg_id] + [r.meta.msg_id for r in reports],
                                             tool="network_summary_template", status="predicted"),
                               n_nodes=len(est.probs), levels=levels, top=sfacts["top"], critical_exposed=crit, contradictions=sfacts["contradictions"],
                               failed_specialists=failed, narrative=narr, narrative_source=src)
        ctx.put(s)
        return reports, s
