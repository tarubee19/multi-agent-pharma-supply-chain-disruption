"""
Agent 0 - Supply-Chain Orchestrator.

Runs the agents in a fixed, auditable workflow and passes TYPED messages between them (dataclasses below), keeping a
decision log. No agent can bypass the typed interface: the optimiser only sees what the knowledge / intelligence agents
pass on, and the validator can veto the optimiser's plan.

    EarlyWarning ->(Alert)-> Diagnosis ->(DiagnosisReport)-> PharmaKnowledge ->(EligibilityReport)->
    SupplierIntel ->(RiskReport)-> Optimiser ->(Plan)-> Validator ->(Verdict)-> [re-plan] -> RecoveryPlan

Each agent can be switched off (ablation); the orchestrator then falls back to the paper's baseline behaviour for
that step (approved sources only, independent alternatives, greedy point plan, no validation).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .agents.diagnosis import DiagnosisAgent
from .agents.optimizer import OptimizerAgent
from .agents.pharma_knowledge import PharmaKnowledgeAgent
from .agents.supplier_intel import SupplierIntelAgent
from .agents.validator import ValidatorAgent


@dataclass
class Config:
    name: str
    knowledge: str = "approved_only"      # approved_only | generic | pharma   (Agent 3 = 'pharma')
    supplier_intel: bool = False          # Agent 4
    method: str = "greedy"                # greedy | milp | stochastic         (Agent 5)
    use_piml: bool = True                 # Agent 2 severity from online PIML (else prior)
    validator: bool = False               # Agent 6
    detector: str = "piml"                # piml | agent1                      (Agent 1) - used by the experiment for t_d
    diag_mode: str = "prior"              # prior | piml | learned | oracle (oracle = analysis only, uses hidden truth)


@dataclass
class Message:
    sender: str
    receiver: str
    kind: str
    content: dict = field(default_factory=dict)


@dataclass
class RecoveryPlan:
    scenario: str
    event_id: int
    decision_day: int
    allocations: dict
    log: list
    explanation: str


class Orchestrator:
    def __init__(self, cfg: Config, diagnosis: DiagnosisAgent):
        self.cfg = cfg
        self.diag = diagnosis
        self.know = PharmaKnowledgeAgent(cfg.knowledge)
        self.rules = PharmaKnowledgeAgent("pharma")              # validator's independent rule base
        self.intel = SupplierIntelAgent() if cfg.supplier_intel else None
        self.opt = OptimizerAgent(cfg.method)
        self.val = ValidatorAgent() if cfg.validator else None

    def run(self, inst) -> RecoveryPlan:
        log = [Message("early_warning", "orchestrator", "alert", dict(day=int(inst.t_d), links=[int(x) for x in inst.obs["affected_links"]]))]
        self.diag.use_piml = self.cfg.use_piml
        d = self.diag.diagnose(inst, mode=self.cfg.diag_mode)
        log.append(Message("diagnosis", "orchestrator", "diagnosis",
                           dict(cause=d["cause"], severity=round(d["severity"], 2), duration_q=[round(x) for x in d["duration_q"]])))
        k = self.know.assess(inst)
        log.append(Message("pharma_knowledge", "orchestrator", "eligibility",
                           dict(eligible=[f"{p}@{m}" for (p, m), v in k["eligible"].items() if v])))
        avail = None
        if self.intel:
            r = self.intel.assess(inst); avail = r["avail"]
            log.append(Message("supplier_intel", "orchestrator", "risk",
                               dict(risky=[f"{p}@{m}: {r['reasons'][(p, m)]}" for (p, m), v in avail.items()
                                      if v < 1 and m not in inst.obs["disrupted_sites_obs"]])))
        plan, secs = self.opt.plan(inst, d, k, avail)
        log.append(Message("optimizer", "orchestrator", "plan", dict(method=self.cfg.method, pairs=len(plan), seconds=round(secs, 3))))
        if self.val:
            rules = self.rules.assess(inst)
            for rnd in range(3):
                bad = self.val.check(inst, plan, rules, avail)
                log.append(Message("validator", "orchestrator", "verdict", dict(round=rnd, violations=[f"{a}: {b}" for a, b in bad])))
                if not bad:
                    break
                k = self.val.repair(dict(eligible={kk: (rules["eligible"].get(kk) if v is not None else None)
                                                   for kk, v in k["eligible"].items()}), bad)
                plan, _ = self.opt.plan(inst, d, k, avail)
        expl = self.explain(inst, d, plan)
        return RecoveryPlan(inst.sid, inst.event_id, inst.t_d, plan, [asdict(m) for m in log], expl)

    @staticmethod
    def explain(inst, d, plan):
        o = inst.obs
        lines = [f"Day {inst.t_d}: disruption at {', '.join(o['disrupted_sites_obs'])} (likely {d['cause']}, "
                 f"severity ~{d['severity']:.0%}, duration {d['duration_q'][0]:.0f}-{d['duration_q'][-1]:.0f} days)."]
        if not plan:
            lines.append("No replacement orders: stock on hand is expected to cover the gap, or no qualified alternative exists.")
        for (p, m), q in sorted(plan.items(), key=lambda kv: -np.sum(kv[1])):
            w = int(np.argmax(np.asarray(q) > 0))
            lines.append(f"Order {np.sum(q):,.0f} units of product {p} from {m} (first arrival week {w}).")
        return " ".join(lines)
