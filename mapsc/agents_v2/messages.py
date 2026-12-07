"""
Phase 7 - typed communication contracts (Pydantic). Every message carries MessageMeta for traceability:
producer agent, run, cycle (decision day), evidence (alert ids / upstream messages / observation days), the tool and
model that produced it, the latest availability time of the information used (must be <= cycle) and its status.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr, model_validator

Status = Literal["confirmed", "predicted", "uncertain", "estimated", "rejected", "approved", "info"]
AGENTS = ("coordinator", "monitoring", "diagnosis", "forecasting", "scenario", "planning", "compliance", "safety",
          "execution", "audit", "runner")


class MessageMeta(BaseModel):
    msg_id: str
    run_id: str
    cycle: int
    producer: str
    tool: str = ""
    model_version: str = ""
    evidence: list = Field(default_factory=list)          # alert ids, upstream msg ids, 'obs:<day>' tokens
    available_at: int                                     # latest observation time of any input used
    status: Status = "info"

    @model_validator(mode="after")
    def _check(self):
        if self.producer not in AGENTS:
            raise ValueError(f"unknown producer {self.producer}")
        if self.available_at > self.cycle:
            raise ValueError(f"information from the future: available_at {self.available_at} > cycle {self.cycle}")
        return self


class Msg(BaseModel):
    meta: MessageMeta
    kind: str = ""

    def model_post_init(self, _):
        if not self.kind:
            self.kind = type(self).__name__


class ExtractedAlert(Msg):
    alert_id: int
    family: str
    category: str
    source: str
    text: str
    entity_text: str
    entity_type: str
    status_reported: str
    event_time: Optional[int] = None
    observation_time: int
    candidates: list = Field(default_factory=list)         # network node ids that could be meant
    resolved_node: Optional[str] = None
    resolution_confidence: float = 0.0
    in_network: bool = False
    ambiguous: bool = False
    is_disruption_report: bool = False                     # event_report family on a network node (reported, not certain)
    is_early_warning: bool = False                         # rumour / regulatory / quality / financial / external forecast
    is_closure: bool = False
    llm_interpretation: Optional[dict] = None


class OperationalSignal(Msg):
    signal: Literal["line_stop", "line_restart", "inventory_discrepancy"]
    links: list = Field(default_factory=list)
    products: list = Field(default_factory=list)
    detail: dict = Field(default_factory=dict)


class EntityResolution(Msg):
    alert_id: int
    candidates: list
    chosen: Optional[str]
    method: Literal["deterministic_exact", "deterministic_elimination", "llm_ranked", "unresolved"]
    confidence: float


class Diagnosis(Msg):
    events: list                                           # per event: node, type, observed_loss (fact), est_loss
    active_nodes: list                                     # (estimated), residual_q (uncertain), active flag
    inactive_links: list
    unresolved_reports: int
    state_digest: str
    n_branches: int


class RiskForecast(Msg):
    horizons: list = [7, 14, 30, 60]
    probs: dict                                            # node -> {H: p_cal_monotone}
    raw: dict                                              # node -> {H: p_raw}
    excluded_active: list
    high_risk: list
    max_abs_change_30: Optional[float] = None
    sparse_evidence: list = Field(default_factory=list)    # nodes with mostly-missing signal features (reliability flag)
    recent_alerts: dict = Field(default_factory=dict)      # node -> alert ids (last 30 d) used as explanation


class ScenarioSet(Msg):
    n_scenarios: int
    n_branches: int
    weight_sum: float
    weight_min: float
    mass_disruptive: Optional[float]
    exp_avail_loss: float
    top: list                                              # [{id, weight, events:[node,type,onset,severity,duration]}]
    probability_mode: str
    seed: int
    change_vs_plan: Optional[float] = None


class PlanProposal(Msg):
    plan_hash: str
    decision_day: int
    state_digest: str
    scenario_msg: str
    m: list
    sigma: list
    objective: float
    expected_cost: float
    cvar: Optional[float]
    solver_status: int
    solver_message: str
    runtime_s: float
    planned_unmet_next: float
    planned_inventory_next: list
    per_product: dict = Field(default_factory=dict)
    extra_allocations: list = Field(default_factory=list)  # proposals outside the link set (e.g. new site) - for compliance
    constraints_added: list = Field(default_factory=list)
    attempt: int = 1
    _weights_check: Optional[float] = PrivateAttr(default=None)

    @staticmethod
    def hash_of(m, sigma, extra, day, digest):
        s = json.dumps(dict(m=[round(float(x), 6) for x in m], s=[round(float(x), 6) for x in sigma], e=extra, d=day, g=digest),
                       sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:16]


class Violation(BaseModel):
    rule: str
    product: Optional[int] = None
    site: Optional[str] = None
    link: Optional[int] = None
    reason: str
    severity: Literal["reject", "warning"] = "reject"


class ComplianceResult(Msg):
    plan_hash: str
    approved: bool
    violations: list = Field(default_factory=list)
    warnings: list = Field(default_factory=list)
    rules_note: str = "simulator rules only (approved links, holds, line status, dosage-form capability); not real-world regulatory compliance"


class SafetyResult(Msg):
    plan_hash: str
    approved: bool
    checks: dict
    failures: list = Field(default_factory=list)


class ExecutionAuthorisation(Msg):
    plan_hash: str
    decision_day: int
    state_digest: str
    token: str


class ExecutionOutcome(Msg):
    plan_hash: str
    committed_day: int
    executed_actions: dict                                 # hook actions recorded by LogPolicy at commit day
    conservation_residual: Optional[float] = None


class CoordinatorDecision(Msg):
    action: str
    allowed: list
    reason: str
    source: Literal["rule", "fixed", "llm", "fallback"]
    llm_error: str = ""


class DecisionReport(Msg):
    facts: list
    predictions: list
    assumptions: list
    recommendation: str
    rejected: list
    narrative: str
    narrative_source: Literal["template", "llm", "llm_rejected_fallback"]


class AuditEvent(Msg):
    agent: str
    tool: str
    ok: bool
    duration_s: float
    output_msg: Optional[str] = None
    note: str = ""


class ErrorEvent(Msg):
    agent: str
    error: str
    retry: int = 0
