"""
Phase 7 - shared run-specific state.

RunContext   one per simulation run: holds the run id, the (planning-safe) inputs, the per-run memory (processed
             alert ids, latest forecast / scenarios / plan in force), the message store, audit trail and budgets.
             Nothing is kept at module level, so runs cannot contaminate each other.
GraphState   the LangGraph state of ONE decision cycle (serialisable flags, counters and routing path); heavy numerical
             objects stay in the RunContext and are referenced by message id.
"""
from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, TypedDict

from .config import OrchestrationConfig
from .messages import AuditEvent, ErrorEvent, MessageMeta, Msg


class BudgetExceeded(RuntimeError):
    pass


class GraphState(TypedDict, total=False):
    t: int
    path: list
    steps: int
    investigations: int
    plan_attempts: int
    next: str
    flags: dict
    end_reason: str


@dataclass
class RunContext:
    cfg: OrchestrationConfig
    twin: dict
    tables: dict                          # exogenous Phase 2 tables (observable columns are enforced by the tools)
    fc: Any
    gen: Any
    dur: Any
    kcap: Any
    llm: Any
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    seed: int = 0
    t: int = -1
    t0: int = 0
    t0_hook: int = 0
    obs: Optional[dict] = None            # World.observe output of the current cycle (days < t + hook snapshot)
    processed_alerts: set = field(default_factory=set)
    prev_active: Any = None
    messages: dict = field(default_factory=dict)
    cycle_msgs: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    # latest products of the specialists (per-run memory)
    state: Any = None                     # Phase 6 StateSnapshot of the current cycle
    diag: Optional[dict] = None
    diag_msg: Optional[str] = None
    diag_cycle: int = -1
    forecast_msg: Optional[str] = None
    forecast_cycle: int = -1
    prev_forecast_msg: Optional[str] = None
    scen_res: Any = None
    scen_pdata: Any = None
    scen_msg: Optional[str] = None
    scen_cycle: int = -1
    plan_in_force: Optional[str] = None
    plan_pdata: Any = None
    last_plan_cycle: int = -10 ** 9
    pending_plan: Optional[str] = None
    pending_pdata: Any = None
    gateway: Any = None
    cycle_tool_calls: int = 0
    _ctr: Any = field(default_factory=itertools.count)

    # --------------------------------------------------------------------- messages
    def meta(self, producer, evidence=(), tool="", model_version="", available_at=None, status="info"):
        return MessageMeta(msg_id=f"{self.run_id}:{self.t}:{producer}:{next(self._ctr)}", run_id=self.run_id, cycle=self.t,
                           producer=producer, tool=tool, model_version=model_version, evidence=list(evidence),
                           available_at=self.t if available_at is None else int(available_at), status=status)

    def put(self, msg: Msg):
        if msg.meta.run_id != self.run_id:
            raise ValueError("message from another run")
        if msg.meta.cycle != self.t:
            raise ValueError("message for another cycle")
        self.messages[msg.meta.msg_id] = msg
        self.cycle_msgs.append(msg.meta.msg_id)
        return msg.meta.msg_id

    def get(self, msg_id):
        return self.messages.get(msg_id) if msg_id else None

    def of_kind(self, kind, cycle=None):
        return [m for m in self.messages.values() if m.kind == kind and (cycle is None or m.meta.cycle == cycle)]

    def log_error(self, agent, err, retry=0):
        e = ErrorEvent(meta=self.meta("runner" if agent not in ("coordinator", "monitoring", "diagnosis", "forecasting", "scenario",
                                                              "planning", "compliance", "safety", "audit") else agent, status="info"),
                       agent=agent, error=str(err)[:500], retry=retry)
        self.errors.append(e); self.put(e)

    def log_audit(self, agent, tool, ok, dt, out=None, note=""):
        a = AuditEvent(meta=self.meta(agent, tool=tool, status="info"), agent=agent, tool=tool, ok=ok, duration_s=dt,
                       output_msg=out, note=note)
        self.audit.append(a)

    def new_cycle(self, t, obs):
        self.t, self.obs = int(t), obs
        self.cycle_msgs = []
        self.cycle_tool_calls = 0
        self.state, self.diag = None, None
        self.pending_plan, self.pending_pdata = None, None
