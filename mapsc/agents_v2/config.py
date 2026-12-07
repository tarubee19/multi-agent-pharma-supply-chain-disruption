"""Phase 7 - orchestration and safety configuration (all thresholds explicit and recorded with every run)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class OrchestrationConfig(BaseModel):
    mode: str = Field("dynamic", description="fixed (B1) | dynamic (B2) | hybrid (B3, LLM coordinator + interpretation)")
    W: int = 26                              # weeks in the decision window (cycles run)
    horizon_weeks: int = 26                  # planning horizon of every LP (Phase 5/6: 26), independent of the window
    schedule_weeks: int = 4                  # scheduled reassessment / re-plan interval
    # materiality thresholds (deterministic routing)
    risk_delta: float = 0.02                 # max |dF_30| over network nodes that counts as a material risk change
    high_risk: float = 0.10                  # F_30 threshold for 'high-risk node'
    scen_delta: float = 0.005                # |d expected availability loss| that counts as a material scenario change
    # budgets per cycle
    max_tool_calls: int = 20
    max_investigations: int = 2
    max_plan_attempts: int = 2
    recursion_limit: int = 40
    # planning
    risk_mode: str = "nominal"               # Phase 4 probability mode (learned) | historical
    n_scenarios: int = 200
    lam: float = 0.0
    alpha: float = 0.9
    diagnosis_mode: str = "piml"
    # safety
    discrepancy_rel: float = 0.25            # planned vs observed inventory relative gap that raises a warning
    concentration_share: float = 0.8
    unnecessary_replan_tol: float = 0.01
    seed_base: int = 1000
