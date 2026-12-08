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


class V7RConfig(BaseModel):
    """Phase 7R (two-workflow architecture). Separate from OrchestrationConfig so Phase 7 runs are unchanged."""
    W: int = 26
    seed_base: int = 1000
    specialists: list = Field(default_factory=lambda: ["weather", "logistics", "operations", "regulatory", "financial", "network"])
    specialist_timeout_s: float = 30.0
    max_rounds: int = 2                      # 1 investigation round + at most 1 coordinator follow-up round
    stale_days: int = 30                     # newest observation older than this -> stale evidence
    high_risk: float = 0.10                  # F_30 high-risk threshold (as Phase 7)
    concentration_share: float = 0.8         # compliance R4 (as Phase 7)
    report_min_p30: float = 0.066            # individual reports for nodes at/above the Phase 3 frozen H=30 alert threshold
    # Final Phase 7R runtime: Phase 3 is the ONLY source of probabilities and intervals. The fusion experts / meta-model
    # (results/v7r/fusion/model) are exploratory research: they were not significantly better than Phase 3 on test
    # (docs/v2/PHASE7R_REPORT.md §6.1), so they are not loaded by default.
    fusion_dir: str = ""
    use_fusion: bool = False
    human_policy: str = "none"               # none | high_risk | all
    prep_expiry_weeks: int = 8
    recovery_horizon_weeks: int = 12
    loss_source: str = "piml"                # recovery diagnosis loss estimate: piml (Phase 6) | observed (selected on validation)
    impact_scenarios: int = 50               # Phase 4 scenarios for report impact indication (assessment only)
    recursion_limit: int = 60
