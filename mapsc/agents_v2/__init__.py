"""Phase 7 - dynamic hybrid multi-agent architecture (docs/v2/PHASE7_DESIGN.md, PHASE7_ARCHITECTURE.md).

LangGraph orchestration of specialised agents over the deterministic Phase 1-6 components:
LLM / rule Coordinator, Monitoring, Diagnosis, Forecasting (Phase 3), Scenarios (Phase 4 + 6), Planning (Phase 5 LP
via Phase 6 state), Compliance, Safety + execution gateway, Audit. Entry point: `runner.MultiAgentRunner`.
"""
