"""Scenario builders shared by selection and comparison. All masks are seed-controlled; identical across architectures.
 availability scenarios (feed-level, Plan A): random persistent q in {0,.25,.5,.75} (seed 5000+SEED), structured compound outages.
 degradation scenarios (within-feed, Plan B): every specialist has fraction f of its own signal units hidden (persistent per network), f in {.25,.5,.75}."""
import numpy as np
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.PLAN_B.training import masking as K
AVAIL = {"avail100": 0.0, "avail75": 0.25, "avail50": 0.5, "avail25": 0.75}
COMPOUND = {"down_external": ("weather", "logistics"), "down_compliance": ("regulatory", "financial"), "down_internal": ("operations", "network")}
def availability(X, name, seed):
    if name in AVAIL: return SY.avail_matrix(X, AVAIL[name], 5000 + seed)
    return SY.avail_down(X, COMPOUND[name])
def degrade_all(X, groups, f, seed):
    """hide fraction f of signal units inside EVERY specialist's own columns (persistent per network). Returns the degraded table."""
    Xd = X.copy()
    for si, (s, c) in enumerate(groups.items()):
        h, un = K.hidden_for(X, c, f=f, seed=seed + 100 * si + int(f * 100)); Xd = K.apply_hidden(Xd, c, h, un)
    return Xd
