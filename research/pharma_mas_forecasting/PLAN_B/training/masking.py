"""PLAN B masking utilities. Hides persistent per-(network, specialist) SIGNAL UNITS inside a specialist's own columns (not whole feeds).
A unit = all columns sharing the prefix before '__' (derived statistics of one underlying signal); columns without '__' are single-column units.
Hidden numeric columns become NaN (never 0); hidden categorical tier/region become NaN one-hots (handled in `matrix`), never the all-zero code."""
from __future__ import annotations
import numpy as np
from collections import OrderedDict
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
SEVERITIES = (0.0, 0.25, 0.5, 0.75)
CAT = ("tier", "region")
def units(cols):
    u = OrderedDict()
    for c in cols: u.setdefault(c.split("__")[0] if "__" in c else c, []).append(c)
    return u
def n_hide(f, n_units):
    """units hidden at severity f: at least 1 if f>0, at least 1 unit always remains; round half up."""
    if f <= 0 or n_units <= 1: return 0
    return int(min(n_units - 1, max(1, np.floor(f * n_units + 0.5))))
def realised(cols_by_spec):
    """{spec: {f: n_hide}} and the distinct non-zero n_hide values (candidate de-duplication)."""
    return {s: {f: n_hide(f, len(units(c))) for f in SEVERITIES} for s, c in cols_by_spec.items()}
def network_index(X):
    u, inv = np.unique(X.scenario_id.to_numpy(), return_inverse=True); return u, inv
def draw_hidden(n_nets, n_units_, nh, seed):
    """boolean [n_nets, n_units] with exactly nh hidden units per network (nh may be an int or a per-network int array); reproducible by seed."""
    rng = np.random.default_rng(seed); H = np.zeros((n_nets, n_units_), bool); nh = np.broadcast_to(np.asarray(nh), (n_nets,))
    for i in range(n_nets):
        if nh[i] > 0: H[i, rng.choice(n_units_, nh[i], replace=False)] = True
    return H
def hidden_for(X, cols, f=None, per_network_f=None, seed=0):
    """-> (hidden [n_rows, n_units] bool, unit names). f fixed severity, or per_network_f = array of severities per network (S-random)."""
    un = units(cols); nu = len(un); nets, inv = network_index(X)
    if per_network_f is not None: nh = np.array([n_hide(x, nu) for x in per_network_f])
    else: nh = n_hide(f or 0.0, nu)
    H = draw_hidden(len(nets), nu, nh, seed); return H[inv], list(un)
def random_severities(n_nets, seed, grid=SEVERITIES):
    return np.random.default_rng(seed).choice(np.asarray(grid), n_nets)
def apply_hidden(X, cols, hidden, unit_names):
    """Copy of X with the hidden units' columns set to NaN (tier/region -> 'UNK', converted to NaN one-hots by `matrix`)."""
    Xm = X.copy(); un = units(cols)
    for j, u in enumerate(unit_names):
        off = hidden[:, j]
        if not off.any(): continue
        for c in un[u]:
            if c in CAT:
                v = Xm[c].astype(object).to_numpy(copy=True); v[off] = "UNK"; Xm[c] = v
            else:
                v = Xm[c].to_numpy(np.float32, copy=True); v[off] = np.nan; Xm[c] = v
    return Xm
def matrix(X, cols):
    """Plan A `to_matrix` plus: rows whose tier/region is 'UNK' get NaN (not 0) in the corresponding one-hot columns."""
    M = A.to_matrix(X, cols).astype(np.float32)
    num = [c for c in cols if c not in CAT]; k = len(num)
    if "tier" in cols:
        M[(X["tier"] == "UNK").to_numpy(), k] = np.nan; k += 1
    if "region" in cols:
        M[(X["region"] == "UNK").to_numpy(), k:k + 5] = np.nan
    return M
def mask_table_for_spec(X, cols, f=None, per_network_f=None, seed=0):
    h, un = hidden_for(X, cols, f=f, per_network_f=per_network_f, seed=seed); return apply_hidden(X, cols, h, un), h, un
