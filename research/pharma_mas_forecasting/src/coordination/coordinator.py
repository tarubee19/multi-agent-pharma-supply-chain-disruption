"""Coordinator: aggregates specialist findings into structured coordination features. It NEVER emits a probability; the
final probability is produced by a fitted ML meta-model on these features (src/fusion/meta.py).

Functions (each can be ablated): corroboration, contradiction detection, staleness tracking, missing-information
tracking, bounded follow-up (request the 'deep' view from at most `budget` specialists), failure handling (unavailable
specialists are masked, not imputed with invented values), provenance (explain_row)."""
from __future__ import annotations

import numpy as np

SPECS = ("weather", "logistics", "operations", "regulatory", "financial", "network")
STALE_DAYS = 30.0
FUNCS = ("corroboration", "contradiction", "staleness", "missing", "followup")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def col(X, c):
    return X[c].to_numpy(np.float32) if c in X.columns else np.zeros(len(X), np.float32)


def contradictions(X):
    """Rule-based contradiction flags (vectorised, observable columns only). Returns dict name -> bool array."""
    official = sum(np.nan_to_num(col(X, f"al_{g}__n30")) for g in ("warning_letter", "form483", "capa", "qdev", "distress", "disc_notice"))
    c = {}
    c["rumour_uncorroborated"] = (col(X, "al_rumour__n30") > 0) & (official == 0)
    c["issue_then_closed"] = (col(X, "al_resolved__n30") > 0) & ((col(X, "al_qdev__n30") + col(X, "al_form483__n30")) > 0)
    c["forecast_cancelled"] = (col(X, "ext_storm__cancelled30") + col(X, "ext_port__cancelled30")) > 0
    c["distress_vs_credit"] = (col(X, "al_distress__n30") > 0) & (np.nan_to_num(col(X, "credit_risk_score__d30")) < 0)
    c["allocation_vs_otif"] = (col(X, "al_allocation__n30") > 0) & (np.nan_to_num(col(X, "otif_rate__z"), nan=-9) > -0.5)
    return c


class Coordinator:
    def __init__(self, budget=2, funcs=FUNCS, stale_days=STALE_DAYS):
        self.budget, self.funcs, self.stale_days = budget, set(funcs), stale_days
        self.thr = {}                                              # H -> {spec: elevated threshold on logit (train OOF q90)}

    def fit_thresholds(self, H, lp_basic_oof):
        self.thr[H] = {s: float(np.nanquantile(v, 0.90)) for s, v in lp_basic_oof.items()}

    def followup_choice(self, H, lp_basic, avail, stale, con_any):
        """Bounded follow-up: per row choose up to `budget` AVAILABLE specialists whose basic finding is most worth a deeper
        look: elevated relative to its own threshold, plus a bonus when the evidence is stale or contradictory. The decision
        uses only basic findings and evidence descriptors (observable), never labels."""
        n = len(avail); S = len(SPECS)
        pr = np.full((n, S), -np.inf, np.float32)
        for j, s in enumerate(SPECS):
            bonus = 1.0 * (np.nan_to_num(stale[:, j], nan=0.0) > self.stale_days) + 1.0 * con_any
            pr[:, j] = np.where(avail[:, j] > 0, np.nan_to_num(lp_basic[:, j], nan=-9) - self.thr[H][s] + bonus, -np.inf)
        order = np.argsort(-pr, 1)
        q = np.zeros((n, S), np.float32)
        for r in range(min(self.budget, S)):
            j = order[:, r]; ok = np.isfinite(pr[np.arange(n), j])
            q[np.arange(n)[ok], j[ok]] = 1.0
        return q

    def coordinate(self, H, find, avail, X):
        """find: {'basic': (n,S) probs, 'deep': (n,S) probs, 'stale': (n,S), 'missing': (n,S), 'evidence': (n,S)}.
        Returns dict name->array of coordination/meta features, plus 'queried'."""
        lpb, lpd = logit(find["basic"]), logit(find["deep"])
        a = avail.astype(np.float32); n, S = a.shape
        cons = contradictions(X); con_any = np.sum([v for v in cons.values()], 0).astype(np.float32)
        q = self.followup_choice(H, np.where(a > 0, lpb, np.nan), a, find["stale"], con_any) if "followup" in self.funcs \
            else np.zeros((n, S), np.float32)
        lp = np.where(q > 0, lpd, lpb)
        lp = np.where(a > 0, lp, np.nan)
        out = {f"lp_{s}": lp[:, j] for j, s in enumerate(SPECS)}
        out.update({f"avail_{s}": a[:, j] for j, s in enumerate(SPECS)})
        out["n_avail"] = a.sum(1)
        if "followup" in self.funcs:
            out.update({f"queried_{s}": q[:, j] for j, s in enumerate(SPECS)}); out["n_queried"] = q.sum(1)
        thr = np.array([self.thr[H][s] for s in SPECS], np.float32)
        if "corroboration" in self.funcs:
            el = (lp > thr[None, :]) & (a > 0)
            with np.errstate(all="ignore"):
                out.update(n_elevated=el.sum(1).astype(np.float32), lp_max=np.nanmax(np.where(a > 0, lp, -np.inf), 1),
                           lp_mean=np.nanmean(lp, 1), lp_std=np.nanstd(lp, 1))
            out["lp_max"] = np.where(np.isfinite(out["lp_max"]), out["lp_max"], np.nan)
        if "contradiction" in self.funcs:
            out.update({f"con_{k}": v.astype(np.float32) for k, v in cons.items()}); out["con_total"] = con_any
        if "staleness" in self.funcs:
            st = np.where(a > 0, find["stale"], np.nan)
            out.update({f"stale_{s}": st[:, j] for j, s in enumerate(SPECS)})
            with np.errstate(all="ignore"):
                out["stale_mean"] = np.nanmean(st, 1); out["stale_share"] = np.nanmean(st > self.stale_days, 1)
        if "missing" in self.funcs:
            ms = np.where(a > 0, find["missing"], np.nan)
            out.update({f"miss_{s}": ms[:, j] for j, s in enumerate(SPECS)})
            with np.errstate(all="ignore"):
                out["miss_mean"] = np.nanmean(ms, 1)
        out["_queried"] = q
        return out


def explain_row(X, i, find, avail, probs, H):
    """Provenance record for one (node, day): which specialist, which observable feature values, as-of day."""
    row = X.iloc[i]
    items = []
    for j, s in enumerate(SPECS):
        if not avail[i, j]:
            items.append(dict(specialist=s, status="unavailable")); continue
        items.append(dict(specialist=s, status="ok", p_basic=float(find["basic"][i, j]), p_deep=float(find["deep"][i, j]),
                          staleness_days=None if np.isnan(find["stale"][i, j]) else float(find["stale"][i, j]),
                          missing_share=float(find["missing"][i, j]), evidence_items=int(find["evidence"][i, j])))
    con = [k for k, v in contradictions(X.iloc[[i]]).items() if v[0]]
    return dict(scenario_id=row.scenario_id, node_id=row.node_id, as_of_day=int(row.t), horizon=H, probability=float(probs[i]),
                specialists=items, contradictions=con)
