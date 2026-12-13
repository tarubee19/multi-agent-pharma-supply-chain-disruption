"""Apply a trained bundle to any table X under an availability pattern; returns probabilities for every architecture."""
from __future__ import annotations

import numpy as np

from ..adapters import mapsc_adapter as A
from ..agents.specialist import evidence_arrays
from ..coordination.coordinator import Coordinator, SPECS, FUNCS, logit
from ..fusion import meta as M
from . import system as SY

ABL = ("no_corroboration", "no_contradiction", "no_staleness", "no_missing", "no_followup")
BUDGETS = (0, 1, 2, 3, 6)


class Cache:
    """Per-table cache of the expensive raw model outputs (specialist views on clean X)."""
    def __init__(self, bundle, X):
        self.b, self.X = bundle, X
        self.spec = bundle["sysm"].predict_all(X)                  # clean specialists: availability is applied afterwards
        self._single = {}

    def single(self, Xm, key):
        if key not in self._single:
            self._single[key] = self.b["sysm"].single.predict(Xm)
        return self._single[key]


def variants(bundle, X, H, avail=None, cache=None, key="clean", which=("A", "A_aug", "B", "C", "D", "E", "ABL", "BUD")):
    sysm = bundle["sysm"]; n = len(X); cache = cache or Cache(bundle, X)
    avail = np.ones((n, 6), np.float32) if avail is None else avail
    Xm = X if avail.min() == 1 else SY.mask_columns(X, avail, sysm.groups)
    out = {}
    cols = sysm.cols
    if "A" in which or "A_aug" in which:
        if bundle.get("family") == "gru":                      # second model family: centralised GRUs (clean-trained / failure-trained)
            out["A"] = bundle["gru_central"]["plain"].predict_H(Xm)[H]; out["A_aug"] = bundle["gru_central"]["aug"].predict_H(Xm)[H]
        else:
            Mx = A.to_matrix(Xm, cols)
            out["A"] = bundle["aug_model"][(H, "plain")].predict(Mx)
            out["A_aug"] = bundle["aug_model"][H].predict(Mx)
    f = sysm.findings(X, H=H, pred=cache.spec)
    if "B" in which:
        for j, s in enumerate(SPECS):
            out[f"B_{s}"] = np.where(avail[:, j] > 0, f["deep"][:, j], np.nan)
    def coord(b, funcs=FUNCS):
        c = Coordinator(budget=b, funcs=funcs); c.thr = sysm.thr; return c.coordinate(H, f, avail, X)
    if "C" in which:
        out["C1_mean"] = M.late_mean(f["deep"], avail)
        cf = coord(6, ("followup",))
        out["C2_lr"] = bundle["meta"][(H, "C2")].predict(cf); out["C3_gbm"] = bundle["meta"][(H, "C3")].predict(cf)
    if "D" in which:
        b = bundle["choice"][H]["budget"]
        out["D"] = bundle["meta"][(H, f"D_b{b}")].predict(coord(b))
        out["D_clean_trained"] = bundle["meta"][(H, "D_clean")].predict(coord(b))
    if "ABL" in which:
        b = bundle["choice"][H]["budget"]
        for nm in ABL:
            mdl, fs = bundle["meta"][(H, "D_" + nm)]
            out["D_" + nm] = mdl.predict(coord(0 if "followup" in nm else b, fs))
    if "BUD" in which:
        for bb in BUDGETS:
            out[f"D_b{bb}"] = bundle["meta"][(H, f"D_b{bb}")].predict(coord(bb))
    if "E" in which:
        pr = cache.single(Xm, key)
        ev = evidence_arrays(Xm, cols); mdl, thr_all = bundle["meta"][(H, "E")]
        sf = dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev)
        ef = SY.single_agent_features(sf, Xm, H, thr_all)
        out["E_single_agent"] = mdl.predict(ef)
    return out
