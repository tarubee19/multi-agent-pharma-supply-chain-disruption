"""
Agent 1 - Early Warning Agent.

Input : observable rolling signals per supplier link and per product (backlog cover, receipt shortfall, days since last
        receipt, cancellations, sourcing-share moves, stock cover, demand ratio, physics residuals) + text-alert counts.
Output: risk scores
        - link_risk[link, t]   P(supplier link is disrupted now or within 14 days)
        - prod_risk[prod, t]   P(a shortage of this medicine starts in 15-60 days)
Model : gradient-boosted trees (HistGradientBoosting), chosen in Experiment 1 against LR / RF / GRU / rules.
"""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ALERT_FEATS = ("alerts30", "alerts_off30")


def future_any(y, h):
    """1 if y is true at any day in [t, t+h]"""
    c = np.cumsum(np.pad(y.astype(np.int32), ((0, 0), (0, h + 1))), 1)
    G, n = y.shape
    prev = np.concatenate([np.zeros((G, 1), np.int64), c[:, :n - 1]], 1)
    return (c[:, h:h + n] - prev) > 0


def link_target(link, h=14):
    return future_any(link["y_dis"], h)


def flat(X, rows=None, step=1, cols=None):
    G, n, F = X.shape
    days = np.arange(0, n, step)
    Z = X[:, days] if rows is None else X[rows][:, days]
    Z = Z.reshape(-1, F)
    return Z if cols is None else Z[:, cols]


class EarlyWarningAgent:
    def __init__(self, use_alerts=True, max_iter=300):
        self.use_alerts = use_alerts
        self.link_model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=63,
                                                         l2_regularization=1.0, random_state=0)
        self.prod_model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=63,
                                                         l2_regularization=1.0, random_state=0)

    def _cols(self, names):
        return [i for i, n in enumerate(names) if self.use_alerts or n not in ALERT_FEATS]

    def fit(self, d, step=5):
        L, P = d["link"], d["prod"]
        self.lcols, self.pcols = self._cols(L["names"]), self._cols(P["names"])
        yl = link_target(L)[:, ::step].reshape(-1)
        self.link_model.fit(flat(L["X"], step=step, cols=self.lcols), yl)
        ok = ~P["in_short"][:, ::step].reshape(-1)
        Xp = flat(P["X"], step=step, cols=self.pcols)[ok]
        self.prod_model.fit(Xp, P["y_onset"][:, ::step].reshape(-1)[ok])
        return self

    def fit_arrays(self, lnames, pnames, Xl, yl, Xp, yp, okp):
        self.lcols, self.pcols = self._cols(lnames), self._cols(pnames)
        self.link_model.fit(Xl[:, self.lcols], yl)
        self.prod_model.fit(Xp[okp][:, self.pcols], yp[okp])
        return self

    def predict(self, d):
        L, P = d["link"], d["prod"]
        G, n, _ = L["X"].shape
        lr = self.link_model.predict_proba(flat(L["X"], cols=self.lcols))[:, 1].reshape(G, n)
        Gp = P["X"].shape[0]
        pr = self.prod_model.predict_proba(flat(P["X"], cols=self.pcols))[:, 1].reshape(Gp, n)
        return dict(link_risk=lr.astype(np.float32), prod_risk=pr.astype(np.float32))

    def save(self, f):
        pickle.dump(self, open(f, "wb"))
