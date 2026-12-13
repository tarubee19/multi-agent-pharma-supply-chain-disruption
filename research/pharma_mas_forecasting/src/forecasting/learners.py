"""Probability learners with one common interface: fit(X, y) / predict(X) -> P(y=1). NaN-tolerant.
Same learner classes are used for centralised models and for specialist agents so that architecture comparisons are not
confounded by model class."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


class LGBM:
    def __init__(self, n=200, leaves=15, lr=0.06, seed=SEED, min_child=200):
        self.p = dict(n_estimators=n, num_leaves=leaves, learning_rate=lr, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                      min_child_samples=min_child, reg_lambda=5.0, random_state=seed, n_jobs=4, verbose=-1)

    def fit(self, X, y):
        self.m = lgb.LGBMClassifier(**self.p).fit(X, y); return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class XGB:
    def __init__(self, n=200, depth=4, lr=0.06, seed=SEED):
        self.p = dict(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.7, colsample_bytree=0.7, min_child_weight=20,
                      reg_lambda=5.0, random_state=seed, n_jobs=4, tree_method="hist", verbosity=0)

    def fit(self, X, y):
        self.m = xgb.XGBClassifier(**self.p).fit(X, y); return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class LR:
    """Median-impute + missing indicators + standardise + L2 logistic (Phase 3 recipe)."""
    def __init__(self, C=0.1, seed=SEED):
        self.C = C; self.seed = seed

    def fit(self, X, y):
        self.m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                               LogisticRegression(C=self.C, max_iter=300, random_state=self.seed)).fit(X, y); return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class RF:
    def __init__(self, n=100, min_leaf=100, max_rows=300_000, seed=SEED):
        self.n, self.min_leaf, self.max_rows, self.seed = n, min_leaf, max_rows, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        ix = rng.choice(len(X), min(len(X), self.max_rows), replace=False)
        self.imp = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True).fit(X[ix])
        self.m = RandomForestClassifier(self.n, min_samples_leaf=self.min_leaf, max_features="sqrt", max_samples=0.5, n_jobs=4,
                                        random_state=self.seed).fit(self.imp.transform(X[ix]), y[ix]); return self

    def predict(self, X):
        return self.m.predict_proba(self.imp.transform(X))[:, 1]


def make(name, **kw):
    return dict(lgbm=LGBM, xgb=XGB, lr=LR, rf=RF)[name](**kw)
