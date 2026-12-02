"""
Phase 3 - model factories. Every preprocessing step lives inside the sklearn Pipeline, so it is fitted on the
training rows only (imputer medians, scaler moments, one-hot / ordinal categories).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import CATEGORICAL

SEED = 0


class BaseRate:
    """Historical base rate, optionally by tier (train labels only)."""

    def __init__(self, by_tier=True):
        self.by_tier = by_tier

    def fit(self, X, y):
        y = np.asarray(y)
        self.overall_ = float(y.mean())
        self.rate_ = {k: float(y[(X.tier == k).to_numpy()].mean()) for k in X.tier.unique()} if self.by_tier else {}
        return self

    def predict_proba(self, X):
        p = X.tier.map(self.rate_).fillna(self.overall_).to_numpy() if self.by_tier else np.full(len(X), self.overall_)
        return np.c_[1 - p, p]


def _num(cols):
    return [c for c in cols if c not in CATEGORICAL]


def _cat(cols):
    return [c for c in cols if c in CATEGORICAL]


def logistic(cols, C=0.1):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                                               ("sc", StandardScaler())]), _num(cols)),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), _cat(cols))], sparse_threshold=0)
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=400, random_state=SEED))])


def hgb(cols, lr=0.05, leaves=31, min_leaf=200, l2=1.0, max_iter=400):
    cat = _cat(cols)
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), cat),
                             ("num", "passthrough", _num(cols))], sparse_threshold=0, verbose_feature_names_out=False)
    clf = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_leaf, l2_regularization=l2,
                                         max_iter=max_iter, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                         categorical_features=list(range(len(cat))) if cat else None, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def random_forest(cols, n=100, min_leaf=100):
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), _num(cols)),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), _cat(cols))], sparse_threshold=0)
    return Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=n, min_samples_leaf=min_leaf, max_features="sqrt",
                                                                  max_samples=0.5, n_jobs=2, random_state=SEED))])


def lightgbm(cols, leaves=31, lr=0.05, n=600):
    import lightgbm as lgb
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), _cat(cols)),
                             ("num", "passthrough", _num(cols))], sparse_threshold=0, verbose_feature_names_out=False)
    clf = lgb.LGBMClassifier(num_leaves=leaves, learning_rate=lr, n_estimators=n, min_child_samples=200, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=2, verbose=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit(model, X, y, cols):
    if isinstance(model, BaseRate):
        return model.fit(X, y)
    return model.fit(X[cols], np.asarray(y))


def proba(model, X, cols):
    if isinstance(model, BaseRate):
        return model.predict_proba(X)[:, 1]
    return np.clip(model.predict_proba(X[cols])[:, 1], 1e-6, 1 - 1e-6)
