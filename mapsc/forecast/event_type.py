"""
Phase 4 - conditional event-type model  q_i(k) = P(type k | a new disruption starts at node i, information at t).

One model per node tier, so types that do not apply to a tier get probability exactly 0:
  manufacturer : quality, regulatory, logistics, natural disaster, discontinuation
  api_supplier : api shortage, natural disaster
Methods: historical frequencies (by tier) | multinomial logistic regression | HistGradientBoosting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from .impact_dataset import APPLICABLE, TYPES

SEED = 0


def _num(cols):
    return [c for c in cols if c not in ("tier", "region")]


def _lr(cols, C=0.1):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                                               ("sc", StandardScaler())]), _num(cols)),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"])], sparse_threshold=0)
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=1000, random_state=SEED))])


def _hgb(cols):
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), ["region"]),
                             ("num", "passthrough", _num(cols))], sparse_threshold=0, verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                                                                          l2_regularization=1.0, max_iter=300, early_stopping=True,
                                                                          categorical_features=[0], random_state=SEED))])


class TypeModel:
    """method in {'historical', 'logistic', 'hgb'}; fit/predict per tier; predict_proba -> DataFrame over all TYPES."""

    def __init__(self, method="logistic", cols=None, C=0.1):
        self.method, self.cols, self.C = method, cols, C
        self.models, self.freq, self.tier_cols = {}, {}, {}

    def fit(self, rows):
        for tier, classes in APPLICABLE.items():
            d = rows[rows.tier == tier]
            y = d.event_type.to_numpy(); w = d.w.to_numpy()
            self.freq[tier] = {k: float(w[y == k].sum() / w.sum()) for k in classes}
            if self.method == "historical" or len(classes) < 2:
                continue
            cols = [c for c in self.cols if c in ("tier", "region") or d[c].notna().any()]   # drop columns empty in this tier
            self.tier_cols[tier] = cols
            m = _lr(cols, self.C) if self.method == "logistic" else _hgb(cols)
            m.fit(d[cols], y, clf__sample_weight=w)
            self.models[tier] = m
        return self

    def predict_proba(self, X):
        out = pd.DataFrame(0.0, index=X.index, columns=TYPES)
        for tier, classes in APPLICABLE.items():
            idx = X.index[X.tier == tier]
            if not len(idx):
                continue
            if tier in self.models:
                m = self.models[tier]
                p = m.predict_proba(X.loc[idx, self.tier_cols[tier]])
                for j, k in enumerate(m.classes_):
                    out.loc[idx, k] = p[:, j]
            else:
                for k, v in self.freq[tier].items():
                    out.loc[idx, k] = v
        s = out.sum(1).to_numpy()
        assert np.allclose(s[s > 0], 1.0, atol=1e-6)
        return out
