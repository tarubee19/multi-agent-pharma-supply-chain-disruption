"""Forecasting adapters (spec §6): frozen Phase 3, L2 logistic, LightGBM and a temporal GRU.

Rows are (scenario_id, node_id, t) of the Phase 3 weekly grid. The sequence store holds EVERY weekly row of every node
(including days inside disruptions, built as-of by the same `build_features`), so a GRU window has no gaps that would
reveal hidden state.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..forecast.dataset import DAYS, load_tables
from ..forecast.features import KEYS, build_features
from ..forecast.labels import HORIZONS
from ..forecast import train as T3
from ..forecast.predict import RiskForecaster
from . import data as D
from .interfaces import BaseForecaster

SEQ_STEPS = 13                       # t-84, ..., t-7, t  (L = 12 weeks)
WEEKS = len(DAYS)


def cached_rows(split):
    """The Phase 3 table (eligible node-days with labels). Read-only reuse of cache/v2p3."""
    return pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p3", f"{D.check_split(split)}.parquet"))


def train_rows():
    X = cached_rows("train")
    return X[X.t % 14 == 6].reset_index(drop=True)                   # Phase 3 training days (biweekly)


def columns(X):
    drop = set(KEYS) | {f"y{H}" for H in HORIZONS} | {"days_to_onset", "split"}
    num = [c for c in X.columns if c not in drop and c not in ("tier", "region")]
    return num + ["tier", "region"]


class Phase3Forecaster(BaseForecaster):
    name = "phase3"

    def __init__(self):
        self.fc = RiskForecaster.load(os.path.join(D.ROOT, "results", "v2", "models", "selected"))

    def fit(self, **kw):
        return self                                                    # frozen

    def predict_proba(self, rows):
        """Calibrated model output per horizon (Phase 3's own calibrators)."""
        out = {}
        for H, m in self.fc.models.items():
            out[H] = self.fc.calibrators[H].predict(T3.proba(m, rows, self.fc.cols))
        return out


class SklearnForecaster(BaseForecaster):
    """One pipeline per horizon, configuration chosen by val log loss. Returns UNCALIBRATED probabilities."""

    def __init__(self, name, factories):
        self.name, self.factories, self.models, self.chosen = name, factories, {}, {}

    def fit(self, train, val, cols, log=print):
        from sklearn.metrics import log_loss
        Xtr = _float32(train, cols)
        Xva = _float32(val, cols)
        for H in HORIZONS:
            tr, va = (train[f"y{H}"] >= 0).to_numpy(), (val[f"y{H}"] >= 0).to_numpy()
            best = None
            for cfg, make in self.factories.items():
                model = make(cols)
                if "pre__cat__dtype" in model.get_params():
                    model.set_params(pre__cat__dtype=np.float32)
                model.fit(Xtr[tr] if not tr.all() else Xtr, train[f"y{H}"].to_numpy()[tr])
                p = np.clip(model.predict_proba(Xva[va])[:, 1], 1e-6, 1 - 1e-6)
                ll = log_loss(val[f"y{H}"].to_numpy()[va], p)
                log(f"{self.name} H{H} {cfg}: val log loss {ll:.5f}")
                if best is None or ll < best[0]:
                    best = (ll, cfg, model)
            self.chosen[H], self.models[H] = best[1], best[2]
        self.cols = cols
        return self

    def predict_proba(self, rows):
        X = _float32(rows, self.cols)
        return {H: np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6) for H, m in self.models.items()}


def _float32(df, cols):
    X = df[cols].copy()
    num = [c for c in cols if c not in ("tier", "region")]
    X[num] = X[num].astype(np.float32)
    return X


def logistic_forecaster():
    return SklearnForecaster("logistic_l2", {f"C={C}": (lambda cols, C=C: T3.logistic(cols, C=C)) for C in (0.01, 0.1, 1.0)})


def gbdt_forecaster():
    return SklearnForecaster("gbdt_lightgbm", {
        "leaves31_lr0.05": lambda cols: T3.lightgbm(cols, leaves=31, lr=0.05),
        "leaves63_lr0.03": lambda cols: T3.lightgbm(cols, leaves=63, lr=0.03)})


# ------------------------------------------------------------------------------------------------ sequence store
def store_paths(split):
    base = os.path.join(D.CACHE, f"seq_{split}")
    return base + ".npy", base + "_nodes.parquet"


def build_store(split, num_cols, chunk=200, log=print):
    """float32 array (nodes, WEEKS, features) written as .npy, node order in a parquet side file."""
    path, meta_path = store_paths(split)
    if os.path.exists(path) and os.path.exists(meta_path):
        return path
    tb = load_tables(D.DATA, D.check_split(split))
    nodes = tb["nodes_v2"][["scenario_id", "node_id", "tier", "region"]].sort_values(["scenario_id", "node_id"])
    nodes = nodes.reset_index(drop=True)
    os.makedirs(D.CACHE, exist_ok=True)
    arr = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float32, shape=(len(nodes), WEEKS, len(num_cols)))
    ids = list(nodes.scenario_id.unique())
    pos = 0
    for a in range(0, len(ids), chunk):
        part = set(ids[a:a + chunk])
        sub = {k: v[v.scenario_id.isin(part)] for k, v in tb.items()}
        meta = nodes[nodes.scenario_id.isin(part)][["scenario_id", "node_id"]]
        F = build_features(sub, meta, DAYS)
        assert (F.node_id.to_numpy()[::WEEKS] == meta.node_id.to_numpy()).all()
        arr[pos:pos + len(meta)] = F[num_cols].to_numpy(np.float32).reshape(len(meta), WEEKS, -1)
        pos += len(meta)
        log(f"store {split}: {pos}/{len(nodes)} nodes")
    arr.flush()
    del arr
    os.replace(path + ".tmp", path)
    nodes.to_parquet(meta_path, index=False)
    return path


class SeqData:
    """Maps table rows to causal windows of the store: step k of row (node, week w) is week w - (12 - k)."""

    def __init__(self, split, rows):
        path, meta_path = store_paths(split)
        self.store = np.load(path, mmap_mode="r")
        meta = pd.read_parquet(meta_path)
        key = {(s, n): g for g, (s, n) in enumerate(zip(meta.scenario_id, meta.node_id))}
        self.node = np.array([key[(s, n)] for s, n in zip(rows.scenario_id, rows.node_id)], np.int64)
        self.week = ((rows.t.to_numpy() - DAYS[0]) // 7).astype(np.int64)
        tiers, regions = sorted(meta.tier.unique()), ["CN", "EU", "IN", "PR", "US"]
        static = np.zeros((len(meta), len(tiers) + len(regions)), np.float32)
        for g, (t, r) in enumerate(zip(meta.tier, meta.region)):
            static[g, tiers.index(t)] = 1
            if r in regions:
                static[g, len(tiers) + regions.index(r)] = 1
        self.static = static

    def window(self, idx):
        """-> (x (B, SEQ, F) raw with NaN, valid (B, SEQ) bool, static (B, S))."""
        g, w = self.node[idx], self.week[idx]
        wk = w[:, None] + np.arange(-(SEQ_STEPS - 1), 1)[None, :]
        valid = wk >= 0
        x = np.asarray(self.store[g[:, None], np.maximum(wk, 0)], np.float32)
        x[~valid] = np.nan
        return x, valid, self.static[g]


def make_net(n_in, hidden):
    from torch import nn

    class Net(nn.Module):
        def __init__(self, h):
            super().__init__()
            self.gru = nn.GRU(n_in, h, batch_first=True)
            self.head = nn.Linear(h, len(HORIZONS))

        def forward(self, x):
            return self.head(self.gru(x)[0][:, -1])

    return Net(hidden)


class GRUForecaster(BaseForecaster):
    """Single-layer GRU over 13 weekly as-of feature rows, four horizon heads, masked BCE (spec §18.3)."""

    def __init__(self, hidden=32, seed=0):
        self.name, self.hidden, self.seed = f"gru_h{hidden}_s{seed}", hidden, seed

    # scaling is fitted on the TRAIN rows' own feature vectors only
    @staticmethod
    def fit_scaler(seq, idx, sample=100_000, seed=0):
        rng = np.random.default_rng(seed)
        take = np.sort(rng.choice(idx, size=min(sample, len(idx)), replace=False))
        x = np.asarray(seq.store[seq.node[take], seq.week[take]], np.float64)
        mean = np.nan_to_num(np.nanmean(x, 0))
        sd = np.nan_to_num(np.nanstd(x, 0))
        sd[sd < 1e-6] = 1.0
        miss = np.where(np.isnan(x).mean(0) > 0.001)[0]
        return dict(mean=mean.astype(np.float32), sd=sd.astype(np.float32), miss=miss)

    def _x(self, seq, idx):
        import torch
        x, valid, static = seq.window(idx)
        sc = self.scaler
        isnan = np.isnan(x)
        z = np.clip((x - sc["mean"]) / sc["sd"], -10, 10)
        z[isnan] = 0.0
        S = x.shape[1]
        z = np.concatenate([z, isnan[:, :, sc["miss"]].astype(np.float32), valid[:, :, None].astype(np.float32),
                            np.repeat(static[:, None, :], S, 1)], axis=2)
        return torch.from_numpy(z.astype(np.float32))

    def fit(self, train_seq, ytr, val_seq, yva, scaler, base_rate, epochs=12, patience=3, batch=1024, lr=1e-3, log=print):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        self.scaler = scaler
        rng = np.random.default_rng(self.seed)
        n_in = self._x(train_seq, np.arange(2)).shape[2]

        self.net = make_net(n_in, self.hidden)
        with torch.no_grad():                                          # start at the train base rate
            self.net.head.bias.copy_(torch.tensor(np.log(base_rate / (1 - base_rate)), dtype=torch.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        best, bad, state = np.inf, 0, None
        for ep in range(epochs):
            self.net.train()
            order = rng.permutation(len(ytr))
            for a in range(0, len(order), batch):
                idx = np.sort(order[a:a + batch])
                y = torch.from_numpy(ytr[idx].astype(np.float32))
                mask = (y >= 0).float()
                loss = nn.functional.binary_cross_entropy_with_logits(self.net(self._x(train_seq, idx)), y.clamp(min=0),
                                                                      weight=mask, reduction="sum") / mask.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            p = self.predict_proba(val_seq)
            from sklearn.metrics import log_loss
            ll = float(np.mean([log_loss(yva[:, j][yva[:, j] >= 0], p[H][yva[:, j] >= 0]) for j, H in enumerate(HORIZONS)]))
            log(f"{self.name} epoch {ep}: val log loss {ll:.5f}")
            if ll < best - 1e-5:
                best, bad, state = ll, 0, {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(state)
        self.val_log_loss = best
        return self

    @classmethod
    def load(cls, path, hidden, seed, seq):
        """A GRU saved by bench_forecasting (state and train-fitted scaler); `seq` only fixes the input width."""
        import torch
        blob = torch.load(path, weights_only=False)
        m = cls(hidden, seed)
        m.scaler = blob["scaler"]
        m.net = make_net(m._x(seq, np.arange(2)).shape[2], hidden)
        m.net.load_state_dict(blob["state"])
        return m

    def predict_proba(self, rows, batch=4096):
        """rows: SeqData -> {H: probabilities}."""
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(rows.node), batch):
                out.append(torch.sigmoid(self.net(self._x(rows, np.arange(a, min(a + batch, len(rows.node)))))).numpy())
        p = np.clip(np.concatenate(out), 1e-6, 1 - 1e-6)
        return {H: p[:, j].astype(np.float64) for j, H in enumerate(HORIZONS)}
