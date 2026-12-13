"""Temporal baseline: GRU over the last K biweekly feature snapshots of a node (time-varying columns only).
Snapshots at t, t-14, ..., t-14(K-1) are taken from the SAME as-of table (each snapshot already uses only data with
observation_time <= its own day), so the sequence never contains future information. Missing snapshots (node was in an
active disruption then, or t<14k) are zero-filled with a mask channel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

K, STEP = 4, 14


def build_sequences(X, num_cols, K=K, step=STEP, mu=None, sd=None):
    """X rows -> array [n, K, F+1]. mu/sd from the training rows (fit on train only)."""
    key = X[["scenario_id", "node_id", "t"]].reset_index(drop=True)
    V = X[num_cols].to_numpy(np.float32)
    if mu is None:
        mu = np.nanmean(V, 0); sd = np.nanstd(V, 0) + 1e-6
        mu = np.nan_to_num(mu); 
    Z = np.nan_to_num((V - mu) / sd).clip(-6, 6).astype(np.float32)
    pos = {k: i for i, k in enumerate(zip(key.scenario_id, key.node_id, key.t))}
    S = np.zeros((len(X), K, Z.shape[1] + 1), np.float32)
    sid, nid, tt = key.scenario_id.to_numpy(), key.node_id.to_numpy(), key.t.to_numpy()
    for j in range(K):
        idx = np.array([pos.get((s, n, t - j * step), -1) for s, n, t in zip(sid, nid, tt)])
        ok = idx >= 0
        S[ok, K - 1 - j, :-1] = Z[idx[ok]]; S[ok, K - 1 - j, -1] = 1.0
    return S, mu, sd


class GRUNet(nn.Module):
    def __init__(self, f, h=48):
        super().__init__(); self.g = nn.GRU(f, h, batch_first=True); self.o = nn.Sequential(nn.Linear(h, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x):
        return self.o(self.g(x)[0][:, -1]).squeeze(-1)


class GRU:
    def __init__(self, epochs=6, bs=2048, lr=2e-3, seed=0):
        self.epochs, self.bs, self.lr, self.seed = epochs, bs, lr, seed

    def fit(self, S, y, S_val=None, y_val=None):
        torch.manual_seed(self.seed); torch.set_num_threads(4)
        self.net = GRUNet(S.shape[2]); opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        with torch.no_grad():
            self.net[-1].bias if False else None
        pr = float(np.mean(y)); self.net.o[-1].bias.data.fill_(float(np.log(pr / (1 - pr))))
        Xt, yt = torch.from_numpy(S), torch.from_numpy(y.astype(np.float32))
        lossf = nn.BCEWithLogitsLoss(); best, state = 1e9, None
        for ep in range(self.epochs):
            self.net.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), self.bs):
                b = perm[i:i + self.bs]; opt.zero_grad(); l = lossf(self.net(Xt[b]), yt[b]); l.backward(); opt.step()
            if S_val is not None:
                pv = np.clip(self.predict(S_val), 1e-6, 1 - 1e-6)
                ll = float(-np.mean(y_val * np.log(pv) + (1 - y_val) * np.log(1 - pv)))
                if ll < best:
                    best, state = ll, {k: v.clone() for k, v in self.net.state_dict().items()}
        if state is not None:
            self.net.load_state_dict(state)
        return self

    def predict(self, S):
        self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(S), 8192):
                out.append(torch.sigmoid(self.net(torch.from_numpy(S[i:i + 8192]))).numpy())
        return np.concatenate(out)
