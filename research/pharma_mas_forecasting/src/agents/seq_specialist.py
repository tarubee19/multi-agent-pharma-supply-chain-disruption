"""Second model family (Phase 4, Task 3): GRU specialists / single agent / centralised model over K=4 biweekly as-of snapshots (the same information as the GBM family
plus its own recent history; every snapshot is itself as-of, so no future data). One multi-horizon network per (agent, view, fold) with four masked-BCE heads (H=7/14/30/60).
Input per snapshot: z-scored numeric columns (NaN->0), one 'feed-down' flag per column family (all columns of the family NaN), static tier/region one-hots, snapshot-present flag.
FIXED, UNTUNED hyper-parameters for every GRU architecture (hidden 48, lr 2e-3, wd 1e-4, batch 2048, 6 epochs, each epoch on a random 50% of the training rows)."""
from __future__ import annotations
import os, time, copy
import numpy as np, pandas as pd, torch, torch.nn as nn
from ..adapters import mapsc_adapter as A
from .specialist import SpecialistAgent

K, STEP = 4, 14; HZ = A.HORIZONS
FAIR = os.environ.get('GRU_FAIR') == '1'          # Phase 6 fair-budget protocol (identical rule for every GRU fit)
FITLOG = []                                       # one record per fitted network: epochs, hidden size, held-out loss, seconds, parameters


MAXEP, PATIENCE, HIDDEN, HOLD = 30, 3, (48, 96), 0.10


class Net(nn.Module):
    def __init__(self, f, h=48):
        super().__init__(); self.g = nn.GRU(f, h, batch_first=True); self.o = nn.Sequential(nn.Linear(h, 24), nn.ReLU(), nn.Linear(24, len(HZ)))
    def forward(self, x): return self.o(self.g(x)[0][:, -1])


def fit_net(S, Y, seed, epochs=6, bs=2048, lr=2e-3, frac=0.5, groups=None):
    """S float16 [n,K,F]; Y dict H -> int labels (-1 masked)."""
    if FAIR: return fit_net_fair(S, Y, seed, bs, lr, frac, groups)
    torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed)
    net = Net(S.shape[2]); ys = np.stack([Y[H] for H in HZ], 1); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for j, H in enumerate(HZ):
        m = ys[:, j] >= 0; pr = float(np.clip(ys[m, j].mean(), 1e-4, 0.5)); net.o[-1].bias.data[j] = float(np.log(pr / (1 - pr)))
    yt = torch.from_numpy(ys.astype(np.float32))
    for ep in range(epochs):
        net.train(); idx = rng.permutation(len(S))[: int(frac * len(S))]
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]; xb = torch.from_numpy(S[b].astype(np.float32)); yb = yt[b]; msk = (yb >= 0).float(); opt.zero_grad()
            l = (nn.functional.binary_cross_entropy_with_logits(net(xb), yb.clamp(min=0), reduction="none") * msk).sum() / msk.sum().clamp(min=1); l.backward(); opt.step()
    return net


def pred_net(net, S):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(S), 8192): out.append(torch.sigmoid(net(torch.from_numpy(S[i:i + 8192].astype(np.float32)))).numpy())
    return np.concatenate(out)                                     # [n, 4]


def _family(c): return c.split("__")[0] if "__" in c else c


class SeqSpecialistAgent(SpecialistAgent):
    def __init__(self, name, cols, learner="gru", horizons=HZ):
        super().__init__(name, cols, learner, horizons); self.stats = {}

    def _mat(self, X, vc):
        num = [c for c in vc if c not in ("tier", "region")]; V = X[num].to_numpy(np.float32); key = tuple(vc)
        if key not in self.stats:
            mu = np.nan_to_num(np.nanmean(V, 0)); sd = np.nan_to_num(np.nanstd(V, 0)) + 1e-6; self.stats[key] = (mu, sd)
        mu, sd = self.stats[key]; Z = np.nan_to_num((V - mu) / sd).clip(-6, 6)
        fams = {}
        for i, c in enumerate(num): fams.setdefault(_family(c), []).append(i)
        flags = np.stack([np.isnan(V[:, ix]).all(1) for ix in fams.values()], 1).astype(np.float32) if fams else np.zeros((len(X), 0), np.float32)
        st = [c for c in vc if c in ("tier", "region")]; static = A.to_matrix(X, st) if st else np.zeros((len(X), 0), np.float32)
        base = np.hstack([Z, flags, static]).astype(np.float16); n, F = base.shape
        code = pd.factorize(X.scenario_id.astype(str) + "|" + X.node_id.astype(str))[0].astype(np.int64); t = X.t.to_numpy().astype(np.int64); keyv = code * 1000 + t
        order = np.argsort(keyv); ks = keyv[order]; S = np.zeros((n, K, F + 1), np.float16)
        for j in range(K):
            q = keyv - j * STEP; pos = np.searchsorted(ks, q); pos = np.minimum(pos, n - 1); ok = ks[pos] == q; r = order[pos]
            S[ok, K - 1 - j, :-1] = base[r[ok]]; S[ok, K - 1 - j, -1] = 1.0
        return S

    def fit_oof(self, X, groups, Y, seed=0):
        oof = {}
        for view, vc in self.views.items():
            S = self._mat(X, vc); p = np.full((len(X), len(HZ)), np.nan); nets = []
            for k, (tr, te) in enumerate(self.folds(groups, seed)):
                net = fit_net(S[tr], {H: Y[H][tr] for H in HZ}, seed + k, groups=np.asarray(groups)[tr]); nets.append(net); p[te] = pred_net(net, S[te])
            self.models[(view, "mh")] = nets
            for j, H in enumerate(HZ): oof[(view, H)] = p[:, j]
            del S
        return oof

    def predict(self, X):
        out = {}
        for view, vc in self.views.items():
            S = self._mat(X, vc); p = np.mean([pred_net(n, S) for n in self.models[(view, "mh")]], 0)
            for j, H in enumerate(HZ): out[(view, H)] = p[:, j]
        return out


class SeqCentral(SeqSpecialistAgent):
    """Centralised GRU on all columns (one network, no OOF); optionally trained on a failure-augmented stack."""
    def fit(self, X, Y, seed=0):
        S = self._mat(X, self.views["deep"]); self.net = fit_net(S, Y, seed, groups=X.scenario_id.to_numpy()); return self
    def predict_H(self, X):
        p = pred_net(self.net, self._mat(X, self.views["deep"])); return {H: p[:, j] for j, H in enumerate(HZ)}


def fit_net_fair(S, Y, seed, bs=2048, lr=2e-3, frac=0.5, groups=None):
    """Identical protocol for every GRU fit (specialists, single agent, centralised, plain or failure-augmented): hold out 10% of the TRAINING NETWORKS
    (all failure-augmented copies of a network stay together), train up to 30 epochs (each on a random 50% of rows), stop after 3 epochs without
    improvement of the held-out masked BCE (summed over horizons), keep the best epoch, and choose hidden size in {48, 96} by the same held-out loss.
    No validation-split, test or holdout data is used. Held-out networks are not refitted into the model (small, equal cost for every architecture)."""
    rng = np.random.default_rng(seed); n = len(S); ys = np.stack([Y[H] for H in HZ], 1)
    g = groups if groups is not None else np.arange(n); ug = np.unique(g); hg = rng.choice(ug, max(1, int(HOLD * len(ug))), replace=False); hold = np.isin(g, hg); tri = np.where(~hold)[0]; hoi = np.where(hold)[0]
    yt = torch.from_numpy(ys.astype(np.float32)); Sh = torch.from_numpy(S[hoi].astype(np.float32)); yh = yt[hoi]; mh = (yh >= 0).float()
    best = None; recs = []
    for hid in HIDDEN:
        t0 = time.time(); torch.manual_seed(seed); torch.set_num_threads(2); r2 = np.random.default_rng(seed + 7)
        net = Net(S.shape[2], hid); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        for j in range(len(HZ)):
            m = ys[tri, j] >= 0; pr = float(np.clip(ys[tri][m, j].mean(), 1e-4, 0.5)); net.o[-1].bias.data[j] = float(np.log(pr / (1 - pr)))
        bl, bs_, bep, bad, hist = 1e9, None, 0, 0, []
        for ep in range(MAXEP):
            net.train(); idx = tri[r2.permutation(len(tri))[: int(frac * len(tri))]]
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]; xb = torch.from_numpy(S[b].astype(np.float32)); yb = yt[b]; msk = (yb >= 0).float(); opt.zero_grad()
                l = (nn.functional.binary_cross_entropy_with_logits(net(xb), yb.clamp(min=0), reduction="none") * msk).sum() / msk.sum().clamp(min=1); l.backward(); opt.step()
            net.eval()
            with torch.no_grad(): lo = np.concatenate([nn.functional.binary_cross_entropy_with_logits(net(Sh[i:i + 8192]), yh[i:i + 8192].clamp(min=0), reduction="none").numpy() for i in range(0, len(Sh), 8192)])
            hl = float((lo * mh.numpy()).sum() / max(mh.sum().item(), 1)); hist.append(round(hl, 5))
            if hl < bl - 1e-5: bl, bs_, bep, bad = hl, copy.deepcopy(net.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= PATIENCE: break
        net.load_state_dict(bs_); rec = dict(hidden=hid, best_epoch=bep, epochs_run=len(hist), heldout_bce=bl, seconds=round(time.time() - t0, 1), params=sum(p.numel() for p in net.parameters()), n_train=int(len(tri)), hist=hist)
        if best is None or bl < best[0]: best = (bl, net, rec)
        recs.append(dict(rec, F=int(S.shape[2])))
    for r in recs: r["chosen"] = r["hidden"] == best[2]["hidden"]; FITLOG.append(r)
    return best[1]
