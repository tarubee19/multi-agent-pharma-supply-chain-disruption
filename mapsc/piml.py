"""
PIML disruption-window estimator (reproduction of the paper's formulation, adapted to the buyer's view of a supplier).

Physics (per supplier link, daily):
    backlog balance          db/dt = lambda(t) - r(t)                     (orders in, receipts out)
    capacity-limited supply  r(t)  = R(t) * c(t)                          (R = expected receipts if healthy)
    capacity dynamics        dc/dt = -theta_d*a(t)*(c - c_floor) + theta_u*(1 - a(t))*(1 - c)
                             (solved in closed form for the window, blended with sigmoids -> differentiable, no loop)
    differentiable window    a(t)  = sigmoid((t - ts)/s) * sigmoid((te - t)/s)

Hybrid loss = data fit on receipts + backlog-balance (ODE) consistency + duration prior + window sharpness
              + regularisation, fitted with Adam, batched over episodes, multi-start.
Outputs per episode: ts, te (impact window seen in receipts), c_floor (severity = 1 - c_floor), the fitted c(t),
and an uncertainty band from the multi-start ensemble.
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_num_threads(2)


def _smooth(x, w=14):
    k = np.ones(w) / w
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), k, "valid"), 1, x)


def prepare(orders, receipts, outstanding, nominal, lead):
    """orders/receipts/outstanding: (B, n) forward-filled observed series. Returns normalised tensors."""
    nom = np.maximum(nominal, 1e-6)[:, None]
    lam = _smooth(orders) / nom
    r = _smooth(receipts) / nom
    # expected healthy receipts = orders placed one lead time earlier (what should be arriving now)
    R = np.zeros_like(lam)
    for i, L in enumerate(np.asarray(lead, int)):
        R[i, L:] = lam[i, :-L] if L > 0 else lam[i]
        R[i, :L] = lam[i, :1]
    R = np.maximum(R, 0.05)
    b = outstanding / nom
    return [torch.tensor(a, dtype=torch.float32) for a in (lam, r, R, b)]


def fit(lam, r, R, b, init_ts, init_te, iters=250, restarts=(0.0, -20.0, 20.0), s=3.0, lr=2.0, prior=(3.0, 400.0),
        w_ode=0.5, w_prior=1e-3, mask=None, grid=None):
    """Batched fit. init_ts/init_te: (B,) day guesses. mask: (B,n) days allowed in the loss (online use).
    Returns dict of numpy arrays (best restart) plus ensemble spread."""
    B, n = r.shape
    t = torch.arange(n, dtype=torch.float32)[None, :]
    m = torch.ones(B, n) if mask is None else torch.tensor(mask, dtype=torch.float32)
    results = []
    starts = [(np.asarray(init_ts, np.float32) + sh, np.asarray(init_te, np.float32) + sh / 2) for sh in restarts]
    if grid is not None:                                        # global multi-start across the window
        starts += [(np.full(B, g, np.float32), np.full(B, g + 60, np.float32)) for g in grid]
    for s_ts, s_te in starts:
        ts = torch.tensor(s_ts, requires_grad=True)
        te = torch.tensor(s_te, requires_grad=True)
        zf = torch.full((B,), -0.5, requires_grad=True)          # c_floor = sigmoid(zf)
        zd = torch.full((B,), -1.0, requires_grad=True)          # theta_d = softplus
        zu = torch.full((B,), -3.0, requires_grad=True)          # theta_u = softplus
        opt = torch.optim.Adam([{"params": [ts, te], "lr": lr}, {"params": [zf, zd, zu], "lr": 0.05}])
        for it in range(iters):
            opt.zero_grad()
            c, loss, parts = _forward(t, ts, te, zf, zd, zu, lam, r, R, b, m, s, prior, w_ode, w_prior)
            loss.sum().backward()
            opt.step()
            with torch.no_grad():
                te.data = torch.maximum(te.data, ts.data + 1.0)
        with torch.no_grad():
            c, loss, parts = _forward(t, ts, te, zf, zd, zu, lam, r, R, b, m, s, prior, w_ode, w_prior)
        results.append(dict(ts=ts.detach().numpy().copy(), te=te.detach().numpy().copy(),
                            floor=torch.sigmoid(zf).detach().numpy().copy(), c=c.numpy(), loss=loss.numpy(),
                            fit=parts[0].numpy(), ode=parts[1].numpy()))
    L = np.stack([x["loss"] for x in results])
    best = L.argmin(0)
    pick = lambda k: np.stack([x[k] for x in results])[best, np.arange(B)]
    out = {k: pick(k) for k in ["ts", "te", "floor", "loss", "fit", "ode"]}
    out["c"] = np.stack([x["c"] for x in results])[best, np.arange(B)]
    # ensemble uncertainty: spread across restarts whose loss is within 20% of the best
    ok = L <= L.min(0, keepdims=True) * 1.2 + 1e-9
    for k in ["ts", "te", "floor"]:
        v = np.stack([x[k] for x in results]); v = np.where(ok, v, np.nan)
        out[k + "_lo"], out[k + "_hi"] = np.nanmin(v, 0), np.nanmax(v, 0)
    return out


def _forward(t, ts, te, zf, zd, zu, lam, r, R, b, m, s, prior, w_ode, w_prior):
    B, n = r.shape
    a = torch.sigmoid((t - ts[:, None]) / s) * torch.sigmoid((te[:, None] - t) / s)
    floor = torch.sigmoid(zf)[:, None]
    th_d = torch.nn.functional.softplus(zd)[:, None] + 0.02
    th_u = torch.nn.functional.softplus(zu)[:, None] + 0.005
    # closed-form solution of the capacity ODE under the (soft) binary window: exponential decay to the floor
    # inside [ts, te], exponential recovery after te; blended with the sigmoid window so it stays differentiable
    ain = torch.sigmoid((t - ts[:, None]) / s); aout = torch.sigmoid((t - te[:, None]) / s)
    c_in = floor + (1 - floor) * torch.exp(-th_d * torch.relu(t - ts[:, None]))
    c_te = floor + (1 - floor) * torch.exp(-th_d * torch.relu(te - ts)[:, None])
    c_after = 1 - (1 - c_te) * torch.exp(-th_u * torch.relu(t - te[:, None]))
    c = ((1 - ain) + ain * ((1 - aout) * c_in + aout * c_after)).clamp(0.0, 1.0)
    rhat = R * c
    msum = m.sum(1).clamp(min=1.0)
    l_fit = ((rhat - r) ** 2 * m).sum(1) / msum
    # backlog balance: b(t) = b(t0) + sum(lambda - r_hat)  (physics residual, scaled by a 30-day volume)
    bhat = b[:, :1] + torch.cumsum(lam - rhat, 1)
    l_ode = (((bhat - b) / 30.0) ** 2 * m).sum(1) / msum
    dur = te - ts
    l_prior = torch.relu(prior[0] - dur) ** 2 + torch.relu(dur - prior[1]) ** 2
    l_sharp = (a * (1 - a) * m).sum(1) / msum                 # binary sharpening of the window
    loss = l_fit + w_ode * l_ode + w_prior * l_prior + 0.01 * l_sharp + 1e-3 * (th_u[:, 0] ** 2)
    return c, loss, (l_fit.detach(), l_ode.detach())


def threshold_baseline(r, R, lo=0.8, hi=0.95, k_in=7, k_out=14):
    """Data-driven (no physics) change-point estimate on implied capacity r/R."""
    ratio = (r / R).numpy() if torch.is_tensor(r) else r / R
    B, n = ratio.shape
    ts = np.full(B, np.nan); te = np.full(B, np.nan); sev = np.zeros(B)
    for i in range(B):
        x = ratio[i]
        low = np.convolve(x < lo, np.ones(k_in), "valid") == k_in
        if not low.any():
            continue
        s0 = int(np.argmax(low)); ts[i] = s0
        rec = np.convolve(x[s0:] > hi, np.ones(k_out), "valid") == k_out
        te[i] = s0 + (int(np.argmax(rec)) if rec.any() else n - s0)
        sev[i] = 1 - np.clip(x[s0:int(te[i]) + 1].min(), 0, None)
    return dict(ts=ts, te=te, sev=sev, ratio=ratio)
