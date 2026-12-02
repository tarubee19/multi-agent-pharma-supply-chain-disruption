"""
Observable, causal features for the agents (no true_* / label_* inputs, no future data).

Everything is computed on (group, day) arrays: each link / product has exactly T=730 days, so a split
is reshaped to shape (n_groups, 730) and rolling windows are cumulative-sum differences along the day axis.

build_split(root, split) -> dict with
    link:  X (G,T,F) float32, names, y_dis (G,T) current supply disruption, meta DataFrame (scenario, link, ...)
    prod:  X (P,T,F), names, y_onset (P,T) shortage starts in 15-60 d, in_short (P,T), meta
    events: supply events (for lead-time evaluation), shortages table
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

T = 730
FORM = {"oral_solid": 0, "sterile_injectable": 1, "biologic": 2}
OFFICIAL = ("FDA", "government", "supplier", "carrier", "CDC")


SHARD = None   # set to an int to read only daily shard part-SHARD (100 scenarios) of a split


def _read(root, split, table, cols):
    files = sorted(glob.glob(os.path.join(root, split, table, "*.parquet")))
    if SHARD is not None:
        files = [files[SHARD]]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def _grid(df, key, cols):
    df = df.sort_values(["scenario_id", key, "day"], kind="stable")
    G = len(df) // T
    out = {c: df[c].to_numpy().reshape(G, T) for c in cols}
    meta = df[["scenario_id", key]].iloc[::T].reset_index(drop=True)
    return out, meta


def _ffill(a):
    """forward-fill NaNs along axis 1 (data gaps); leading NaNs -> 0"""
    a = a.astype(np.float32).copy()
    m = np.isnan(a)
    idx = np.where(~m, np.arange(a.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    a = a[np.arange(a.shape[0])[:, None], idx]
    a[np.isnan(a)] = 0.0
    return a


def _roll(a, w):
    """trailing sum over the last w days including today (causal)"""
    c = np.cumsum(a, axis=1, dtype=np.float64)
    out = c.copy()
    out[:, w:] = c[:, w:] - c[:, :-w]
    return out.astype(np.float32)


def _lag(a, k):
    out = np.zeros_like(a)
    out[:, k:] = a[:, :-k]
    out[:, :k] = a[:, :1]
    return out


def _days_since(mask):
    """days since mask was last True (capped at 120)"""
    G, n = mask.shape
    out = np.zeros((G, n), np.float32)
    last = np.full(G, -120.0)
    for t in range(n):
        last = np.where(mask[:, t], t, last)
        out[:, t] = np.minimum(120.0, t - last)
    return out


def _alert_counts(alerts, entities_per_group, scen_per_group, window=30):
    """For each group: rolling count of alerts whose entity is in the group's entity set.
    returns (all, official) arrays (G,T)."""
    G = len(entities_per_group)
    allc = np.zeros((G, T), np.float32); offc = np.zeros((G, T), np.float32)
    byscen = {s: d for s, d in alerts.groupby("scenario_id")}
    for g in range(G):
        d = byscen.get(scen_per_group[g])
        if d is None:
            continue
        d = d[d.entity.isin(entities_per_group[g])]
        if not len(d):
            continue
        off = d.source.str.contains("|".join(OFFICIAL), case=False).to_numpy()
        np.add.at(allc[g], d.day.to_numpy(), 1.0)
        np.add.at(offc[g], d.day.to_numpy()[off], 1.0)
    return _roll(allc, window), _roll(offc, window)


def build_split(root, split, with_labels=True):
    st = {k: pd.read_parquet(os.path.join(root, split, f"{k}.parquet"))
          for k in ["scenarios", "nodes", "products", "links", "events", "shortages", "alerts"]}
    if SHARD is not None:
        ids = set(pd.read_parquet(sorted(glob.glob(os.path.join(root, split, "product_daily", "*.parquet")))[SHARD],
                                  columns=["scenario_id"]).scenario_id.unique())
        st = {k: v[v.scenario_id.isin(ids)].reset_index(drop=True) for k, v in st.items()}
    nodes = st["nodes"].set_index(["scenario_id", "node_id"])
    prods = st["products"].set_index(["scenario_id", "product_id"])
    links = st["links"].set_index(["scenario_id", "link_id"])
    alerts = st["alerts"][["scenario_id", "day", "source", "entity_type", "entity"]]   # observable alert fields only

    # ------------------------------------------------------------------ links
    lcols = ["orders_obs", "receipts_obs", "cancelled_obs", "damaged_obs", "outstanding_obs", "share", "data_gap"]
    lab = ["label_disrupted", "label_event_id"] if with_labels else []
    ld = _read(root, split, "link_daily", ["scenario_id", "link_id", "day"] + lcols + lab)
    L, lmeta = _grid(ld, "link_id", lcols + lab)
    del ld
    li = links.loc[list(zip(lmeta.scenario_id, lmeta.link_id))].reset_index()
    pr = prods.loc[list(zip(li.scenario_id, li.product_id))].reset_index()
    mreg = nodes.loc[list(zip(li.scenario_id, li.manufacturer))].region.to_numpy()
    areg = nodes.loc[list(zip(li.scenario_id, li.api_supplier))].region.to_numpy()
    nsrc = li.groupby(["scenario_id", "product_id"]).link_id.transform("count").to_numpy()

    o = _ffill(L["orders_obs"]); r = _ffill(L["receipts_obs"]); b = _ffill(L["outstanding_obs"])
    ca = _ffill(L["cancelled_obs"]); dm = _ffill(L["damaged_obs"]); sh = _ffill(L["share"])
    nom = li.nominal_daily.to_numpy(np.float32)[:, None]
    lead = (li.transit_days.to_numpy(np.float32) + 3.0)[:, None]
    o28, r28, r7 = _roll(o, 28), _roll(r, 28), _roll(r, 7)
    cover = b / np.maximum(nom, 1e-6) / lead                       # outstanding orders in units of normal lead time
    recv_ratio = r28 / np.maximum(_lag(o28, int(np.median(lead))), 1e-6)
    recv_ratio = np.clip(recv_ratio, 0, 3)
    recv_nom = r28 / (28 * nom)
    since_rcv = _days_since(r > 1e-6)
    ents = [{li.manufacturer[g], li.api_supplier[g], pr.name[g], mreg[g], areg[g], f"REGION-{mreg[g]}", f"REGION-{areg[g]}",
             pr.therapeutic_class[g]} for g in range(len(li))]
    a30, aoff30 = _alert_counts(alerts, ents, li.scenario_id.to_numpy())
    # PIML-style physics residual (rolling form of the paper's estimator): implied capacity factor
    # c_hat = receipts / expected receipts, and backlog growth db/dt = orders - receipts
    c_hat = np.clip(r28 / np.maximum(28 * nom * sh / np.maximum(sh.mean(1, keepdims=True), 1e-6), 1e-6), 0, 2)
    db = (_roll(o, 14) - _roll(r, 14)) / (14 * nom)
    stat = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], T, 1)
    feats = dict(cover=cover, d_cover7=cover - _lag(cover, 7), d_cover28=cover - _lag(cover, 28),
                 recv_ratio=recv_ratio, recv_nom=recv_nom, recv7_nom=r7 / (7 * nom), since_rcv=since_rcv,
                 cancel28=_roll(ca, 28) / (28 * nom), damage28=_roll(dm, 28) / np.maximum(r28 + _roll(dm, 28), 1e-6),
                 share=sh, d_share28=sh - _lag(sh, 28), alerts30=a30, alerts_off30=aoff30,
                 c_hat=c_hat, backlog_growth=db, gap=L["data_gap"].astype(np.float32),
                 transit=stat(li.transit_days), qc=stat(li.qc_release_days), n_sources=stat(nsrc),
                 critical=stat(pr.critical), form=stat(pr.dosage_form.map(FORM)))
    Xl = np.stack(list(feats.values()), -1).astype(np.float32)
    link = dict(X=Xl, names=list(feats), meta=li.assign(mfr_region=mreg, api_region=areg, n_sources=nsrc))
    if with_labels:
        link["y_dis"] = L["label_disrupted"].astype(bool); link["event_id"] = L["label_event_id"]

    # ------------------------------------------------------------------ products
    pcols = ["demand_obs", "dispensed_obs", "unmet_obs", "inventory_obs"]
    plab = ["label_onset_15_60d", "label_shortage", "label_shortage_next30d"] if with_labels else []
    pdd = _read(root, split, "product_daily", ["scenario_id", "product_id", "day"] + pcols + plab)
    Pg, pmeta = _grid(pdd, "product_id", pcols + plab)
    del pdd
    pi = prods.loc[list(zip(pmeta.scenario_id, pmeta.product_id))].reset_index()
    dem = _ffill(Pg["demand_obs"]); inv = _ffill(Pg["inventory_obs"]); un = _ffill(Pg["unmet_obs"])
    d28 = _roll(dem, 28) / 28; d7 = _roll(dem, 7) / 7; d56 = _roll(dem, 56) / 56
    doc = inv / np.maximum(d28, 1e-6)
    # aggregate link features to product (share-weighted / worst-case)
    key = dict(zip(zip(pi.scenario_id, pi.product_id), range(len(pi))))
    pidx = np.array([key[(s, p)] for s, p in zip(li.scenario_id, li.product_id)])
    w = np.maximum(sh, 1e-3)
    def agg_max(a):
        out = np.full((len(pi), T), -1e9, np.float32); np.maximum.at(out, pidx, a); return out
    def agg_wmean(a):
        num = np.zeros((len(pi), T), np.float32); den = np.zeros((len(pi), T), np.float32)
        np.add.at(num, pidx, a * w); np.add.at(den, pidx, w); return num / np.maximum(den, 1e-6)
    stat_p = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], T, 1)
    pf = dict(days_cover=np.clip(doc, 0, 365), d_cover14=np.clip(doc, 0, 365) - np.clip(_lag(doc, 14), 0, 365),
              inv_vs_safety=doc / stat_p(pi.safety_days), demand_ratio=d7 / np.maximum(d56, 1e-6),
              unmet28=_roll(un, 28) / np.maximum(28 * d28, 1e-6),
              max_cover=agg_max(cover), w_cover=agg_wmean(cover), w_recv_ratio=agg_wmean(recv_ratio),
              min_recv_nom=-agg_max(-recv_nom), max_since_rcv=agg_max(since_rcv), w_c_hat=agg_wmean(c_hat),
              max_backlog_growth=agg_max(db), alerts30=agg_max(a30), alerts_off30=agg_max(aoff30),
              n_sources=stat_p(np.bincount(pidx, minlength=len(pi))), critical=stat_p(pi.critical),
              form=stat_p(pi.dosage_form.map(FORM)), safety_days=stat_p(pi.safety_days))
    Xp = np.stack(list(pf.values()), -1).astype(np.float32)
    prod = dict(X=Xp, names=list(pf), meta=pi, link_to_prod=pidx)
    if with_labels:
        prod["y_onset"] = Pg["label_onset_15_60d"].astype(bool); prod["in_short"] = Pg["label_shortage"].astype(bool)
        prod["y_next30"] = Pg["label_shortage_next30d"].astype(bool)
    ev = st["events"]
    return dict(link=link, prod=prod, events=ev[(ev.category == "supply") & ev.in_horizon].copy(),
                all_events=ev, shortages=st["shortages"], static=st)


def cache(root, split, out="cache"):
    import pickle
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, f"{split}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    d = build_split(root, split)
    pickle.dump(d, open(f, "wb"), protocol=4)
    return d


def build_train(root="data", out="cache", step=5, full_shards=6):
    """Memory-lean training set: every `step`-th day of all shards (+ targets computed on full days first),
    and full daily sequences for the first `full_shards` shards (for sequence models)."""
    import pickle
    global SHARD
    f = os.path.join(out, "train_sub.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    from .agents.early_warning import link_target
    n = len(glob.glob(os.path.join(root, "train", "link_daily", "*.parquet")))
    parts = dict(Xl=[], yl=[], Xp=[], yp=[], okp=[], full_l=[], full_yl=[], full_p=[], full_yp=[], full_okp=[])
    for k in range(n):
        SHARD = k
        d = build_split(root, "train")
        L, P = d["link"], d["prod"]
        yl = link_target(L)
        parts["Xl"].append(L["X"][:, ::step].reshape(-1, L["X"].shape[-1])); parts["yl"].append(yl[:, ::step].reshape(-1))
        parts["Xp"].append(P["X"][:, ::step].reshape(-1, P["X"].shape[-1])); parts["yp"].append(P["y_onset"][:, ::step].reshape(-1))
        parts["okp"].append(~P["in_short"][:, ::step].reshape(-1))
        if k < full_shards:
            parts["full_l"].append(L["X"].astype(np.float16)); parts["full_yl"].append(yl)
            parts["full_p"].append(P["X"].astype(np.float16)); parts["full_yp"].append(P["y_onset"]); parts["full_okp"].append(~P["in_short"])
        names = (L["names"], P["names"])
        print("train shard", k, flush=True)
        del d, L, P
    SHARD = None
    res = {k: np.concatenate(v) for k, v in parts.items()}
    res["names"] = names
    pickle.dump(res, open(f, "wb"), protocol=4)
    return res
