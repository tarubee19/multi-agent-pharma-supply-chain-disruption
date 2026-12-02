"""
Experiment 1 - Does the Early Warning Agent warn earlier than the paper's (physics-residual) detection?

Two levels:
  A. supplier link: target = disrupted now or within 14 days. Event metric: detection delay after the true event start.
  B. medicine: target = shortage starts in 15-60 days. Event metric: warning lead time before the shortage starts.
Thresholds are set on VAL to a fixed false-alarm rate (5% of negative days) and applied unchanged to TEST splits.
Models: rule, PIML-residual detector, logistic regression, random forest, HGB (signals only), GRU (signals only),
        Agent 1 = HGB (signals + text alerts).
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.agents.early_warning import ALERT_FEATS, EarlyWarningAgent, flat, future_any, link_target  # noqa: E402
from mapsc.features import cache  # noqa: E402

FA = 0.05
STEP = 5
torch.set_num_threads(2)


# ----------------------------------------------------------------------------- GRU
class GRUNet(torch.nn.Module):
    def __init__(self, F, H=48):
        super().__init__()
        self.gru = torch.nn.GRU(F, H, batch_first=True)
        self.head = torch.nn.Linear(H, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h).squeeze(-1)


def fit_gru(X, y, mask, qt, epochs=4, crop=200, bs=128, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    G, n, F = X.shape
    net = GRUNet(F); opt = torch.optim.Adam(net.parameters(), 1e-3)
    pw = torch.tensor(float((~y[mask]).sum() / max(y[mask].sum(), 1)))
    for ep in range(epochs):
        order = rng.permutation(G)
        for k in range(0, G, bs):
            idx = order[k:k + bs]; s = rng.integers(0, n - crop)
            xb = torch.tensor(qt_apply(qt, X[idx, s:s + crop]))
            yb = torch.tensor(y[idx, s:s + crop].astype(np.float32)); mb = torch.tensor(mask[idx, s:s + crop].astype(np.float32))
            mb[:, :28] = 0                                   # warm-up of the recurrent state
            out = net(xb)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, yb, pos_weight=pw, reduction="none") * mb).sum() / mb.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def qt_apply(qt, X):
    s = X.shape
    return qt.transform(X.reshape(-1, s[-1])).reshape(s).astype(np.float32)


def gru_predict(net, X, qt, bs=256):
    out = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            out.append(torch.sigmoid(net(torch.tensor(qt_apply(qt, X[k:k + bs])))).numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- evaluation
def thresh_at_fa(score, neg, fa=FA):
    return float(np.quantile(score[neg], 1 - fa))


def link_eval(d, score, thr):
    """event-level detection delay for supply events on observable links"""
    L = d["link"]; meta = L["meta"]; ev = d["events"]
    key = {(s, l): i for i, (s, l) in enumerate(zip(meta.scenario_id, meta.link_id))}
    alarm = score >= thr
    delays = []
    for e in ev.itertuples():
        for l in json.loads(e.affected_links):
            i = key.get((e.scenario_id, l))
            if i is None or L["X"][i, max(e.start_day - 30, 0):e.start_day, L["names"].index("share")].mean() < 0.05:
                continue                                          # buyer not sourcing from this link: unobservable
            end = int(e.end_day) if e.end_day == e.end_day else 729
            win = alarm[i, max(e.start_day - 14, 0):min(end + 1, 730)]
            delays.append(np.argmax(win) - min(14, e.start_day) if win.any() else np.nan)
    dl = np.array(delays, float)
    det = ~np.isnan(dl)
    y = link_target(L)
    # false alarms: rising edges of the alarm on days with no disruption within the next 14 days, per link-year
    edges = alarm & ~np.pad(alarm, ((0, 0), (1, 0)))[:, :-1]
    fa_year = float((edges & ~y).sum() / (alarm.shape[0] * 2.0))
    return dict(n_events=len(dl), recall=float(det.mean()), recall_30d=float((dl <= 30).mean()),
                median_delay=float(np.nanmedian(dl)), mean_delay=float(np.nanmean(dl)), false_alarms_per_link_year=fa_year)


def smooth7(s):
    c = np.cumsum(np.pad(s, ((0, 0), (7, 0)), mode="edge"), 1)
    return ((c[:, 7:] - c[:, :-7]) / 7.0).astype(np.float32)


def prod_eval(d, score, thr):
    """Sustained warning: alarm on the 7-day smoothed risk; lead time = length of the uninterrupted alarm run that
    ends the day before the shortage starts (capped at 60 days)."""
    P = d["prod"]; meta = P["meta"]; sh = d["shortages"]
    key = {(s, p): i for i, (s, p) in enumerate(zip(meta.scenario_id, meta.product_id))}
    alarm = smooth7(score) >= thr
    leads = []
    for s in sh.itertuples():
        if s.start_day < 75:
            continue
        i = key[(s.scenario_id, s.product_id)]
        win = alarm[i, s.start_day - 60:s.start_day][::-1]
        leads.append(float(np.argmin(win)) if not win.all() else 60.0)
    ld = np.array(leads, float)
    neg = ~P["in_short"] & ~future_any(P["in_short"], 60)
    edges = alarm & ~np.pad(alarm, ((0, 0), (1, 0)))[:, :-1]
    return dict(n_shortages=len(ld), warned_7d_ahead=float((ld >= 7).mean()), warned_15d_ahead=float((ld >= 15).mean()),
                warned_30d_ahead=float((ld >= 30).mean()), median_lead_days=float(np.median(ld)), mean_lead_days=float(ld.mean()),
                false_alarms_per_product_year=float((edges & neg).sum() / (alarm.shape[0] * 2.0)))


def scores_rules(d):
    L, P = d["link"], d["prod"]
    li = {n: i for i, n in enumerate(L["names"])}; pi = {n: i for i, n in enumerate(P["names"])}
    link = dict(rule_cover=L["X"][..., li["cover"]],
                piml_residual=np.maximum(0, 1 - L["X"][..., li["c_hat"]]) + np.maximum(0, L["X"][..., li["backlog_growth"]]))
    prod = dict(rule_cover=-P["X"][..., pi["days_cover"]],
                piml_residual=np.maximum(0, 1 - P["X"][..., pi["w_c_hat"]]) + np.maximum(0, P["X"][..., pi["max_backlog_growth"]]))
    return link, prod


def main():
    t0 = time.time()
    from mapsc.features import build_train
    tr = build_train()
    va = cache("data", "val")
    tests = ["test", "test_ood_severe", "test_ood_network", "test_ood_noise"]
    lnames, pnames = tr["names"]
    noal_l = [i for i, n in enumerate(lnames) if n not in ALERT_FEATS]
    noal_p = [i for i, n in enumerate(pnames) if n not in ALERT_FEATS]
    # ---------------- train learned models (every 5th day of all 2000 train scenarios) ----------------
    Xl, yl_f = tr["Xl"][:, noal_l], tr["yl"]
    Xp, yp_f = tr["Xp"][tr["okp"]][:, noal_p], tr["yp"][tr["okp"]]
    rng = np.random.default_rng(0)
    sub_l = rng.choice(len(Xl), min(400_000, len(Xl)), replace=False); sub_p = rng.choice(len(Xp), min(400_000, len(Xp)), replace=False)
    models = {}
    lr = lambda: make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200_000), LogisticRegression(max_iter=500, C=1.0))
    rf = lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=50, max_features=0.5, n_jobs=2, random_state=0)
    hgb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
    for name, mk in [("logistic_regression", lr), ("random_forest", rf), ("hgb_signals", hgb)]:
        big = name != "random_forest"
        ml = mk().fit(Xl if big else Xl[sub_l], yl_f if big else yl_f[sub_l])
        mp = mk().fit(Xp if big else Xp[sub_p], yp_f if big else yp_f[sub_p])
        models[name] = (ml, mp, noal_l, noal_p)
        print("trained", name, round(time.time() - t0), flush=True)
    agent = EarlyWarningAgent(use_alerts=True).fit_arrays(lnames, pnames, tr["Xl"], tr["yl"], tr["Xp"], tr["yp"], tr["okp"])
    agent.save("results/early_warning_agent.pkl")
    print("trained agent1", round(time.time() - t0), flush=True)
    qt_l = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200_000).fit(Xl[sub_l])
    qt_p = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200_000).fit(Xp[sub_p])
    # GRU on full daily sequences of the first 600 train scenarios (memory limit of this machine)
    fl = tr["full_l"][..., noal_l].astype(np.float32)
    gl = fit_gru(fl, tr["full_yl"], np.ones_like(tr["full_yl"]), qt_l); del fl
    fp = tr["full_p"][..., noal_p].astype(np.float32)
    gp = fit_gru(fp, tr["full_yp"], tr["full_okp"], qt_p); del fp
    print("trained gru", round(time.time() - t0), flush=True)
    del Xl, Xp, tr

    def all_scores(d):
        lk, pk = scores_rules(d)
        G, n = d["link"]["X"].shape[:2]; Gp = d["prod"]["X"].shape[0]
        for name, (ml, mp, cl, cp) in models.items():
            lk[name] = ml.predict_proba(flat(d["link"]["X"], cols=cl))[:, 1].reshape(G, n)
            pk[name] = mp.predict_proba(flat(d["prod"]["X"], cols=cp))[:, 1].reshape(Gp, n)
        lk["gru_signals"] = gru_predict(gl, d["link"]["X"][..., noal_l], qt_l)
        pk["gru_signals"] = gru_predict(gp, d["prod"]["X"][..., noal_p], qt_p)
        a = agent.predict(d); lk["agent1_signals+alerts"] = a["link_risk"]; pk["agent1_signals+alerts"] = a["prod_risk"]
        return lk, pk

    # ---------------- thresholds on val ----------------
    lv, pv = all_scores(va)
    yv = link_target(va["link"]); negp_v = ~va["prod"]["in_short"] & ~future_any(va["prod"]["in_short"], 60)
    thr_l = {k: thresh_at_fa(v, ~yv) for k, v in lv.items()}
    thr_p = {k: thresh_at_fa(smooth7(v), negp_v) for k, v in pv.items()}
    thr_p1 = {k: thresh_at_fa(smooth7(v), negp_v, 0.01) for k, v in pv.items()}
    res = {}
    for sp in tests:
        d = cache("data", sp)
        lk, pk = all_scores(d)
        y = link_target(d["link"]); okp_t = ~d["prod"]["in_short"]; yo = d["prod"]["y_onset"]
        res[sp] = dict(link={}, product={})
        for k in lk:
            res[sp]["link"][k] = dict(auroc=float(roc_auc_score(y.ravel(), lk[k].ravel())),
                                      pr_auc=float(average_precision_score(y.ravel(), lk[k].ravel())),
                                      **link_eval(d, lk[k], thr_l[k]))
            res[sp]["product"][k] = dict(auroc=float(roc_auc_score(yo[okp_t], pk[k][okp_t])),
                                         pr_auc=float(average_precision_score(yo[okp_t], pk[k][okp_t])),
                                         **prod_eval(d, pk[k], thr_p[k]))
            res[sp]["product_fa1pct"] = res[sp].get("product_fa1pct", {})
            res[sp]["product_fa1pct"][k] = prod_eval(d, pk[k], thr_p1[k])
        if sp == "test":
            np.savez_compressed("results/exp1_test_scores.npz", link_risk=lk["agent1_signals+alerts"], prod_risk=pk["agent1_signals+alerts"],
                                link_piml=lk["piml_residual"], prod_piml=pk["piml_residual"])
            np.savez_compressed("results/exp1_test_all_scores.npz", **{f"link__{k}": v.astype(np.float16) for k, v in lk.items()},
                                **{f"prod__{k}": v.astype(np.float16) for k, v in pk.items()})
        print(sp, round(time.time() - t0), flush=True)
        for lvl in ["link", "product", "product_fa1pct"]:
            for k, v in res[sp][lvl].items():
                print(f"  {lvl:7s} {k:24s} " + " ".join(f"{a}={b:.3f}" for a, b in v.items() if isinstance(b, float)), flush=True)
    res["thresholds"] = dict(link=thr_l, product=thr_p, product_fa1pct=thr_p1, false_alarm_rate_on_val=FA)
    json.dump(res, open("results/exp1_early_warning.json", "w"), indent=1)


if __name__ == "__main__":
    main()
