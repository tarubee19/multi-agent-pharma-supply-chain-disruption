"""PharmaNet-G2: an independently parameterised second synthetic lineage (Phase 4, Task 2).
Same PROBLEM (node-day forecasting of new supplier-disruption onsets from as-of signals, partitioned across six feeds; same feature SCHEMA so frozen models can be scored)
but a different generating process. It is NOT a re-seeding of the original generator (mapsc.sim2) and shares none of its code or parameter values:
 * network structure : random preferential-attachment sourcing graphs (5-14 nodes, 2-4 API nodes), graph-dependent hazards (degree, single sourcing)
 * disruption mechanism: PRECURSOR-SCHEDULED events. A pending event is scheduled when a hazard (latent-factor- and renewal-age-dependent) fires; it manifests after a
   LOGNORMAL lead time; during the lead, observable precursors ramp up unless the event is 'silent' (type-specific probability of NO precursors). Original: hazard-driven onsets.
 * latent dynamics     : OU factors + slow degradation episodes + region-shared shocks + a hidden factor U (never emitted) entering every hazard.
 * signal dependencies : heavy-tailed (Student-t / gamma / Poisson) noise, node-specific reporting cadence (lognormal heterogeneity) with outage gaps; cross-feed
   dependencies (financial stress -> quality stress with lag; logistics stress <- regional shocks; operations stress <- demand surges).
 * observability       : API nodes report a PARTIAL set of operations signals (the original gives them none); storm/port feeds carry forecast revisions and cancellations (false alarms).
 * durations / lead times: lognormal (type-specific); discontinuation is absorbing.
Labels follow the original task definition: y_H = 1 if a NEW onset occurs in (t, t+H]; 0 if none and t+H <= T; -1 (masked) if the node is in an active disruption at t or
the horizon is right-censored without an onset. Only as-of information enters features (all windows are trailing). Hidden factors/schedules are never written to the tables."""
from __future__ import annotations
import os, numpy as np, pandas as pd

T = 730; HORIZONS = (7, 14, 30, 60); REGIONS = ("CN", "EU", "IN", "PR", "US")
SIG = ["otif_rate", "lead_time_dev_days", "fulfil_cv", "responsiveness_days", "utilisation", "batch_reject_rate", "deviations", "open_investigations",
       "release_delay_days", "credit_risk_score", "payment_terms_stress_days"]
ALERTS = ["warning_letter", "form483", "capa", "qdev", "distress", "disc_notice", "planned", "allocation", "resolved", "rumour", "eventrep"]
LEADING = ["warning_letter", "form483", "capa", "qdev", "distress", "rumour"]
TYPES = ["quality_failure", "regulatory_action", "logistics_disruption", "natural_disaster", "discontinuation", "api_shortage"]
# type -> (base daily scheduling rate, lognormal lead (median, sigma), P(silent), duration lognormal (median, sigma) or None=absorbing)
CFG = {"quality_failure": (1.9e-4, (34, .6), .30, (55, .6)), "regulatory_action": (1.2e-4, (21, .5), .25, (28, .5)),
       "logistics_disruption": (1.7e-4, (9, .7), .35, (12, .6)), "natural_disaster": (0.9e-4, (4, .6), .15, (9, .5)),
       "discontinuation": (0.55e-4, (80, .5), .40, None), "api_shortage": (1.9e-4, (45, .6), .30, (70, .6))}
SCHEMA_SUFFIX = ["last", "age", "z", "d30", "mean30", "mean90", "n90", "trend", "never"]


def schema():
    c = ["tier", "region"]
    for s in SIG: c += [f"{s}__{x}" for x in SCHEMA_SUFFIX]
    c += ["ext_trade_risk__last", "ext_trade_risk__d90", "ext_trade_risk__age"]
    for e in ("ext_storm", "ext_port"): c += [f"{e}__{x}" for x in ("prob", "n_open", "age", "revisions", "cancelled30")]
    for a in ALERTS: c += [f"al_{a}__n30", f"al_{a}__n180"]
    c += ["al_sources__n90", "al_dups__n90", "al_res_conf__mean180", "al_region_vague__n30", "al_region_eventrep__n30", "al_days_since_leading"]
    c += ["net_is_api", "net_headroom", "net_n_links", "net_n_partners", "net_n_single_source", "net_sterile_share", "net_n_sisters", "net_n_region_nodes"]
    return c


def _graph(rng, n_net):
    rows = []
    for g in range(n_net):
        n = int(rng.integers(5, 15)); na = int(rng.integers(2, 5)); na = min(na, n - 2)
        tier = np.array(["api_supplier"] * na + ["manufacturer"] * (n - na)); reg = rng.choice(len(REGIONS), n, p=rng.dirichlet(np.ones(5) * 2.0))
        deg = np.ones(na); links = []
        for m in range(na, n):
            k = int(rng.integers(1, min(3, na) + 1)); p = deg / deg.sum(); src = rng.choice(na, k, replace=False, p=p)       # preferential attachment
            for a in src: links.append((a, m)); deg[a] += 1
        deg_all = np.zeros(n); part = [set() for _ in range(n)]
        for a, m in links: deg_all[a] += 1; deg_all[m] += 1; part[a].add(m); part[m].add(a)
        nsingle = np.array([sum(1 for (a, mm) in links if mm == i) == 1 for i in range(n)], float)
        for i in range(n):
            rows.append(dict(g=g, i=i, tier=tier[i], region=int(reg[i]), deg=deg_all[i], npart=len(part[i]), single=nsingle[i] if tier[i] == "manufacturer" else float(deg_all[i] <= 1),
                             sterile=float(rng.random() < .35), headroom=float(rng.beta(2, 3)), nsis=int((tier == tier[i]).sum()) - 1, nreg=int((reg == reg[i]).sum()) - 1))
    return pd.DataFrame(rows)


def _ou(x, rho, sig, rng, shock=0.0): return rho * x + sig * rng.standard_normal(x.shape).astype(np.float32) + shock


def generate(n_net, seed, step=14):
    rng = np.random.default_rng(seed); G = _graph(rng, n_net); N = len(G); net = G.g.to_numpy(); api = (G.tier == "api_supplier").to_numpy(); reg = G.region.to_numpy()
    grp = net * 5 + reg; ug, gidx = np.unique(grp, return_inverse=True); NG = len(ug)
    z = lambda: np.zeros(N, np.float32)
    xq, xe, xf, xl, xu = z(), z(), z(), z(), z(); xu += rng.standard_normal(N).astype(np.float32) * .5
    off = {k: rng.standard_normal(N).astype(np.float32) for k in ("q", "e", "f", "l")}
    deg_z = ((G.deg - G.deg.mean()) / (G.deg.std() + 1e-6)).to_numpy().astype(np.float32); single = G.single.to_numpy().astype(np.float32)
    cad = np.exp(rng.normal(0, .5, N)).astype(np.float32); gap_until = np.full(N, -1)
    reg_shock = np.zeros(NG, np.float32); demand = np.zeros(N, np.float32); epi_until = np.full((N, 4), -1); epi_amp = np.zeros((N, 4), np.float32)
    pend_day = {k: np.full(N if k != "natural_disaster" else NG, -1) for k in TYPES}; pend_lead = {k: np.ones_like(v, float) for k, v in pend_day.items()}
    pend_sil = {k: np.zeros_like(v, bool) for k, v in pend_day.items()}; last_ev = {k: np.zeros(N) - rng.uniform(0, 400, N) for k in TYPES}
    disr_until = np.full(N, -1); in_disr = np.zeros((T, N), bool); onset = np.zeros((T, N), bool); otype = np.full((T, N), -1, np.int8)
    S = {s: np.full((T, N), np.nan, np.float32) for s in SIG}; A = {a: np.zeros((T, N), np.float32) for a in ALERTS}
    conf = np.full((T, N), np.nan, np.float32); srcs = np.zeros((T, N), np.float32); dups = np.zeros((T, N), np.float32); vague = np.zeros((T, NG), np.float32); evrep_g = np.zeros((T, NG), np.float32)
    storm_prob = np.full((T, NG), np.nan, np.float32); storm_open = np.zeros((T, NG), np.float32); storm_rev = np.zeros((T, NG), np.float32); storm_cx = np.zeros((T, NG), np.float32)
    port_prob = np.full((T, NG), np.nan, np.float32); port_open = np.zeros((T, NG), np.float32); port_rev = np.zeros((T, NG), np.float32); port_cx = np.zeros((T, NG), np.float32)
    trade = np.zeros((T, NG), np.float32); tr = rng.normal(50, 8, NG).astype(np.float32); r_api = np.zeros(N, np.float32)
    ramp = {k: np.zeros(N, np.float32) for k in TYPES}; ramp_g = np.zeros(NG, np.float32)
    storm_pending = np.full(NG, -1); false_alarm_until = np.full(NG, -1); port_until = np.full(NG, -1)
    for t in range(T):
        # --- latent dynamics
        reg_shock = _ou(reg_shock, .93, .35, rng); rs = reg_shock[gidx]
        demand = _ou(demand, .97, .15, rng); xf = _ou(xf, .985, .09, rng); xq = _ou(xq, .975, .12, rng, 0.04 * np.maximum(xf, 0)); xe = _ou(xe, .97, .13, rng, 0.2 * demand)
        xl = _ou(xl, .96, .15, rng, 0.12 * rs); xu = _ou(xu, .99, .05, rng)
        newepi = rng.random((N, 4)) < 0.0012; epi_until = np.where(newepi, t + rng.lognormal(np.log(60), .6, (N, 4)).astype(int), epi_until)
        epi_amp = np.where(newepi, rng.uniform(.8, 2.0, (N, 4)).astype(np.float32), epi_amp); ea = np.where(epi_until > t, epi_amp, 0.0)
        # --- precursor ramps for pending events
        for k in TYPES:
            pd_ = pend_day[k]; act = (pd_ >= t) & ~pend_sil[k]; rr = np.where(act, np.clip(1 - (pd_ - t) / pend_lead[k], 0, 1), 0.0).astype(np.float32)
            if k == "natural_disaster": ramp_g = rr
            else: ramp[k] = rr
        rd = np.where(ramp_g[gidx] > 0, ramp_g[gidx], 0.0)
        Sq = xq + off["q"] * .3 + ea[:, 0] + 2.2 * ramp["quality_failure"] + .6 * ramp["regulatory_action"]
        Se = xe + off["e"] * .3 + ea[:, 1] + 1.4 * ramp["quality_failure"]
        Sf = xf + off["f"] * .3 + ea[:, 2] + 2.0 * ramp["discontinuation"]
        Sl = xl + off["l"] * .3 + ea[:, 3] + 2.4 * ramp["logistics_disruption"] + 1.6 * rd
        dis = disr_until > t; in_disr[t] = dis; dsf = dis.astype(np.float32)
        # --- hazards -> schedule new pending events
        wts = {"quality_failure": (.55 * xq + .35 * xe + .25 * xu + .20 * deg_z * 0), "regulatory_action": .5 * xq + .3 * xu + .35 * (t - last_ev["regulatory_action"] > 300),
               "logistics_disruption": .6 * xl + .25 * xu + .25 * single, "discontinuation": .7 * xf + .3 * xu - .2 * deg_z, "api_shortage": .5 * xu + .35 * deg_z + .3 * xf + .3 * rs}
        for k, (base, (lm, ls), psil, dur) in CFG.items():
            if k == "natural_disaster": continue
            h = base * np.exp(wts[k]) * (1 + .6 * np.minimum((t - last_ev[k]) / 365.0, 2.0)); h = h * (api if k == "api_shortage" else (~api if k in ("quality_failure",) else 1.0))
            fire = (rng.random(N) < h) & (pend_day[k] < t) & ~dis & (t < T - 3)
            L = np.maximum(1, rng.lognormal(np.log(lm), ls, N)).astype(int); pend_day[k] = np.where(fire, t + L, pend_day[k]); pend_lead[k] = np.where(fire, L, pend_lead[k]); pend_sil[k] = np.where(fire, rng.random(N) < psil, pend_sil[k])
        base, (lm, ls), psil, dur = CFG["natural_disaster"]; hg = base * np.exp(.5 * reg_shock) * 3.0 / 3.0; fire = (rng.random(NG) < hg) & (pend_day["natural_disaster"] < t) & (t < T - 3)
        L = np.maximum(1, rng.lognormal(np.log(lm), ls, NG)).astype(int); pend_day["natural_disaster"] = np.where(fire, t + L, pend_day["natural_disaster"]); pend_lead["natural_disaster"] = np.where(fire, L, pend_lead["natural_disaster"])
        pend_sil["natural_disaster"] = np.where(fire, rng.random(NG) < psil, pend_sil["natural_disaster"])
        # --- onsets
        for k in TYPES:
            d0 = pend_day[k]
            if k == "natural_disaster":
                hit_g = d0 == t
                if hit_g.any():
                    evrep_g[min(t + 1, T - 1), hit_g] += 1; hit = hit_g[gidx] & (rng.random(N) < .8) & ~dis
                else: hit = np.zeros(N, bool)
            else: hit = (d0 == t) & ~dis
            if hit.any():
                dd = CFG[k][3]; dl = np.full(N, 10 ** 6) if dd is None else np.maximum(1, rng.lognormal(np.log(dd[0]), dd[1], N)).astype(int)
                onset[t] |= hit; otype[t][hit] = TYPES.index(k); disr_until = np.where(hit, t + dl, disr_until); last_ev[k] = np.where(hit, t, last_ev[k]); dis = disr_until > t; dsf = dis.astype(np.float32)
                A["eventrep"][min(t + int(rng.integers(0, 6)), T - 1)] += hit
            if k != "natural_disaster": pend_day[k] = np.where(d0 <= t, -1, d0)
            else: pend_day[k] = np.where(d0 <= t, -1, d0)
        # --- storm / port feeds with forecast revisions and cancellations (false alarms)
        pg = pend_day["natural_disaster"]; open_ = (pg >= t) & ~pend_sil["natural_disaster"]
        fa_new = rng.random(NG) < .004; false_alarm_until = np.where(fa_new, t + rng.integers(2, 8, NG), false_alarm_until); fa = false_alarm_until > t
        storm_prob[t] = np.where(open_, np.clip(.25 + .7 * np.clip(1 - (pg - t) / pend_lead["natural_disaster"], 0, 1) + rng.normal(0, .08, NG), 0, 1), np.where(fa, rng.uniform(.2, .5, NG), np.nan))
        storm_open[t] = (open_ | fa); storm_rev[t] = (open_ | fa) * rng.poisson(1.5, NG); storm_cx[t] = np.where(fa_new, 1, 0)
        pn = rng.random(NG) < .006; port_until = np.where(pn, t + rng.integers(3, 20, NG), port_until); po = port_until > t
        port_prob[t] = np.where(po, np.clip(.3 + .25 * np.maximum(reg_shock, 0) + rng.normal(0, .1, NG), 0, 1), np.nan); port_open[t] = po; port_rev[t] = po * rng.poisson(1.0, NG); port_cx[t] = pn * (rng.random(NG) < .4)
        tr = tr + rng.normal(0, 1.2, NG).astype(np.float32) + .15 * (50 - tr) + 1.5 * (np.bincount(gidx, weights=(ramp["api_shortage"] if True else 0), minlength=NG) > 0); trade[t] = tr
        # --- alerts (Poisson; leading alerts follow precursor ramps, others are background / lagging)
        rate = lambda b, *terms: b + sum(g * r for g, r in terms)
        A["warning_letter"][t] = rng.poisson(rate(.0008, (.10, ramp["regulatory_action"] ** 2)))
        A["form483"][t] = rng.poisson(rate(.0015, (.06, ramp["regulatory_action"]), (.01, np.maximum(Sq, 0))))
        A["capa"][t] = rng.poisson(rate(.0012, (.05, ramp["quality_failure"]), (.03, ramp["regulatory_action"])))
        A["qdev"][t] = rng.poisson(rate(.002, (.08, ramp["quality_failure"]), (.004, np.maximum(Sq, 0))))
        A["distress"][t] = rng.poisson(rate(.0006, (.05, ramp["discontinuation"]), (.003, np.maximum(Sf, 0))))
        A["disc_notice"][t] = rng.poisson(rate(.00005, (.08, ramp["discontinuation"] ** 4)))
        A["planned"][t] = rng.poisson(.0016); A["allocation"][t] = rng.poisson(rate(.0008, (.03, ramp["api_shortage"]), (.003, np.maximum(demand, 0))))
        A["rumour"][t] = rng.poisson(rate(.004, (.03, (ramp["api_shortage"] + ramp["quality_failure"]) / 2), (.01, np.abs(rs) > 1.5)))
        A["resolved"][t] = (disr_until == t + 1)
        na = sum(A[a][t] for a in ALERTS if a not in ("planned", "resolved")); srcs[t] = na * rng.uniform(.6, 1.0, N); dups[t] = na * rng.uniform(0, .4, N)
        conf[t] = np.where(na > 0, rng.beta(2, 2, N), np.nan); vague[t] = rng.poisson(.01 + .12 * ramp_g, NG)
        # --- signals (observed with node-specific cadence and outage gaps)
        out = rng.random(N) < .0007; gap_until = np.where(out, t + rng.integers(7, 40, N), gap_until); up = gap_until <= t
        def obs(p): return (rng.random(N) < np.clip(p * cad, 0, 1)) & up
        tdist = lambda sc: sc * rng.standard_t(4, N).astype(np.float32)
        mf = ~api
        vals = {"otif_rate": (obs(.55) & mf, np.clip(.95 - .028 * Se - .022 * Sl - .12 * dsf + tdist(.012), .3, 1)), "lead_time_dev_days": (obs(.5) & mf, 1.4 + 1.5 * Sl + .5 * Se + 6 * dsf + rng.gamma(2, .5, N)),
                "fulfil_cv": (obs(.4) & mf, np.maximum(.12 + .028 * Sl + .02 * Se + 0.05 * dsf + tdist(.015), .01)), "responsiveness_days": (obs(.35) & mf, np.maximum(2 + .8 * Se + .4 * Sq + 1.5 * dsf + tdist(.5), .2)),
                "utilisation": (obs(.45) & mf, np.clip(.8 + .07 * demand - .04 * Se - .3 * dsf + tdist(.03), .2, 1.3)),
                "batch_reject_rate": (obs(np.where(api, .12, .3)), np.maximum(.008 * np.exp(.5 * Sq + .2 * dsf) * np.exp(tdist(.15)), 0)),
                "deviations": (obs(np.where(api, .15, .5)), rng.poisson(2 * np.exp(.33 * Sq + .5 * dsf)).astype(np.float32)), "open_investigations": (obs(np.where(api, .1, .3)), rng.poisson(np.exp(.4 * Sq + .2 * Se + .4 * dsf)).astype(np.float32)),
                "release_delay_days": (obs(.25) & mf, np.maximum(1.5 + 1.1 * Sq + .5 * Se + tdist(.5), 0)), "credit_risk_score": (obs(.08), np.clip(50 + 6.5 * Sf + 5 * off["f"] + 12 * dsf + tdist(2), 0, 100)),
                "payment_terms_stress_days": (obs(.1) & mf, np.maximum(5 + 2.4 * Sf + .5 * Sl + tdist(.8), 0))}
        for s, (m, v) in vals.items(): S[s][t] = np.where(m, v, np.nan)
        for k in TYPES: pass
    # ---------- as-of features at sampled days
    tdays = np.arange(6, T - 1, step); cols = schema(); nt = len(tdays); out = {}
    def pre(a): return np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a.astype(np.float64), 0)], 0)
    def win(P, t, w): return P[t + 1] - P[np.maximum(t + 1 - w, 0)]
    day = np.arange(T, dtype=np.float64)[:, None]
    for s in SIG:
        v = S[s]; ok = ~np.isnan(v); v0 = np.where(ok, v, 0.0); Pc, Ps, Pq, Pd, Pdd = pre(ok), pre(v0), pre(v0 ** 2), pre(v0 * day), pre(ok * day)
        idx = np.where(ok, np.arange(T)[:, None], -1); np.maximum.accumulate(idx, axis=0, out=idx)
        for j, t in enumerate(tdays):
            pass
        last_i = idx[tdays]; has = last_i >= 0; lv = np.where(has, np.take_along_axis(v0, np.maximum(last_i, 0), 0), np.nan)
        age = np.where(has, tdays[:, None] - last_i, np.nan); n_all = Pc[tdays + 1]; mu = Ps[tdays + 1] / np.maximum(n_all, 1); sd = np.sqrt(np.maximum(Pq[tdays + 1] / np.maximum(n_all, 1) - mu ** 2, 0)) + 1e-6
        n30, s30 = win(Pc, tdays, 30), win(Ps, tdays, 30); n90, s90 = win(Pc, tdays, 90), win(Ps, tdays, 90)
        m30 = np.where(n30 > 0, s30 / np.maximum(n30, 1), np.nan); m90 = np.where(n90 > 0, s90 / np.maximum(n90, 1), np.nan)
        sx, sy, sxy, sxx = win(Pdd, tdays, 90), s90, win(Pd, tdays, 90), win(pre(ok * day ** 2), tdays, 90); den = n90 * sxx - sx ** 2
        slope = np.where((n90 >= 4) & (np.abs(den) > 1e-6), (n90 * sxy - sx * sy) / np.where(np.abs(den) > 1e-6, den, 1), np.nan) * 14
        out[f"{s}__last"] = lv; out[f"{s}__age"] = age; out[f"{s}__z"] = np.where(n_all >= 5, (lv - mu) / sd, np.nan); out[f"{s}__d30"] = lv - m30; out[f"{s}__mean30"] = m30
        out[f"{s}__mean90"] = m90; out[f"{s}__n90"] = np.where(n90 > 0, n90, np.nan) if False else n90; out[f"{s}__trend"] = slope; out[f"{s}__never"] = (~has).astype(np.float32)
    gi = gidx; tg = tdays
    out["ext_trade_risk__last"] = trade[tg][:, gi]; out["ext_trade_risk__d90"] = (trade[tg] - trade[np.maximum(tg - 90, 0)])[:, gi]; out["ext_trade_risk__age"] = np.zeros((nt, N))
    for nm, pr, op, rv, cx in (("ext_storm", storm_prob, storm_open, storm_rev, storm_cx), ("ext_port", port_prob, port_open, port_rev, port_cx)):
        okp = ~np.isnan(pr); idp = np.where(okp, np.arange(T)[:, None], -1); np.maximum.accumulate(idp, axis=0, out=idp); lastp = idp[tg]
        age = np.where((lastp >= 0) & (tg[:, None] - lastp <= 6), tg[:, None] - lastp, np.nan); pv = np.where(~np.isnan(age), np.take_along_axis(np.nan_to_num(pr), np.maximum(lastp, 0), 0), np.nan)
        out[f"{nm}__prob"] = pv[:, gi]; out[f"{nm}__n_open"] = op[tg][:, gi]; out[f"{nm}__age"] = age[:, gi]; out[f"{nm}__revisions"] = win(pre(rv), tg, 7)[:, gi]; out[f"{nm}__cancelled30"] = win(pre(cx), tg, 30)[:, gi]
    for a in ALERTS:
        P = pre(A[a]); out[f"al_{a}__n30"] = win(P, tg, 30); out[f"al_{a}__n180"] = win(P, tg, 180)
    out["al_sources__n90"] = win(pre(srcs), tg, 90); out["al_dups__n90"] = win(pre(dups), tg, 90)
    okc = ~np.isnan(conf); n180 = win(pre(okc), tg, 180); out["al_res_conf__mean180"] = np.where(n180 > 0, win(pre(np.nan_to_num(conf)), tg, 180) / np.maximum(n180, 1), np.nan)
    out["al_region_vague__n30"] = win(pre(vague), tg, 30)[:, gi]; out["al_region_eventrep__n30"] = win(pre(evrep_g), tg, 30)[:, gi]
    lead_any = sum(A[a] for a in LEADING) > 0; il = np.where(lead_any, np.arange(T)[:, None], -1); np.maximum.accumulate(il, axis=0, out=il); li = il[tg]
    out["al_days_since_leading"] = np.where(li >= 0, tg[:, None] - li, np.nan)
    for c, v in (("net_is_api", api.astype(float)), ("net_headroom", G.headroom), ("net_n_links", G.deg), ("net_n_partners", G.npart), ("net_n_single_source", G.single), ("net_sterile_share", G.sterile),
                 ("net_n_sisters", G.nsis), ("net_n_region_nodes", G.nreg)): out[c] = np.broadcast_to(np.asarray(v, float)[None], (nt, N))
    # ---------- labels: new onset in (t, t+H]
    cum = np.concatenate([np.zeros((1, N)), np.cumsum(onset, 0)], 0); y = {}
    for H in HORIZONS:
        e = np.minimum(tdays + H, T - 1); cnt = cum[e + 1] - cum[tdays + 1]; yy = np.where(cnt > 0, 1, 0); yy = np.where((cnt == 0) & (tdays + H > T - 1)[:, None], -1, yy); yy = np.where(in_disr[tdays], -1, yy); y[H] = yy.astype(np.int8)
    rows = {"scenario_id": np.repeat(np.array([f"g2-{seed}-{n:05d}" for n in net])[None], nt, 0), "node_id": np.repeat(np.array([f"{'API' if a else 'MFG'}-{REGIONS[r]}-{i:02d}" for a, r, i in zip(api, reg, G.i)])[None], nt, 0),
            "t": np.repeat(tdays[:, None], N, 1), "tier": np.repeat(G.tier.to_numpy()[None], nt, 0), "region": np.repeat(np.array(REGIONS)[reg][None], nt, 0)}
    df = pd.DataFrame({k: v.reshape(-1) for k, v in rows.items()})
    for c in cols:
        if c in ("tier", "region"): continue
        df[c] = np.asarray(out[c], np.float32).reshape(-1)
    for H in HORIZONS: df[f"y{H}"] = y[H].reshape(-1)
    # analysis-only metadata (NOT features): type and lead of the next onset within 60 days, aligned with the table rows
    nxt = np.full((T + 1, N), -1, np.int64)
    for t in range(T - 1, -1, -1): nxt[t] = np.where(onset[t], t, nxt[t + 1])
    ni = nxt[tdays + 1]; ok = (ni >= 0) & (ni <= tdays[:, None] + 60); typ = np.where(ok, np.take_along_axis(otype.astype(np.int64), np.maximum(ni, 0), 0), -1)
    meta = pd.DataFrame({"next_type": np.array(TYPES + ["none"])[np.where(typ >= 0, typ, len(TYPES))].reshape(-1), "days_to_next": np.where(ok, ni - tdays[:, None], -1).reshape(-1)})
    return meta, df[["scenario_id", "node_id", "t"] + cols + [f"y{H}" for H in HORIZONS]]


if __name__ == "__main__":
    import sys, time
    PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    split, n_net, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); meta, df = generate(n_net, seed)
    os.makedirs(os.path.join(PKG, "data", "g2"), exist_ok=True); df.to_parquet(os.path.join(PKG, "data", "g2", f"{split}.parquet")); meta.to_parquet(os.path.join(PKG, "data", "g2", f"{split}_meta.parquet"))
    print(split, df.shape, {f"y{H}": round(float((df[f'y{H}'] == 1).sum() / max((df[f'y{H}'] >= 0).sum(), 1)), 4) for H in HORIZONS}, round(time.time() - t0), "s")
