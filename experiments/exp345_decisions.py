"""
Experiments 3, 4, 5 - decision quality, end to end, scored against the simulator's hidden truth.

For every supply disruption in the TEST split (start day 30..600) the decision day t_d is the first alarm of the
detecting agent on an affected supplier link (thresholds from Experiment 1, set on VAL at 5% false-alarm rate):
  detector 'piml'   = the paper's physics-residual detection,   detector 'agent1' = Early Warning Agent.
If nothing alarms within 120 days of the start, the system takes no action for that disruption.

Exp 3  optimiser:   no outsourcing | greedy (paper) | MILP (global) | stochastic MILP         [agent1 + pharma + SI]
Exp 4  knowledge:   generic | generic + validator | approved-only | pharma knowledge          [agent1 + MILP]
Exp 5  ablation:    agents added one at a time, from the paper's pipeline to the full multi-agent system
Reference: oracle (decides at the true start with the true gap, eligibility, lead times and availability).
Statistics: total cost relative to no action (sum over disruptions), per-disruption median, service level,
            critical unmet units, infeasible share, paired bootstrap 95% CI of the cost difference vs the paper.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.agents.diagnosis import DiagnosisAgent, online_piml  # noqa: E402
from mapsc.agents.optimizer import milp_plan  # noqa: E402
from mapsc.features import _ffill, _grid, _read  # noqa: E402
from mapsc.orchestrator import Config, Orchestrator  # noqa: E402
from mapsc.planning import SplitData, build_instance, evaluate  # noqa: E402

SPLIT = os.environ.get("SPLIT", "test")

# Agent 2 decision-time mode chosen on VALIDATION (results/exp345_val_summary.json): "prior" = Reader-conditioned
# duration/severity distribution (beat online PIML, the learned head and even the oracle point diagnosis).
SEL = "prior"
ABLATION = [
    Config("A. Paper: PIML detect + PIML diagnosis + greedy", detector="piml", knowledge="approved_only", method="greedy", diag_mode="piml"),
    Config("B. + Global optimiser (MILP)", detector="piml", knowledge="approved_only", method="milp", diag_mode="piml"),
    Config("C. + Early Warning agent", detector="agent1", knowledge="approved_only", method="milp", diag_mode="piml"),
    Config("D. + Pharma Knowledge agent", detector="agent1", knowledge="pharma", method="milp", diag_mode="piml"),
    Config("E. + Supplier Intelligence agent", detector="agent1", knowledge="pharma", supplier_intel=True, method="milp", diag_mode="piml"),
    Config("F. + Alert-conditioned diagnosis (Agent 2 decision mode)", detector="agent1", knowledge="pharma", supplier_intel=True, method="milp", diag_mode=SEL),
    Config("G. + Uncertainty (stochastic MILP)", detector="agent1", knowledge="pharma", supplier_intel=True, method="stochastic", diag_mode=SEL),
    Config("H. + Validator = FULL multi-agent", detector="agent1", knowledge="pharma", supplier_intel=True, method="stochastic", validator=True, diag_mode=SEL),
]
EXP3 = [Config(f"opt:{m}", detector="agent1", knowledge="pharma", supplier_intel=True, method=m, validator=True, diag_mode=SEL)
        for m in ["none", "greedy", "milp", "stochastic"]]
EXP4 = [Config("know:generic", detector="agent1", knowledge="generic", method="stochastic", diag_mode=SEL),
        Config("know:generic+validator", detector="agent1", knowledge="generic", method="stochastic", validator=True, diag_mode=SEL),
        Config("know:approved_only", detector="agent1", knowledge="approved_only", method="stochastic", diag_mode=SEL),
        Config("know:pharma", detector="agent1", knowledge="pharma", method="stochastic", diag_mode=SEL)]
SELECT = [Config(f"diag:{m}", detector="agent1", knowledge="pharma", supplier_intel=True, method="stochastic", validator=True, diag_mode=m)
          for m in ["prior", "piml", "learned", "oracle"]]
EXTRA = [Config("single-agent detector: PIML detect + full decision stack", detector="piml", knowledge="pharma", supplier_intel=True,
                method="stochastic", validator=True, diag_mode=SEL)]


def decision_days(D, scores, thr, meta):
    key = {(s, l): i for i, (s, l) in enumerate(zip(meta.scenario_id, meta.link_id))}
    out = {}
    for e in D.events.itertuples():
        days = []
        for l in json.loads(e.affected_links):
            i = key[(e.scenario_id, l)]
            win = scores[i, max(e.start_day - 14, 0):min(e.start_day + 121, 730)] >= thr
            if win.any():
                days.append(max(e.start_day - 14, 0) + int(np.argmax(win)))
        out[e.event_id, e.scenario_id] = min(days) if days else None
    return out


def oracle_plan(inst):
    tr = inst.truth
    el = {k: (dict(qual_days=tr["qual_days"][k], setup=k not in inst.obs["approved"]) if v else None) for k, v in tr["eligible"].items()}
    o = inst.obs; saved = o["declared_spare"]
    o["declared_spare"] = tr["spare"]
    avail = {k: float(np.mean(v)) for k, v in tr["avail"].items()}
    p = milp_plan(inst, [tr["gap"]], [1.0], dict(eligible=el), avail)
    o["declared_spare"] = saved
    return p


def bootstrap_ci(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    rel = (a[idx].sum(1) - b[idx].sum(1)) / b[idx].sum(1)
    return [float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]


def main():
    t0 = time.time()
    D = SplitData("data", SPLIT)
    diag = DiagnosisAgent(pd.read_parquet("data/train/events.parquet"))
    sc = np.load(f"results/exp1_{SPLIT}_scores.npz")
    thr = json.load(open("results/exp1_early_warning.json"))["thresholds"]["link"]
    meta = pd.read_parquet(f"results/{SPLIT}_link_meta.parquet")
    ev = D.events
    D.events = ev[(ev.category == "supply") & ev.in_horizon & (ev.start_day >= 30) & (ev.start_day <= 600)].copy()
    td = {"piml": decision_days(D, sc["link_piml"], thr["piml_residual"], meta),
          "agent1": decision_days(D, sc["link_risk"], thr["agent1_signals+alerts"], meta)}
    # observed series for the online PIML fit
    ld = _read("data", SPLIT, "link_daily", ["scenario_id", "link_id", "day", "orders_obs", "receipts_obs", "outstanding_obs"])
    G, lmeta = _grid(ld, "link_id", ["orders_obs", "receipts_obs", "outstanding_obs"]); del ld
    G = {k: _ffill(v) for k, v in G.items()}
    lkey = {(s, l): i for i, (s, l) in enumerate(zip(lmeta.scenario_id, lmeta.link_id))}
    print("setup", round(time.time() - t0), "s", flush=True)

    rows, plans_kept = [], []
    configs = SELECT if os.environ.get("ONLY_SELECT") else ABLATION + EXP3 + EXP4 + EXTRA + SELECT[1:]
    # ---- pass 1: build all instances (both detectors) ----
    todo = []
    for e in D.events.sort_values("scenario_id").itertuples():
        insts = {}
        for det in ["piml", "agent1"]:
            t = td[det][(e.event_id, e.scenario_id)]
            insts[det] = None if t is None else build_instance(D, e, int(t))
        any_inst = next((x for x in insts.values() if x is not None), None) or build_instance(D, e, int(e.start_day) + 120)
        if any_inst is None:
            continue
        oi = build_instance(D, e, int(e.start_day))
        todo.append((e, insts, any_inst, oi))
    print("instances", len(todo), round(time.time() - t0), "s", flush=True)
    # ---- pass 2: ONE batched online PIML fit for every affected link of every decision (Agent 2) ----
    ids, tds, noms, leads, owner = [], [], [], [], []
    for j, (e, insts, _, _) in enumerate(todo):
        links = D.scenario(e.scenario_id)["links"] if False else None
        for det, inst in insts.items():
            if inst is None:
                continue
            for l in inst.obs["affected_links"]:
                ids.append(lkey[(e.scenario_id, l)]); tds.append(inst.t_d); owner.append((j, det))
                noms.append(inst.obs["v_link"][l] / max(inst.obs["demand"][inst.obs["link_product"][l]], 1e-9))
                leads.append(inst.obs["lag_est"][l])
    ids = np.array(ids)
    nominal = np.array([D.links.set_index(["scenario_id", "link_id"]).nominal_daily.get(k, 1.0) for k in zip(lmeta.scenario_id.iloc[ids], lmeta.link_id.iloc[ids])])
    transit = np.array([D.links.set_index(["scenario_id", "link_id"]).transit_days.get(k, 5) for k in zip(lmeta.scenario_id.iloc[ids], lmeta.link_id.iloc[ids])])
    on_all, sev_all = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    for s0 in range(0, len(ids), 4000):
        sl = slice(s0, s0 + 4000)
        on_all[sl], sev_all[sl] = online_piml({"orders": G["orders_obs"][ids[sl]], "receipts": G["receipts_obs"][ids[sl]],
                                               "outstanding": G["outstanding_obs"][ids[sl]]}, np.array(tds)[sl], nominal[sl], transit[sl] + 3)
    agg = {}
    for (j, det), on, sv in zip(owner, on_all, sev_all):
        agg.setdefault((j, det), []).append((on, sv))
    for (j, det), v in agg.items():
        inst = todo[j][1][det]; on = np.array([x[0] for x in v]); sv = np.array([x[1] for x in v])
        if np.isfinite(sv).any():
            inst.obs["est_sev"] = float(np.nanmean(sv))
            inst.obs["onset_est"] = int(np.nanmin(on)) - int(np.median(list(inst.obs["lag_est"].values())))
    print("online PIML", len(ids), "links", round(time.time() - t0), "s", flush=True)
    # learned diagnosis head (Agent 2): duration quantiles + severity from observable features at t_d
    import pickle
    from mapsc.agents.diagnosis import diag_features
    from mapsc.features import cache
    head = pickle.load(open("results/diagnosis_head.pkl", "rb")); fc = cache("data", SPLIT)
    for e, insts, _, _ in todo:
        for inst in insts.values():
            if inst is None:
                continue
            f = diag_features(fc, e.scenario_id, inst.obs["affected_links"], inst.t_d)
            if f is not None:
                q = sorted(float(np.expm1(head[f"dur_q{k}"].predict(f[None])[0])) for k in (25, 50, 75))
                inst.obs["learned"] = dict(duration_q=[max(1.0, v) for v in q],
                                           severity=float(np.clip(head["severity"].predict(f[None])[0], 0.05, 1.0)))
    del fc
    print("learned diagnosis", round(time.time() - t0), "s", flush=True)
    for n, (e, insts, any_inst, oi) in enumerate(todo):
        none_cost = evaluate(oi if oi is not None else any_inst, {})
        base = dict(scenario=e.scenario_id, event_id=e.event_id, type=e.event_type, start=e.start_day,
                    gap=none_cost["gap_units"], none_cost=none_cost["total_cost"], none_unmet_crit=none_cost["unmet_critical"],
                    td_piml=td["piml"][(e.event_id, e.scenario_id)], td_agent1=td["agent1"][(e.event_id, e.scenario_id)])
        for c in configs:
            inst = insts[c.detector]
            if inst is not None:
                inst.obs["true_sev"] = e.severity               # read ONLY by the analysis-only oracle diagnosis
            if inst is None or c.method == "none":
                m = none_cost
                secs = 0.0
            else:
                rp = Orchestrator(c, diag).run(inst)
                m = evaluate(inst, rp.allocations)
                secs = sum(x["content"].get("seconds", 0) for x in rp.log if x["kind"] == "plan")
                if c.name.startswith("H.") and len(plans_kept) < 25:
                    plans_kept.append(dict(scenario=e.scenario_id, event=int(e.event_id), explanation=rp.explanation, log=rp.log))
            rows.append(dict(base, config=c.name, est_sev=(inst.obs.get("est_sev") if inst is not None else None), true_sev=e.severity,
                             td=(inst.t_d if inst is not None else None), cost=m["total_cost"], service=m["service_level"], unmet=m["unmet_units"],
                             unmet_crit=m["unmet_critical"], infeasible=m["infeasible_share"], pairs=m["n_pairs"], solve_s=secs))
        if oi is not None:
            m = evaluate(oi, oracle_plan(oi))
            rows.append(dict(base, config="Oracle (perfect information)", cost=m["total_cost"], service=m["service_level"],
                             unmet=m["unmet_units"], unmet_crit=m["unmet_critical"], infeasible=0.0, pairs=m["n_pairs"], solve_s=0.0))
        if n % 100 == 0:
            print(n, round(time.time() - t0), "s", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(f"results/exp345_{SPLIT}_rows.parquet")
    json.dump(plans_kept, open(f"results/example_plans_{SPLIT}.json", "w"), indent=1, default=str)
    summarize(R)


def summarize(R, out=None):
    out = out or f"results/exp345_{SPLIT}_summary.json"
    ref = ABLATION[0].name if (R.config == ABLATION[0].name).any() else R.config.iloc[0]
    paper = R[R.config == ref].set_index(["scenario", "event_id"]).cost
    res = {}
    for c, g in R.groupby("config", sort=False):
        g = g.set_index(["scenario", "event_id"])
        common = g.index.intersection(paper.index)
        res[c] = dict(n=len(g), cost_vs_no_action=float(g.cost.sum() / g.none_cost.sum()),
                      cost_reduction_vs_paper=float(1 - g.cost.loc[common].sum() / paper.loc[common].sum()),
                      ci95_cost_change_vs_paper=bootstrap_ci(g.cost.loc[common].to_numpy(), paper.loc[common].to_numpy()),
                      median_rel_cost=float(np.median(g.cost / np.maximum(g.none_cost, 1e-9))),
                      service_level=float(1 - g.unmet.sum() / max(g.gap.sum(), 1e-9)),
                      critical_unmet_vs_no_action=float(g.unmet_crit.sum() / max(g.none_unmet_crit.sum(), 1e-9)),
                      infeasible_share=float(g.infeasible.mean()), mean_solve_s=float(g.solve_s.mean()))
    e = R.drop_duplicates(["scenario", "event_id"])
    res["_decision_days"] = dict(n_disruptions=len(e),
                                 detected_piml=float(e.td_piml.notna().mean()), detected_agent1=float(e.td_agent1.notna().mean()),
                                 median_td_minus_start_piml=float(np.nanmedian(e.td_piml - e.start)),
                                 median_td_minus_start_agent1=float(np.nanmedian(e.td_agent1 - e.start)))
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        if k.startswith("_"):
            print(k, v)
        else:
            print(f"{k:52s} cost/no-action={v['cost_vs_no_action']:.3f}  vs paper={100 * v['cost_reduction_vs_paper']:+.1f}% "
                  f"CI{[round(100 * x, 1) for x in v['ci95_cost_change_vs_paper']]}  service={v['service_level']:.3f} "
                  f"crit_unmet={v['critical_unmet_vs_no_action']:.3f} infeasible={v['infeasible_share']:.3f}")
    return res


if __name__ == "__main__":
    main()
