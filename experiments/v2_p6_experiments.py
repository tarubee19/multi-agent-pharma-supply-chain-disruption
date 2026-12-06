"""Phase 6 experiments (docs/v2/PHASE6_DESIGN.md §10). Checkpointed per case; resumable in time-boxed chunks.

    python experiments/v2_p6_experiments.py --stage select  [--budget SECONDS]   # validation only -> thresholds.json
    python experiments/v2_p6_experiments.py --stage test    [--budget SECONDS]   # main, OOD, ablations (needs thresholds)
    python experiments/v2_p6_experiments.py --pilot                              # 2 test cases, all main methods
"""
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mapsc.closedloop import oracle as OR  # noqa: E402  (evaluation only)
from mapsc.closedloop.diagnosis import DurationModel, diagnose  # noqa: E402
from mapsc.closedloop.engine import ClosedLoopConfig, HOOK_PHASE, run_closed_loop  # noqa: E402
from mapsc.closedloop.execution import LogPolicy  # noqa: E402
from mapsc.closedloop.state import build_state  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402  (evaluation only)
from mapsc.closedloop import reopt as RO  # noqa: E402
from mapsc.forecast.dataset import load_tables, perturb_tables  # noqa: E402
from mapsc.forecast.labels import build_node_labels  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.forecast.scenarios import ScenarioGenerator  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402
from mapsc.prescribe import planner as PL  # noqa: E402
from mapsc.prescribe.policies import PlanPolicy  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/phase6")
THR = os.path.join(OUT, "thresholds.json")
DAYS = (180, 450)
W = 26
KAPPAS = (1.0, 2.0, 4.0, 8.0, 16.0)
THETAS = (0.05, 0.10, 0.20, 0.40)
_G = {}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def _init():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["gen"] = ScenarioGenerator.load("results/v2/phase4/generator")
    _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))      # training split only


def _split(split):
    if split not in _G:
        _G[split] = dict(tables=load_tables("data_v2", split), lab=build_node_labels("data_v2", split))
    return _G[split]


def thresholds():
    return json.load(open(THR)) if os.path.exists(THR) else dict(kappa=2.0, theta=0.10, source="default (pilot only)")


def method_specs(thr):
    k, th = thr["kappa"], thr["theta"]
    return {
        "M0_reactive_default": dict(kind="reactive", recourse="none"),
        "M1_reactive_fast_recourse": dict(kind="reactive", recourse="rr"),
        "M2_static_P5_SP": dict(kind="static_p5", status="observed"),
        "M2p_P5_label_status": dict(kind="static_p5", status="label"),
        "M2s_static_t0_P6": dict(kind="cl", cfg=dict(reoptimise=False)),
        "M3_CL_historical": dict(kind="cl", cfg=dict(risk="historical")),
        "M4_CL_learned": dict(kind="cl", cfg=dict()),
        "M5_CL_learned_conseq": dict(kind="cl", cfg=dict(gating="conseq", kappa=k)),
        "M6_CL_oracle": dict(kind="cl", cfg=dict(diagnosis="prior"), oracle=True),
        # ---- validation grid ----
        **{f"V_conseq_k{x:g}": dict(kind="cl", cfg=dict(gating="conseq", kappa=x)) for x in KAPPAS},
        **{f"V_prob_th{x:g}": dict(kind="cl", cfg=dict(gating="prob", theta=x)) for x in THETAS},
        # ---- ablations ----
        "A_no_state_update": dict(kind="cl", cfg=dict(state_update=False)),
        "A_no_piml": dict(kind="cl", cfg=dict(diagnosis="prior")),
        "A_no_diagnosis": dict(kind="cl", cfg=dict(diagnosis="heuristic")),
        "A_no_scenario_refresh": dict(kind="cl", cfg=dict(scenario_refresh=False)),
        "A_no_reject_fix": dict(kind="cl", cfg=dict(reject_fix=False)),
        "A_never_prepare": dict(kind="cl", cfg=dict(gating="never")),
        "A_fixed_prob": dict(kind="cl", cfg=dict(gating="prob", theta=th)),
        "A_interval2": dict(kind="cl", cfg=dict(interval=2)),
        "A_interval8": dict(kind="cl", cfg=dict(interval=8)),
        "A_no_event_trigger": dict(kind="cl", cfg=dict(event_trigger=False)),
        "A_holding_x2": dict(kind="cl", cfg=dict(cost_mult=dict(holding=2.0))),
        "A_cvar90": dict(kind="cl", cfg=dict(lam=1.0, alpha=0.9)),
    }


MAIN = ["M0_reactive_default", "M1_reactive_fast_recourse", "M2_static_P5_SP", "M2p_P5_label_status", "M2s_static_t0_P6", "M3_CL_historical",
        "M4_CL_learned", "M5_CL_learned_conseq", "M6_CL_oracle"]
OOD = ["M0_reactive_default", "M1_reactive_fast_recourse", "M2_static_P5_SP", "M2s_static_t0_P6", "M3_CL_historical", "M4_CL_learned",
       "M5_CL_learned_conseq", "M6_CL_oracle"]
SELECT = ["M0_reactive_default", "M4_CL_learned"] + [f"V_conseq_k{x:g}" for x in KAPPAS] + [f"V_prob_th{x:g}" for x in THETAS]
ABL = ["M0_reactive_default", "M2_static_P5_SP", "M2s_static_t0_P6", "M4_CL_learned", "M5_CL_learned_conseq", "M3_CL_historical",
       "A_no_state_update", "A_no_piml", "A_no_diagnosis", "A_no_scenario_refresh", "A_no_reject_fix", "A_never_prepare",
       "A_fixed_prob", "A_interval2", "A_interval8", "A_holding_x2"]
# world/information variants (each re-runs the listed methods in a modified world or information stream)
VARIANTS = {"delay7": dict(delay=7), "delay14": dict(delay=14), "noisy_missing": dict(perturb=True, gap_mult=3.0),
            "stress": dict(stress=True)}
VAR_METHODS = ["M0_reactive_default", "M2_static_P5_SP", "M2s_static_t0_P6", "M4_CL_learned", "M5_CL_learned_conseq"]


# ----------------------------------------------------------------------------------------------- metrics (evaluation)
def outcome_metrics(world, out, t0, tables, recs=None):
    c = world.window_cost(out, t0, W)
    sl = slice(t0 + 1, t0 + 1 + 7 * W)
    un = out["product"]["unmet"][:, sl]; dem = out["product"]["demand"][:, sl]
    crit = np.array([p["critical"] for p in world.sc["products"]])
    # time to restore fulfilment: first stockout day -> start of 14 consecutive days without unmet
    rest = []
    for p in range(un.shape[0]):
        s = np.where(un[p] > 1e-6)[0]
        if len(s) == 0:
            continue
        d, run = s[0], 0
        for x in range(s[0], un.shape[1]):
            run = run + 1 if un[p, x] <= 1e-6 else 0
            if run >= 14:
                rest.append(x - 13 - s[0]); break
        else:
            rest.append(un.shape[1] - s[0])                      # not restored within the window (censored)
    a = tables["alerts_v2"]
    od = sorted(set(a[(a.family == "event_report") & (a.observation_time > t0) & (a.observation_time <= t0 + 7 * W)].observation_time.astype(int)))
    late = np.zeros(un.shape[1], bool)
    for d in od:
        late[max(0, d - t0 - 1):d - t0 - 1 + 28] = True
    from mapsc.sim import economics as eco_mod
    eco = eco_mod.economics(world.sc)
    late_cost = float((un[:, late] * eco["shortage_penalty"][:, None]).sum())
    r = out["link"]["receipts"][:, sl]
    LK = world.sc["links"]; lp = np.array([L["product"] for L in LK]); s0 = np.array([L["share0"] for L in LK])
    tot = np.zeros(len(crit)); np.add.at(tot, lp, r.sum(1))
    mix = r.sum(1) / np.maximum(tot[lp], 1e-9)
    alt = float(0.5 * np.abs(mix - s0).sum() / max(len(crit), 1))
    util = float((r.mean(1) / np.maximum(out["Kcap"], 1e-9)).mean())
    c.update(backlog_days=int((un.sum(0) > 1e-6).sum()), restore_days_mean=float(np.mean(rest)) if rest else 0.0,
             n_stockout_products=len(rest), late_prep_shortage=late_cost, alt_supplier_shift=alt, capacity_util=util,
             crit_unmet=float(un[crit].sum()) if crit.any() else 0.0)
    if recs:
        lat = []
        for d in od:
            nxt = [x["t"] for x in recs if x["t"] >= d]
            if nxt:
                lat.append(nxt[0] - d)
        c["obs_to_replan_days"] = float(np.mean(lat)) if lat else np.nan
        ch = 0
        prev = None
        for x in recs:
            if x["m"] is not None and prev is not None and (np.abs(np.subtract(x["m"], prev["m"])).max() > 0.01 or
                                                            np.abs(np.subtract(x["sigma"], prev["sigma"])).max() > 0.01):
                ch += 1
            if x["m"] is not None:
                prev = x
        c.update(n_replans=len(recs), n_event_replans=sum(x["trigger"] == "event" for x in recs), n_changed=ch,
                 solver_fail=sum(x["solver_status"] != 0 for x in recs), kept_previous=sum(x["kept_previous"] for x in recs),
                 replan_time_mean=float(np.mean([x["t_total"] for x in recs])), replan_time_max=float(np.max([x["t_total"] for x in recs])),
                 n_scen_mean=float(np.mean([x["n_scen"] for x in recs])))
        # planned vs executed unmet over the next interval after each replan
        pv = []
        for x in recs:
            if np.isfinite(x.get("planned_unmet_next", np.nan)):
                a0 = x["t"] - t0 - 1
                pv.append((x["planned_unmet_next"], float(out["product"]["unmet"][:, x["t"]:x["t"] + 28].sum())))
        c["planned_vs_exec"] = pv
    return c


def case_strata(world, t0):
    ev = [e for e in world.sc["events"] if e.get("category") == "supply" and t0 < e["start"] <= t0 + 7 * W]
    st = sorted(e["start"] for e in ev)
    multi = any(b - a <= 30 for a, b in zip(st, st[1:]))
    sup = [(e["start"], e.get("end") or 10 ** 6) for e in world.sc["events"] if e.get("category") == "supply"
           and e["start"] <= t0 + 7 * W and (e.get("end") is None or e["end"] > t0)]
    dsurge = any(e.get("category") == "demand" and e["start"] <= t0 + 7 * W and (e.get("end") or 10 ** 6) > t0 and
                 any(s <= (e.get("end") or 10 ** 6) and e["start"] <= en for s, en in sup) for e in world.sc["events"])
    return dict(n_future_supply_events=len(ev), multi_correlated=bool(multi), demand_surge_with_supply=bool(dsurge))


def forecast_pairs(recs, lab, sid, H=30):
    """(p_raw, y, node, t) for nodes that are eligible by the planner's own diagnosis (evaluation-only labels)."""
    meta = lab["meta"]; gi = np.where(meta.scenario_id.to_numpy() == sid)[0]
    gidx = {meta.node_id.iloc[g]: g for g in gi}
    out = []
    for x in recs:
        t = x["t"]
        for n, p in (x.get("risk_raw30") or {}).items():
            if n in x["active_nodes"] or n not in gidx:
                continue
            g = gidx[n]
            y = lab["y"][H][g, t]
            if lab["eligible"][g, t] and np.isfinite(y):
                out.append((float(p), float(y), n, int(t)))
    return out


# ----------------------------------------------------------------------------------------------- one case
def job(args):
    split, i, t0, methods, var = args
    try:
        if "fc" not in _G:
            _init()
        S = _split(split); sid = f"{split}-{i:05d}"
        tb = {k: v[v.scenario_id == sid] for k, v in S["tables"].items()}
        if var.get("perturb"):
            tb = perturb_tables(tb, seed=i, drop_num=0.4, drop_alert=0.3, delay=0)
        if var.get("delay"):
            tb = perturb_tables(tb, seed=i, drop_num=0.0, drop_alert=0.0, delay=var["delay"])
        twin = network_twin(split, i)
        world = World(split, i, stress_t=t0 if var.get("stress") else None, gap_mult=var.get("gap_mult", 1.0))
        kcap = D.build(twin, t0, ({}, {}, {}, {})).links.Kcap.to_numpy()
        specs = method_specs(thresholds())
        d0 = t0 + ((HOOK_PHASE - t0) % 7)
        base_out = world.run(LogPolicy(twin, t0, W, [], kcap, recourse="none"))
        rows, extra = [], {}
        for name in methods:
            sp = specs[name]; t1 = time.time(); recs = None; plan_info = {}
            if sp["kind"] == "reactive":
                out = world.run(LogPolicy(twin, t0, W, [], kcap, recourse=sp["recourse"]))
            elif sp["kind"] == "static_p5":
                if sp["status"] == "label":                                # Phase 5 exactly (label status, data_v2 obs)
                    meta = S["lab"]["meta"]; gi = np.where(meta.scenario_id.to_numpy() == sid)[0]
                    active = [meta.node_id.iloc[g] for g in gi if S["lab"]["ongoing"][g, t0]]
                    ctx = PL.make_context(tb, t0, twin, D.observed_state("data_v2", split, sid, t0), active)
                    seed = 1000 * i + t0
                else:                                                      # observed status at the first hook day
                    st = build_state(world.observe(base_out, d0, _snap(world, twin, t0, kcap, d0)), tb, twin)
                    pdx = RO.make_pdata(st, twin, None)
                    active = diagnose(st, pdx.links, twin, _G["dur"], mode="prior")["active_nodes"]
                    active = [a for a in active if not a.startswith("REGION-")]
                    ctx = PL.make_context(tb, t0, twin, st.state_tuple(), active)
                    seed = 1000 * i + t0
                plan = PL.plan_method("sp", ctx, fc=_G["fc"], gen=_G["gen"], seed=seed)
                plan_info = dict(status=plan["info"].get("status"), runtime=plan["info"].get("runtime"), active=active,
                                 m=np.round(plan["m"], 4).tolist())
                out = world.run(PlanPolicy(twin, t0, W, m=plan["m"], sigma=plan["sigma"], recourse="rr", links=ctx["base"].links))
            else:
                cfg = ClosedLoopConfig(name=name, seed=1000 * i, **sp["cfg"])
                ov = None
                if sp.get("oracle"):
                    dm = world.demand_mult()
                    ov = lambda pdata, state, dg, _w=world, _dm=dm, _tw=twin: OR.oracle_attach(pdata, _tw, _w, dg["inactive_links"], _dm)
                r = run_closed_loop(world, twin, tb, _G["fc"], _G["gen"], _G["dur"], cfg, t0, kcap, scenario_override=ov)
                out, recs = r["out"], r["recs"]
                if name in ("M4_CL_learned", "M3_CL_historical"):
                    extra[f"forecast_{name}"] = forecast_pairs(recs, S["lab"], sid)
            m = outcome_metrics(world, out, t0, tb, recs)
            # identical trajectories before the methods can differ
            pre_same = bool(np.array_equal(out["product"]["inventory"][:, :t0], base_out["product"]["inventory"][:, :t0]))
            rows.append(dict(split=split, i=i, t=t0, method=name, var=var.get("name", "base"), wall=time.time() - t1,
                             pre_t_identical=pre_same, plan_info=plan_info,
                             recs=_slim(recs), **{k: v for k, v in m.items()}))
        return dict(ok=True, rows=rows, strata=case_strata(world, t0), extra=extra)
    except Exception as e:
        import traceback
        return dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:], split=split, i=i, t=t0)


def _snap(world, twin, t0, kcap, d0):
    pol = LogPolicy(twin, t0, W, [], kcap, recourse="none")
    world.run(pol)
    return pol.snap[d0]


def _slim(recs):
    if recs is None:
        return None
    keep = ("t", "trigger", "n_new_reports", "line_change", "state_digest", "observed_events", "diagnosis", "active_nodes",
            "inactive_links", "scen", "n_scen", "solver_status", "objective", "expected_cost", "noprep_objective", "m", "sigma",
            "prepare", "gating", "solve_time", "t_diag", "t_scen", "t_total", "kept_previous", "planned_unmet_next", "held",
            "unresolved_reports", "risk_F30")
    return [{k: x.get(k) for k in keep} for x in recs]


def run(jobs, tag, workers=2, deadline=None):
    """Checkpointed per (case, method) unit; merged per case once all units exist. Resumable under a deadline."""
    f = f"{OUT}/raw_{tag}.joblib"
    if os.path.exists(f):
        log("cached", tag); return joblib.load(f)
    pdir = f"{OUT}/parts_{tag}"; os.makedirs(pdir, exist_ok=True)
    units = [(j[0], j[1], j[2], [m], j[4]) for j in jobs for m in j[3]]
    name = lambda u: f"{pdir}/{u[0]}_{u[1]:05d}_{u[2]}_{u[4].get('name', 'base')}_{u[3][0]}.joblib"
    todo = [u for u in units if not os.path.exists(name(u))]
    if todo:
        with Pool(workers, initializer=_init) as pool:
            it = pool.imap(job, todo)
            for u in todo:
                if deadline is not None and time.time() > deadline:
                    break
                r = next(it)
                joblib.dump(r, name(u), compress=3)
                if not r["ok"]:
                    log("FAILED", u[:4], r["error"])
            pool.terminate()
    left = [u for u in units if not os.path.exists(name(u))]
    if left:
        log(tag, "partial:", len(units) - len(left), "/", len(units)); return None
    res = []
    for j in jobs:
        parts = [joblib.load(name((j[0], j[1], j[2], [m], j[4]))) for m in j[3]]
        ok = all(p["ok"] for p in parts)
        res.append(dict(ok=ok, rows=[x for p in parts if p["ok"] for x in p["rows"]], strata=next((p["strata"] for p in parts if p["ok"]), None),
                        extra={k: v for p in parts if p["ok"] for k, v in p["extra"].items()},
                        errors=[p["error"] for p in parts if not p["ok"]], split=j[0], i=j[1], t=j[2]))
    joblib.dump(res, f, compress=3)
    log(tag, "done", sum(r["ok"] for r in res), "ok,", sum(not r["ok"] for r in res), "failed")
    return res


def select(res):
    """Validation-only threshold choice: lowest mean closed-loop cost; ties -> the less aggressive gate."""
    rows = pd.DataFrame([x for r in res if r["ok"] for x in r["rows"]])
    assert (rows.split == "val").all(), "thresholds may only be selected on validation data"
    m = rows.groupby("method").total.mean()
    k = min(KAPPAS, key=lambda x: (round(m[f"V_conseq_k{x:g}"], 0), -x))
    th = min(THETAS, key=lambda x: (round(m[f"V_prob_th{x:g}"], 0), -x))
    out = dict(kappa=k, theta=th, source="validation: val networks 0-7 x t0 {180,450}; lowest mean 26-week cost",
               val_mean_cost={a: float(b) for a, b in m.items()}, selected_at=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(out, open(THR, "w"), indent=1)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dl = time.time() + float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None
    if "--pilot" in sys.argv:
        res = run([("test", i, t, MAIN, {}) for i in (31, 2) for t in (180,)], "pilot", deadline=dl)
        if res:
            for r in res:
                if not r["ok"]:
                    print(r["error"], r["trace"]); continue
                for x in r["rows"]:
                    print(f"{x['i']} {x['t']} {x['method']:28s} total {x['total']/1e6:9.3f}M short {x['shortage']/1e6:8.3f} hold {x['holding']/1e6:6.3f} "
                          f"surge {x['surge']/1e6:6.3f} crit_fill {x['critical_fill_rate']:.4f} replans {x.get('n_replans', '-')} wall {x['wall']:.0f}s pre_same {x['pre_t_identical']}")
        sys.exit(0)
    stage = sys.argv[sys.argv.index("--stage") + 1]
    if stage == "select":
        res = run([("val", i, t, SELECT, {}) for i in range(8) for t in DAYS], "select", deadline=dl)
        if res is not None:
            print(select(res))
        sys.exit(0)
    assert os.path.exists(THR), "run --stage select first (thresholds must come from validation)"
    main = run([("test", i, t, MAIN, {}) for i in range(30) for t in DAYS], "main", deadline=dl)
    if main is None:
        sys.exit(0)
    ood = run([(sp, i, t, OOD, {"name": sp}) for sp in ("test_ood_severe", "test_ood_noise") for i in range(6) for t in DAYS],
              "ood", deadline=dl)
    if ood is None:
        sys.exit(0)
    abl = run([("test", i, t, ABL, {}) for i in range(6) for t in DAYS], "ablations", deadline=dl)
    if abl is None:
        sys.exit(0)
    var = run([("test", i, t, VAR_METHODS, dict(v, name=k)) for k, v in VARIANTS.items() for i in range(4) for t in DAYS],
              "variants", deadline=dl)
    if var is None:
        sys.exit(0)
    log("all done")
