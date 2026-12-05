"""
Phase 5 experiments: plan with every method from OBSERVABLE information, execute each plan in the TRUE world
(and in the severity-stressed true world) with the unchanged v1 simulator, and record window costs.

    python experiments/v2_p5_experiments.py --pilot        # 6 test network-days, all methods
    python experiments/v2_p5_experiments.py                # main (test), OOD, ablations -> results/v2/phase5/raw_*.joblib
"""
import os
import sys
import time
from multiprocessing import Pool

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.labels import build_node_labels  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.forecast.scenarios import ScenarioGenerator  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402
from mapsc.prescribe import evaluation as EV  # noqa: E402
from mapsc.prescribe import oracle as OR  # noqa: E402   (evaluation script: the only legitimate oracle importer)
from mapsc.prescribe import planner as PL  # noqa: E402
from mapsc.prescribe.policies import PlanPolicy  # noqa: E402

OUT = "results/v2/phase5"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

# method name -> planner kwargs
MAIN = {
    "M0_reactive_default": dict(method="reactive_default"),
    "M1_reactive_fast_recourse": dict(method="reactive_rr"),
    "M2_paper_greedy_recourse": dict(method="paper_greedy"),
    "M3_greedy_proactive": dict(method="greedy_proactive"),
    "M4_deterministic_EV": dict(method="deterministic"),
    "M5_SP_historical_risk": dict(method="sp", probability_mode="historical"),
    "M6_SP_learned_risk": dict(method="sp"),
    "M7_SP_learned_CVaR90": dict(method="sp", lam=0.5, alpha=0.90),
    "M8_SP_learned_CVaR95": dict(method="sp", lam=0.5, alpha=0.95),
    "S_learned_scale0.7": dict(method="sp", probability_mode="scale_0.7"),
    "S_learned_scale1.5": dict(method="sp", probability_mode="scale_1.5"),
    "S_learned_severe": dict(method="sp", probability_mode="severe"),
    "S_learned_noisy": dict(method="sp", probability_mode="noisy"),
    "S_learned_severity_stress": dict(method="sp", severity_stress=True),
    "S_learned_CVaR90_severity_stress": dict(method="sp", severity_stress=True, lam=0.5, alpha=0.90),
    "S_historical_CVaR90": dict(method="sp", probability_mode="historical", lam=0.5, alpha=0.90),
    "ORACLE": dict(method="oracle"),
}
OOD_METHODS = ["M0_reactive_default", "M1_reactive_fast_recourse", "M2_paper_greedy_recourse", "M4_deterministic_EV",
               "M5_SP_historical_risk", "M6_SP_learned_risk", "M7_SP_learned_CVaR90", "S_learned_severe", "S_learned_noisy",
               "S_learned_severity_stress", "ORACLE"]
ABLATIONS = {
    "A_full": dict(method="sp"),
    "A_stock_only": dict(method="sp", first_stage=("stock",)),
    "A_shift_only": dict(method="sp", first_stage=("shift",)),
    "A_no_recourse": dict(method="sp", _recourse="none"),
    "A_no_correlation": dict(method="sp", correlation=False),
    "A_K25": dict(method="sp", max_scen=25),
    "A_K50": dict(method="sp", max_scen=50),
    "A_detect1w": dict(method="sp", detect_weeks=1),
    "A_detect5w": dict(method="sp", detect_weeks=5),
    "A_holding_x2": dict(method="sp", cost_mult=dict(holding=2.0)),
    "A_penalty_x0.5": dict(method="sp", cost_mult=dict(penalty=0.5)),
    "A_n100_draws": dict(method="sp", n=100),
    "A_n400_draws": dict(method="sp", n=400),
}
_G = {}


def _init():
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["gen"] = ScenarioGenerator.load("results/v2/phase4/generator")


def _split(split):
    if split not in _G:
        _G[split] = dict(tables=load_tables("data_v2", split), lab=build_node_labels("data_v2", split))
    return _G[split]


def feasibility(plan, ctx):
    L = ctx["base"].links
    out = {}
    if plan["sigma"] is not None:
        s = np.asarray(plan["sigma"]); prod = L["product"].to_numpy()
        sums = np.bincount(prod, weights=s, minlength=len(ctx["base"].products))
        out["sigma_sum_err"] = float(np.abs(sums - 1).max())
        held, down = L.held.to_numpy(), L.down.to_numpy()
        # a hold / down restriction binds only where the product keeps an active, unheld alternative (else the
        # admissibility repair in milp.solve lets the remaining supplier absorb the volume)
        alt = np.array([(~down & ~held & (prod == p)).any() for p in prod])
        out["sigma_hold_violation"] = float(np.maximum(0, s - L.share0.to_numpy())[held & alt].max()) if (held & alt).any() else 0.0
        dn = down & ~np.array([down[prod == p].all() for p in prod])
        out["sigma_down_violation"] = float(s[dn].max()) if dn.any() else 0.0
        out["sigma_range_ok"] = bool((s >= -1e-9).all() and (s <= 1 + 1e-9).all())
    st = plan["info"].get("status")
    if st is not None:
        out["solver_ok"] = bool(st == 0)
    if plan["m"] is not None:
        m = np.asarray(plan["m"]); out["m_range_ok"] = bool((m >= 1 - 1e-9).all() and (m <= D.M_LEVELS[-1] * 1.0001 + 1e-9).all())
    return out


def job(args):
    split, i, t, methods = args
    try:
        if "fc" not in _G:
            _init()
        S = _split(split)
        sid = f"{split}-{i:05d}"
        tb = {k: v[v.scenario_id == sid] for k, v in S["tables"].items()}
        meta = S["lab"]["meta"]; gi = np.where(meta.scenario_id.to_numpy() == sid)[0]
        active = [meta.node_id.iloc[g] for g in gi if S["lab"]["ongoing"][g, t]]
        twin = network_twin(split, i)
        ctx = PL.make_context(tb, t, twin, D.observed_state("data_v2", split, sid, t), active)
        sc2 = EV.truth_world(split, i); sc2s = EV.stress_world(sc2, t)
        rows = []
        for name in methods:
            kw = dict((MAIN | ABLATIONS)[name])
            rec = kw.pop("_recourse", None)
            if kw["method"] == "oracle":                                          # evaluation-only: true future as one scenario
                pd_ = OR.oracle_pdata(PL.with_scenarios(ctx, PL.scenarios(ctx, _G["fc"], _G["gen"])), twin, split, i, t, sc2)
                plan = PL.plan_method("sp", ctx, pdata=pd_)
            else:
                plan = PL.plan_method(fc=_G["fc"], gen=_G["gen"], ctx=ctx, seed=1000 * i + t, **kw)
            if rec:
                plan["recourse"] = rec
            res = {}
            for wname, world in (("truth", sc2), ("stress", sc2s)):
                pol = \
                    PlanPolicy(twin, t, D.W, m=plan["m"], sigma=plan["sigma"], recourse=plan["recourse"], links=ctx["base"].links)
                res[wname] = EV.window_cost(world, EV.run(world, pol), t, D.W)
            rows.append(dict(split=split, i=i, t=t, method=name, m=None if plan["m"] is None else np.round(plan["m"], 4).tolist(),
                             sigma=None if plan["sigma"] is None else np.round(plan["sigma"], 4).tolist(), recourse=plan["recourse"],
                             info={k: v for k, v in plan["info"].items() if k != "plan_scen_costs"}, plan_scen_costs=plan["info"].get("plan_scen_costs"),
                             feas=feasibility(plan, ctx), **{f"{w}_{k}": v for w, d in res.items() for k, v in d.items()}))
        return dict(ok=True, rows=rows, n_products=len(ctx["base"].products), n_links=len(ctx["base"].links), held=sorted(ctx["held"]), active=active)
    except Exception as e:
        import traceback
        return dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:], split=split, i=i, t=t)


def run(jobs, tag, workers=2, deadline=None):
    """Checkpointed: each case is saved under parts_{tag}/ as it finishes; the merged raw file is written once all
    cases exist. With a deadline (unix time) no new batch starts after it, so the run can be resumed in chunks."""
    f = f"{OUT}/raw_{tag}.joblib"
    if os.path.exists(f):
        log("cached", tag); return joblib.load(f)
    pdir = f"{OUT}/parts_{tag}"; os.makedirs(pdir, exist_ok=True)
    name = lambda j: f"{pdir}/{j[0]}_{j[1]:05d}_{j[2]}.joblib"
    todo = [j for j in jobs if not os.path.exists(name(j))]
    if todo:
        with Pool(workers, initializer=_init) as pool:
            for b in range(0, len(todo), workers):
                if deadline is not None and time.time() > deadline:
                    break
                batch = todo[b:b + workers]
                for j, r in zip(batch, pool.map(job, batch)):
                    joblib.dump(r, name(j), compress=3)
    left = [j for j in jobs if not os.path.exists(name(j))]
    if left:
        log(tag, "partial:", len(jobs) - len(left), "/", len(jobs)); return None
    res = [joblib.load(name(j)) for j in jobs]
    joblib.dump(res, f, compress=3)
    log(tag, "done", sum(r["ok"] for r in res), "ok,", sum(not r["ok"] for r in res), "failed")
    return res


if __name__ == "__main__":
    DAYS = (180, 450)
    if "--pilot" in sys.argv:
        res = run([("test", i, t, list(MAIN)) for i in (0, 1, 2) for t in DAYS], "pilot")
        for r in res:
            if not r["ok"]:
                print(r["error"], r["trace"]); continue
            print(r["rows"][0]["split"], r["rows"][0]["i"], r["rows"][0]["t"], "P", r["n_products"], "L", r["n_links"], "active", r["active"], "held", r["held"])
            for x in r["rows"]:
                print(f"   {x['method']:34s} truth {x['truth_total']:12.0f} (short {x['truth_shortage']:11.0f} hold {x['truth_holding']:9.0f} prem {x['truth_premium']:9.0f} surge {x['truth_surge']:8.0f}) "
                      f"critfill {x['truth_critical_fill_rate']:.4f} | stress {x['stress_total']:12.0f} | {x['info'].get('solver', '')}{x['info'].get('status', '')} "
                      f"{x['info'].get('solve_time', x['info'].get('runtime', 0)):.1f}s m {x['m']}")
        sys.exit(0)
    dl = None
    if "--budget" in sys.argv:
        dl = time.time() + float(sys.argv[sys.argv.index("--budget") + 1])
    main = run([("test", i, t, list(MAIN)) for i in range(100) for t in DAYS], "main", deadline=dl)
    if main is None:
        sys.exit(0)
    ood = run([(sp, i, t, OOD_METHODS) for sp in ("test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal")
               for i in range(30) for t in DAYS], "ood", deadline=dl)
    if ood is None:
        sys.exit(0)
    abl = run([("test", i, t, list(ABLATIONS)) for i in range(20) for t in DAYS], "ablations", deadline=dl)
    if abl is None:
        sys.exit(0)
    log("all done")
