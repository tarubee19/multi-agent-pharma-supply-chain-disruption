"""Recovery experiments on val (spec §9, §18).

    python experiments/bench_recovery.py --stage gap     # single decision, val 30-129 x t0 {180,450}, input decomposition
    python experiments/bench_recovery.py --stage tune    # (s,S) parameters on val 130-149
    python experiments/bench_recovery.py --stage closed  # 26-week closed loop, val 30-59 x t0 {180,450}, all policies
Output: results/benchmark/recovery_gap_rows.json, recovery_ss_tuning.json, recovery_closed_rows.csv
Existing files in results/v7r are not touched.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2 import recovery_lp as RL  # noqa: E402
from mapsc.agents_v2.confirmation import ConfirmationAgent  # noqa: E402
from mapsc.agents_v2.messages import MessageMeta  # noqa: E402
from mapsc.agents_v2.recovery_agent import _branches  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy, schedule  # noqa: E402
from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import recovery as R  # noqa: E402
from mapsc.closedloop import reopt as RO  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel, diagnose  # noqa: E402
from mapsc.closedloop.engine import HOOK_PHASE  # noqa: E402
from mapsc.closedloop.state import build_state  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402

W_EVAL, W_PLAN = 8, 12
T0S = (180, 450)
SS_GRID = [dict(s=s, S=S, kappa=k) for s, S, k in itertools.product((0.9, 1.1), (1.5, 3.0), (1.5, 3.0))]
GAP_VARIANTS = ("realistic", "true_demand", "true_loss", "true_duration", "true_events", "true_all")
_G = {}


def _init():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    _G["T"] = D.tables(D.SPLIT)
    _G["fc"] = RiskForecaster.load(os.path.join(D.ROOT, "results/v2/models/selected"))
    _G["dur"] = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train/events.parquet")))


def _net(i):
    return D.subset(_G["T"], [D.sid(D.SPLIT, i)]), network_twin(D.SPLIT, i), World(D.SPLIT, i)


class _Ctx:
    def __init__(self, t, tables, twin, obs):
        self.t, self.tables, self.twin, self.obs, self._m = t, tables, twin, obs, []

    def meta(self, *a, **k):
        return MessageMeta(msg_id=f"m{len(self._m)}", run_id="gap", cycle=self.t, producer="confirmation",
                           available_at=k.get("available_at", self.t))

    def put(self, m):
        self._m.append(m)

    def get(self, i):
        return None


# ------------------------------------------------------------------------------------------------ gap diagnosis
def gap_job(case):
    """One decision at the first confirmed disruption; plans differ only in which inputs are replaced by truth."""
    i, t0 = case
    tb, twin, world = _net(i)
    dur = _G["dur"]
    nP = len(twin["products"])
    d0 = t0 + ((HOOK_PHASE - t0) % 7)
    pol0 = RecoveryPolicy(twin, t0, 26, [])
    base = world.run(pol0)
    t = conf = None
    for k in range(26 - W_EVAL):
        tt = d0 + 7 * k
        msgs = ConfirmationAgent(_Ctx(tt, tb, twin, world.observe(base, tt, pol0.snap[tt]))).run()
        if msgs:
            t, conf = tt, msgs
            break
    if t is None:
        return dict(i=i, t0=t0, case=False)
    st = build_state(world.observe(base, t, pol0.snap[t]), tb, twin)
    nodes = {m.node for m in conf}
    st.events = [e for e in st.events if e["node"] in nodes]
    pdx = RO.make_pdata(st, twin, None, W=W_PLAN)
    dg = diagnose(st, pdx.links, twin, dur, mode="piml")
    true_ev = [e for e in world.sc["events"] if e.get("category") == "supply"]
    true_dem = base["product"]["demand"][:, t:t + 7 * W_PLAN]
    true_dem = np.pad(true_dem, ((0, 0), (0, 7 * W_PLAN - true_dem.shape[1])), mode="edge").reshape(nP, W_PLAN, 7).sum(2)

    def truth_for(node):
        cand = [e for e in true_ev if e.get("node") == node and e["start"] <= t and (e.get("end") is None or e["end"] > t)]
        return cand[-1] if cand else None

    def with_truth(what):
        events = [dict(e) for e in dg["events"]]
        for d in events:
            e = truth_for(d["node"])
            if e is None:
                continue
            if what == "loss":
                if "floor" in e:
                    d["est_loss"] = float(1 - e["floor"])
                elif "loss" in e:
                    d["est_loss"] = float(e["loss"])
            else:
                end = e.get("end")
                res = 7.0 * W_PLAN if end is None else float(end - t)
                d["residual_q"] = [res] * len(d["residual_q"])
        return _branches(events, dur, t)

    crit = np.array([p["critical"] for p in twin["products"]])
    row = dict(i=i, t0=t0, case=True, t=t, confirmed=sorted(nodes), basis=sorted({m.basis for m in conf}),
               n_products=nP, matched_true_events=int(sum(truth_for(n) is not None for n in nodes)))
    none_u = base["product"]["unmet"][:, t:t + 7 * W_EVAL]
    row["none_exec8"], row["none_exec8_crit"] = float(none_u.sum()), float(none_u[crit].sum())
    row["none_cost8"] = R.outcome(world, base, twin, t, W_EVAL)["economic_cost"]
    for v in GAP_VARIANTS:
        sets, wts, dem = dg["branches"], dg["branch_w"], None
        w_na = max(1, int(np.ceil((dg["res_min"] or 7 * W_PLAN) / 7)))
        if v == "true_demand":
            dem = true_dem
        elif v in ("true_loss", "true_duration"):
            sets, wts = with_truth(v.split("_")[1])
        elif v in ("true_events", "true_all"):
            sets, wts, w_na = [true_ev], [1.0], 1
            dem = true_dem if v == "true_all" else None
        rp = RL.plan(pdx, twin, st, sets, wts, dg["inactive_links"], w_na=w_na, demand=dem)
        row[f"{v}_status"] = int(rp.status)
        if not rp.ok:
            continue
        sh, m = schedule(rp, (pdx.links["product"].to_numpy(), pdx.links.share0.to_numpy()), RL.scope_products(pdx, nodes))
        o = world.run(RecoveryPolicy(twin, t0, 26, [dict(kind="recovery", day=t, shares=sh, m=m)]))
        plan_u = rp.expected("unmet")[:, :W_EVAL]
        exec_u = o["product"]["unmet"][:, t:t + 7 * W_EVAL]
        weeks = exec_u.shape[1] // 7
        exec_w = exec_u[:, :7 * weeks].reshape(nP, weeks, 7).sum(2)
        scope = np.isin(pdx.links["product"].to_numpy(), RL.scope_products(pdx, nodes))
        sl = slice(t, t + 7 * W_EVAL)
        row.update({f"{v}_plan8": float(plan_u.sum()), f"{v}_exec8": float(exec_u.sum()),
                    f"{v}_plan8_crit": float(plan_u[crit].sum()), f"{v}_exec8_crit": float(exec_u[crit].sum()),
                    f"{v}_plan_weekly": [float(x) for x in plan_u.sum(0)], f"{v}_exec_weekly": [float(x) for x in exec_w.sum(0)],
                    f"{v}_plan_orders8": float(rp.expected("orders")[scope, :W_EVAL].sum()),
                    f"{v}_exec_orders8": float(o["link"]["orders"][scope, sl].sum()),
                    f"{v}_plan_ship8": float(rp.expected("ship")[scope, :W_EVAL].sum()),
                    f"{v}_exec_receipts8": float(o["link"]["receipts"][scope, sl].sum()),
                    f"{v}_cost8": R.outcome(world, o, twin, t, W_EVAL)["economic_cost"]})
    return row


# ------------------------------------------------------------------------------------------------ closed loop
def closed_job(job):
    i, t0, policy, params = job
    tb, twin, world = _net(i)
    t1 = time.time()
    out, runner = R.run_policy(policy, world, twin, tb, _G["fc"], _G["dur"], t0, i, ss_params=params)
    row = dict(i=i, t0=t0, policy=policy, **R.outcome(world, out, twin, t0), runtime_s=time.time() - t1)
    row.update(executed=0, safety_rejected=0, compliance_rejected=0, solver_failed=0, violations=0,
               safety_failures="", recommendations_completed=0)
    if runner is not None:
        failures = {}
        for c in runner.trace:
            path = c.get("path_b", [])
            row["executed"] += int(bool(c.get("executed")))
            # counted from the graph path, which every runner records
            row["safety_rejected"] += int("safety" in path and "execute" not in path)
            row["compliance_rejected"] += int("compliance" in path and "safety" not in path)
            row["solver_failed"] += int(bool(c.get("flags", {}).get("solver_failed")))
            row["violations"] += int(c.get("violations", 0))
        for m in runner.ctx.messages.values():
            if type(m).__name__ == "SafetyResult" and not m.approved:
                for f in m.failures:
                    failures[f.split(":")[0]] = failures.get(f.split(":")[0], 0) + 1
        row["safety_failures"] = json.dumps(failures)
        if policy.startswith("mapsc_prep_"):
            row["recommendations_completed"] = int(runner.prep.ledger.counts().get("completed", 0))
    if params is not None:
        row.update({f"{'ss' if policy == 'sS_dual' else 'buffer'}_{k}": v for k, v in params.items()})
    return row


def run_pool(fn, jobs, workers, label):
    t0, rows = time.time(), []
    with Pool(workers, initializer=_init) as pool:
        for n, r in enumerate(pool.imap_unordered(fn, jobs), 1):
            rows.append(r)
            if n % (1 if label == "gate" else 20) == 0 or n == len(jobs):
                print(time.strftime("%H:%M:%S"), label, f"{n}/{len(jobs)}", round(time.time() - t0), flush=True)
    return rows


def run_resumable(jobs, workers, budget, store):
    """Append each finished run to `store`; skip runs already there. -> all rows, or None while some are pending."""
    done = {}
    if os.path.exists(store):
        with open(store) as f:
            for line in f:
                r = json.loads(line)
                done[(r["i"], r["t0"], r["policy"])] = r
    todo = [j for j in jobs if j[:3] not in done]
    start, running = time.time(), []
    if todo:
        with Pool(workers, initializer=_init) as pool, open(store, "a") as f:
            while todo or running:
                while todo and len(running) < workers and not (budget and time.time() - start > budget):
                    running.append(pool.apply_async(closed_job, (todo.pop(0),)))
                if not running:
                    break
                time.sleep(1)
                for h in [h for h in running if h.ready()]:
                    running.remove(h)
                    r = h.get()
                    done[(r["i"], r["t0"], r["policy"])] = r
                    f.write(json.dumps(r, default=float) + "\n")
                    f.flush()
    print(time.strftime("%H:%M:%S"), f"closed {sum(j[:3] in done for j in jobs)}/{len(jobs)}", flush=True)
    return [done[j[:3]] for j in jobs] if all(j[:3] in done for j in jobs) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gap", "tune", "closed", "gate"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n", type=int, default=0, help="limit number of networks (smoke runs)")
    ap.add_argument("--budget", type=int, default=0, help="closed: stop starting runs after this many seconds (resumable)")
    a = ap.parse_args()
    os.makedirs(D.OUT, exist_ok=True)
    if a.stage == "gap":
        cases = [(i, t0) for i in range(30, 30 + (a.n or 100)) for t0 in T0S]
        rows = sorted(run_pool(gap_job, cases, a.workers, "gap"), key=lambda r: (r["i"], r["t0"]))
        json.dump(rows, open(os.path.join(D.OUT, "recovery_gap_rows.json"), "w"), default=float)
    elif a.stage == "tune":
        jobs = [(i, t0, "sS_dual", p) for p in SS_GRID for i in range(130, 130 + (a.n or 20)) for t0 in T0S]
        rows = pd.DataFrame(run_pool(closed_job, jobs, a.workers, "tune"))
        g = rows.groupby(["ss_s", "ss_S", "ss_kappa"])[["unmet_critical", "unmet_total", "economic_cost"]].sum()
        best = g.sort_values(["unmet_critical", "unmet_total", "economic_cost"]).index[0]
        json.dump(dict(selected=dict(s=best[0], S=best[1], kappa=best[2]), networks="val 130-149",
                       rule="baseline tuning: fewest critical, then total unmet units, then cost",
                       grid=g.reset_index().to_dict("records")),
                  open(os.path.join(D.OUT, "recovery_ss_tuning.json"), "w"), indent=1)
    elif a.stage == "gate":                      # Experiment 8 only: gate decisions of the frozen reactive workflow
        jobs = [(i, 180, "recovery_lp", None) for i in range(30, 30 + (a.n or 15))]
        rows = pd.DataFrame(run_pool(closed_job, jobs, a.workers, "gate"))
        rows.sort_values("i").to_csv(os.path.join(D.OUT, "recovery_gate_rows.csv"), index=False)
    else:
        params = json.load(open(os.path.join(D.OUT, "recovery_ss_tuning.json")))["selected"]
        jobs = [(i, t0, p, params if p == "sS_dual" else None)
                for i in range(30, 30 + (a.n or 30)) for t0 in T0S for p in R.POLICIES]
        rows = run_resumable(jobs, a.workers, a.budget, os.path.join(D.CACHE, "closed_rows.jsonl"))
        if rows is None:
            return
        rows = pd.DataFrame(rows)
        rows.sort_values(["i", "t0", "policy"]).to_csv(os.path.join(D.OUT, "recovery_closed_rows.csv"), index=False)


if __name__ == "__main__":
    main()
