"""
Phase 7R - plan-vs-execution consistency of recovery decisions (docs/v2/PHASE7R_DESIGN.md §5-6).

Cases: networks 0..N-1 of a split x t0 in {180, 450}; the decision day is the first weekly hook day in the 26-week
window with an observable CONFIRMED disruption (ConfirmationAgent rules on the default-buyer observations).
For each case, with identical worlds and the same confirmed events:

  old_*  Phase 5 LP (milp.solve, unchanged) on the Phase 6 state with the confirmed-event diagnosis branches, executed as
         in Phases 6/7: first stage (m, sigma) through LogPolicy, rule RR between decisions.
  new_*  Phase 7R recovery LP (corrections C1-C6), executed week by week through RecoveryPolicy (two levers only).
  *_diag        realistic inputs: Phase 6 diagnosis (PIML current loss, KM residual-duration branches), forecast demand
  *_observed    (new only) realistic, current loss = observed receipt shortfall once visible (validation-selected option)
  *_controlled  evaluation-only: the planner is given the TRUE supply events and TRUE demand of the world, which isolates
                model / execution fidelity from estimation error. Never available to the system.
  none          default buyer, no decision (reference)

Metrics over the 8 weeks after the decision: planned vs executed unmet units (4 and 8 weeks), absolute and relative
error, executed cost (Phase 5 window_cost over 8 weeks), critical unmet. Outputs results/v7r/gap/{split}_rows.json.

    python experiments/v7r_gap.py --split val --n 30      # selection of the loss source (validation only)
    python experiments/v7r_gap.py --split test --n 30     # development test set (networks 0-29; see report §7)
    python experiments/v7r_gap.py --split test --start 30 --n 30 --tag fresh   # networks 30-59, never used in Phase 7R
                                                                               # development -> results/v7r/gap/test_fresh_rows.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2 import recovery_lp as RL  # noqa: E402
from mapsc.agents_v2.config import V7RConfig  # noqa: E402
from mapsc.agents_v2.confirmation import ConfirmationAgent  # noqa: E402
from mapsc.agents_v2.recovery_agent import _branches  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy, schedule  # noqa: E402
from mapsc.closedloop import reopt as RO  # noqa: E402
from mapsc.closedloop import scenarios as SC  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel, diagnose  # noqa: E402
from mapsc.closedloop.engine import HOOK_PHASE  # noqa: E402
from mapsc.closedloop.execution import LogPolicy  # noqa: E402
from mapsc.closedloop.state import build_state  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402

W = 8          # evaluation window (weeks)
WP = 12        # planning horizon (weeks); only the first W weeks are evaluated
_G = {}


def _init(split):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    _G["T"] = load_tables("data_v2", split)
    _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))
    _G["split"] = split


class _Ctx:
    def __init__(self, t, tables, twin, obs):
        self.t, self.tables, self.twin, self.obs, self._m = t, tables, twin, obs, []

    def meta(self, *a, **k):
        from mapsc.agents_v2.messages import MessageMeta
        return MessageMeta(msg_id=f"m{len(self._m)}", run_id="gap", cycle=self.t, producer="confirmation",
                           available_at=k.get("available_at", self.t))

    def put(self, m):
        self._m.append(m)

    def get(self, i):
        return None


def none_res():
    return types.SimpleNamespace(scenarios=pd.DataFrame(dict(scenario_id=["S_NONE"], weight=[1.0], is_no_disruption=[True])),
                                 events=pd.DataFrame())


def job(args):
    i, t0 = args
    split = _G["split"]
    sid = f"{split}-{i:05d}"
    tb = {k: v[v.scenario_id == sid] for k, v in _G["T"].items()}
    twin = network_twin(split, i); world = World(split, i); dur = _G["dur"]
    nP = len(twin["products"])
    kcap = D.build(twin, t0, ({}, {}, {}, {})).links.Kcap.to_numpy()
    d0 = t0 + ((HOOK_PHASE - t0) % 7)
    pol0 = RecoveryPolicy(twin, t0, 26, []); base = world.run(pol0)
    t = conf = None
    for k in range(26 - W):
        tt = d0 + 7 * k
        obs = world.observe(base, tt, pol0.snap[tt])
        msgs = ConfirmationAgent(_Ctx(tt, tb, twin, obs)).run()
        if msgs:
            t, conf = tt, msgs
            break
    if t is None:
        return dict(i=i, t0=t0, case=False)
    obs = world.observe(base, t, pol0.snap[t]); st = build_state(obs, tb, twin)
    nodes = {m.node for m in conf}
    st.events = [e for e in st.events if e["node"] in nodes]
    pdx = RO.make_pdata(st, twin, None, W=WP)
    dg = diagnose(st, pdx.links, twin, dur, mode="piml")
    true_dem = base["product"]["demand"][:, t:t + 7 * WP].reshape(nP, WP, 7).sum(2)
    true_ev = [e for e in world.sc["events"] if e.get("category") == "supply"]
    crit = np.array([p["critical"] for p in twin["products"]])
    wk = lambda o: o["product"]["unmet"][:, t:t + 7 * W].reshape(nP, W, 7).sum(2)
    row = dict(i=i, t0=t0, case=True, t=t, confirmed=sorted(nodes), basis=sorted({m.basis for m in conf}),
               demand8=float(true_dem.sum()), n_products=nP)
    out = {}
    out["none"] = (None, base)
    # ---------- old: Phase 5 LP with confirmed-event branches (and controlled: true events + true demand)
    for tag in ("old_diag", "old_controlled"):
        p = RO.make_pdata(st, twin, None, W=WP)
        if tag == "old_controlled":
            p.demand = true_dem
            p2, _ = SC.attach(p, twin, none_res(), dict(branches=[true_ev], branch_w=[1.0], res_min=None, inactive_links=dg["inactive_links"]), seed=0)
        else:
            p2, _ = SC.attach(p, twin, none_res(), dg, seed=0)
        r = RO.solve(p2)
        pu = np.einsum("s,spw->pw", p2.weights, r.sol["u"])[:, :W] if r.status == 0 else np.full((nP, W), np.nan)
        o = world.run(LogPolicy(twin, t0, 26, [dict(day=t, m=r.m, sigma=r.sigma, held=p2.links.held.to_numpy())], kcap))
        out[tag] = (pu, o)
    # ---------- new: recovery LP + week-by-week execution
    variants = {"new_diag": ("piml", False), "new_observed": ("observed", False), "new_controlled": (None, True)}
    fg = {m["node_id"]: m["fg_days"] for m in twin["manufacturers"]}
    for tag, (ls, ctrl) in variants.items():
        if ctrl:
            sets, wts, dem, w_na = [true_ev], [1.0], true_dem, 1
        else:
            g = {**dg, "events": [dict(e) for e in dg["events"]]}
            if ls == "observed":
                for d in g["events"]:
                    vis = max([fg.get(pdx.links.mfr.iat[l], 0) + pdx.links.transit.iat[l] for l in d["links"]] + [0]) + 14
                    if d["elapsed"] >= vis and d["type"] != "discontinuation":
                        d["est_loss"] = float(d["observed_loss"])
                g["branches"], g["branch_w"] = _branches(g["events"], dur, t)
            sets, wts, dem = g["branches"], g["branch_w"], None
            w_na = max(1, int(np.ceil((g["res_min"] or 7 * WP) / 7)))
        rp = RL.plan(pdx, twin, st, sets, wts, dg["inactive_links"], w_na=w_na, demand=dem)
        row[f"{tag}_objective"] = float(rp.objective)
        sh, m = schedule(rp, (pdx.links["product"].to_numpy(), pdx.links.share0.to_numpy()), RL.scope_products(pdx, nodes))
        o = world.run(RecoveryPolicy(twin, t0, 26, [dict(kind="recovery", day=t, shares=sh, m=m)]))
        out[tag] = (rp.expected("unmet")[:, :W] if rp.ok else np.full((nP, W), np.nan), o)
        row[f"{tag}_status"] = int(rp.status); row[f"{tag}_runtime"] = float(rp.runtime)
    for tag, (pu, o) in out.items():
        eu = wk(o)
        row[f"{tag}_exec4"] = float(eu[:, :4].sum()); row[f"{tag}_exec8"] = float(eu.sum())
        row[f"{tag}_exec8_crit"] = float(eu[crit].sum())
        wc = world.window_cost(o, t - 1, W)
        row[f"{tag}_cost8"] = float(wc["total"]); row[f"{tag}_crit_unmet8"] = float(wc["unmet_critical"])
        if pu is not None:
            row[f"{tag}_plan4"] = float(np.nansum(pu[:, :4])); row[f"{tag}_plan8"] = float(np.nansum(pu))
            row[f"{tag}_plan_weekly"] = [float(x) for x in np.nansum(pu, 0)]
            row[f"{tag}_exec_weekly"] = [float(x) for x in eu.sum(0)]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=30); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs("results/v7r/gap", exist_ok=True)
    cases = [(i, t0) for i in range(a.start, a.start + a.n) for t0 in (180, 450)]
    t1 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.split,)) as pool:
        rows = []
        for r in pool.imap_unordered(job, cases):
            rows.append(r)
            print(time.strftime("%H:%M:%S"), r["i"], r["t0"], r.get("t"), r.get("confirmed"), {k: round(v) for k, v in r.items()
                  if isinstance(v, float) and (k.endswith("plan8") or k.endswith("exec8"))}, flush=True)
    name = f"{a.split}_{a.tag}" if a.tag else a.split
    json.dump(rows, open(f"results/v7r/gap/{name}_rows.json", "w"), indent=1, default=float)
    print("done", round(time.time() - t1), "s")


if __name__ == "__main__":
    main()
