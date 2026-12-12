"""Record what frozen Phase 7R produces on val, week by week, for the detection comparison (arms M1-M3).

Runs the UNCHANGED proactive graph (human policy "none") on the default-buyer world, plus ConfirmationAgent, and stores
per cycle: Phase 3 F30, round-1 and final corroboration counts, evidence items and confirmations.

    python experiments/bench_evidence.py --start 0 --n 40
    python experiments/bench_evidence.py --start 200 --n 100
Output: cache/benchmark/evidence/val-XXXXX.joblib (one file per network; existing files are kept).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2.config import V7RConfig  # noqa: E402
from mapsc.agents_v2.graph_v7r import V7RRunner  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy  # noqa: E402
from mapsc.agents_v2.specialists import aggregate  # noqa: E402
from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.prescribe import data as PD  # noqa: E402

DIR = os.path.join(D.CACHE, "evidence")
FIRST_DAY = 121                                    # first weekly hook day that can fall in an eligible event window
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    _G["T"] = D.tables(D.SPLIT)
    _G["fc"] = RiskForecaster.load(os.path.join(D.ROOT, "results/v2/models/selected"))
    _G["dur"] = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train/events.parquet")))


def job(i):
    s = D.sid(D.SPLIT, i)
    path = os.path.join(DIR, f"{s}.joblib")
    if os.path.exists(path):
        return s, 0.0
    t0 = time.time()
    tb = D.subset(_G["T"], [s])
    world = World(D.SPLIT, i)
    run = V7RRunner(world, network_twin(D.SPLIT, i), tb, _G["fc"], _G["dur"], cfg=V7RConfig(), network_index=i)
    ctx = run.ctx
    ctx.t0 = ctx.t0_hook = FIRST_DAY
    pol = RecoveryPolicy(run.ctx.twin, FIRST_DAY, 87, [])          # no entries: default buyer; records hook snapshots
    base = world.run(pol)
    cycles = []
    for t in (int(x) for x in D.HOOKS if x >= FIRST_DAY):
        ctx.new_cycle(t, world.observe(base, t, pol.snap[t]))
        ctx.state_held = sorted(PD.regulatory_holds(ctx.tables, t))
        a = run.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": ctx.cfg.recursion_limit})
        run.confirmation.run()
        confirmed = [(m.node, m.basis, m.meta.msg_id) for m in run.confirmation.active()]
        findings = [ctx.get(x) for x in a["findings"]]
        est, summ = ctx.get(ctx.risk_msg), ctx.get(a["summary"])
        r1 = aggregate([f for f in findings if f.round == 1], list(summ.nodes), 1, ctx.cfg)[0]
        evidence = {}
        for f in findings:
            if f.status != "ok":
                continue
            for n, nf in f.nodes.items():
                for e in nf.get("evidence", []):
                    evidence.setdefault(n, []).append(dict(e, specialist=f.specialist, round=f.round))
        cycles.append(dict(t=t,
                           p30={n: float(est.probs[n][30]) for n in est.probs},
                           ncorr_r1={n: int(r1[n]["n_corroborating"]) for n in r1},
                           ncorr={n: int(summ.nodes[n]["n_corroborating"]) for n in summ.nodes},
                           evidence=evidence, confirmed=confirmed))
    os.makedirs(DIR, exist_ok=True)
    joblib.dump(cycles, path + ".tmp", compress=3)
    os.replace(path + ".tmp", path)
    return s, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    ids = list(range(a.start, a.start + a.n))
    if a.workers == 1:
        _init()
        it = map(job, ids)
    else:
        it = Pool(a.workers, initializer=_init).imap_unordered(job, ids)
    for s, dt in it:
        print(time.strftime("%H:%M:%S"), s, round(dt, 1), flush=True)
