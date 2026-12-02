"""
Run the full multi-agent system on one disruption and print the recovery plan.

    python -m mapsc.cli --list                       # list disruptions in the test split
    python -m mapsc.cli --scenario test-00003 --event 2 [--config full|paper]

Uses the Early Warning Agent's risk scores saved by Experiment 1 for the decision day.
"""
import argparse
import json

import numpy as np
import pandas as pd

from .agents.diagnosis import DiagnosisAgent, online_piml
from .features import _ffill, _grid, _read
from .orchestrator import Config, Orchestrator
from .planning import SplitData, build_instance, evaluate

CFG = {"full": Config("full", detector="agent1", knowledge="pharma", supplier_intel=True, method="stochastic", validator=True),
       "paper": Config("paper", detector="piml", knowledge="approved_only", method="greedy")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario"); ap.add_argument("--event", type=int); ap.add_argument("--config", default="full")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    D = SplitData("data", "test")
    ev = D.events[(D.events.category == "supply") & D.events.in_horizon]
    if a.list:
        print(ev[["scenario_id", "event_id", "event_type", "root_node", "start_day", "severity"]].head(40).to_string(index=False)); return
    e = ev[(ev.scenario_id == a.scenario) & (ev.event_id == a.event)].iloc[0]
    c = CFG[a.config]
    sc = np.load("results/exp1_test_scores.npz"); meta = pd.read_parquet("results/test_link_meta.parquet")
    thr = json.load(open("results/exp1_early_warning.json"))["thresholds"]["link"]
    key = "link_risk" if c.detector == "agent1" else "link_piml"; tk = "agent1_signals+alerts" if c.detector == "agent1" else "piml_residual"
    days = []
    for l in json.loads(e.affected_links):
        i = int(np.where((meta.scenario_id == e.scenario_id) & (meta.link_id == l))[0][0])
        w = sc[key][i, max(e.start_day - 14, 0):e.start_day + 121] >= thr[tk]
        if w.any():
            days.append(max(e.start_day - 14, 0) + int(np.argmax(w)))
    if not days:
        print("No alarm within 120 days of the disruption: the system would not act."); return
    inst = build_instance(D, e, min(days))
    ld = _read("data", "test", "link_daily", ["scenario_id", "link_id", "day", "orders_obs", "receipts_obs", "outstanding_obs"])
    ld = ld[(ld.scenario_id == e.scenario_id) & ld.link_id.isin(inst.obs["affected_links"])]
    G, _ = _grid(ld, "link_id", ["orders_obs", "receipts_obs", "outstanding_obs"]); G = {k: _ffill(v) for k, v in G.items()}
    links = D.scenario(e.scenario_id)["links"].loc[sorted(inst.obs["affected_links"])]
    on, sev = online_piml({"orders": G["orders_obs"], "receipts": G["receipts_obs"], "outstanding": G["outstanding_obs"]},
                          np.full(len(links), inst.t_d), links.nominal_daily.to_numpy(), (links.transit_days + 3).to_numpy())
    if np.isfinite(sev).any():
        inst.obs["est_sev"] = float(np.nanmean(sev))
    rp = Orchestrator(c, DiagnosisAgent(pd.read_parquet("data/train/events.parquet"))).run(inst)
    print(f"TRUE event (hidden from agents): {e.event_type} at {e.root_node}, day {e.start_day}, severity {e.severity:.2f}\n")
    for m in rp.log:
        print(f"[{m['sender']:>16s} -> {m['receiver']}] {m['kind']}: {m['content']}")
    print("\nPLAN:", rp.explanation)
    r, n = evaluate(inst, rp.allocations), evaluate(inst, {})
    print(f"\nScored against truth: cost {r['total_cost']:,.0f} vs no action {n['total_cost']:,.0f}; service level "
          f"{r['service_level']:.1%} vs {n['service_level']:.1%}")


if __name__ == "__main__":
    main()
