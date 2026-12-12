"""Shared scoring of Alert lists against truth events (spec §8). SCORING ONLY."""
from __future__ import annotations

import numpy as np

from . import data as D

WINDOW = 60
STEP = 7
EVAL_LO, EVAL_HI = D.ONSET_LO - WINDOW, D.T       # false alarms are counted on alerts raised in this range


def _rank(scores):
    return sorted(scores, key=lambda k: (-scores[k], str(k)))


def score_network(alerts, events, active, nodes, lo=EVAL_LO, hi=EVAL_HI):
    """alerts / events of ONE network -> (per-event rows, false-alarm summary)."""
    by_day = {a.day: a for a in alerts if lo <= a.day < hi}
    days = sorted(by_day)
    rows = []
    for e in events:
        s = e["scenario_id"]
        onset, truth_n = e["onset"], set(e["nodes"])
        miss = 0.0 if e["edges"] else np.nan          # no downstream link: edge metrics are undefined, not zero
        row = dict(scenario_id=s, onset=onset, type=e["type"], detected=0, pre=0, post=0, delay=np.nan,
                   hit1=0, hit3=0, edge_precision=np.nan, edge_recall=miss, edge_f1=miss, edge_exact=miss, edge_partial=miss,
                   localised=0, evidence=np.nan)
        for d in days:
            if not onset - WINDOW <= d <= onset + WINDOW:
                continue
            a = by_day[d]
            # a day inside an EARLIER episode of the same node is ambiguous, not a hit
            if d < onset and any(active[(s, n)][d] for n in truth_n):
                continue
            hit_n = truth_n & set(a.suppliers)
            hit_e = e["edges"] & set(a.edges)
            if not hit_n and not hit_e:
                continue
            sup, edges = _rank(a.suppliers), set(a.edges)
            tp = len(e["edges"] & edges)
            prec = tp / len(edges) if edges and e["edges"] else np.nan
            rec = tp / len(e["edges"]) if e["edges"] else np.nan
            row.update(detected=1, pre=int(d < onset), post=int(d >= onset), delay=int(d - onset),
                       hit1=int(bool(sup) and sup[0] in truth_n), hit3=int(bool(truth_n & set(sup[:3]))),
                       edge_precision=prec, edge_recall=rec,
                       edge_f1=2 * prec * rec / (prec + rec) if tp else miss,
                       edge_exact=int(e["edges"] <= edges) if e["edges"] else np.nan,
                       edge_partial=int(tp > 0) if e["edges"] else np.nan, localised=int(bool(edges)),
                       evidence=int(any(k.split(":")[0] in truth_n for k, _ in a.evidence)))
            break
        rows.append(row)
    # false-alarm episodes: consecutive grid days on which a node is alerted outside every event window of that node
    windows = {}
    for e in events:
        for n in e["nodes"]:
            windows.setdefault(n, []).append((e["onset"] - WINDOW, e["end"]))
    sc_id = alerts[0].scenario_id if alerts else None
    fa = tp_alerts = fa_alerts = 0
    last = {}
    for d in days:
        for n in by_day[d].suppliers:
            ok = any(a <= d <= b for a, b in windows.get(n, [])) or (sc_id and (sc_id, n) in active and active[(sc_id, n)][d])
            if ok:
                tp_alerts += 1
                continue
            fa_alerts += 1
            if last.get(n) != d - STEP:
                fa += 1
            last[n] = d
    node_years = len(nodes) * (hi - lo) / 365.0
    return rows, dict(false_episodes=fa, false_alert_weeks=fa_alerts, true_alert_weeks=tp_alerts, node_years=node_years)


def summarise(rows, fas):
    """Pooled metrics over networks."""
    n = len(rows)
    det = [r for r in rows if r["detected"]]
    mean = lambda k, rs: float(np.nanmean([r[k] for r in rs])) if rs else float("nan")
    ep = sum(f["false_episodes"] for f in fas)
    ny = sum(f["node_years"] for f in fas)
    tw, fw = sum(f["true_alert_weeks"] for f in fas), sum(f["false_alert_weeks"] for f in fas)
    return dict(events=n, detection_rate=mean("detected", rows), pre_onset_warning_rate=mean("pre", rows),
                post_onset_detection_rate=mean("post", rows),
                delay_median=float(np.median([r["delay"] for r in det])) if det else float("nan"),
                delay_mean=mean("delay", det), false_episodes_per_node_year=ep / ny if ny else float("nan"),
                alert_precision=tw / (tw + fw) if tw + fw else float("nan"),
                supplier_hit1=mean("hit1", rows), supplier_hit3=mean("hit3", rows),
                edge_precision=mean("edge_precision", det), edge_recall=mean("edge_recall", rows),
                edge_f1=mean("edge_f1", rows), edge_exact=mean("edge_exact", rows),
                edge_partial=mean("edge_partial", rows), localisation_coverage=mean("localised", rows),
                evidence_coverage=mean("evidence", det))
