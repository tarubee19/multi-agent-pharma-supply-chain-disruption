"""Write docs/RESULTS.md (all result tables) directly from the JSON result files."""
import json

E1 = json.load(open("results/exp1_early_warning.json"))
E2 = json.load(open("results/exp2_piml_diagnosis.json"))
D = json.load(open("results/exp345_test_summary.json"))
V = json.load(open("results/exp345_val_summary.json"))
H = json.load(open("results/diagnosis_head_val.json"))
SPL = [("test", "iid test"), ("test_ood_severe", "OOD severe"), ("test_ood_network", "OOD network"), ("test_ood_noise", "OOD noise")]
NICE = {"rule_cover": "Rule (open-order cover)", "piml_residual": "Paper: PIML residual detection", "logistic_regression": "Logistic regression",
        "random_forest": "Random forest", "hgb_signals": "XGBoost-style GBT (signals only)", "gru_signals": "GRU (signals only)",
        "agent1_signals+alerts": "**Early Warning Agent (signals + alerts)**"}
out = ["# Results (generated from `results/*.json` by `experiments/make_tables.py`)\n"]

out.append("## Experiment 1 - Early warning\n\n### 1a. Supplier-link detection (test split; threshold = 5% false-alarm rate on validation)\n")
out.append("| Model | AUROC | PR-AUC | Recall | Detected <=30 d | Median delay after onset (d) | False alarms / supplier-year |")
out.append("|---|---|---|---|---|---|---|")
for k, v in E1["test"]["link"].items():
    out.append(f"| {NICE[k]} | {v['auroc']:.3f} | {v['pr_auc']:.3f} | {v['recall']:.2f} | {v['recall_30d']:.2f} | {v['median_delay']:.0f} | {v['false_alarms_per_link_year']:.2f} |")
out.append("\n### 1b. Out-of-distribution robustness (supplier-link, PIML detection vs Early Warning Agent)\n")
out.append("| Split | AUROC (paper -> agent) | Median delay d (paper -> agent) | False alarms/yr (paper -> agent) |")
out.append("|---|---|---|---|")
for s, n in SPL:
    a, b = E1[s]["link"]["piml_residual"], E1[s]["link"]["agent1_signals+alerts"]
    out.append(f"| {n} | {a['auroc']:.3f} -> **{b['auroc']:.3f}** | {a['median_delay']:.0f} -> **{b['median_delay']:.0f}** | "
               f"{a['false_alarms_per_link_year']:.2f} -> **{b['false_alarms_per_link_year']:.2f}** |")
out.append("\n### 1c. Medicine shortage warning 15-60 days ahead (test split; sustained alarm on 7-day smoothed risk, 5% FA on validation)\n")
out.append("| Model | AUROC | PR-AUC | Warned >=15 d ahead | Warned >=30 d ahead | Median lead (d) | False alarms / product-year |")
out.append("|---|---|---|---|---|---|---|")
for k, v in E1["test"]["product"].items():
    out.append(f"| {NICE[k]} | {v['auroc']:.3f} | {v['pr_auc']:.3f} | {v['warned_15d_ahead']:.2f} | {v['warned_30d_ahead']:.2f} | {v['median_lead_days']:.0f} | {v['false_alarms_per_product_year']:.2f} |")

out.append("\n## Experiment 2 - PIML diagnosis (retrospective, the paper's setting)\n")
out.append("| Split | Episodes | Median onset error d (change-point -> PIML) | Onset within 21 d | Median duration error d | Severity MAE | Physical consistency rate |")
out.append("|---|---|---|---|---|---|---|")
for s, n in [x for x in SPL if x[0] in E2]:
    p, t = E2[s]["piml"], E2[s]["thr"]
    out.append(f"| {n} | {E2[s]['n_episodes']} | {t['onset_medAE']:.0f} -> **{p['onset_medAE']:.0f}** | {t['onset_within_21d']:.2f} -> **{p['onset_within_21d']:.2f}** | "
               f"{t['duration_medAE']:.0f} -> **{p['duration_medAE']:.0f}** | {t['severity_MAE']:.3f} -> {p['severity_MAE']:.3f} | {t['PCR']:.2f} -> **{p['PCR']:.2f}** |")
out.append(f"\nRaw implied-capacity ratio (no model) physical consistency on iid test: {E2['test']['raw_ratio']['PCR']:.2f}.")

def row(k, label=None):
    v = D[k]; ci = v["ci95_cost_change_vs_paper"]
    return (f"| {label or k} | {100 * (1 - v['cost_vs_no_action']):.1f}% | {100 * v['cost_reduction_vs_paper']:+.1f}% "
            f"[{-100 * ci[1]:.1f}, {-100 * ci[0]:.1f}] | {v['service_level']:.3f} | {v['critical_unmet_vs_no_action']:.2f} | {100 * v['infeasible_share']:.1f}% |")
hdr = ("| Configuration | Cost removed vs no action | Cost reduction vs paper [95% CI] | Service level | Critical unmet (x no action) | Infeasible orders |\n"
       "|---|---|---|---|---|---|")
dd = D["_decision_days"]
out.append(f"\n## Experiments 3-5 - Decisions, end to end (test split, {dd['n_disruptions']} disruptions, scored on hidden truth)\n")
out.append(f"Decision day: the paper's detection acts on {100 * dd['detected_piml']:.0f}% of disruptions (median {dd['median_td_minus_start_piml']:.0f} d after onset); "
           f"the Early Warning Agent on {100 * dd['detected_agent1']:.0f}% (median {dd['median_td_minus_start_agent1']:.0f} d).\n")
out.append("### Experiment 5 - Ablation (agents added one at a time)\n"); out.append(hdr)
for k in D:
    if k[:2] in ("A.", "B.", "C.", "D.", "E.", "F.", "G.", "H."):
        out.append(row(k, f"**{k}**" if k.startswith("H.") else k))
out.append(row("single-agent detector: PIML detect + full decision stack", "Full stack but paper's detector (value of Agent 1)"))
out.append(row("Oracle (perfect information)", "Oracle (perfect information, upper bound)"))
out.append("\n### Experiment 3 - Optimiser (all other agents on)\n"); out.append(hdr)
for k, lab in [("opt:none", "No outsourcing"), ("opt:greedy", "Paper's greedy"), ("opt:milp", "Global MILP (point forecast)"), ("opt:stochastic", "**Stochastic MILP (uncertainty-aware)**")]:
    out.append(row(k, lab))
out.append("\n### Experiment 4 - Pharmaceutical knowledge (stochastic MILP)\n"); out.append(hdr)
for k, lab in [("know:generic", "Generic: any plant can make any medicine"), ("know:generic+validator", "Generic + Validator agent"),
               ("know:approved_only", "Approved sources only (conservative)"), ("know:pharma", "**Pharma Knowledge agent**")]:
    out.append(row(k, lab))
out.append("\n### Agent 2 at decision time - diagnosis mode (selected on VALIDATION, test shown for completeness)\n")
out.append("| Mode | Validation cost removed | Test cost removed |\n|---|---|---|")
for m in ["prior", "learned", "piml", "oracle"]:
    vk = f"diag:{m}"; tk = vk if vk in D else "H. + Validator = FULL multi-agent"
    out.append(f"| {m} | {100 * (1 - V[vk]['cost_vs_no_action']):.1f}% | {100 * (1 - D[tk]['cost_vs_no_action']):.1f}% |")
out.append(f"\nLearned diagnosis head on validation: duration MAE {H['duration_MAE_learned']:.0f} d vs {H['duration_MAE_prior']:.0f} d (prior); "
           f"severity MAE {H['severity_MAE_learned']:.3f} vs {H['severity_MAE_prior']:.3f}; severity correlation {H['severity_corr_learned']:.2f}. "
           "More accurate, but not better decisions than the hedged cause-conditioned prior.")
open("docs/RESULTS.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
