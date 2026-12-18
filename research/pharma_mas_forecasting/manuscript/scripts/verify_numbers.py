"""Independent verification: recompute headline numbers from raw per-network score arrays and compare with stored summary tables/CSVs.  python manuscript/scripts/verify_numbers.py"""
import os, hashlib, re, json
from common import *
ok = True
def check(name, a, b, tol=1e-9):
    global ok; good = abs(a - b) <= tol; ok &= good; print(("PASS " if good else "FAIL "), name, f"{a:.6f} vs {b:.6f}")
# 1. confirmation: group means vs stored confirmation_tables.md
txt = open(os.path.join(CONF, "confirmation_tables.md")).read().split("## Between-seed SD")[0]
SC = load_conf(); M = ["clean", "fixed_individual", "random_individual", "fixed_common_f50", "random_common_R2", "armM", "A_aug", "E_aug", "A_S_aug", "E_S_aug"]
bt = Boot(SC, CONF_SCEN, M)
G = [("ALL", 0), ("feed_outage", 1), ("within_feed_degradation", 2), ("compound", 3)]
for m in M:
    line = [l for l in txt.splitlines() if l.startswith(m + " ")][0].split(); vals = [float(x) for x in line[1:5]]
    for g, i in G: check(f"confirm {m} {g}", round(float(bt.point(m, CONF_GROUPS[g]).mean()), 5), vals[i], 1e-9)
print("seeds", bt.seeds, "networks", bt.nn)
# 2. OOD: log-loss means vs stored summary
SCo = load_ood(); mp = pd.read_csv(os.path.join(OOD, "ood_model_summary.csv")); scen = sorted(mp.scenario.unique()); mods = ["clean", "fixed_individual", "random_individual", "A_S_aug", "E_S_aug", "A_aug", "E_aug"]
bo = Boot(SCo, scen, mods)
for m in mods:
    for s in scen: check(f"ood {m} {s}", float(bo.point(m, s).mean()), float(mp[(mp.model == m) & (mp.scenario == s)].logloss.iloc[0]), 1e-9)
print("ood seeds", bo.seeds, "networks", bo.nn)
# 3. split identity (sha256 of the stored evaluation tables)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
pc = sha(os.path.join(PKG, "data", "g2", "planb_confirm.parquet")); print("planb_confirm sha256", pc[:16], "(protocol records 2e8ab241...)"); ok &= pc.startswith("2e8ab241")
po = sha(os.path.join(OOD, "..", "data", "planb_ood.parquet")); rec = open(os.path.join(OOD, "..", "data", "planb_ood.sha256")).read(); print("planb_ood sha256", po[:16]); ok &= po in rec
print("ALL VERIFIED" if ok else "VERIFICATION FAILED")
