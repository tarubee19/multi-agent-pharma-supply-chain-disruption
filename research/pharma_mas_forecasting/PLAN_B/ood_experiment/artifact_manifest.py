"""Hash manifest of every pre-existing artifact this experiment depends on or must not touch (Plan A results/docs/source, existing Plan B everything, frozen checkpoints for seeds 2-5).
  python .../artifact_manifest.py write    # before scoring
  python .../artifact_manifest.py verify   # after scoring"""
import os, sys, hashlib, glob
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); HERE = os.path.dirname(os.path.abspath(__file__)); MAN = os.path.join(HERE, "results", "artifact_manifest.sha256")
def files():
    out = []
    for root in ("results", "src", "experiments", "docs", "configs", "PLAN_B"):
        for dp, dn, fn in os.walk(os.path.join(PKG, root)):
            dn[:] = [d for d in dn if d not in ("__pycache__", "ood_experiment")]
            out += [os.path.join(dp, f) for f in fn if not f.endswith(".pyc")]
    for sd in (2, 3, 4, 5): out += glob.glob(os.path.join(PKG, "data", "cache", f"*seed{sd}.joblib")) if False else [os.path.join(PKG, "data", "cache", f) for f in (f"g2_arch_bundle_seed{sd}.joblib", f"g2_e_aug_seed{sd}.joblib", f"planb_g2_cands_seed{sd}.joblib", f"planb_g2_central_s_seed{sd}.joblib", f"planb_g2_confirm_teams_seed{sd}.joblib")]
    out += [os.path.join(PKG, "data", "g2", f"{s}.parquet") for s in ("train", "val", "test", "confirm", "confirm2", "planb_pilot", "planb_confirm")]
    return sorted(set(out))
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
if sys.argv[1] == "write":
    os.makedirs(os.path.dirname(MAN), exist_ok=True); open(MAN, "w").write("".join(f"{h(p)}  {os.path.relpath(p, PKG)}\n" for p in files())); print(len(files()), "files hashed")
else:
    bad = [p for l in open(MAN) for hh, p in [l.rstrip("\n").split("  ", 1)] if (not os.path.exists(os.path.join(PKG, p))) or h(os.path.join(PKG, p)) != hh]
    print("MISMATCH" if bad else "ALL UNCHANGED", bad[:10], sum(1 for _ in open(MAN)), "files"); sys.exit(1 if bad else 0)
