import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, time
from mapsc.forecast.dataset import build_table, load_tables, perturb_tables
t0=time.time(); reps={}
for sp in ["train","val","test","test_ood_severe","test_ood_network","test_ood_noise","test_ood_signal"]:
    X, r = build_table("data_v2", sp); reps[sp]=r; print(sp, X.shape, round(time.time()-t0), {k:(v['positives'],round(v['base_rate'],4)) for k,v in r.items() if k.startswith('y')}, flush=True)
X, r = build_table("data_v2", "val", tables=perturb_tables(load_tables("data_v2","val"), seed=0), tag="val_stress"); reps["val_stress"]=r
print("val_stress", X.shape, flush=True)
json.dump(reps, open("results/v2/phase3_dataset_report.json","w"), indent=1)
