import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, numpy as np, pandas as pd
from mapsc.forecast.dataset import load_tables
from mapsc.forecast.predict import RiskForecaster
from mapsc.forecast.scenarios import ScenarioGenerator
from mapsc.forecast.scenario_adapter import network_twin
from mapsc.forecast.labels import build_node_labels
from mapsc.prescribe import data as D, milp
tb=load_tables("data_v2","test"); lab=build_node_labels("data_v2","test")
fc=RiskForecaster.load("results/v2/models/selected"); gen=ScenarioGenerator.load("results/v2/phase4/generator")
for i,t in [(3,180),(7,450)]:
    sid=f"test-{i:05d}"; tbs={k:v[v.scenario_id==sid] for k,v in tb.items()}
    meta=lab["meta"]; gi=np.where(meta.scenario_id==sid)[0]; active=[meta.node_id.iloc[g] for g in gi if lab["ongoing"][g,t]]
    twin=network_twin("test",i)
    t0=time.time(); res=gen.generate(tbs,t,fc,twin=twin,n_scenarios=200,seed=i*1000+t,simulate=False,active_nodes=active); t1=time.time()
    st=D.observed_state("data_v2","test",sid,t); held=D.regulatory_holds(tbs,t)
    pdd=D.build(twin,t,st,held=held,down=active); pdd=D.attach_scenarios(pdd,twin,res); t2=time.time()
    print(sid,t,"scen",len(pdd.weights),"P",len(pdd.products),"L",len(pdd.links),"held",held,"down",active,"gen",round(t1-t0,1),"data",round(t2-t1,1))
    print(" I0",pdd.I0.round(0)," base",pdd.base_stock.round(0)," dem/wk",pdd.demand[:,0].round(0))
    print(" A min per scen", np.round(pdd.A.min(axis=(1,2))[:8],2), "tau", pdd.tau[:8])
    for lam,al in [(0,0.9),(0.5,0.9),(0.5,0.95)]:
        r=milp.solve(pdd,lam=lam,alpha=al)
        print(f"  lam {lam} a {al}: status {r.status} {r.message[:40]} t {r.runtime:.1f}s vars {r.n_vars} cons {r.n_cons} E {r.expected_cost:.1f} CVaR {r.cvar:.1f} m {r.m} sigma {np.round(r.sigma,2)} gap {r.mip_gap}")
    rf=milp.solve(pdd,fixed=dict(m=np.ones(len(pdd.products)),sigma=pdd.links.share0.to_numpy()))
    print("  no-prep E", round(rf.expected_cost,1), "CVaR90", round(rf.cvar,1), "status", rf.status)

# --- diagnosis: cost of the no-disruption scenario under no preparation
r0 = milp.solve(pdd, fixed=dict(m=np.ones(len(pdd.products)), sigma=pdd.links.share0.to_numpy()))
s0 = pdd.scen_ids.index("S_NONE")
print("S_NONE cost no-prep", r0.scen_cost[s0], "unmet units by product", r0.sol["u"][s0].sum(1).round(0), "weeks short", (r0.sol["u"][s0] > 1e-6).sum(1))
print("inventory path p0", r0.sol["I"][s0][0][:12].round(0), "pipe", r0.sol["pipe"][:, :4].round(0), "outstanding", pdd.outstanding.round(0))
print("cap per week vs demand", (7 * pdd.links.Kcap).round(0).tolist(), pdd.demand[:, 0].round(0), "lead", pdd.links.lead.tolist())
