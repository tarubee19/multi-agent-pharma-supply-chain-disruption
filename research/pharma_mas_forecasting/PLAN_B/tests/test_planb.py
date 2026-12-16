"""PLAN B tests (masking, specialist isolation, reproducibility, OOF equality with Plan A, split hygiene). Run: python -m pytest research/pharma_mas_forecasting/PLAN_B/tests -q"""
import os, sys, glob, hashlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ["GEN"] = "g2"
import numpy as np, pytest
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.agents.specialist import SpecialistAgent
from research.pharma_mas_forecasting.PLAN_B.training import masking as K, specialists as SP
@pytest.fixture(scope="module")
def X():
    v = A.table("val"); return v[v.scenario_id.isin(np.unique(v.scenario_id)[:40])].reset_index(drop=True)
@pytest.fixture(scope="module")
def groups(X): return A.specialist_columns(A.feature_cols(X))[0]
def test_units_partition_columns(groups):
    for s, c in groups.items(): assert sorted(sum(K.units(c).values(), [])) == sorted(c)
def test_n_hide_rules(groups):
    for s, c in groups.items():
        nu = len(K.units(c)); assert K.n_hide(0, nu) == 0
        for f in (.25, .5, .75): assert 1 <= K.n_hide(f, nu) <= nu - 1
    assert K.n_hide(.25, 2) == K.n_hide(.75, 2) == 1
def test_masking_only_own_columns_nan_and_persistent(X, groups):
    s = "operations"; c = groups[s]; Xm, h, un = K.mask_table_for_spec(X, c, f=.5, seed=3)
    other = [x for x in X.columns if x not in c]; assert Xm[other].equals(X[other])           # nothing outside the specialist changes
    nets = X.scenario_id.to_numpy()
    for n in np.unique(nets)[:10]: rows = h[nets == n]; assert (rows == rows[0]).all()           # persistent per network
    assert (h.sum(1) == K.n_hide(.5, len(K.units(c)))).all()
def test_hidden_values_are_nan_not_zero(X, groups):
    c = groups["financial"]; Xm, h, un = K.mask_table_for_spec(X, c, f=.5, seed=1); un_cols = K.units(c)
    for j, u in enumerate(un):
        for col in un_cols[u]:
            if col in K.CAT: continue
            assert np.isnan(Xm.loc[h[:, j], col].to_numpy(np.float32)).all()
def test_categorical_unk_becomes_nan_onehot_not_zero(X, groups):
    c = groups["network"]; Xm = X.copy(); Xm["tier"] = "UNK"; Xm["region"] = "UNK"; M = K.matrix(Xm, c); num = [x for x in c if x not in K.CAT]
    assert np.isnan(M[:, len(num):]).all()
    M0 = K.matrix(X, c); assert not np.isnan(M0[:, len(num):]).any()
def test_matrix_identical_to_plan_a_when_unmasked(X, groups):
    for s, c in groups.items(): a, b = A.to_matrix(X, c), K.matrix(X, c); assert np.array_equal(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9))
def test_masking_reproducible_and_seed_dependent(X, groups):
    c = groups["regulatory"]; h1 = K.hidden_for(X, c, f=.5, seed=7)[0]; h2 = K.hidden_for(X, c, f=.5, seed=7)[0]; h3 = K.hidden_for(X, c, f=.5, seed=8)[0]
    assert np.array_equal(h1, h2) and not np.array_equal(h1, h3)
def test_random_severity_mixture(X, groups):
    c = groups["operations"]; nets = np.unique(X.scenario_id); sev = K.random_severities(len(nets), 5); h, _ = K.hidden_for(X, c, per_network_f=sev, seed=5)
    assert set(np.unique(sev)) <= set(K.SEVERITIES); assert h.sum(1).min() == 0 or (sev > 0).all()
def test_specialist_sees_only_its_columns(X, groups):
    ag = SP.MaskedSpecialist("regulatory", groups["regulatory"], "lgbm"); own = set(groups["regulatory"])
    for view, vc in ag.views.items(): assert set(vc) <= own
    other = set(sum([v for k, v in groups.items() if k != "regulatory"], [])); assert not (own & other)
def test_candidate_ids_dedupe(groups):
    assert SP.candidate_ids(groups["weather"]) == ["clean", "fixed_nh1", "rand_R1", "rand_R2", "rand_R3"]
    assert SP.candidate_ids(groups["logistics"]) == ["clean", "fixed_nh1", "fixed_nh2", "rand_R1", "rand_R2", "rand_R3"]
def test_clean_candidate_equals_plan_a_oof():
    """Training with nothing masked reproduces Plan A's SpecialistAgent.fit_oof exactly (same folds, learner, seeds)."""
    t = A.table("train", days=np.arange(6, 730, 14)); t = t[t.scenario_id.isin(np.unique(t.scenario_id)[:45])].reset_index(drop=True)
    c = A.specialist_columns(A.feature_cols(t))[0]["weather"]; Y = SY.labels(t); g = t.scenario_id.to_numpy()
    a = SpecialistAgent("weather", c, "lgbm").fit_oof(t, g, Y, 0); b = SP.MaskedSpecialist("weather", c, "lgbm").fit_oof_masked(t, t, g, Y, 0)
    for k in a: assert np.allclose(a[k], b[k], equal_nan=True, atol=1e-9)
def test_oof_is_out_of_fold_by_network():
    g = np.repeat(np.arange(30), 5); folds = SpecialistAgent.folds(g, 0)
    for tr, te in folds: assert not (set(g[tr]) & set(g[te]))
def test_no_eval_split_in_training_script():
    src = open(os.path.join(os.path.dirname(__file__), "..", "training", "train_candidates.py")).read()
    assert 'A.table("train"' in src and 'A.table("test"' not in src and "planb_confirm" not in src and "confirm2" not in src and "holdout" not in src and 'A.table("pilot' not in src and 'planb_pilot' not in src   # 'results/pilot/selection.json' (frozen selection file path) is allowed
def test_plan_a_results_unchanged_manifest():
    man = os.path.join(os.path.dirname(__file__), "..", "configs", "plan_a_manifest.sha256")
    if not os.path.exists(man): pytest.skip("manifest not yet written")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for line in open(man):
        h, p = line.split(None, 1); p = p.strip(); assert hashlib.sha256(open(os.path.join(root, p), "rb").read()).hexdigest() == h, p


# ---- team / comparator pipeline (no training) ----
def _sel(fixed, rnd):
    from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
    return {"S-fixed": {s: {"selected": fixed.get(s, "clean")} for s in SPECS}, "S-random": {s: {"selected": (rnd if isinstance(rnd, str) else rnd.get(s, "clean"))} for s in SPECS}}
def _groups():
    import os; os.environ["GEN"] = "g2"
    from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
    import pandas as pd, glob
    cols = A.feature_cols(pd.read_parquet(os.path.join(A.G2DIR, "val.parquet")).head(50)); return A.specialist_columns(cols)[0]
def test_team_search_size_and_dedupe():
    from research.pharma_mas_forecasting.PLAN_B.coordination import team_compare as TC
    g = _groups(); T = TC.team_defs(_sel({"operations": "fixed_nh6", "regulatory": "fixed_nh4"}, {"operations": "rand_R2", "logistics": "rand_R1"}), g)
    assert sum(v[1] in ("ref", "S-fixed") for v in T.values()) <= 12 and sum(v[1] in ("ref", "S-random") for v in T.values()) <= 12
    cfgs = [tuple(sorted(v[0].items())) for v in T.values()]; assert len(cfgs) == len(set(cfgs))                  # no duplicated team
    T2 = TC.team_defs(_sel({}, "clean"), g); assert T2["fixed_individual"][0] == T2["clean"][0]                  # all-clean individual selection == clean team config
def test_common_level_uses_same_nhide_rule():
    from research.pharma_mas_forecasting.PLAN_B.coordination import team_compare as TC
    g = _groups(); assert TC.cid_for("operations", g["operations"], 0.5) == "fixed_nh6" and TC.cid_for("weather", g["weather"], 0.75) == "fixed_nh1" and TC.cid_for("weather", g["weather"], 0) == "clean"
def test_centralised_matched_stack_has_both_exposures():
    import numpy as np, pandas as pd, os
    from research.pharma_mas_forecasting.PLAN_B.baselines import central_s as CS
    from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
    X = pd.read_parquet(os.path.join(A.G2DIR, "val.parquet")); X = X[X.scenario_id.isin(sorted(X.scenario_id.unique())[:20])].reset_index(drop=True)
    cols = A.feature_cols(X); groups = A.specialist_columns(cols)[0]
    st, nc = CS.stack_tables(X, groups, 0); assert nc == 6 and len(st) == 6 * len(X)
    w = groups["weather"]; n = len(X); f = [st[w].iloc[k * n:(k + 1) * n].isna().mean().mean() for k in range(6)]
    assert f[0] == st[w].iloc[:n].isna().mean().mean() and f[4] > 0 and f[5] >= f[3]                              # degradation copies hide more as f grows; copy 0 is the clean copy
    st2, _ = CS.stack_tables(X, groups, 0); assert st2[w].equals(st[w]) or st2[w].isna().equals(st[w].isna())      # reproducible
