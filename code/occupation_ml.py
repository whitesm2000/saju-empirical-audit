"""Held-out lift from all chart features over birth-year/season/gender/country controls: capped vs representative samples."""
import os; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
from occ_common import *
import lightgbm as lgb, hashlib, multiprocessing as mp
from sklearn.metrics import roc_auc_score as auc
CF = [c for c in NAT if c != "ord" and not c.startswith("sp_") and c not in ("ys", "yb", "ms", "mb", "ds", "db")]; DP = ["d_stem", "d_branch", "d_pillar60"]
def job(a):
    n, o = a; d = S[n]; y = d["o_" + o].to_numpy(); te = d.te.to_numpy(); P = {}
    for k, cols in (("base", B), ("full", B + CF), ("day", DP)):
        m = lgb.LGBMClassifier(n_estimators=150, learning_rate=.03, num_leaves=15, min_child_samples=35, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=42, verbose=-1, n_jobs=1).fit(d.loc[~te, cols], y[~te]); P[k] = m.predict_proba(d.loc[te, cols])[:, 1]
    yt = y[te]; g = np.random.default_rng(42); b = []; dd = []
    for _ in range(400): i = g.integers(0, len(yt), len(yt)); b.append(auc(yt[i], P["full"][i]) - auc(yt[i], P["base"][i])); dd.append(auc(yt[i], P["day"][i]))
    b, dd = np.array(b), np.array(dd); e = auc(yt, P["day"]); return n, o, len(yt), int(yt.sum()), auc(yt, P["base"]), auc(yt, P["full"]), auc(yt, P["full"]) - auc(yt, P["base"]), *np.quantile(b, [.025, .975]), 2 * stats.norm.sf(abs(b.mean() / b.std())), e, 2 * stats.norm.sf(abs((e - .5) / dd.std()))
if __name__ == "__main__":
    C = complete(); g = np.random.default_rng(3); T = truncated(); T["te"] = T.split == "test"
    i = np.unique(np.concatenate([g.choice(np.flatnonzero(C["o_" + o]), 10000, replace=False) for o in OCC6])); R = C.iloc[i].reset_index(drop=True); R["te"] = [int(hashlib.sha256(("wd_" + p).encode()).hexdigest()[:8], 16) % 2 == 1 for p in R.p]
    S = {"capped": T, "representative": R}; B = ["c_year", "c1", "c2", "c3", "c4", "c_g", "c_c"]
    for d in S.values():
        s = smooth(d); d["c_year"] = d.birth_year.astype(float); d[["c1", "c2", "c3", "c4"]] = s[:, 2:6]; d["c_g"] = s[:, 6]; top = d.country.value_counts().index[:15]; d["c_c"] = d.country.map({c: k + 1. for k, c in enumerate(sorted(top))}).fillna(0.)
    with mp.get_context("fork").Pool(8) as p: r = pd.DataFrame(p.map(job, [(n, o) for n in S for o in OCC6], chunksize=1), columns="sample occupation n_test pos auc_base auc_full delta lo hi p auc_day p_day".split())
    r["q_day"] = r.groupby("sample").p_day.transform(lambda v: bh(v)); r.to_csv(RES / "occupation_ml.csv", index=False); print(r.round(4).to_string())
