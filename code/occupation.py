"""Truncated versus complete occupation cohorts: birth-year concentration, estimator grid, FE families."""
from occ_common import *
T = truncated(); C = complete(); rng = np.random.default_rng(7)
i = np.concatenate([rng.choice(np.flatnonzero(C["o_" + o]), min(4000, int(C["o_" + o].sum())), replace=False) for o in OCC6]); R = C.iloc[np.unique(i)].reset_index(drop=True)
print("N", len(T), len(R), len(C))
h = []
for n, d in (("truncated", T), ("random order", R), ("complete", C)):
    for o in OCC6:
        y = d.birth_year[d["o_" + o] == 1]; h.append((n, o, len(y), y.median(), y.between(1920, 1924).mean() * 100))
h = pd.DataFrame(h, columns=["sample", "occupation", "n", "median_birth_year", "pct_born_1920_24"]); h.to_csv(RES / "occupation_birth_years.csv", index=False); print(h.round(1).to_string())
g = []
for n, d in (("truncated", T), ("random order", R), ("complete", C)):
    y, x = d.o_writer.to_numpy(float), d.has_hwagae.to_numpy(float); X = np.column_stack([x, smooth(d)]); s = strata(d, ["birth_year", "birth_month", "gender"]); k = informative(y, s)
    for lab, m in (("all rows", np.ones(len(d), bool)), ("informative strata", k)):
        b, se_, _ = irls(X[m], y[m]); g.append((n, lab, "logit, smooth covariates", m.sum(), np.exp(b[0]), np.exp(b[0] - 1.96 * se_[0]), np.exp(b[0] + 1.96 * se_[0]), 2 * stats.norm.sf(abs(b[0] / se_[0])), "OR"))
        XX = np.linalg.pinv(X[m].T @ X[m]); bb = XX @ X[m].T @ y[m]; e = y[m] - X[m] @ bb; sb = np.sqrt(XX[0, 0] * (e @ e) / (m.sum() - X.shape[1])); g.append((n, lab, "LPM, smooth covariates", m.sum(), bb[0], bb[0] - 1.96 * sb, bb[0] + 1.96 * sb, 2 * stats.norm.sf(abs(bb[0] / sb)), "beta"))
    o, l, u, p = mh(y, x, s); g.append((n, "informative strata", "odds ratio, exact strata (Mantel-Haenszel)", k.sum(), o, l, u, p, "OR"))
    b, p, m, se_ = fe(y, x, s); g.append((n, "informative strata", "LPM, exact strata", m, b, b - 1.96 * se_, b + 1.96 * se_, p, "beta"))
g = pd.DataFrame(g, columns=["sample", "rows", "estimator", "n", "est", "lo", "hi", "p", "scale"]); g.to_csv(RES / "hwagae_writer_grid.csv", index=False); print(g.round(4).to_string())
f = []
for n, d in (("truncated", T), ("complete", C)):
    s = strata(d, ["birth_year", "birth_month", "gender"])
    for o, v in SPEC: b, p, m, se_ = fe(d["o_" + o].to_numpy(), d[v].to_numpy(), s); f.append(("WD", n, o, v, m, b, se_, p))
E_ = complete(["singer", "actor", "athlete", "politician", "writer"], ["Q884", "Q17"], 1945, 2002); s = strata(E_, ["birth_year", "birth_month", "gender", "country"]); print("EA complete", len(E_), E_.country.value_counts().to_dict())
for o, v in SPEC_EA: b, p, m, se_ = fe(E_["o_" + o].to_numpy(), E_[v].to_numpy(), s); f.append(("EA", "complete", o, v, m, b, se_, p))
f = pd.DataFrame(f, columns=["cohort", "sample", "occupation", "feature", "n_eff", "beta", "se", "p"]); f["q"] = f.groupby(["cohort", "sample"]).p.transform(lambda v: bh(v)); f.to_csv(RES / "occupation_fe.csv", index=False); print(f.round(4).to_string())
