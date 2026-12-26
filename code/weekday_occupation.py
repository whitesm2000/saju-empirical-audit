"""Weekday of birth and occupation: within birth year-month-gender strata, then also within country."""
from occ_common import *
C = complete(); w = (C.ord % 7).to_numpy(); o = []
cc = C.country.value_counts(); C["cg"] = C.country.where(C.country.isin(cc.index[:40]), "other")
for nm, k in (("year, month, gender", ["birth_year", "birth_month", "gender"]), ("year, month, gender, country", ["birth_year", "birth_month", "gender", "cg"])):
    s = strata(C, k); n = np.bincount(s); H = np.column_stack([(w == d) * 1. for d in range(1, 7)]); H -= np.column_stack([np.bincount(s, H[:, j]) / n for j in range(6)])[s]; XX = np.linalg.inv(H.T @ H)
    for oc in OCC6: y = C["o_" + oc].to_numpy(float); r = y - (np.bincount(s, y) / n)[s]; b = XX @ H.T @ r; e = r - H @ b; W = b @ (H.T @ H) @ b / (e @ e / (len(y) - len(n) - 6)); o.append((nm, oc, W, stats.chi2.sf(W, 6)))
o = pd.DataFrame(o, columns=["strata", "occupation", "wald_chi2_6", "p"]); o.to_csv(RES / "weekday_occupation.csv", index=False); print(o.round(5).to_string())
for c in ("Q30", "Q17", "Q148", "Q668", "Q142", "Q183"): m = (C.country == c).to_numpy(); print(c, m.sum(), "weekend share x 3.5", ((w[m] == 0) | (w[m] == 6)).mean().round(3) * 3.5, "after 1970", ((w == 0) | (w == 6))[m & (C.birth_year >= 1970).to_numpy()].mean().round(4) * 3.5, "politician share", C.o_politician[m].mean().round(2), "actor", C.o_actor[m].mean().round(2))
