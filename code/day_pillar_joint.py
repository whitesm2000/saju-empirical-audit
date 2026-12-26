"""60-level Day Pillar joint test within birth-year x month x gender strata, complete cohort; the 60-day cycle is shifted by a random number of days in each calendar month."""
from occ_common import *
C = complete(); s = strata(C, ["birth_year", "birth_month", "gender"]); n = np.bincount(s); ym = (C.birth_year * 12 + C.birth_month).to_numpy(); u, iv = np.unique(ym, return_inverse=True)
kk, ki = np.unique(iv * 32 + C.birth_day.to_numpy(), return_inverse=True); cnt = np.bincount(ki); m, day = kk // 32, kk % 32; dp = np.zeros(len(kk), int); dp[ki] = C.d_pillar60.to_numpy(int); g = np.random.default_rng(1); RS = {}
for o in OCC6: y = C["o_" + o].to_numpy(float); r = y - (np.bincount(s, y) / n)[s]; RS[o] = np.bincount(ki, r), r.var()
def q(d): c = np.bincount(d, cnt, 60); return np.array([(np.bincount(d, a, 60) ** 2 / c).sum() / v for a, v in RS.values()])
obs = q(dp); N = np.array([q((day + g.integers(0, 60, len(u))[m]) % 60) for _ in range(5000)])
r = pd.DataFrame(dict(occupation=OCC6, stat=obs, null_mean=N.mean(0), p_perm=(1 + (N >= obs).sum(0)) / 5001)); r["q"] = bh(r.p_perm); r.to_csv(RES / "day_pillar_joint.csv", index=False); print(r.round(4).to_string())
