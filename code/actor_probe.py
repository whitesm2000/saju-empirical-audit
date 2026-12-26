"""Follow-up of the one joint Day Pillar signal (actors): split-half stability, leverage by date, country and denominator."""
from occ_common import *
import hashlib
C = complete(); y = C.o_actor.to_numpy(float); s = strata(C, ["birth_year", "birth_month", "gender"]); n = np.bincount(s); r = y - (np.bincount(s, y) / n)[s]; dp = C.d_pillar60.to_numpy(int); ym = (C.birth_year * 12 + C.birth_month).to_numpy(); u, iv = np.unique(ym, return_inverse=True); day = C.birth_day.to_numpy(); base = np.zeros(len(u), int); base[iv] = (dp - day) % 60
def test(m, B=300, seed=1):
    g = np.random.default_rng(seed); rr, d, i, k = r[m] - 0, dp[m], iv[m], day[m]; ss = np.unique(s[m], return_inverse=True)[1]; yy = y[m]; nn = np.bincount(ss); rr = yy - (np.bincount(ss, yy) / nn)[ss]
    f = lambda q: (np.bincount(q, rr, 60) ** 2 / np.maximum(np.bincount(q, minlength=60), 1)).sum() / rr.var(); o = f(d); N = np.array([f((k + g.integers(0, 60, len(u))[i]) % 60) for _ in range(B)]); return o, N.mean(), (1 + (N >= o).sum()) / (B + 1), np.bincount(d, rr, 60) / np.bincount(d, minlength=60)
Z = []
def rec(l, t, m): Z.append((l, int(m.sum()), int(y[m].sum()), t[0], t[1], t[2])); return t
h = np.array([int(hashlib.sha256(p.encode()).hexdigest()[:8], 16) % 2 for p in C.p]); a, b = rec('Random half A', test(h == 0), h == 0), rec('Random half B', test(h == 1), h == 1); print("person split halves", [round(v, 3) for v in a[:3]], [round(v, 3) for v in b[:3]], "corr of 60 effects", np.corrcoef(a[3], b[3])[0, 1].round(3))
yr = C.birth_year % 2 == 0; a, b = rec('Even birth years', test(yr.to_numpy()), yr.to_numpy()), rec('Odd birth years', test(~yr.to_numpy()), ~yr.to_numpy()); print("even/odd birth years", [round(v, 3) for v in a[:3]], [round(v, 3) for v in b[:3]], "corr", np.corrcoef(a[3], b[3])[0, 1].round(3), stats.pearsonr(a[3], b[3]).pvalue.round(3))
for lo, hi in ((1920, 1949), (1950, 1969), (1970, 1994)): print(lo, hi, [round(v, 3) for v in rec(f'Born {lo}–{hi}', test(C.birth_year.between(lo, hi).to_numpy()), C.birth_year.between(lo, hi).to_numpy())[:3]])
for c, nm in (("Q30", "US"), ("Q17", "JP"), ("Q148", "CN"), ("Q668", "IN"), ("Q142", "FR")): print(nm, [round(v, 3) for v in rec({'US':'United States','JP':'Japan','CN':'China','IN':'India','FR':'France'}[nm], test((C.country == c).to_numpy()), (C.country == c).to_numpy())[:3]], int(y[(C.country == c)].sum()))
f = C.assign(r=r, y=y).groupby(["birth_year", "birth_month", "birth_day"]).agg(r=("r", "sum"), n=("y", "size"), a=("y", "sum")).reset_index(); f["z"] = f.r / np.sqrt(f.n * .15); print("top dates\n", f.sort_values("z", ascending=False).head(8).round(2).to_string())
t = test(np.ones(len(C), bool)); e = t[3] * 100; print("largest pillar effects (pp)", np.sort(e)[[0, 1, -2, -1]].round(2), "sd", e.std().round(3), "mean n per pillar", len(C) / 60)

pd.DataFrame(Z, columns=["group", "n", "actors", "stat", "null_mean", "p"]).to_csv(RES / "actor_probe.csv", index=False)
