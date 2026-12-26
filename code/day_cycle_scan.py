"""usage: day_cycle_scan.py [weekday]. Is the joint day-pillar signal specific to a 60-day cycle? Same test for every cycle length from 40 to 90 days, six occupations."""
import os; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
from occ_common import *
import multiprocessing as mp
C = complete(); s = strata(C, ["birth_year", "birth_month", "gender"]); n = np.bincount(s); ym = (C.birth_year * 12 + C.birth_month).to_numpy(); u, iv = np.unique(ym, return_inverse=True); day = C.birth_day.to_numpy(); od = C.ord.to_numpy()
K = iv * 32 + day; kk, ki = np.unique(K, return_inverse=True); cnt = np.bincount(ki); kiv, kd = kk // 32, kk % 32; kod = np.zeros(len(kk), int); kod[ki] = od
RS = {}; WD = 'weekday' in sys.argv; wk = np.unique((C.birth_year // 5).to_numpy() * 100 + (od % 7) * 2 + (C.gender == 'F').to_numpy(), return_inverse=True)[1]; wn = np.bincount(wk)
for o in OCC6: y = C["o_" + o].to_numpy(float); r = y - (np.bincount(s, y) / n)[s]; r = r - WD * (np.bincount(wk, r) / wn)[wk]; RS[o] = (np.bincount(ki, r), r.var())
def f(P):
    g = np.random.default_rng(P); st = lambda d: [(np.bincount(d, RS[o][0], P) ** 2 / np.bincount(d, cnt, P)).sum() / RS[o][1] for o in OCC6]
    a = np.array(st(kod % P)); N = np.array([st((kd + g.integers(0, P, len(u))[kiv]) % P) for _ in range(400)]); return [(P, o, a[j], N[:, j].mean(), N[:, j].std(), (1 + (N[:, j] >= a[j]).sum()) / 401) for j, o in enumerate(OCC6)]
if __name__ == "__main__":
    with mp.get_context("fork").Pool(10) as p: r = pd.DataFrame(sum(p.map(f, range(40, 91), chunksize=1), []), columns=["period", "occupation", "stat", "null_mean", "null_sd", "p"])
    r["z"] = (r.stat - r.null_mean) / r.null_sd; r.to_csv(RES / ("day_cycle_scan_weekday.csv" if WD else "day_cycle_scan.csv"), index=False)
    r7 = r[r.period % 7 != 0]; print("not multiples of 7: share p<.05", (r7.p < .05).groupby(r7.occupation).mean().round(3).to_dict()); print("multiples of 7: share", (r[r.period % 7 == 0].p < .05).groupby(r.occupation).mean().round(3).to_dict()); print(r.pivot(index="period", columns="occupation", values="p").round(3).loc[[*range(55, 66)]].to_string()); print((r.p < .05).groupby(r.occupation).mean().round(3)); print(r.groupby("occupation").z.agg(["mean", "std", "max"]).round(2)); print(r[r.p < .01].sort_values("p").round(4).to_string())
