"""Simulated truncation: keep the first K persons per occupation in date order and measure the false-positive rate of arbitrary rules."""
import os; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
from placebo_crosssection import *
def prep(a):
    n, K = a; g = np.random.default_rng(K); L = [np.flatnonzero(C["o_" + o]) for o in OCC6]
    if n == "date order": idx = [l[np.argsort(ordk[l], kind="stable")[:K]] for l in L]
    else: idx = [g.choice(l, min(K, len(l)), replace=False) for l in L]
    d = C.iloc[np.unique(np.concatenate(idx))].reset_index(drop=True); X = smooth(d); s = strata(d, ["birth_year", "birth_month", "gender"]); Q, out = {}, {}
    for o in OCC6:
        y = d["o_" + o].to_numpy(float); _, _, m = irls(X, y); W = m * (1 - m); Q[o] = (X.T * W) @ X; k = informative(y, s); inv = np.unique(s[k], return_inverse=True)[1]; nn = np.bincount(inv); yk = y[k]; out[o] = (y, m, W, k, yk - (np.bincount(inv, yk) / nn)[inv], nn, None, inv)
    S[a] = (d, X, Q, s, out); r = pd.DataFrame(run((a, range(300))), columns=["a", "occupation", "rule", "pl", "pf"]); span = np.mean([np.ptp(d.birth_year[d["o_" + o] == 1]) for o in OCC6])
    return n, K, len(d), span, (r.pl < .05).mean(), (r.pf < .05).mean()
if __name__ == "__main__":
    import placebo_crosssection as pc
    C = complete(); S = pc.S = {}; ordk = C.ord.to_numpy()
    with Pool(6) as p: r = pd.DataFrame(p.map(prep, [(n, K) for K in (16000, 8000, 4000, 2000, 1000) for n in ("date order", "random order")], chunksize=1), columns=["order", "K", "n", "mean_birth_year_span", "fpr_smooth", "fpr_strata"])
    r.to_csv(RES / "truncation_curve.csv", index=False); print(r.round(3).to_string())
