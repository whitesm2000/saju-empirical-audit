"""False-positive rates of arbitrary birth-date rules on capped, random-order and complete occupation samples."""
import os; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
from occ_common import *
import multiprocessing as mp; Pool = mp.get_context("fork").Pool
K = 1000
def rules(d, seed):
    """'has star' rules with the structure of the classical ones but random targets: a target branch is assigned at random
    to each of 12 year-branches and 12 day-branches; the rule fires if either target occurs among year/month/day branches"""
    g = np.random.default_rng(seed); a = g.integers(0, 12, 12); yb, mb, db = (d[c].to_numpy() for c in ("yb", "mb", "db")); t1, t2 = a[yb], a[db]
    return ((t1 == yb) | (t1 == mb) | (t1 == db) | (t2 == yb) | (t2 == mb) | (t2 == db)).astype(np.float64)
def run(a):
    n, seeds = a; d, X, Q, s, out = S[n]; res = []
    for sd in seeds:
        x = rules(d, sd)
        for o, (y, m, W, k, yd, nn, ss, inv) in out.items():
            u = x @ (y - m); wx = x * W; b = np.linalg.solve(Q[o], X.T @ wx); v = x @ wx - (X.T @ wx) @ b; p1 = 2 * stats.norm.sf(abs(u / v**.5))
            xk = x[k]; xk = xk - (np.bincount(inv, xk) / nn)[inv]; b2 = xk @ yd / (xk @ xk); e = yd - b2 * xk; df = len(yd) - len(nn) - 1; p2 = 2 * stats.t.sf(abs(b2 / np.sqrt(e @ e / df / (xk @ xk))), df)
            res.append((n, o, sd, p1, p2))
    return res
if __name__ == "__main__":
    T = truncated(); C = complete(); g = np.random.default_rng(11)
    i = np.unique(np.concatenate([g.choice(np.flatnonzero(C["o_" + o]), len(T) // 6, replace=False) for o in OCC6])); Rn = C.iloc[i].reset_index(drop=True)
    big = C.iloc[np.sort(g.choice(len(C), 200000, replace=False))].reset_index(drop=True); S = {}
    for n, d in (("capped, as returned", T), ("random order, same cap", Rn), ("complete (200k draw)", big)):
        X = smooth(d); s = strata(d, ["birth_year", "birth_month", "gender"]); Q, out = {}, {}
        for o in OCC6:
            y = d["o_" + o].to_numpy(float); _, _, m = irls(X, y); W = m * (1 - m); Q[o] = (X.T * W) @ X; k = informative(y, s); inv = np.unique(s[k], return_inverse=True)[1]; nn = np.bincount(inv); yk = y[k]
            out[o] = (y, m, W, k, yk - (np.bincount(inv, yk) / nn)[inv], nn, None, inv)
        S[n] = (d, X, Q, s, out)
    jobs = [(n, list(range(b, min(b + 50, 300 if "200k" in n else K)))) for n in S for b in range(0, 300 if "200k" in n else K, 50)]
    with Pool(7) as p: r = pd.DataFrame(sum(p.map(run, jobs, chunksize=1), []), columns=["sample", "occupation", "rule", "p_logit", "p_fe"])
    q = r.groupby(["sample", "occupation"]).agg(rules=("rule", "size"), logit=("p_logit", lambda v: (v < .05).mean()), fe=("p_fe", lambda v: (v < .05).mean())).reset_index()
    q.to_csv(RES / "placebo_crosssection.csv", index=False); print(q.round(3).to_string()); print(q.groupby("sample")[["logit", "fe"]].mean().round(3))
    b = irls(smooth(T), T.o_writer.to_numpy(float))[2]; print("auc-free check: fitted p range writer", b.min(), b.max())
