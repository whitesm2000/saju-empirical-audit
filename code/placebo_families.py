"""Arbitrary rules put through the same randomisation tests as the Four Pillars rules, family by family (complete data).
A rule marks one random partner branch for each of the 12 day branches; its statistic is linear in a 12 x 12 table of weights."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
from omnibus import *
import omnibus as OM
DB = NAT["db"].to_numpy(int); DP60 = np.array([(6 * NA["ds"] - 5 * NA["db"]) % 60]).ravel().astype(int); DS = NAT["ds"].to_numpy(int)
def tab(a, b, w, k=12): return np.bincount(a * k + b, w, k * k).reshape(k, k)
def timing(c, et, dt):
    s = c.et == et; pi = c.pi[s]; a = DB[np.searchsorted(NAT.ord.to_numpy(), ORDS[dt])][pi]; m = c.mask[s]; n = m.sum(1); w = 1 / np.bincount(pi, minlength=len(c.P))[pi]; w = w / w.sum()
    r, k = np.nonzero(m); return tab(a, c.ek[s] % 12, w) - tab(a[r], c.ck[s][r, k] % 12, (w / n)[r])
T = lambda g, B: np.eye(12)[g.integers(0, 12, (B, 12))].reshape(B, 144)
def work(s):
    R = s >= 0; g = np.random.default_rng(5000 + s) if R else None; o = {}; ud = W.ud[shuffle_within(W.us, g)] if R else W.ud
    for k, ets in (("WD", ("death_sudden", "marriage", "divorce", "career_peak")), ("EA", ("death_all", "marriage")), ("FAM", ("father_death", "mother_death", "child_birth"))):
        for e in ets: o[f"annual {k}", e] = timing(W.co[k], e, ud[W.ui[k]])
        if k != "FAM":
            for e in ets[:3]: o[f"monthly {k}", e] = timing(W.wol[k], e, ud[W.ui[k]])
    b = W.cb[shuffle_within(W.y2, g)] if R else W.cb; o["pairing", "-"] = tab(DB[W.ca], DB[b], None)
    w = W.emc
    if R:
        w = np.zeros(len(NAT))
        for m in np.flatnonzero(W.emm): j = slice(MF[m], MF[m] + ML[m]); q = W.eml[j]; w[j] = q + W.phi ** .5 * (g.multinomial(W.emm[m], q / q.sum()) - q)
        w = np.maximum(w, 0)
    w = w - dayfit(w)
    o["eminence", "year branch x day branch"] = tab(NAT.yb.to_numpy(int), DB, w); o["eminence", "day pillar"] = np.bincount(DP60, w, 60)
    y = (g.random(len(W.dy)) < W.dm) * 1. if R else W.dy; o["divorce", "-"] = DV @ (y - W.dm); return o
if __name__ == "__main__":
    B, K = int(sys.argv[2]), 1000; OM.W = W = Omni(sys.argv[1]); g = np.random.default_rng(7); TT = T(g, K); D60 = (g.random((K, 60)) < g.choice([1 / 12, 1 / 6, 1 / 4, 1 / 3], (K, 1))) * 1.
    X = TT.reshape(K, 12, 12)[:, DB[W.ca[W.dv]], DB[W.cb[W.dv]]]; w = W.dm * (1 - W.dm); H = np.linalg.pinv((W.dX.T * w) @ W.dX); DV = X - (X * w) @ W.dX @ H @ W.dX.T
    with mp.get_context("fork").Pool(10) as p: Z = p.map(work, range(-1, B), chunksize=8)
    out = []
    for k in Z[0]:
        A = np.stack([z[k].ravel() for z in Z]); S = A @ (D60 if k[1] == "day pillar" else TT).T if k[0] != "divorce" else A; N = S[1:]; P = 2 * stats.norm.sf(np.abs((S - N.mean(0)) / N.std(0, ddof=1))); f = (P < .05).mean(1); d = (A - A[1:].mean(0)); keep = d[1:].std(0) > 0; q = ((d[:, keep] / d[1:, keep].std(0)) ** 2).sum(1)
        out.append((*k, f[0], f[1:].mean(), np.quantile(f[1:], .975), (1 + (f[1:] >= f[0]).sum()) / (B + 1), q[0] / q[1:].mean(), (1 + (q[1:] >= q[0]).sum()) / (B + 1)))
    o = pd.DataFrame(out, columns="family outcome share_p05 null_share null_97.5 p_share chi2_ratio p_chi2".split()); o["B"] = B; o.to_csv(RES / f"placebo_families_{sys.argv[1]}.csv", index=False); print(o.round(3).to_string())
