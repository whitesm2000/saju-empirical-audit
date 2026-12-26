"""Same-birth-date pairs in the complete occupation cohort: shared occupation versus same gender-year-month, different day."""
from occ_common import *
C = complete(); tw = pd.read_parquet(HERE / "raw/ev_twins.parquet") if (HERE / "raw/ev_twins.parquet").exists() else None
O = C[["o_" + o for o in OCC6]].to_numpy(bool); g = np.random.default_rng(1); fem = (C.gender == "F").to_numpy(int); ym = (C.birth_year * 12 + C.birth_month - 1).to_numpy() * 2 + fem; dk = C.ord.to_numpy() * 2 + fem
o1 = np.argsort(dk, kind="stable"); s1 = dk[o1]; o2 = np.argsort(ym, kind="stable"); s2 = ym[o2]; sib = {t for a in tw[["p", "q"]].to_numpy() for t in (tuple(a), tuple(a[::-1]))} if tw is not None else set(); P = C.p.to_numpy()
K = np.unique(dk); lo, hi = np.searchsorted(s1, K), np.searchsorted(s1, K, "right"); k = hi - lo >= 2; K, lo, hi = K[k], lo[k], hi[k]
def run(excl):
    R, S, Z = [], [], []
    for _ in range(20):
        a = o1[lo + (g.random(len(K)) * (hi - lo)).astype(int)]; b = o1[lo + (g.random(len(K)) * (hi - lo)).astype(int)]; m = ym[a]; l, h = np.searchsorted(s2, m), np.searchsorted(s2, m, "right"); c = o2[l + (g.random(len(K)) * (h - l)).astype(int)]
        ok = (a != b) & (dk[c] != dk[a]); is_s = np.array([(P[i], P[j]) in sib for i, j in zip(a, b)]) if sib else np.zeros(len(a), bool)
        if excl: ok &= ~is_s
        x, y = (O[a] & O[b]).any(1) * 1., (O[a] & O[c]).any(1) * 1.; x[~ok] = np.nan; y[~ok] = np.nan; R.append(x); S.append(y); Z.append(is_s[a != b].mean())
    x, y = np.nanmean(R, 0), np.nanmean(S, 0); ok = ~np.isnan(x); d = (x - y)[ok]; p, t = tp(d[:, None]); return ok.sum(), x[ok].mean(), y[ok].mean(), d.mean(), d.std(ddof=1) / len(d)**.5, p[0], np.mean(Z)
o = []
for e in ((False, True) if sib else (False,)): r = run(e); o.append((e, *r))
o = pd.DataFrame(o, columns=["known_siblings_excluded", "dates", "shared_same_day", "shared_other_day", "diff", "se", "p", "share_sibling_pairs"]); o.to_csv(RES / "same_date_pairs.csv", index=False); print(o.round(5).to_string())
