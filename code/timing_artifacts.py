"""Calendar confounding in within-person event timing: event-year skew, calendar-only models, chart
shuffles, alternative referent windows and arbitrary (placebo) cyclic systems."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
from common import *
from build_events import frames
MODE = sys.argv[1] if len(sys.argv) > 1 else 'capped'
import multiprocessing as mp; Pool = mp.get_context('fork').Pool
import lightgbm as lgb
CAL = ["se_stem", "se_branch"]; DROP = CAL + ["se_b_rel_y_b", "se_clash_year_branch"]  # the two relational terms dropped here are functions of age modulo 12
SH = [f for f in FY if not f.startswith("yk_") and f not in DROP]; LK = SH + CAL
CO = {}
def cohort(k):
    if k not in CO:
        c, r = k; CO[k] = Cohort(*FR[c], referent=r, year_only="calendar")
    return CO[k]
def auc(c, et, feat):
    """feat(rows, year, kyear) -> matrix; returns per-event concordance on the locked test half"""
    s = np.flatnonzero(c.et == et); yrs = np.column_stack([c.ey[s], c.cy[s]]); ok = yrs >= 0; r, k = np.nonzero(ok)
    X = feat(s[r], yrs[r, k]); y = (k == 0).astype(int); te = c.test[s][r]
    m = lgb.LGBMClassifier(n_estimators=120, learning_rate=.03, num_leaves=15, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=42, verbose=-1, n_jobs=1).fit(X[~te], y[~te])
    P = np.full(yrs.shape, np.nan); P[r[te], k[te]] = m.predict_proba(X[te])[:, 1]; P = P[c.test[s]]
    a = np.where(np.isnan(P[:, 1:]), np.nan, (P[:, :1] > P[:, 1:]) + .5 * (P[:, :1] == P[:, 1:])); return np.nanmean(a, 1)
def chartfeat(c, names, seed):
    j = [FY.index(f) for f in names]; d = np.arange(len(c.P)) if seed == 0 else shuffle_within(SYEAR[c.date], np.random.default_rng(seed))
    return lambda r, y: Y[c.date[d[c.pi[r]]], c.g[d[c.pi[r]]], (y - 1984) % 60][:, j].astype(np.float32)
def placebo(c, P, seed, shuffle, withcal):
    g = np.random.default_rng(seed); nl, yl = g.permutation(P), g.permutation(P); tabs = g.integers(0, 2, (8, P, P)); d = shuffle_within(SYEAR[c.date], np.random.default_rng(seed + 9999)) if shuffle else np.arange(len(c.P))
    def f(r, y):
        n, k = nl[ORDS[c.date[d[c.pi[r]]]] % P], yl[y % P]; return np.column_stack([t[n, k] for t in tabs] + ([k] if withcal else [])).astype(np.float32)
    return f
def job(a):
    c = cohort((a["cohort"], a["referent"])); m = a["model"]
    if m == "calendar only": f = lambda r, y: np.column_stack([(y - 1984) % 10, (y - 1984) % 12]).astype(np.float32)
    elif m == "placebo": f = placebo(c, a["P"], a["seed"], a["shuffle"], a["cal"])
    else: f = chartfeat(c, SH if m == "relational" else LK, a["seed"])
    w = auc(c, a["event"], f); return {**a, "auc": w.mean(), "se": w.std(ddof=1) / len(w)**.5, "n_test": len(w)}
if __name__ == "__main__":
    FR = frames(MODE)
    J = []; ev = [("WD", e) for e in ("death_sudden", "marriage", "divorce", "career_peak")] + [("EA", e) for e in ("death_all", "marriage", "divorce")]
    for c, e in ev:
        for r in (["original", "bidirectional", "stratified"] if "death" in e else ["original"]):
            J.append(dict(cohort=c, event=e, referent=r, model="calendar only", seed=0)); K = 20 if r == "original" else 5
            J += [dict(cohort=c, event=e, referent=r, model=m, seed=s) for m in ("relational", "relational + calendar") for s in range(K + 1)]
    J += [dict(cohort="WD", event="death_sudden", referent="original", model="placebo", P=P, seed=s, shuffle=h, cal=k) for P in (7, 10, 11, 12, 13, 60) for s in range(1, 9) for h in (0, 1) for k in (0, 1)]
    [cohort((c, r)) for c in ("WD", "EA") for r in ("original", "bidirectional", "stratified")]; J.sort(key=lambda a: (a["event"] != "death_sudden", a["event"]))
    with Pool(9) as p: R = pd.DataFrame(p.map(job, J, chunksize=2))
    R.to_csv(RES / f"timing_ml_{MODE}.csv", index=False)
    z = R[R.model != "placebo"]; b = z.assign(kind=np.where(z.seed == 0, "real", "shuffled")).groupby(["cohort", "event", "referent", "model", "kind"]).auc.agg(["mean", "std", "min", "max", "count"]); print(b.round(4).to_string())
    print(R[R.model == "placebo"].groupby(["P", "cal", "shuffle"]).auc.agg(["mean", "std"]).round(4).unstack().to_string())
    o = []
    for (c, e) in ev:
        k = cohort((c, "original")); s = k.et == e; full = s & (k.mask.sum(1) == 11); y = k.ey[full]; n = np.bincount(y % 12, minlength=12); a = stats.chisquare(n)
        s5 = ((k.ey - 4) % 10)[s] // 2; cs = ((k.cy - 4) % 10) // 2; ex = np.array([((cs == i) & k.mask)[s].sum(1).__truediv__(k.mask[s].sum(1)).sum() for i in range(5)]); x = stats.chisquare(np.bincount(s5, minlength=5), ex * s.sum() / ex.sum())
        o.append((c, e, full.sum(), a.statistic, a.pvalue, *(np.roll(n, -4) / n.sum() * 12), x.statistic, x.pvalue, *(np.bincount(s5, minlength=5) / ex)))
    o = pd.DataFrame(o, columns=["cohort", "event", "n", "chi2_branch", "p_branch", *["rel_" + b for b in "zi chou yin mao chen si wu wei shen you xu hai".split()], "chi2_elem", "p_elem", *["rel_" + b for b in "wood fire earth metal water".split()]]); o.to_csv(RES / f"event_year_skew_{MODE}.csv", index=False); print(o.T.to_string())
