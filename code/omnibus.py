"""Randomisation inference for the full rule set. usage: omnibus.py {capped|complete} n_perm [procs]
Reference distribution: birthdays reassigned among people of the same sexagenary birth year (timing), random days of the birth
month (eminence), partners reassigned within the second partner's birth year (pairing), outcomes redrawn from the covariate
model (divorce), feature vectors reassigned within strata (occupations). A person's reassigned birthday is the same in every
cohort. The mean and SD of a statistic over the replicates give its expectation, standard error and p-value."""
import os, sys, time; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import multiprocessing as mp
from occ_common import *
from build_events import frames
HYP = {"WD": pd.read_csv(OLD / "annual_global.csv"), "EA": pd.read_csv(OLD / "annual_east_asia.csv"), "FAM": pd.read_csv(OLD / "family.csv")}
WOL = pd.read_csv(OLD / "monthly.csv"); EMI = [c for c in NAT if c.startswith("sp_")]; assert len(EMI) == 18
PAIR = ["day_stem_combine","day_branch_yukhap","day_branch_samhap","day_branch_clash","day_branch_wonjin","day_branch_punish","day_cheonguk_jichung","day_stem_generate","day_stem_control","elem_complementarity","combined_elem_entropy","yongsin_mutual_score","yongsin_elem_supply","johu_complement","gunghap_composite_score"]
DIV = ["gunghap_composite_score","day_stem_combine","day_branch_yukhap","day_branch_clash","day_branch_wonjin","day_cheonguk_jichung","year_samhap","year_clash","year_wonjin","yongsin_mutual_score","day_only_elem_comp","elem_complementarity"]
O0 = int(NAT.ord[0]); NA = {c: NAT[c].to_numpy() for c in ("ys","yb","ms","mb","ds","db","yongsin_elem","is_winter_birth","is_summer_birth")}; EL = NAT[["elem_wood","elem_fire","elem_earth","elem_metal","elem_water"]].to_numpy(); DOM = EL.argmax(1)
import calendar_engine as se
def mat(f, n): return np.array([[f(i, j) for j in range(n)] for i in range(n)], float)
CL, HX, WJ = (mat(lambda i, j, d=d: d.get(i) == j, 12) for d in (se.BRANCH_CLASH, se.BRANCH_SIX_COMBINE, se.BRANCH_WONJIN)); PU = mat(lambda i, j: (i, j) in se.PUNISHMENT_PAIRS, 12); SM = mat(lambda i, j: i != j and any({i, j} <= t for t, _ in se.TRIADS), 12)
SC, SX = mat(lambda i, j: se.STEM_COMBINE.get(i) == j, 10), mat(lambda i, j: se.STEM_CLASH.get(i) == j, 10); SE_, BE = np.array(se.STEM_ELEM), np.array(se.BRANCH_ELEM)
def pairf(a, b):
    """compatibility features for index arrays a, b into the natal table"""
    N = NA; f = {}; y, d, s = (N["yb"][a], N["yb"][b]), (N["db"][a], N["db"][b]), (N["ds"][a], N["ds"][b]); e = (SE_[s[1]] - SE_[s[0]]) % 5
    f["day_stem_combine"] = SC[s]; f["day_branch_yukhap"] = HX[d]; f["day_branch_samhap"] = SM[d]; f["day_branch_clash"] = CL[d]; f["day_branch_wonjin"] = WJ[d]; f["day_branch_punish"] = PU[d]; f["day_cheonguk_jichung"] = SX[s] * CL[d]
    f["day_stem_generate"] = ((e == 1) | (e == 4)) * 1.; f["day_stem_control"] = ((e == 2) | (e == 3)) * 1.; v, w = EL[a], EL[b]
    f["elem_complementarity"] = 1 - (v * w).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1) + 1e-9); c = (v + w) / 2; f["combined_elem_entropy"] = -(c * np.log(c + 1e-12)).sum(1)
    ya, yb_ = N["yongsin_elem"][a].astype(int), N["yongsin_elem"][b].astype(int); r = np.arange(len(a)); f["yongsin_mutual_score"] = (DOM[b] == ya) * 1. + (DOM[a] == yb_); f["yongsin_elem_supply"] = w[r, ya] + v[r, yb_]
    f["johu_complement"] = N["is_winter_birth"][a] * N["is_summer_birth"][b] + N["is_summer_birth"][a] * N["is_winter_birth"][b]
    f["year_samhap"], f["year_clash"], f["year_wonjin"] = SM[y], CL[y], WJ[y]; g = f
    f["gunghap_composite_score"] = 1.5*g["day_stem_combine"]+1.5*g["day_branch_yukhap"]+g["day_branch_samhap"]+.8*SM[y]+.8*HX[y]+g["yongsin_mutual_score"]+.5*g["day_stem_generate"]+.5*g["johu_complement"]-1.5*g["day_branch_clash"]-1.5*g["day_branch_wonjin"]-2*g["day_cheonguk_jichung"]-g["day_branch_punish"]-.8*CL[y]-.8*WJ[y]
    p, q = (np.eye(5)[SE_[N["ds"][k]]] + np.eye(5)[BE[N["db"][k]]] for k in (a, b)); f["day_only_elem_comp"] = 1 - (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)
    return f
_ym = np.array([(D.date.fromordinal(o).year * 12 + D.date.fromordinal(o).month) for o in range(O0, O0 + len(NAT))]); MO = _ym[0]; ML = np.bincount(_ym - MO); MF = np.concatenate([[0], np.cumsum(ML)[:-1]])
_s = NAT[EMI].to_numpy(float); C0 = SYEAR[np.searchsorted(ORDS, D.date(1924, 6, 1).toordinal())]
_d = [D.date.fromordinal(o) for o in range(O0, O0 + len(NAT))]; _dm = np.array([d.day for d in _d]); _yr = np.array([d.year - 1800 for d in _d]); _wd = np.arange(O0, O0 + len(NAT)) % 7
DAY = [np.unique(g, return_inverse=True)[1] for g in (_dm + 32 * (_yr // 10), _wd + 7 * (_yr // 5), _dm + 32 * np.array([d.month for d in _d]), _ym - MO)]
def dayfit(w, it=12):
    """expected number of recorded births per date: month total x (day of month by decade) x (weekday by five years) x (calendar date)"""
    l = (_dm != 1) * 1.
    for _ in range(it):
        for g in DAY: a, b = np.bincount(g, w), np.bincount(g, l); l = l * np.divide(a, b, out=np.zeros(len(a)), where=b > 0)[g]
    return l
class Omni:
    def __init__(self, mode):
        self.mode = mode; F = frames(mode); self.co = {k: Cohort(*F[k], year_only="calendar") for k in ("WD", "EA", "FAM")}
        self.wol = {k: self.month_panel(F[k][1], self.co[k]) for k in ("WD", "EA")}
        q = pd.concat([pd.DataFrame({"q": F[k][0].person_id.str.split("_").str[1], "k": v, "d": self.co[k].date}) for k, v in (("WD", 1), ("EA", 2), ("FAM", 4))]); a = q.groupby("q", sort=False).agg(k=("k", "sum"), d=("d", "first")); self.ud = a.d.to_numpy(); self.us = SYEAR[self.ud] * 8 + a.k.to_numpy(); ix = pd.Series(np.arange(len(a)), index=a.index); self.ui = {k: ix[F[k][0].person_id.str.split("_").str[1]].to_numpy() for k in self.co}
        self.em = F["people_ord"] - O0; self.emc = np.bincount(self.em, minlength=len(NAT)); l = self.eml = dayfit(self.emc); k = l > 0; self.emm = np.bincount(_ym[self.em] - MO, minlength=len(ML)); self.phi = max(1, ((self.emc - l)[k] ** 2 / l[k]).sum() / (k.sum() - sum(len(np.unique(g[k])) for g in DAY))); cp = F["couples"]; self.ca, self.cb = ordv(cp.y1, cp.m1, cp.d1) - O0, ordv(cp.y2, cp.m2, cp.d2) - O0; self.y2 = cp.y2.to_numpy()
        s = cp[(cp.y1.between(1900, 1960)) & (cp.y2.between(1900, 1960)) & (cp.d1 != 1) & (cp.d2 != 1)]; self.dv = np.flatnonzero(cp.index.isin(s.index)); z = lambda v: (v - v.mean()) / v.std()
        dum = pd.get_dummies(pd.DataFrame({"a": (s.y1.clip(upper=1959) // 10).astype(str), "b": (s.y2.clip(upper=1959) // 10).astype(str)}), drop_first=True, dtype=float); self.dX = np.column_stack([np.ones(len(s)), z(s.y1), z(s.y2), z((s.y2 - s.y1).abs().astype(float)), (s.m1 == s.m2) * 1., dum]); self.dy = s.is_divorced.to_numpy(float); self.dm = irls(self.dX, self.dy)[2]
        f = pairf(self.ca[self.dv], self.cb[self.dv]); self.dq = {k: (f[k] if set(np.unique(f[k])) <= {0., 1.} else (f[k] - f[k].mean()) / f[k].std()) for k in DIV}; self.oc = []
        w = self.dm * (1 - self.dm); H = np.linalg.pinv((self.dX.T * w) @ self.dX); self.ds = {}; self.lor = {}
        for k, x in self.dq.items():  # score test: predictor made orthogonal to the covariates, one-step log odds ratio
            t = x - self.dX @ (H @ ((self.dX.T * w) @ x)); self.ds[k] = t / (t @ (w * t)); self.lor[k] = irls(np.column_stack([x, self.dX]), self.dy)[0][0]
        for d, sp, keys in ((truncated() if mode == "capped" else complete(), SPEC, ["birth_year", "birth_month", "gender"]), (self.ea_occ(), SPEC_EA, ["birth_year", "birth_month", "gender", "country"])):
            s = strata(d, keys); o = np.argsort(s, kind="stable"); inv = s[o]; n = np.bincount(inv); cols = sorted({v for _, v in sp}); X = d[cols].to_numpy(np.float32)[o]; L = []
            X = X - np.column_stack([np.bincount(inv, X[:, j]) / n for j in range(X.shape[1])]).astype(np.float32)[inv]  # stratum means and sums of squares do not change under permutation within strata
            for oc, v in sp: y = d["o_" + oc].to_numpy(float)[o]; k = informative(y, inv); j = cols.index(v); L.append((j, int(k.sum()), np.where(k, y - (np.bincount(inv, y) / n)[inv], 0).astype(np.float32), (X[k, j].astype(float) ** 2).sum()))
            self.oc.append((inv, X, L))
    def ea_occ(self):
        if self.mode == "complete": return complete(["singer", "actor", "athlete", "politician", "writer"], ["Q884", "Q17"], 1945, 2002)
        p = pd.read_parquet(DATA / "ea_people.parquet"); p = p[p.occ_group != "other"].reset_index(drop=True)
        for o in ("singer", "actor", "athlete", "politician", "writer"): p["o_" + o] = (p.occ_group == o).astype(int)
        return attach(p)
    def month_panel(self, E, c):
        """day-dated events: event month pillar index and the other eleven months of the same solar year"""
        import copy; E = E[(E.event_day != 1)].reset_index(drop=True); o = ordv(E.event_year, E.event_month, E.event_day) - O0; ok = (o >= 0) & (o < len(NAT)); E, o = E[ok], o[ok]; m = copy.copy(c); pid = {p: i for i, p in enumerate(c.P.person_id)}
        m.pi = np.array([pid[p] for p in E.person_id]); m.et = E.event_type.to_numpy(); off = (NA["mb"][o] - 2) % 12; st = ((NA["ys"][o] % 5) * 2 + 2) % 10
        k = lambda q: (6 * ((st[:, None] + q) % 10) - 5 * ((q + 2) % 12)) % 60
        al = k(np.tile(np.arange(12), (len(o), 1))); r = np.arange(len(o)); m.ek = al[r, off]; m.ck = np.stack([al[r, (off + j) % 12] for j in range(1, 12)], 1); m.mask = np.ones_like(m.ck, bool); return m
    def go(self, rng=None):
        """list of (family, outcome, rule, n, statistic, cases)"""
        out = []; R = rng is not None; ud = self.ud[shuffle_within(self.us, rng)] if R else self.ud
        sy = STARTS[C0 + rng.integers(0, 12, len(self.ud))] + 40 if R else ud
        for k in ("WD", "EA", "FAM"):
            c = self.co[k]; dt = ud[self.ui[k]]; ry = sy[self.ui[k]]
            def block(c, fam, et, g, pre, tab, nm):
                f = [pre + x for x in g.feature]; n = len(np.unique(c.pi[c.et == et])); sj = np.array([x.endswith("samjae") for x in f]); a, h = raw_diff(c, f, et, dt, tab, nm)
                if R and sj.any(): a[sj], h[sj] = raw_diff(c, [x for x in f if x.endswith("samjae")], et, ry, tab, nm)
                out.extend((fam, et, x, n, u, v) for x, u, v in zip(g.feature, a, h))
            for et, g in HYP[k].groupby("event_type", sort=False): block(c, "annual " + k, et, g, "yk_" if k == "FAM" else "", Y, FY)
            if k != "FAM":
                for et, g in WOL[WOL.cohort.str.startswith("Wiki" if k == "WD" else "East")].groupby("event_type", sort=False): block(self.wol[k], "monthly " + k, et, g, "", M, FM)
        w = self.emc  # people per date; replicates are multinomial draws from the fitted day model, with its residual overdispersion
        if R:
            w = np.zeros(len(NAT))
            for m in np.flatnonzero(self.emm): j = slice(MF[m], MF[m] + ML[m]); q = self.eml[j]; w[j] = q + self.phi ** .5 * (rng.multinomial(self.emm[m], q / q.sum()) - q)
            w = np.maximum(w, 0)
        l = dayfit(w); v = (w - l) @ _s / len(self.em); out += [("eminence", "-", x[3:], len(self.em), a, 1e9) for x, a in zip(EMI, v)]
        b = self.cb[shuffle_within(self.y2, rng)] if R else self.cb; q = pairf(self.ca, b); out += [("pairing", "-", k, len(b), q[k].mean(), q[k].sum()) for k in PAIR]
        y = (rng.random(len(self.dy)) < self.dm) * 1. if R else self.dy
        for k in DIV: x = self.dq[k]; out.append(("divorce", "-", k, len(y), self.ds[k] @ (y - self.dm), x.sum() if set(np.unique(x)) <= {0., 1.} else 1e9))
        for nm, (inv, X, L), sp in zip(("occupation WD", "occupation EA"), self.oc, (SPEC, SPEC_EA)):
            if R: X = X[np.argsort(inv + rng.random(len(inv)))]
            out += [(nm, o, vv, k, np.dot(X[:, j], yd) / xx, 1e9) for (j, k, yd, xx), (o, vv) in zip(L, sp)]
        return out
def stat(p, fam):
    q = pd.Series(p).groupby(fam).transform(lambda v: bh(v)); return dict(n05=(p < .05).sum(), ks=stats.kstest(p, "uniform").statistic, median=np.median(p), minp=p.min(), fdr_family=(q < .05).sum(), fdr_pooled=(bh(p) < .05).sum())
def one(s): return np.array([(r[4], r[5]) for r in W.go(np.random.default_rng(1000 + s))])
if __name__ == "__main__":
    mode, B = sys.argv[1], int(sys.argv[2]); t0 = time.time(); W = Omni(mode); obs = pd.DataFrame(W.go(), columns=["family", "outcome", "rule", "n", "stat", "cases"]); print("phi", W.phi); obs.loc[obs.family == "eminence", "reference"] = W.eml @ _s / len(W.em); print("setup", round(time.time() - t0, 1), len(obs), flush=True); t0 = time.time()
    with mp.get_context("fork").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as pool: R = np.stack(pool.map(one, range(B), chunksize=4))
    N, ec = R[:, :, 0], R[:, :, 1].mean(0); mu, sd = N.mean(0), N.std(0, ddof=1); fam = obs.family.to_numpy(); sparse = ec < 10
    obs["null_mean"], obs["est"], obs["se"], obs["expected_cases"], obs["null_skew"] = mu, obs.stat - mu, sd, ec, stats.skew(N)
    A = np.vstack([obs.stat.to_numpy(), N]); dev = np.abs(A - mu); Pz = 2 * stats.norm.sf(dev / sd); rk = np.empty_like(Pz)
    for j in range(A.shape[1]): o_ = np.sort(dev[1:, j]); ge = B - np.searchsorted(o_, dev[:, j] - 1e-12); rk[:, j] = np.r_[(1 + ge[0]) / (B + 1), ge[1:] / B]
    P = np.where(sparse, np.minimum(rk, 1), Pz); obs["p"], obs["p_rank"] = P[0], rk[0]; P = P[1:]
    obs["odds_ratio"] = [np.exp(W.lor[r]) if f == "divorce" else np.nan for f, r in zip(obs.family, obs.rule)]
    obs["q_family"] = obs.groupby("family").p.transform(lambda v: bh(v)); obs["q_pooled"] = bh(obs.p); obs["q_by"] = by(obs.p); obs["p_minp_adjusted"] = [(1 + (P.min(1) <= x).sum()) / (B + 1) for x in obs.p]; obs["null_rejection_rate"] = (P < .05).mean(0)
    so = np.sort(P, 1); lv = [a for a in np.geomspace(.0002, .025, 80) if ((so >= np.quantile(so, a, 0)) & (so <= np.quantile(so, 1 - a, 0))).all(1).mean() >= .95]; a = max(lv) if lv else 0.  # too few replicates: use their range
    pd.DataFrame({"rank": np.arange(1, so.shape[1] + 1), "p_obs": np.sort(obs.p), "median": np.median(so, 0), "lo_point": np.quantile(so, .025, 0), "hi_point": np.quantile(so, .975, 0), "lo_sim": np.quantile(so, a, 0), "hi_sim": np.quantile(so, 1 - a, 0)}).to_csv(RES / f"omnibus_{mode}_envelope.csv", index=False)
    o = stat(obs.p.to_numpy(), fam); R = pd.DataFrame([stat(p, fam) for p in P]); S = pd.DataFrame([{"statistic": k, "observed": o[k], "null_mean": R[k].mean(), "null_2.5": R[k].quantile(.025), "null_97.5": R[k].quantile(.975), "p_perm": (1 + ((R[k] >= o[k]) if k not in ("median", "minp") else (R[k] <= o[k])).sum()) / (B + 1)} for k in o]); S["B"] = B; S["sim_level"] = a
    obs.to_csv(RES / f"omnibus_{mode}_tests.csv", index=False); S.to_csv(RES / f"omnibus_{mode}_calibration.csv", index=False)
    print("perm", round(time.time() - t0, 1)); print(S.round(4).to_string()); print(obs.groupby("family").agg(tests=("p", "size"), nmin=("n", "min"), nmax=("n", "max"), p05=("p", lambda v: (v < .05).sum()), minq=("q_family", "min"), nullrate=("null_rejection_rate", "mean"), nullmax=("null_rejection_rate", "max")).round(3).to_string()); print("sparse", obs[sparse][["family", "outcome", "rule", "n", "expected_cases", "p", "p_rank"]].round(3).to_string()); print(obs[(obs.p < .05) | (obs.p_rank < .05)].round(5).drop(columns=["q_by"]).to_string()); print("max |p - p_rank|", np.abs(obs.p - obs.p_rank).max())
