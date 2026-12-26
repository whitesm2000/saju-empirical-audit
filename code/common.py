"""Shared loaders: vectorised within-person panels built from the pre-computed calendar tables."""
import datetime as D, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent.parent; ROOT = HERE; DATA = ROOT / "data"; RES = HERE / "results"
OLD = ROOT / "archived_tables"

_z = np.load(HERE / "data/timing.npz")
ORDS, Y, M, FY, FM = _z["ords"], _z["Y"], _z["M"], [str(x) for x in _z["fy"]], [str(x) for x in _z["fm"]]
def ordv(y, m, d): return np.array([D.date(int(a), int(b), int(c)).toordinal() for a, b, c in zip(y, m, d)])
def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    r = np.empty(n); r[o] = np.minimum(q, 1); return r
def by(p): return np.minimum(bh(p) * np.sum(1 / np.arange(1, len(p) + 1)), 1)
def tp(x, axis=0):
    """two-sided one-sample t-test p and t"""
    n = x.shape[axis]; s = x.std(axis=axis, ddof=1) / np.sqrt(n); m = x.mean(axis=axis)
    t = np.divide(m, s, out=np.zeros_like(m), where=s > 0); return 2 * stats.t.sf(np.abs(t), n - 1), t
class Cohort:
    """events -> (chart row, gender, event year, up to 12 control years + mask); person index for averaging"""
    def __init__(self, P, E, referent="original", year_only="previous"):
        """year_only: 'previous' = as archived (1 January dates fall before the solar new year); 'calendar' = use the stated year"""
        if isinstance(P, str): P = pd.read_parquet(DATA / P); E = pd.read_parquet(DATA / E)
        self.P = P; pid = {p: i for i, p in enumerate(P.person_id)}
        self.date = np.searchsorted(ORDS, ordv(P.birth_year, P.birth_month, P.birth_day)); self.g = (P.gender == "F").to_numpy().astype(int)
        E = E.reset_index(drop=True); early = (E.event_month == 1) | ((E.event_month == 2) & (E.event_day < 4)); early &= (year_only == "previous") | ~((E.event_month == 1) & (E.event_day == 1)); sy = (E.event_year - early).to_numpy()
        same = {}
        for p, t, y in zip(E.person_id, E.event_type, sy): same.setdefault((p, t), set()).add(y)
        ctr = np.full((len(E), 12), -1)
        for i, (p, t, y, b, dd) in enumerate(zip(E.person_id, E.event_type, sy, E.birth_year, E.death_year)):
            death = t in ("death_all", "death_sudden")
            if not death and y < b + 15 and year_only != "previous": continue  # adult events only
            if referent == "bidirectional" and death: c = [v for v in range(y - 6, y + 6) if v != y and b + 1 <= v <= 2024]
            elif referent == "stratified":
                s = 1900 + 12 * ((y - 1900) // 12); c = [v for v in range(s, s + 12) if v != y and b + 1 <= v <= 2024]
            elif death: c = [v for v in range(y - 11, y) if v >= b + 1]
            else:
                mx = int(dd) if pd.notna(dd) else 2024; mn = b + 15; lo, hi = y - 6, y + 5
                if hi > mx: lo -= hi - mx; hi = mx
                if lo < mn: s = mn - lo; lo += s; hi = min(mx, hi + s)
                c = [v for v in range(lo, hi + 1) if v != y and mn <= v <= mx and v not in same[p, t]]
            if len(c) >= 6: ctr[i, :len(c)] = c
        ok = ctr[:, 5] >= 0; self.all_events = len(E); E = E[ok].reset_index(drop=True); self.E = E
        self.ey = sy[ok]; self.cy = ctr[ok]; self.mask = self.cy >= 0; self.pi = np.array([pid[p] for p in E.person_id]); self.et = E.event_type.to_numpy()
        self.test = (E.split == "test").to_numpy()
        k = lambda v: (v - 1984) % 60
        self.ek, self.ck = k(self.ey), k(self.cy)
    def delta(self, feats, et, donor=None, tab=Y, names=FY):
        """person-averaged event-minus-control difference; donor = person permutation of charts"""
        s = self.et == et; pi = self.pi[s]; src = pi if donor is None else donor[pi]
        j = [names.index(f) for f in feats]; T = tab[self.date[src], self.g[src]][:, :, j].astype(np.float32) / 10
        r = np.arange(len(pi)); ev = T[r, self.ek[s]]; m = self.mask[s][:, :, None]
        ct = (T[r[:, None], self.ck[s]] * m).sum(1) / m.sum(1)
        u, inv = np.unique(pi, return_inverse=True); n = np.bincount(inv)[:, None]
        agg = lambda v: np.stack([np.bincount(inv, v[:, c]) for c in range(v.shape[1])], 1) / n
        return agg(ev), agg(ct)

_n = pd.read_parquet(HERE / "data/natal.parquet", columns=["ord", "ys", "yb", "ms", "mb"])
_y = np.array([D.date.fromordinal(int(o)).year - (D.date.fromordinal(int(o)).timetuple().tm_yday < 60 and b != (D.date.fromordinal(int(o)).year - 4) % 12) for o, b in zip(ORDS, _n.yb[: len(ORDS)])])
assert (_n.ord.to_numpy()[: len(ORDS)] == ORDS).all()
SY0 = _y.min(); SYEAR = _y - SY0; _cnt = np.bincount(SYEAR)
STARTS = np.searchsorted(SYEAR, np.arange(len(_cnt)))
def raw_diff(c, feats, et, date=None, tab=Y, names=FY):
    """mean over persons of the person-averaged event-minus-comparison difference (one value per rule), and the number of
    event years in which the rule applies; date = calendar-table row of each person's (possibly reassigned) birthday"""
    s = c.et == et; pi = c.pi[s]; dt = (c.date if date is None else date)[pi]; g = c.g[pi]; r = np.arange(len(pi)); m = c.mask[s]; n = m.sum(1); ek, ck = c.ek[s], c.ck[s]
    w = 1 / np.bincount(pi, minlength=len(c.P))[pi]; w = w / w.sum(); out, hits = [], []
    for f in feats:
        j = names.index(f); e = tab[dt, g, ek, j] / 10; out.append(w @ (e - (tab[dt[:, None], g[:, None], ck, j] / 10 * m).sum(1) / n)); hits.append(e.sum())
    return np.array(out), np.array(hits)
def shuffle_within(strata, rng):
    """random permutation of indices within strata (integer codes)"""
    o = np.argsort(strata, kind="stable"); q = np.lexsort((rng.random(len(strata)), strata)); r = np.empty(len(strata), int); r[o] = q; return r
