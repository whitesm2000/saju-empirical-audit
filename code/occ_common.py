"""Occupation samples (truncated as extracted; complete enumeration) and stratified estimators."""
from common import *
OCC6 = ["athlete", "politician", "scientist", "actor", "writer", "composer_musician"]
SPEC = [("actor","has_dohwa"),("actor","tgg_1"),("composer_musician","has_hwagae"),("writer","has_hwagae"),("writer","tgg_4"),("athlete","has_yeokma"),("athlete","has_yangin"),("athlete","tgg_0"),("politician","tgg_3"),("scientist","tgg_4")]
SPEC_EA = [("singer","has_dohwa"),("singer","tgg_1"),("actor","has_dohwa"),("actor","tgg_1"),("athlete","has_yeokma"),("athlete","has_yangin"),("politician","tgg_3"),("writer","has_hwagae"),("writer","tgg_4")]
NAT = pd.read_parquet(HERE / "data/natal.parquet")
def attach(d):
    d["ord"] = ordv(d.birth_year, d.birth_month, d.birth_day); return d.merge(NAT, on="ord", how="inner")
def truncated():
    p = pd.read_parquet(DATA / "wd_people.parquet"); p = p[p.occ_group != "other"].copy()
    for o in OCC6: p["o_" + o] = (p.occ_group == o).astype(np.int8)
    return attach(p.reset_index(drop=True))
def complete(occs=OCC6, countries=None, lo=1920, hi=1994, raw=False):
    r = pd.read_parquet(HERE / "raw/occupation_complete.parquet"); r = r[r.occ.isin(occs)]
    if countries: r = r[r.c.isin(countries)]
    r = r.dropna(subset=["d", "p", "g"])
    r = r[r.groupby("p").d.transform("nunique") == 1]  # drop people with conflicting birth dates
    m = pd.crosstab(r.p, r.occ).clip(upper=1).astype(np.int8).add_prefix("o_")
    b = r.sort_values(["p", "d", "c"]).drop_duplicates("p").set_index("p")
    d = b[["d", "g", "c"]].join(m).reset_index(); t = d.d.str.split("-", expand=True).astype(int)
    d["birth_year"], d["birth_month"], d["birth_day"] = t[0], t[1], t[2]; d["gender"] = np.where(d.g == "Q6581097", "M", "F"); d["country"] = d.c
    d = d[d.birth_year.between(lo, hi)]
    if not raw: d = d[d.birth_day != 1]
    return attach(d.reset_index(drop=True))
def strata(d, keys): return d.groupby(keys, sort=False).ngroup().to_numpy()
def informative(y, s):
    n = np.bincount(s); k = np.bincount(s, y); ok = (k > 0) & (k < n); return ok[s]
def fe(y, x, s):
    """within-stratum demeaned LPM slope and OLS p-value (degrees of freedom net of the strata)"""
    k = informative(y, s); y, x, s = y[k].astype(float), x[k].astype(float), np.unique(s[k], return_inverse=True)[1]
    n = np.bincount(s); y = y - (np.bincount(s, y) / n)[s]; x = x - (np.bincount(s, x) / n)[s]
    b = x @ y / (x @ x); e = y - b * x; df = len(y) - len(n) - 1; se = np.sqrt(e @ e / df / (x @ x)); return b, 2 * stats.t.sf(abs(b / se), df), len(y), se
def mh(y, x, s):
    """Mantel-Haenszel common odds ratio with Robins-Breslow-Greenland 95% CI and p"""
    a = np.bincount(s, y * x); b = np.bincount(s, (1 - y) * x); c = np.bincount(s, y * (1 - x)); d = np.bincount(s, (1 - y) * (1 - x)); n = a + b + c + d
    R, S, P, Q = a * d / n, b * c / n, (a + d) / n, (b + c) / n; o = R.sum() / S.sum()
    v = (P * R).sum() / (2 * R.sum() ** 2) + (P * S + Q * R).sum() / (2 * R.sum() * S.sum()) + (Q * S).sum() / (2 * S.sum() ** 2)
    z = np.log(o) / np.sqrt(v); return o, np.exp(np.log(o) - 1.96 * v ** .5), np.exp(np.log(o) + 1.96 * v ** .5), 2 * stats.norm.sf(abs(z))
def smooth(d):
    a = 2 * np.pi * np.array([D.date.fromordinal(int(o)).timetuple().tm_yday for o in d.ord]) / 365.25; z = (d.birth_year - d.birth_year.mean()) / d.birth_year.std()
    return np.column_stack([np.ones(len(d)), z, np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a), d.gender == "M"]).astype(float)
def irls(X, y, it=30):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        m = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); w = m * (1 - m) + 1e-10; H = np.linalg.pinv((X.T * w) @ X); st = H @ (X.T @ (y - m)); b += st
        if np.abs(st).max() < 1e-8: break
    return b, np.sqrt(np.diag(H)), m
