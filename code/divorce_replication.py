"""Test of the three divorce associations found among couples with a recorded cause of ending, in couples not used before.
Fixed before the query was run (25 December 2026): couples whose marriage has an end date but no recorded end cause; both births of
day precision, 1900-1960, not on day 1; "divorced" = the marriage ended in a calendar year before the first death of either
partner (or both alive), "until death" = it ended in the year of the first death, all others dropped; same covariates, same score
test, same three features, two-sided, Holm correction over three. The other nine features are listed for completeness."""
from omnibus import *
from fetch_complete_events import fetch, B as PB, dt
P0 = HERE / "raw/couple_enddate.parquet"
Q = f"SELECT ?p ?d ?g ?q ?d2 ?g2 ?e ?x ?x2 WHERE {{ ?p p:P26 ?s . ?s ps:P26 ?q ; pq:P582 ?e . FILTER NOT EXISTS {{ ?s pq:P1534 ?c }} {PB} {dt('?d','1900-01-01','1960-12-31')} ?q wdt:P31 wd:Q5; wdt:P21 ?g2; p:P569/psv:P569 ?n2 . ?n2 wikibase:timeValue ?d2 ; wikibase:timePrecision 11 . {dt('?d2','1900-01-01','1960-12-31')} OPTIONAL{{?p wdt:P570 ?x}} OPTIONAL{{?q wdt:P570 ?x2}} }}"
if not P0.exists():
    f = fetch(Q); f.columns = [c.strip("?") for c in f.columns]
    for c in f: f[c] = f[c].str.extract(r"/entity/(Q\d+)>")[0] if c in ("p", "q", "g", "g2") else f[c].str.extract(r"(\d{4}-\d\d-\d\d)T")[0]
    f.to_parquet(P0, index=False)
f = pd.read_parquet(P0); print("rows", len(f)); f["k"] = np.where(f.p < f.q, f.p + f.q, f.q + f.p)
old = frames("complete")["couples"]; ok_ = set(np.where(old.p1 < old.p2, old.p1 + old.p2, old.p2 + old.p1)); f = f[~f.k.isin(ok_) & (f.p != f.q) & f.e.notna() & f.g.isin(["Q6581097", "Q6581072"]) & f.g2.isin(["Q6581097", "Q6581072"])]
f = f[(f.groupby("k").d.transform("nunique") <= 2)]; Y4 = lambda c: f[c].str[:4].astype(float); e, x = Y4("e"), np.fmin(Y4("x"), Y4("x2")); f["o"] = np.where(x.isna() | (e < x), 1., np.where(e == x, 0., np.nan))
f = f.dropna(subset=["o"]); f = f[f.groupby("k").o.transform("nunique") == 1]; sw = (f.g == "Q6581072") & (f.g2 == "Q6581097"); a = f.copy(); a.loc[sw, ["d", "g", "d2", "g2", "p", "q"]] = f.loc[sw, ["d2", "g2", "d", "g", "q", "p"]].to_numpy()
n1 = a.groupby("k")[["d", "d2"]].transform("nunique").max(axis=1); a = a[n1 == 1].drop_duplicates("k"); a = a[(a.d.str[8:] != "01") & (a.d2.str[8:] != "01")]
u, v = (a[c].str.split("-", expand=True).astype(int) for c in ("d", "d2")); s = pd.DataFrame(dict(y1=u[0], m1=u[1], y2=v[0], m2=v[1])); y = a.o.to_numpy(); z = lambda t: (t - t.mean()) / t.std()
X = np.column_stack([np.ones(len(s)), z(s.y1), z(s.y2), z((s.y2 - s.y1).abs().astype(float)), (s.m1 == s.m2) * 1., pd.get_dummies(pd.DataFrame({"a": (s.y1.clip(upper=1959) // 10).astype(str), "b": (s.y2.clip(upper=1959) // 10).astype(str)}), drop_first=True, dtype=float)])
F = pairf(ordv(u[0], u[1], u[2]) - O0, ordv(v[0], v[1], v[2]) - O0); m = irls(X, y)[2]; w = m * (1 - m); H = np.linalg.pinv((X.T * w) @ X); o = []; T = pd.read_csv(RES / "omnibus_complete_tests.csv").query("family=='divorce'").set_index("rule")
for k in DIV:
    x = F[k]; x = x if set(np.unique(x)) <= {0., 1.} else (x - x.mean()) / x.std(); t = x - X @ (H @ ((X.T * w) @ x)); b, se = irls(np.column_stack([x, X]), y)[:2]
    o.append((k, len(y), int(y.sum()), t @ (y - m) / np.sqrt(t @ (w * t)), np.exp(b[0]), np.exp(b[0] - 1.96 * se[0]), np.exp(b[0] + 1.96 * se[0]), T.odds_ratio[k], T.p[k]))
o = pd.DataFrame(o, columns="rule n divorced z odds_ratio lo hi original_or original_p".split()); o["p"] = 2 * stats.norm.sf(o.z.abs()); M = o.rule.isin(["day_stem_combine", "day_branch_clash", "elem_complementarity"]); r = o.p[M].rank(); o.loc[M, "p_holm"] = [min(1, max(p * (4 - j) for p, j in zip(o.p[M], r) if j <= i)) for i in r]
o.to_csv(RES / "divorce_replication.csv", index=False); print(o.round(4).to_string())
