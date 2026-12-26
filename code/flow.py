"""Cohort flow (query rows -> day-precision, eligible events -> analysed people), overlaps and headcounts."""
from build_events import *
R = HERE / "raw"; o = []; F = {}
SRC = {("WD", "death_sudden"): ["death_sudden"], ("WD", "marriage"): ["marriage"], ("WD", "divorce"): ["divorce"], ("WD", "career_peak"): ["career_peak"], ("EA", "death_all"): ["ea_death_" + k for k in ("KR", "JP", "CN", "TW")], ("EA", "marriage"): [], ("EA", "divorce"): [], ("FAM", "father_death"): ["father_death"], ("FAM", "mother_death"): ["mother_death"], ("FAM", "child_birth"): ["child_birth"]}
for m in ("capped", "complete"):
    F[m] = frames(m)
    for (c, e), fs in SRC.items():
        k = Cohort(*F[m][c], year_only="calendar") if (m, c) not in F else F[m, c]; F[m, c] = k; E = F[m][c][1]; E = E[E.event_type == e]; s = k.et == e
        rows = sum(len(pd.read_parquet(R / f"ev_{f}.parquet")) for f in fs) if m == "complete" and fs else np.nan
        day = sum((pd.read_parquet(R / f"ev_{f}.parquet").ep == "11").sum() for f in fs) if m == "complete" and fs else np.nan
        o.append((m, c, e, rows, day, len(E), E.person_id.nunique(), s.sum(), len(np.unique(k.pi[s])), k.mask[s].sum(1).mean()))
d = pd.DataFrame(o, columns="mode cohort event query_rows day_precision_rows eligible_events eligible_people analysed_events analysed_people mean_comparison_years".split()); d.to_csv(RES / "flow.csv", index=False); print(d.to_string())
h = []
for m in ("capped", "complete"):
    q = {c: set(F[m][c][0].person_id.str.split("_").str[1]) for c in ("WD", "EA", "FAM")}; cp = F[m]["couples"]
    if "p1" in cp: q["CPL"] = set(cp.p1) | set(cp.p2)
    if m == "complete": q["OCC"] = set(__import__("occ_common").complete().p); h.append((m, "any dated event", len(q["WD"] | q["EA"] | q["FAM"]))); h.append((m, "events or occupation or couple", len(set().union(*q.values()))))
    ks = list(q)
    for i, a in enumerate(ks):
        h.append((m, a, len(q[a])))
        for b in ks[i + 1:]: h.append((m, f"{a} & {b}", len(q[a] & q[b])))
    h.append((m, "couples", len(cp))); h.append((m, "couples divorced", int(cp.is_divorced.sum()))); h.append((m, "eminence", len(F[m]["people_ord"])))
    E = pd.concat([F[m][c][1] for c in ("WD", "EA", "FAM")])
h = pd.DataFrame(h, columns=["mode", "group", "n"]); h.to_csv(RES / "headcount.csv", index=False); print(h.to_string())
p = []
for f in sorted(R.glob("ev_*.parquet")):
    x = pd.read_parquet(f)
    if "ep" in x: p.append((f.stem[3:], len(x), *(100 * (x.ep == k).mean() for k in ("9", "10", "11")), 100 * (x.e.str[5:] == "01-01").mean()))
p = pd.DataFrame(p, columns="query rows pct_year pct_month pct_day pct_jan1".split()); p.to_csv(RES / "date_precision.csv", index=False); print(p.round(2).to_string())

b = pd.concat([pd.read_parquet(f)[["p", "d", "g"]] for f in sorted(R.glob("ev_*.parquet")) if "ep" in pd.read_parquet(f)] + [pd.read_parquet(R / "occupation_complete.parquet")[["p", "d", "g"]]]).dropna(); b = b[b.g.isin(["Q6581097", "Q6581072"])].drop_duplicates(["p", "d"]); n = b.p.nunique(); c = b[~b.duplicated("p", keep=False)]; k = c.d.str[8:] == "01"; r = c[~k].d.between("1880-01-01", "2002-12-31")
e = pd.DataFrame([("all", n), ("conflicting", n - len(c)), ("day1", int(k.sum())), ("outside", int((~r).sum())), ("left", int(r.sum()))], columns=["step", "n"]); e.to_csv(RES / "eminence_flow.csv", index=False); print(e.to_string())
