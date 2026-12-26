"""Person/event frames for the capped (archived) and complete (dated dump, day-precision) cohorts."""
import hashlib
from common import *
def split(p): return "train" if int(hashlib.sha256(p.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"
def frames(mode):
    rd = lambda n: pd.read_parquet(DATA / n)
    if mode == "capped":
        F = {"WD": (rd("wd_people.parquet"), rd("wd_events.parquet")), "EA": (rd("ea_people.parquet"), rd("ea_events.parquet")), "FAM": (rd("wd_family_people.parquet"), rd("wd_family_events.parquet"))}
        c = pd.concat([F["WD"][0], F["EA"][0]]); c = c.assign(q=c.person_id.str.split("_").str[1]).drop_duplicates("q"); c = c[c.birth_day != 1]
        F["people_ord"] = ordv(c.birth_year, c.birth_month, c.birth_day); F["couples"] = rd("wd_couples.parquet"); return F
    R = HERE / "raw"; ev = lambda k: pd.read_parquet(R / f"ev_{k}.parquet").assign(kind=k); g = {"Q6581097": "M", "Q6581072": "F"}
    allb = []
    def clean(f):
        f = f[f.g.isin(g)].dropna(subset=["d"]).copy(); f["ep"] = f.ep.astype(float); allb.append(f[["p", "d", "g"]]); f = f[(f.ep == 11) & f.e.notna()]
        return f[(f.d.str[5:] != "01-01") & (f.e.str[5:] != "01-01")]
    def pe(L, pre):
        f = pd.concat([clean(x) for x in L]); n = f.groupby("p").d.transform("nunique"); m = f.groupby("p").g.transform("nunique"); f = f[(n == 1) & (m == 1)]
        if "x" not in f: f["x"] = None
        P = f.sort_values("x").drop_duplicates("p"); b = P.d.str.split("-", expand=True).astype(int); P = pd.DataFrame({"person_id": pre + P.p, "gender": P.g.map(g), "birth_year": b[0], "birth_month": b[1], "birth_day": b[2], "death_year": P.x.str[:4].astype(float)}); P["split"] = [split(p) for p in P.person_id]
        t = f.e.str.split("-", expand=True).astype(int); E = pd.DataFrame({"person_id": pre + f.p, "event_type": f.kind, "event_year": t[0], "event_month": t[1], "event_day": t[2]}).drop_duplicates(["person_id", "event_type", "event_year"]); E = E.merge(P[["person_id", "split", "gender", "birth_year", "death_year"]], on="person_id")
        a = E.event_year - E.birth_year; lo = E.event_type.map({"marriage": 15, "divorce": 15, "career_peak": 15, "death_sudden": 1, "death_all": 11, "father_death": 15, "mother_death": 15, "child_birth": 18}); hi = E.event_type.map({"father_death": 75, "mother_death": 75, "child_birth": 55}).fillna(115); hi = hi.where(~((E.event_type == "child_birth") & (E.gender == "F")), 46)
        E = E[(a >= lo) & (a <= hi) & (E.event_year <= 2024)]; alive = E.death_year.isna() | (E.event_year <= E.death_year) | E.event_type.str.startswith("death"); E = E[alive].reset_index(drop=True); return P[P.person_id.isin(E.person_id)].reset_index(drop=True), E
    mar, div = ev("marriage"), ev("divorce"); ea = set(pd.concat([pd.read_parquet(R / f"ev_ea_person_{k}.parquet") for k in ("KR", "JP", "CN", "TW")]).p)
    F = {"WD": pe([mar, div, ev("death_sudden"), ev("career_peak")], "wd_"), "FAM": pe([ev("father_death"), ev("mother_death"), ev("child_birth")], "fam_")}
    F["EA"] = pe([pd.concat([ev("ea_death_" + k) for k in ("KR", "JP", "CN", "TW")]).assign(kind="death_all"), mar[mar.p.isin(ea)], div[div.p.isin(ea)]], "ea_")
    o = pd.read_parquet(R / "occupation_complete.parquet"); b = pd.concat(allb + [o[["p", "d", "g"]]]).dropna().drop_duplicates(["p", "d"]); b = b[~b.duplicated("p", keep=False)]; b = b[(b.d.str[8:] != "01") & b.d.between("1880-01-01", "2002-12-31")]; F["people_ord"] = np.array([D.date.fromisoformat(x).toordinal() for x in b.d])
    c = pd.concat([ev("couple_divorced").assign(is_divorced=1), ev("couple_death").assign(is_divorced=0)]); c = c[c.g.isin(g) & c.g2.isin(g) & c.d2.between("1880-01-01", "2000-12-31") & (c.p != c.q)]; sw = (c.g == "Q6581072") & (c.g2 == "Q6581097"); a = c.copy(); a.loc[sw, ["p", "d", "g", "q", "d2", "g2"]] = c.loc[sw, ["q", "d2", "g2", "p", "d", "g"]].to_numpy(); a["k"] = np.where(a.p < a.q, a.p + a.q, a.q + a.p)
    a = a.sort_values(["k", "is_divorced"], ascending=[True, False]).drop_duplicates("k"); a = a[(a.d.str[5:] != "01-01") & (a.d2.str[5:] != "01-01")].reset_index(drop=True); x, y = (a[k].str.split("-", expand=True).astype(int) for k in ("d", "d2")); F["couples"] = pd.DataFrame({"y1": x[0], "m1": x[1], "d1": x[2], "y2": y[0], "m2": y[1], "d2": y[2], "is_divorced": a.is_divorced, "p1": a.p, "p2": a.q}); return F
