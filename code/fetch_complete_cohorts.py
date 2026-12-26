"""Complete (un-truncated) enumeration of the occupation cohorts and uncapped row counts for every
original extraction query, from the QLever index of a dated Wikidata dump. Read-only public CC0 data."""
import concurrent.futures as cf, datetime, io, json, sys
from pathlib import Path
import pandas as pd, requests
HERE = Path(__file__).resolve().parent.parent
URL = "https://qlever.dev/api/wikidata"
PRE = """PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/> PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/> PREFIX psv: <http://www.wikidata.org/prop/statement/value/>
PREFIX wikibase: <http://wikiba.se/ontology#> PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> PREFIX schema: <http://schema.org/> """
def run(q):
    r = requests.get(URL, params={"query": PRE + q}, headers={"Accept": "text/tab-separated-values", "User-Agent": "research-client/1.0"}, timeout=110)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), sep="\t", dtype=str)
def dt(v, lo, hi): return f'FILTER({v}>="{lo}T00:00:00Z"^^xsd:dateTime && {v}<="{hi}T23:59:59Z"^^xsd:dateTime)'
G = "FILTER(?g IN (wd:Q6581097, wd:Q6581072))"
DOB = "p:P569/psv:P569 ?n . ?n wikibase:timeValue ?d ; wikibase:timePrecision 11 ."
OCC = {"athlete": "Q937857", "politician": "Q82955", "scientist": "Q169470", "actor": "Q33999", "writer": "Q36180", "composer_musician": "Q36834", "singer": "Q177220"}
def occ(name):
    lo, hi = ("1945-01-02", "2002-12-31") if name == "singer" else ("1920-01-01", "2002-12-31")
    f = run(f"SELECT ?p ?d ?g ?c WHERE {{ ?p wdt:P106 wd:{OCC[name]}; wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P27 ?c; {DOB} {G} {dt('?d', lo, hi)} }}")
    f.columns = ["p", "d", "g", "c"]
    for k in "pgc": f[k] = f[k].str.extract(r"/entity/(Q\d+)>")[0]
    f["d"] = f["d"].str.extract(r"(\d{4}-\d\d-\d\d)T")[0]
    f["occ"] = name
    return f
COUNTS = {}
def c(name, limit, body): COUNTS[name] = (limit, "SELECT (COUNT(*) AS ?n) WHERE { " + body + " }")
c("marriage_divorce", 25000, f"?p wdt:P31 wd:Q5; wdt:P21 ?g; p:P26 ?s; {DOB} {G} {dt('?d','1880-01-01','2000-01-01')} OPTIONAL{{?s pq:P580 ?a}} OPTIONAL{{?s pq:P582 ?b}} FILTER(BOUND(?a)||BOUND(?b))")
c("sudden_death", 20000, f"?p wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P1196 ?m; p:P570/psv:P570 ?n2; {DOB} ?n2 wikibase:timePrecision 11 . FILTER(?m IN (wd:Q21142718, wd:Q149086, wd:Q10737)) {G} {dt('?d','1880-01-01','2005-01-01')}")
AW = "wd:Q7191 wd:Q38104 wd:Q44585 wd:Q37922 wd:Q80061 wd:Q35637 wd:Q103916 wd:Q103618 wd:Q103360 wd:Q106291 wd:Q41254 wd:Q46525 wd:Q28835 wd:Q185667 wd:Q123737 wd:Q191874"
c("awards", 15000, f"VALUES ?aw {{ {AW} }} ?p p:P166 ?s . ?s ps:P166 ?aw ; pq:P585 ?t . ?p wdt:P31 wd:Q5; wdt:P21 ?g; {DOB} {G} {dt('?d','1880-01-01','2000-01-01')}")
for n in ["athlete", "politician", "scientist", "actor", "writer", "composer_musician"]:
    c("occ_" + n, 4000, f"?p wdt:P106 wd:{OCC[n]}; wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P27 ?c; {DOB} {G} {dt('?d','1920-01-01','1995-01-01')}")
CC = {"KR": "Q884", "JP": "Q17", "CN": "Q148", "TW": "Q865"}
for k, v in CC.items():
    c("ea_deaths_" + k, 3500, f"?p wdt:P31 wd:Q5; wdt:P27 wd:{v}; wdt:P21 ?g; wdt:P569 ?d; wdt:P570 ?e . {G} {dt('?d','1880-01-02','2000-12-31')} {dt('?e','1920-01-02','2024-12-31')}")
c("ea_marriage_divorce", 6000, f"VALUES ?c {{wd:Q884 wd:Q17 wd:Q148 wd:Q865}} ?p wdt:P27 ?c; wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d; p:P26 ?s . {G} {dt('?d','1900-01-02','2000-12-31')} OPTIONAL{{?s pq:P580 ?a}} OPTIONAL{{?s pq:P582 ?b}} FILTER(BOUND(?a)||BOUND(?b))")
for o in ["singer", "actor", "athlete", "politician", "writer"]:
    for k in ["KR", "JP"]:
        c(f"ea_occ_{o}_{k}", 1500, f"?p wdt:P27 wd:{CC[k]}; wdt:P106 wd:{OCC[o]}; wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d . {G} {dt('?d','1945-01-02','2002-12-31')}")
for n, pr, hi in [("father_death", "P22", "1995"), ("mother_death", "P25", "1995")]:
    c("family_" + n, 8000, f"?p wdt:{pr} ?f . ?f wdt:P570 ?e . ?p wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d . {G} {dt('?d','1900-01-02',hi+'-12-31')} {dt('?e','1920-01-02','2024-12-31')}")
c("family_child_birth", 8000, f"?p wdt:P40 ?f . ?f wdt:P569 ?e . ?p wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d . {G} {dt('?d','1900-01-02','1990-12-31')} {dt('?e','1920-01-02','2024-12-31')}")
for lo, hi in [(1890, 1955), (1956, 2000)]:
    c(f"couples_divorced_{lo}_{hi}", 6000, f"?p p:P26 ?s . ?s ps:P26 ?q ; pq:P1534 wd:Q93190 . ?p wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d . ?q wdt:P31 wd:Q5; wdt:P21 ?g2; wdt:P569 ?d2 . {G} FILTER(?g2 IN (wd:Q6581097, wd:Q6581072)) {dt('?d',f'{lo}-01-01',f'{hi}-12-31')}")
for lo, hi in [(1880, 1930), (1931, 1970)]:
    c(f"couples_until_death_{lo}_{hi}", 6000, f"?p p:P26 ?s . ?s ps:P26 ?q ; pq:P1534 wd:Q4 . ?p wdt:P31 wd:Q5; wdt:P21 ?g; wdt:P569 ?d . ?q wdt:P31 wd:Q5; wdt:P21 ?g2; wdt:P569 ?d2 . {G} FILTER(?g2 IN (wd:Q6581097, wd:Q6581072)) {dt('?d',f'{lo}-01-01',f'{hi}-12-31')}")
def cnt(k):
    try: return k, COUNTS[k][0], int(run(COUNTS[k][1]).iloc[0, 0].split("^")[0].strip('"')), ""
    except Exception as e: return k, COUNTS[k][0], None, str(e)[:120]
if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as ex:
        dump = run("SELECT (MAX(?m) AS ?x) WHERE { wikibase:Dump schema:dateModified ?m }").iloc[0, 0]
        fo = [ex.submit(occ, n) for n in OCC]; fc = [ex.submit(cnt, k) for k in COUNTS]
        o = pd.concat([f.result() for f in fo], ignore_index=True)
        o.to_parquet(HERE / "raw/occupation_complete.parquet", index=False)
        ct = pd.DataFrame([f.result() for f in fc], columns=["query", "limit", "uncapped_rows", "error"])
    ct["hits_cap"] = ct.uncapped_rows > ct.limit
    ct.to_csv(HERE / "results/query_caps.csv", index=False)
    json.dump({"index_dump_last_modified": dump, "retrieved_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "endpoint": URL}, open(HERE / "raw/provenance.json", "w"), indent=1)
    print(dump); print(o.groupby("occ").agg(rows=("p", "size"), people=("p", "nunique")).to_string()); print(ct.to_string())
