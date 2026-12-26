"""Complete enumeration of dated events, families and couples (day-precision births), with event-date precision."""
import io, sys, time, pandas as pd, requests
from fetch_complete_cohorts import PRE, URL, dt, G, DOB, AW, CC, HERE
EV = lambda st, var: f"{st} ?nv . ?nv wikibase:timeValue ?e ; wikibase:timePrecision ?ep ."
B = f"?p wdt:P31 wd:Q5; wdt:P21 ?g; {DOB} {G}"
Q = {
 "marriage": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ ?p p:P26 ?s . {EV('?s pqv:P580','')} {B} {dt('?d','1880-01-01','2000-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}",
 "divorce": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ ?p p:P26 ?s . ?s pq:P1534 wd:Q93190 . {EV('?s pqv:P582','')} {B} {dt('?d','1880-01-01','2000-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}",
 "death_sudden": f"SELECT ?p ?d ?g ?e ?ep WHERE {{ ?p wdt:P1196 ?m . VALUES ?m {{wd:Q21142718 wd:Q149086 wd:Q10737}} {EV('?p p:P570/psv:P570','')} {B} {dt('?d','1880-01-01','2005-12-31')} }}",
 "career_peak": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ VALUES ?aw {{ {AW} }} ?p p:P166 ?s . ?s ps:P166 ?aw . {EV('?s pqv:P585','')} {B} {dt('?d','1880-01-01','2000-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}",
 "father_death": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ ?p wdt:P22 ?f . {EV('?f p:P570/psv:P570','')} {B} {dt('?d','1900-01-01','1995-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}",
 "mother_death": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ ?p wdt:P25 ?f . {EV('?f p:P570/psv:P570','')} {B} {dt('?d','1900-01-01','1995-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}",
 "child_birth": f"SELECT ?p ?d ?g ?e ?ep ?x WHERE {{ ?p wdt:P40 ?f . {EV('?f p:P569/psv:P569','')} {B} {dt('?d','1900-01-01','1990-12-31')} OPTIONAL{{?p wdt:P570 ?x}} }}"}
for k, v in CC.items():
    Q["ea_death_" + k] = f"SELECT ?p ?d ?g ?e ?ep WHERE {{ ?p wdt:P27 wd:{v} . {EV('?p p:P570/psv:P570','')} {B} {dt('?d','1880-01-01','2000-12-31')} {dt('?e','1920-01-01','2024-12-31')} }}"
    Q["ea_person_" + k] = f"SELECT ?p WHERE {{ ?p wdt:P27 wd:{v}; p:P26 ?s }}"
for k, w in (("couple_divorced", "Q93190"), ("couple_death", "Q4")):
    Q[k] = f"SELECT ?p ?d ?g ?q ?d2 ?g2 WHERE {{ ?p p:P26 ?s . ?s ps:P26 ?q ; pq:P1534 wd:{w} . {B} {dt('?d','1880-01-01','2000-12-31')} ?q wdt:P31 wd:Q5; wdt:P21 ?g2; p:P569/psv:P569 ?n2 . ?n2 wikibase:timeValue ?d2 ; wikibase:timePrecision 11 . }}"
Q["twins"] = "SELECT ?p ?q WHERE { ?p wdt:P3373 ?q ; wdt:P569 ?d . ?q wdt:P569 ?d }"
def fetch(q):
    """one query; honours Retry-After; raises when retries are exhausted (never re-uses an earlier result)"""
    for a in range(12):
        r = requests.get(URL, params={"query": "PREFIX pqv: <http://www.wikidata.org/prop/qualifier/value/> " + PRE + q}, headers={"Accept": "text/tab-separated-values", "User-Agent": "research-client/1.0"}, timeout=110)
        if r.status_code == 200: return pd.read_csv(io.StringIO(r.text), sep="\t", dtype=str)
        w = int(r.headers.get("Retry-After") or 20); print("  http", r.status_code, "wait", w, r.text[:100].replace("\n", " "), flush=True); time.sleep(w + 1)
    raise RuntimeError("retries exhausted")
if __name__ == "__main__":
    bad = 0
    for k, q in Q.items():
        o = HERE / f"raw/ev_{k}.parquet"
        if o.exists(): continue
        try: f = fetch(q)
        except Exception as e: print("FAILED", k, e, flush=True); bad = 1; continue
        f.columns = [c.strip("?") for c in f.columns]
        for c in f: f[c] = f[c].str.extract(r"/entity/(Q\d+)>")[0] if c in ("p", "q", "g", "g2") else f[c].str.extract(r"(\d{4}-\d\d-\d\d)T")[0] if c in ("d", "d2", "e", "x") else f[c].str.extract(r"(\d+)")[0]
        f.to_parquet(o, index=False); print(k, len(f), flush=True); time.sleep(3)
    print("DONE", "with failures" if bad else "all ok"); sys.exit(bad)
