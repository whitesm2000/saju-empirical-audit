"""Supplement Wikidata cohort with clean marriage & divorce events (smaller fast queries)."""
from __future__ import annotations

import pandas as pd
from build_datasets import DATA_DIR, deterministic_split, parse_wd_date, run_sparql

gender_map = {"http://www.wikidata.org/entity/Q6581097": "M", "http://www.wikidata.org/entity/Q6581072": "F"}

df_p = pd.read_parquet(DATA_DIR / "wd_people.parquet")
df_e = pd.read_parquet(DATA_DIR / "wd_events.parquet")
people_map = {r["person_id"]: r for r in df_p.to_dict("records")}
new_events = []

# 1. Divorces (explicit end cause = divorce Q93190)
print("[WD-Supp] Fetching divorces...")
q_div = """
SELECT ?person ?dob ?gender ?dod ?mEnd WHERE {
  ?person wdt:P31 wd:Q5 ;
          wdt:P21 ?gender ;
          wdt:P569 ?dob ;
          p:P26 ?spStmt .
  ?spStmt pq:P582 ?mEnd ; pq:P1534 wd:Q93190 .
  FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
  FILTER(?dob >= "1890-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "2000-01-01T00:00:00Z"^^xsd:dateTime)
  OPTIONAL { ?person wdt:P570 ?dod . }
} LIMIT 8000
"""
rows = run_sparql(q_div)
print(f"  Got {len(rows)} divorce rows")
for r in rows:
    qid = r["person"]["value"].rsplit("/", 1)[-1]
    pid = f"wd_{qid}"
    bd = parse_wd_date(r["dob"]["value"])
    dv = parse_wd_date(r["mEnd"]["value"])
    g = gender_map.get(r["gender"]["value"])
    if not bd or not dv or not g or dv[0] < bd[0] + 16:
        continue
    # Exclude Jan 1 year-only precision artifacts on birth date
    if bd[1] == 1 and bd[2] == 1:
        continue
    dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
    if pid not in people_map:
        people_map[pid] = {
            "person_id": pid, "split": deterministic_split(pid), "gender": g,
            "birth_year": bd[0], "birth_month": bd[1], "birth_day": bd[2],
            "country": "Unknown", "death_year": dd[0] if dd else None,
            "lifespan": (dd[0] - bd[0]) if (dd and 1 <= dd[0] - bd[0] <= 115) else None,
            "occ_group": "other",
        }
    new_events.append({
        "person_id": pid, "event_type": "divorce",
        "event_year": dv[0], "event_month": dv[1], "event_day": dv[2],
        "age_at_event": (dv[0] - bd[0]) + (dv[1] - bd[1]) / 12.0,
        "split": people_map[pid]["split"], "gender": g,
        "birth_year": bd[0], "death_year": people_map[pid]["death_year"],
    })

# 2. Marriages (split into fast LIMIT 10000 query)
print("[WD-Supp] Fetching marriages...")
q_mar = """
SELECT ?person ?dob ?gender ?dod ?mStart WHERE {
  ?person wdt:P31 wd:Q5 ;
          wdt:P21 ?gender ;
          wdt:P569 ?dob ;
          p:P26/pq:P580 ?mStart .
  FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
  FILTER(?dob >= "1920-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "1995-01-01T00:00:00Z"^^xsd:dateTime)
  OPTIONAL { ?person wdt:P570 ?dod . }
} LIMIT 12000
"""
rows = run_sparql(q_mar)
print(f"  Got {len(rows)} marriage rows")
for r in rows:
    qid = r["person"]["value"].rsplit("/", 1)[-1]
    pid = f"wd_{qid}"
    bd = parse_wd_date(r["dob"]["value"])
    md = parse_wd_date(r["mStart"]["value"])
    g = gender_map.get(r["gender"]["value"])
    if not bd or not md or not g or md[0] < bd[0] + 15:
        continue
    if bd[1] == 1 and bd[2] == 1:
        continue
    dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
    if pid not in people_map:
        people_map[pid] = {
            "person_id": pid, "split": deterministic_split(pid), "gender": g,
            "birth_year": bd[0], "birth_month": bd[1], "birth_day": bd[2],
            "country": "Unknown", "death_year": dd[0] if dd else None,
            "lifespan": (dd[0] - bd[0]) if (dd and 1 <= dd[0] - bd[0] <= 115) else None,
            "occ_group": "other",
        }
    new_events.append({
        "person_id": pid, "event_type": "marriage",
        "event_year": md[0], "event_month": md[1], "event_day": md[2],
        "age_at_event": (md[0] - bd[0]) + (md[1] - bd[1]) / 12.0,
        "split": people_map[pid]["split"], "gender": g,
        "birth_year": bd[0], "death_year": people_map[pid]["death_year"],
    })

df_p_out = pd.DataFrame(list(people_map.values()))
df_e_out = pd.concat([df_e, pd.DataFrame(new_events)], ignore_index=True).drop_duplicates(subset=["person_id", "event_type", "event_year"])
df_p_out.to_parquet(DATA_DIR / "wd_people.parquet", index=False)
df_e_out.to_parquet(DATA_DIR / "wd_events.parquet", index=False)
print(f"[WD-Supp] Total Wikidata people: {len(df_p_out)}, total dated events: {len(df_e_out)}")
print(df_e_out["event_type"].value_counts())
