"""Add 'stayed married until death' (end cause = death Q4) couples to wd_couples.parquet and rerun Design 4."""
from __future__ import annotations

import time
import pandas as pd
from build_datasets import DATA_DIR, parse_wd_date, run_sparql
import run_design4_gunghap as d4

df_old = pd.read_parquet(DATA_DIR / "wd_couples.parquet")
couples = {r["pair_id"]: r for r in df_old.to_dict("records")}
print(f"Loaded {len(couples)} existing divorced couples.")

print("[Couples] Fetching 'til-death-do-us-part' (end cause = death Q4) couples...")
for lo, hi in [(1880, 1930), (1931, 1970)]:
    q = f"""
    SELECT ?p1 ?dob1 ?g1 ?p2 ?dob2 ?g2 ?mStart ?mEnd WHERE {{
      ?p1 wdt:P31 wd:Q5 ; wdt:P21 ?g1 ; wdt:P569 ?dob1 ; p:P26 ?st .
      ?st ps:P26 ?p2 ; pq:P1534 wd:Q4 .
      ?p2 wdt:P31 wd:Q5 ; wdt:P21 ?g2 ; wdt:P569 ?dob2 .
      FILTER(?g1 IN (wd:Q6581097, wd:Q6581072) && ?g2 IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dob1 >= "{lo}-01-01T00:00:00Z"^^xsd:dateTime && ?dob1 <= "{hi}-12-31T23:59:59Z"^^xsd:dateTime)
      OPTIONAL {{ ?st pq:P580 ?mStart . }}
      OPTIONAL {{ ?st pq:P582 ?mEnd . }}
    }} LIMIT 6000
    """
    rows = run_sparql(q)
    print(f"  Til-death {lo}-{hi}: {len(rows)} rows")
    for r in rows:
        q1 = r["p1"]["value"].rsplit("/", 1)[-1]
        q2 = r["p2"]["value"].rsplit("/", 1)[-1]
        if q1 == q2:
            continue
        b1 = parse_wd_date(r["dob1"]["value"])
        b2 = parse_wd_date(r["dob2"]["value"])
        if not b1 or not b2:
            continue
        if (b1[1] == 1 and b1[2] == 1) or (b2[1] == 1 and b2[2] == 1):
            continue
        if not (1880 <= b1[0] <= 2000 and 1880 <= b2[0] <= 2000):
            continue
        g1 = "M" if r["g1"]["value"].endswith("/Q6581097") else "F"
        g2 = "M" if r["g2"]["value"].endswith("/Q6581097") else "F"
        key = f"{min(q1, q2)}_{max(q1, q2)}"
        if key in couples:
            continue
        if g1 == "F" and g2 == "M":
            q1, q2, b1, b2, g1, g2 = q2, q1, b2, b1, g2, g1
        m_yr = parse_wd_date(r["mStart"]["value"])[0] if ("mStart" in r and parse_wd_date(r["mStart"]["value"])) else None
        e_yr = parse_wd_date(r["mEnd"]["value"])[0] if ("mEnd" in r and parse_wd_date(r["mEnd"]["value"])) else None
        couples[key] = {
            "pair_id": key, "split": d4.couple_split(key),
            "p1_id": q1, "p2_id": q2, "g1": g1, "g2": g2,
            "y1": b1[0], "m1": b1[1], "d1": b1[2],
            "y2": b2[0], "m2": b2[1], "d2": b2[2],
            "age_gap": b2[0] - b1[0],
            "marriage_year": m_yr, "end_year": e_yr,
            "is_divorced": 0,
        }
    time.sleep(0.5)

df_all = pd.DataFrame(list(couples.values()))
df_all.to_parquet(DATA_DIR / "wd_couples.parquet", index=False)
print(f"Updated wd_couples.parquet: {len(df_all)} total ({df_all['is_divorced'].sum()} divorced vs {(df_all['is_divorced']==0).sum()} stayed-married-until-death)!")
d4.main()
