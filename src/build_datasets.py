"""
Dataset ingestion & cleaning pipeline for the Saju Empirical Study.

Builds two clean, pre-split (50/50 deterministic hash split on subject ID) cohorts:
1. Cohort A (Astro-Databank Rodden AA/A): Full 8-pillar Saju with verified birth time & coordinates.
   - Outputs: data/adb_people.parquet, data/adb_events.parquet
2. Cohort B (Wikidata Public Figures): Large-N 6-pillar (연·월·일주) cohort with exact Gregorian
   dates of birth, marriage, divorce, major awards, sudden death, and occupation/longevity.
   - Outputs: data/wd_people.parquet, data/wd_events.parquet
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from paths import DATA_DIR, adb_available
DATA_DIR.mkdir(parents=True, exist_ok=True)


def deterministic_split(entity_id: str) -> str:
    """Locked 50/50 train/test split determined strictly by entity ID hash before seeing outcomes."""
    h = int(hashlib.sha256(entity_id.encode("utf-8")).hexdigest()[:8], 16)
    return "train" if (h % 2 == 0) else "test"


def parse_coord(coord_str: str) -> Optional[float]:
    """Parse Astro-Databank coordinate like '45n10' or '9e10' or '73w59' -> signed degrees."""
    if not coord_str:
        return None
    m = re.match(r"^(\d+)([nsewNSEW])(\d+)$", coord_str.strip())
    if not m:
        return None
    deg = int(m.group(1))
    hemi = m.group(2).lower()
    mins = int(m.group(3))
    val = deg + mins / 60.0
    if hemi in ("s", "w"):
        val = -val
    return val


# ---------------------------------------------------------------------------
# Cohort A: Astro-Databank Rodden AA/A (Full 8-Pillar)
# ---------------------------------------------------------------------------

EVENT_BUCKETS = {
    "marriage": {"Relationship : Marriage"},
    "divorce": {"Relationship : Divorce dates"},
    "death_all": {
        "Death, Cause unspecified", "Death by Disease", "Death by Heart Attack",
        "Death by Accident", "Death by Homicide", "Death by Suicide",
        "Death by Cancer", "Death by Stroke", "Death by Fire",
    },
    "death_sudden": {"Death by Accident", "Death by Homicide", "Death by Suicide", "Death by Heart Attack"},
    "career_peak": {"Work : Prize", "Work : Gain social status", "Work : Great Achievement"},
    "career_shift": {"Work : New Job", "Work : New Career", "Work : Published/ Exhibited/ Released", "Work : Begin Major Project"},
    "crisis_loss": {"Death of Mate", "Death of Father", "Death of Mother", "Death of Child", "Crime : Trial dates", "Crime : Homicide Perpetration"},
}

VOCATION_PREFIXES = {
    "voc_entertainment": ("Vocation : Entertainment",),
    "voc_music": ("Vocation : Entertain/Music",),
    "voc_writers": ("Vocation : Writers",),
    "voc_politics": ("Vocation : Politics",),
    "voc_sports": ("Vocation : Sports",),
    "voc_business": ("Vocation : Business", "Vocation : Entertain/Business"),
    "voc_military": ("Vocation : Military",),
    "voc_science_med": ("Vocation : Science", "Vocation : Medical", "Vocation : Education"),
    "voc_art": ("Vocation : Art",),
    "voc_criminal": ("Passions : Criminal Perpetrator",),
}


def build_adb_cohort() -> Tuple[pd.DataFrame, pd.DataFrame]:
    xml_path = DATA_DIR / "c_sample.xml"
    if not adb_available("c_sample.xml"):
        return pd.DataFrame(), pd.DataFrame()
    tree = ET.parse(xml_path)
    root = tree.getroot()

    people_rows: List[Dict] = []
    event_rows: List[Dict] = []

    for e in root.findall("adb_entry"):
        adb_id = e.get("adb_id", "").strip()
        pub = e.find("public_data")
        if pub is None:
            continue
        rodden = (pub.findtext("roddenrating") or "").strip()
        if rodden not in ("AA", "A"):
            continue
        gender = (pub.findtext("gender") or "").strip()
        if gender not in ("M", "F"):
            continue
        dtype_el = pub.find("datatype")
        if dtype_el is not None and dtype_el.get("sdatatype") in ("Event", "Mundane"):
            continue

        bdata = pub.find("bdata")
        if bdata is None:
            continue
        sbdate = bdata.find("sbdate")
        sbtime = bdata.find("sbtime")
        place = bdata.find("place")
        country_el = bdata.find("country")
        if sbdate is None or sbtime is None or place is None:
            continue

        try:
            byear = int(sbdate.get("iyear"))
            bmonth = int(sbdate.get("imonth"))
            bday = int(sbdate.get("iday"))
            jd_ut = float(sbtime.get("jd_ut"))
        except (TypeError, ValueError):
            continue

        # Clean modern Gregorian cohort: 1800-2005
        if not (1800 <= byear <= 2005) or not (1 <= bmonth <= 12) or not (1 <= bday <= 31):
            continue
        cal = sbdate.get("ccalendar", "g")
        if cal != "g":
            continue

        lat = parse_coord(place.get("slati", ""))
        lon = parse_coord(place.get("slong", ""))
        if lat is None or lon is None:
            continue

        country = (country_el.text or "").strip() if country_el is not None else "Unknown"
        name = (pub.findtext("sflname") or pub.findtext("name") or "").strip()

        # Categories
        cats: List[str] = []
        rd = e.find("research_data")
        if rd is not None:
            cats_el = rd.find("categories")
            if cats_el is not None:
                cats = [(c.text or "").strip() for c in cats_el.findall("category") if (c.text or "").strip()]

        voc_flags = {}
        for vkey, prefixes in VOCATION_PREFIXES.items():
            voc_flags[vkey] = int(any(any(c.startswith(p) for p in prefixes) for c in cats))
        has_divorce_cat = int(any("Divorce" in c for c in cats))
        has_psych_diag = int(any(c.startswith("Diagnoses : Psychological") for c in cats))
        has_major_disease = int(any(c.startswith("Diagnoses : Major Diseases") for c in cats))

        # Events
        death_year: Optional[int] = None
        has_divorce_ev = 0
        if rd is not None:
            evs_el = rd.find("events")
            if evs_el is not None:
                for ev in evs_el.findall("event"):
                    sevcode = (ev.get("sevcode") or "").strip()
                    evdata = ev.find("event_data")
                    if evdata is None:
                        continue
                    esb = evdata.find("sbdate")
                    if esb is None:
                        continue
                    try:
                        eyear = int(esb.get("iyear"))
                        emonth = int(esb.get("imonth") or 6)
                        eday = int(esb.get("iday") or 15)
                    except (TypeError, ValueError):
                        continue
                    if eyear < byear or eyear > 2024:
                        continue
                    age = (eyear - byear) + (emonth - bmonth) / 12.0 + (eday - bday) / 365.25
                    if age < 0 or age > 115:
                        continue

                    if sevcode.startswith("Death") and "Death of " not in sevcode:
                        if death_year is None or eyear < death_year:
                            death_year = eyear
                    if sevcode == "Relationship : Divorce dates":
                        has_divorce_ev = 1

                    # Map to pre-registered event buckets
                    matched_buckets = []
                    for bname, codes in EVENT_BUCKETS.items():
                        if sevcode in codes or (bname == "death_all" and sevcode.startswith("Death") and "Death of " not in sevcode):
                            matched_buckets.append(bname)
                    for bname in matched_buckets:
                        event_rows.append({
                            "person_id": f"adb_{adb_id}",
                            "event_type": bname,
                            "sevcode": sevcode,
                            "event_year": eyear,
                            "event_month": emonth,
                            "event_day": eday,
                            "age_at_event": age,
                        })

        lifespan = (death_year - byear) if death_year is not None else None
        if lifespan is not None and (lifespan < 1 or lifespan > 115):
            lifespan = None
            death_year = None

        row = {
            "person_id": f"adb_{adb_id}",
            "split": deterministic_split(f"adb_{adb_id}"),
            "rodden": rodden,
            "name": name,
            "gender": gender,
            "birth_year": byear,
            "birth_month": bmonth,
            "birth_day": bday,
            "jd_ut": jd_ut,
            "lat": lat,
            "lon": lon,
            "country": country,
            "death_year": death_year,
            "lifespan": lifespan,
            "ever_divorced": int(has_divorce_cat or has_divorce_ev),
            "has_psych_diag": has_psych_diag,
            "has_major_disease": has_major_disease,
            **voc_flags,
        }
        people_rows.append(row)

    df_people = pd.DataFrame(people_rows).drop_duplicates(subset=["person_id"])
    df_events = pd.DataFrame(event_rows).drop_duplicates(subset=["person_id", "event_type", "event_year"])
    # Attach death_year / birth_year / split to events for at-risk window calculation
    df_events = df_events.merge(
        df_people[["person_id", "split", "rodden", "gender", "birth_year", "death_year"]],
        on="person_id",
        how="inner",
    )

    df_people.to_parquet(DATA_DIR / "adb_people.parquet", index=False)
    df_events.to_parquet(DATA_DIR / "adb_events.parquet", index=False)
    print(f"[ADB] Saved {len(df_people)} people ({(df_people['rodden']=='AA').sum()} AA, {(df_people['rodden']=='A').sum()} A) and {len(df_events)} dated events.")
    print("[ADB] Event counts:\n", df_events["event_type"].value_counts())
    return df_people, df_events


# ---------------------------------------------------------------------------
# Cohort B: Wikidata Public Figures (Large-N 6-Pillar Replication)
# ---------------------------------------------------------------------------

WD_ENDPOINT = "https://query.wikidata.org/sparql"
WD_HEADERS = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "SajuEmpiricalStudy/0.1 (scientific research pilot)",
}


def run_sparql(query: str, retries: int = 3) -> List[Dict]:
    for attempt in range(retries):
        try:
            r = requests.get(WD_ENDPOINT, params={"query": query}, headers=WD_HEADERS, timeout=65)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            print(f"  SPARQL HTTP {r.status_code}, retry {attempt+1}...")
        except Exception as exc:
            print(f"  SPARQL error ({exc}), retry {attempt+1}...")
        time.sleep(3 * (attempt + 1))
    return []


def parse_wd_date(val: str) -> Optional[Tuple[int, int, int]]:
    """Parse ISO Wikidata date like '1946-06-14T00:00:00Z' -> (1946, 6, 14). Reject Jan 1 year-only artifacts? Kept & flagged."""
    if not val:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})T", val)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1800 <= y <= 2024 and 1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return (y, mo, d)


def fetch_wikidata_events() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch high-precision dated life events & occupations from Wikidata using targeted,
    fast SPARQL queries (each returns in 3-15 seconds, avoids endpoint timeout).
    """
    people_map: Dict[str, Dict] = {}
    event_rows: List[Dict] = []

    def register_person(qid: str, bdate: Tuple[int, int, int], gender: str, country: str = "Unknown",
                        ddate: Optional[Tuple[int, int, int]] = None, occ: Optional[str] = None):
        if qid not in people_map:
            people_map[qid] = {
                "person_id": f"wd_{qid}",
                "split": deterministic_split(f"wd_{qid}"),
                "gender": gender,
                "birth_year": bdate[0],
                "birth_month": bdate[1],
                "birth_day": bdate[2],
                "country": country,
                "death_year": ddate[0] if ddate else None,
                "lifespan": (ddate[0] - bdate[0]) if (ddate and 1 <= ddate[0] - bdate[0] <= 115) else None,
                "occ_group": occ or "other",
            }
        else:
            if ddate and people_map[qid]["death_year"] is None:
                people_map[qid]["death_year"] = ddate[0]
                if 1 <= ddate[0] - bdate[0] <= 115:
                    people_map[qid]["lifespan"] = ddate[0] - bdate[0]
            if occ and people_map[qid]["occ_group"] == "other":
                people_map[qid]["occ_group"] = occ

    gender_map = {"http://www.wikidata.org/entity/Q6581097": "M", "http://www.wikidata.org/entity/Q6581072": "F"}

    # 1. Exact Marriage & Divorce dates (with day-precision birth date via psv:P569)
    print("[WD] Fetching marriage & divorce events...")
    q_marriage = """
    SELECT ?person ?dob ?dobPrec ?gender ?dod ?mStart ?mEnd ?endCause WHERE {
      ?person wdt:P31 wd:Q5 ;
              wdt:P21 ?gender ;
              p:P569/psv:P569 [ wikibase:timeValue ?dob ; wikibase:timePrecision ?dobPrec ] ;
              p:P26 ?spStmt .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dobPrec >= 11)
      FILTER(?dob >= "1880-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "2000-01-01T00:00:00Z"^^xsd:dateTime)
      OPTIONAL { ?spStmt pq:P580 ?mStart . }
      OPTIONAL { ?spStmt pq:P582 ?mEnd . OPTIONAL { ?spStmt pq:P1534 ?endCause . } }
      OPTIONAL { ?person wdt:P570 ?dod . }
      FILTER(BOUND(?mStart) || BOUND(?mEnd))
    } LIMIT 25000
    """
    rows = run_sparql(q_marriage)
    print(f"  Got {len(rows)} spouse rows")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        g = gender_map.get(r["gender"]["value"])
        if not bd or not g:
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        register_person(qid, bd, g, ddate=dd)
        if "mStart" in r:
            md = parse_wd_date(r["mStart"]["value"])
            if md and md[0] >= bd[0] + 15:
                event_rows.append({
                    "person_id": f"wd_{qid}", "event_type": "marriage",
                    "event_year": md[0], "event_month": md[1], "event_day": md[2],
                    "age_at_event": (md[0] - bd[0]) + (md[1] - bd[1]) / 12.0,
                })
        if "mEnd" in r and "endCause" in r and r["endCause"]["value"].endswith("/Q93190"):
            dv = parse_wd_date(r["mEnd"]["value"])
            if dv and dv[0] >= bd[0] + 16:
                event_rows.append({
                    "person_id": f"wd_{qid}", "event_type": "divorce",
                    "event_year": dv[0], "event_month": dv[1], "event_day": dv[2],
                    "age_at_event": (dv[0] - bd[0]) + (dv[1] - bd[1]) / 12.0,
                })

    # 2. Sudden Death events (accidental death Q21142718, homicide Q149086, suicide Q10737)
    print("[WD] Fetching sudden death events (accident / homicide / suicide)...")
    q_sudden = """
    SELECT ?person ?dob ?dobPrec ?gender ?dod ?dodPrec ?manner WHERE {
      ?person wdt:P31 wd:Q5 ;
              wdt:P21 ?gender ;
              wdt:P1196 ?manner ;
              p:P569/psv:P569 [ wikibase:timeValue ?dob ; wikibase:timePrecision ?dobPrec ] ;
              p:P570/psv:P570 [ wikibase:timeValue ?dod ; wikibase:timePrecision ?dodPrec ] .
      FILTER(?manner IN (wd:Q21142718, wd:Q149086, wd:Q10737))
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dobPrec >= 11 && ?dodPrec >= 11)
      FILTER(?dob >= "1880-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "2005-01-01T00:00:00Z"^^xsd:dateTime)
    } LIMIT 20000
    """
    rows = run_sparql(q_sudden)
    print(f"  Got {len(rows)} sudden death rows")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        dd = parse_wd_date(r["dod"]["value"])
        g = gender_map.get(r["gender"]["value"])
        if not bd or not dd or not g or dd[0] <= bd[0]:
            continue
        register_person(qid, bd, g, ddate=dd)
        event_rows.append({
            "person_id": f"wd_{qid}", "event_type": "death_sudden",
            "event_year": dd[0], "event_month": dd[1], "event_day": dd[2],
            "age_at_event": (dd[0] - bd[0]) + (dd[1] - bd[1]) / 12.0,
        })

    # 3. Major Award dates (Nobel, Oscar, Grammy, Pulitzer, Olympic Gold, Fields, Turing, Emmy, Tony, Palme d'Or)
    print("[WD] Fetching major award/peak dates...")
    q_awards = """
    SELECT ?person ?dob ?dobPrec ?gender ?dod ?awDate WHERE {
      VALUES ?award {
        wd:Q7191 wd:Q38104 wd:Q44585 wd:Q37922 wd:Q80061 wd:Q35637
        wd:Q103916 wd:Q103618 wd:Q103360 wd:Q106291 wd:Q41254 wd:Q46525
        wd:Q28835 wd:Q185667 wd:Q123737 wd:Q191874
      }
      ?person wdt:P31 wd:Q5 ;
              wdt:P21 ?gender ;
              p:P569/psv:P569 [ wikibase:timeValue ?dob ; wikibase:timePrecision ?dobPrec ] ;
              p:P166 ?awStmt .
      ?awStmt ps:P166 ?award ; pq:P585 ?awDate .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dobPrec >= 11)
      FILTER(?dob >= "1880-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "2000-01-01T00:00:00Z"^^xsd:dateTime)
      OPTIONAL { ?person wdt:P570 ?dod . }
    } LIMIT 15000
    """
    rows = run_sparql(q_awards)
    print(f"  Got {len(rows)} major award rows")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        ad = parse_wd_date(r["awDate"]["value"])
        g = gender_map.get(r["gender"]["value"])
        if not bd or not ad or not g or ad[0] < bd[0] + 14:
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        register_person(qid, bd, g, ddate=dd)
        event_rows.append({
            "person_id": f"wd_{qid}", "event_type": "career_peak",
            "event_year": ad[0], "event_month": ad[1], "event_day": ad[2],
            "age_at_event": (ad[0] - bd[0]) + (ad[1] - bd[1]) / 12.0,
        })

    # 4. Balanced Cross-Sectional Occupation Cohort (N ~ 3,500 per distinct occupation -> ~21,000 total)
    occ_specs = [
        ("athlete", "wd:Q937857"),        # association football player (clean huge cohort)
        ("politician", "wd:Q82955"),      # politician
        ("scientist", "wd:Q169470"),      # physicist + chemist below
        ("actor", "wd:Q33999"),           # actor
        ("writer", "wd:Q36180"),          # writer
        ("composer_musician", "wd:Q36834"), # composer
    ]
    print("[WD] Fetching balanced occupation cohorts (6 distinct domains)...")
    for occ_name, occ_qid in occ_specs:
        q_occ = f"""
        SELECT ?person ?dob ?dobPrec ?gender ?country ?dod WHERE {{
          ?person wdt:P31 wd:Q5 ;
                  wdt:P106 {occ_qid} ;
                  wdt:P21 ?gender ;
                  wdt:P27 ?country ;
                  p:P569/psv:P569 [ wikibase:timeValue ?dob ; wikibase:timePrecision ?dobPrec ] .
          FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
          FILTER(?dobPrec >= 11)
          FILTER(?dob >= "1920-01-01T00:00:00Z"^^xsd:dateTime && ?dob <= "1995-01-01T00:00:00Z"^^xsd:dateTime)
          OPTIONAL {{ ?person wdt:P570 ?dod . }}
        }} LIMIT 4000
        """
        rows = run_sparql(q_occ)
        print(f"  {occ_name}: {len(rows)} rows")
        for r in rows:
            qid = r["person"]["value"].rsplit("/", 1)[-1]
            bd = parse_wd_date(r["dob"]["value"])
            g = gender_map.get(r["gender"]["value"])
            c = r["country"]["value"].rsplit("/", 1)[-1] if "country" in r else "Unknown"
            dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
            if not bd or not g:
                continue
            register_person(qid, bd, g, country=c, ddate=dd, occ=occ_name)
        time.sleep(1.0)

    df_people = pd.DataFrame(list(people_map.values()))
    df_events = pd.DataFrame(event_rows).drop_duplicates(subset=["person_id", "event_type", "event_year"])
    if len(df_events) > 0:
        df_events = df_events.merge(
            df_people[["person_id", "split", "gender", "birth_year", "death_year"]],
            on="person_id",
            how="inner",
        )

    df_people.to_parquet(DATA_DIR / "wd_people.parquet", index=False)
    df_events.to_parquet(DATA_DIR / "wd_events.parquet", index=False)
    print(f"[WD] Saved {len(df_people)} unique people and {len(df_events)} dated events.")
    if len(df_events) > 0:
        print("[WD] Event counts:\n", df_events["event_type"].value_counts())
    print("[WD] Occupation counts:\n", df_people["occ_group"].value_counts())
    return df_people, df_events


if __name__ == "__main__":
    build_adb_cohort()
    fetch_wikidata_events()
