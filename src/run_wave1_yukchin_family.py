"""
Wave 1 — H3: 육친 (Family-Event Timing: Father's Death, Mother's Death, Child's Birth).

Tests classic Korean 명리학 family-star rules on verified dated family events from
Wikidata (CC0: P22 father death, P25 mother death, P40 child birth) + Astro-Databank (8-pillar):
  - Father's death: 편재(Father Star), 비겁(군겁쟁재/극부), 일지충, 삼재
  - Mother's death: 정인(Mother Star), 재성(재극인/극모), 월지충, 삼재
  - Child's birth:  자식성운 (Men -> 관성, Women -> 식상), 시지 합/충 (ADB Child Palace)
Uses exact within-person 12-year branch cycle + Shuffled-Person Negative Control.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import saju_engine as se
import run_design1_timing as d1
from build_datasets import DATA_DIR, deterministic_split, parse_wd_date, run_sparql

OUT_DIR = Path("/Users/jpark/Documents/saju-study/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
GENDER_MAP = {"http://www.wikidata.org/entity/Q6581097": "M", "http://www.wikidata.org/entity/Q6581072": "F"}


def fetch_wd_family_events() -> Tuple[pd.DataFrame, pd.DataFrame]:
    p_cache = DATA_DIR / "wd_family_people.parquet"
    e_cache = DATA_DIR / "wd_family_events.parquet"
    if p_cache.exists() and e_cache.exists():
        return pd.read_parquet(p_cache), pd.read_parquet(e_cache)

    people: Dict[str, Dict] = {}
    events: List[Dict] = []

    def reg(qid, bd, g, dd=None):
        pid = f"fam_{qid}"
        if pid not in people:
            people[pid] = {
                "person_id": pid, "split": deterministic_split(pid), "gender": g,
                "birth_year": bd[0], "birth_month": bd[1], "birth_day": bd[2],
                "death_year": dd[0] if dd else None,
            }

    # 1. Father's death (P22 -> P570)
    print("[Yukchin] Fetching father death dates from Wikidata...")
    q_fat = """
    SELECT ?person ?dob ?gender ?dod ?fDod WHERE {
      ?person wdt:P31 wd:Q5 ; wdt:P21 ?gender ; wdt:P569 ?dob ; wdt:P22 ?father .
      ?father wdt:P570 ?fDod .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dob >= "1900-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "1995-12-31T23:59:59Z"^^xsd:dateTime)
      FILTER(?fDod >= "1920-01-02T00:00:00Z"^^xsd:dateTime && ?fDod <= "2024-12-31T23:59:59Z"^^xsd:dateTime)
      OPTIONAL { ?person wdt:P570 ?dod . }
    } LIMIT 8000
    """
    rows = run_sparql(q_fat)
    print(f"  Father death rows: {len(rows)}")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        fd = parse_wd_date(r["fDod"]["value"])
        g = GENDER_MAP.get(r["gender"]["value"])
        if not bd or not fd or not g or (bd[1] == 1 and bd[2] == 1) or (fd[1] == 1 and fd[2] == 1):
            continue
        if not (bd[0] + 5 <= fd[0] <= bd[0] + 75):
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        if dd and fd[0] > dd[0]:
            continue
        reg(qid, bd, g, dd)
        events.append({"person_id": f"fam_{qid}", "event_type": "father_death", "event_year": fd[0], "event_month": fd[1], "event_day": fd[2], "age_at_event": fd[0] - bd[0]})
    time.sleep(0.5)

    # 2. Mother's death (P25 -> P570)
    print("[Yukchin] Fetching mother death dates from Wikidata...")
    q_mot = """
    SELECT ?person ?dob ?gender ?dod ?mDod WHERE {
      ?person wdt:P31 wd:Q5 ; wdt:P21 ?gender ; wdt:P569 ?dob ; wdt:P25 ?mother .
      ?mother wdt:P570 ?mDod .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dob >= "1900-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "1995-12-31T23:59:59Z"^^xsd:dateTime)
      FILTER(?mDod >= "1920-01-02T00:00:00Z"^^xsd:dateTime && ?mDod <= "2024-12-31T23:59:59Z"^^xsd:dateTime)
      OPTIONAL { ?person wdt:P570 ?dod . }
    } LIMIT 8000
    """
    rows = run_sparql(q_mot)
    print(f"  Mother death rows: {len(rows)}")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        md = parse_wd_date(r["mDod"]["value"])
        g = GENDER_MAP.get(r["gender"]["value"])
        if not bd or not md or not g or (bd[1] == 1 and bd[2] == 1) or (md[1] == 1 and md[2] == 1):
            continue
        if not (bd[0] + 5 <= md[0] <= bd[0] + 75):
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        if dd and md[0] > dd[0]:
            continue
        reg(qid, bd, g, dd)
        events.append({"person_id": f"fam_{qid}", "event_type": "mother_death", "event_year": md[0], "event_month": md[1], "event_day": md[2], "age_at_event": md[0] - bd[0]})
    time.sleep(0.5)

    # 3. Child's birth (P40 -> P569)
    print("[Yukchin] Fetching child birth dates from Wikidata...")
    q_ch = """
    SELECT ?person ?dob ?gender ?dod ?cDob WHERE {
      ?person wdt:P31 wd:Q5 ; wdt:P21 ?gender ; wdt:P569 ?dob ; wdt:P40 ?child .
      ?child wdt:P569 ?cDob .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dob >= "1900-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "1990-12-31T23:59:59Z"^^xsd:dateTime)
      FILTER(?cDob >= "1920-01-02T00:00:00Z"^^xsd:dateTime && ?cDob <= "2024-12-31T23:59:59Z"^^xsd:dateTime)
      OPTIONAL { ?person wdt:P570 ?dod . }
    } LIMIT 8000
    """
    rows = run_sparql(q_ch)
    print(f"  Child birth rows: {len(rows)}")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        cd = parse_wd_date(r["cDob"]["value"])
        g = GENDER_MAP.get(r["gender"]["value"])
        if not bd or not cd or not g or (bd[1] == 1 and bd[2] == 1) or (cd[1] == 1 and cd[2] == 1):
            continue
        max_parent_age = 55 if g == "M" else 46
        if not (bd[0] + 18 <= cd[0] <= bd[0] + max_parent_age):
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        reg(qid, bd, g, dd)
        events.append({"person_id": f"fam_{qid}", "event_type": "child_birth", "event_year": cd[0], "event_month": cd[1], "event_day": cd[2], "age_at_event": cd[0] - bd[0]})

    df_p = pd.DataFrame(list(people.values()))
    df_e = pd.DataFrame(events).drop_duplicates(subset=["person_id", "event_type", "event_year"])
    df_e = df_e.merge(df_p[["person_id", "split", "gender", "birth_year", "death_year"]], on="person_id", how="inner")
    df_p.to_parquet(p_cache, index=False)
    df_e.to_parquet(e_cache, index=False)
    print(f"[Yukchin] Saved {len(df_p)} people and {len(df_e)} family events:\n{df_e['event_type'].value_counts()}")
    return df_p, df_e


def yukchin_year_features(c: se.SajuChart, nf: Dict[str, float], cal_yr: int) -> Dict[str, float]:
    se_s, se_b = se.year_pillar_for_calendar_year(cal_yr)
    dm_s, dm_b = c.day
    mb = c.month[1]
    yb = c.year[1]
    tg_s = se.ten_god_idx(dm_s, se_s)
    tg_b = se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[se_b])
    g_s, g_b = tg_s // 2, tg_b // 2

    # Child star: Men -> 관성(3); Women -> 식상(1)
    child_star = (1.0 if (g_s == 3 or g_b == 3) else 0.0) if c.gender == "M" else (1.0 if (g_s == 1 or g_b == 1) else 0.0)
    return {
        "se_pyeonjae_father": 1.0 if (tg_s == 4 or tg_b == 4) else 0.0,       # 편재 (부성)
        "se_bigeop_geukbu": 1.0 if (g_s == 0 or g_b == 0) else 0.0,           # 비겁 (극부/재성극)
        "se_jeongin_mother": 1.0 if (tg_s == 9 or tg_b == 9) else 0.0,        # 정인 (모성)
        "se_jaeseong_geukmo": 1.0 if (g_s == 2 or g_b == 2) else 0.0,         # 재성 (재극인/극모)
        "se_clash_month_parents": 1.0 if se.BRANCH_CLASH.get(mb) == se_b else 0.0, # 월지충 (부모궁충)
        "se_clash_day": 1.0 if se.BRANCH_CLASH.get(dm_b) == se_b else 0.0,
        "se_samjae": 1.0 if se_b in se.SAMJAE_MAP[yb] else 0.0,
        "se_child_star": child_star,                                           # 자식성운 (남:관성, 여:식상)
        "se_combine_day": 1.0 if se.BRANCH_SIX_COMBINE.get(dm_b) == se_b else 0.0,
    }


YUKCHIN_HYPS = [
    ("father_death", "se_pyeonjae_father", "Father Star (편재운) in Father's Death Year"),
    ("father_death", "se_bigeop_geukbu", "Bigeop Clashing Father Star (비겁 극부운)"),
    ("father_death", "se_clash_month_parents", "Parents Palace Clash (월지충)"),
    ("father_death", "se_clash_day", "Day Branch Clash (일지충)"),
    ("father_death", "se_samjae", "Samjae (삼재)"),
    ("mother_death", "se_jeongin_mother", "Mother Star (정인운) in Mother's Death Year"),
    ("mother_death", "se_jaeseong_geukmo", "Wealth Clashing Mother Star (재극인/극모운)"),
    ("mother_death", "se_clash_month_parents", "Parents Palace Clash (월지충)"),
    ("mother_death", "se_clash_day", "Day Branch Clash (일지충)"),
    ("mother_death", "se_samjae", "Samjae (삼재)"),
    ("child_birth", "se_child_star", "Child Star (남:관성운, 여:식상운) in Child's Birth Year"),
    ("child_birth", "se_combine_day", "Day Branch 6-Combine (일지합)"),
    ("child_birth", "se_clash_day", "Day Branch Clash (일지충)"),
]


def main():
    df_p, df_e = fetch_wd_family_events()
    charts, natals = d1.build_charts_wd(df_p)
    person_ev_yrs: Dict[Tuple[str, str], set] = {}
    for r in df_e.itertuples(index=False):
        sy = d1.event_solar_year(int(r.event_year), int(r.event_month), int(r.event_day))
        person_ev_yrs.setdefault((r.person_id, r.event_type), set()).add(sy)

    deltas: Dict[str, List[Dict]] = {}
    for r in df_e.itertuples(index=False):
        pid = r.person_id
        if pid not in charts:
            continue
        sy = d1.event_solar_year(int(r.event_year), int(r.event_month), int(r.event_day))
        ctrls = d1.control_years_for_event(sy, r.event_type, int(r.birth_year), r.death_year, person_ev_yrs[(pid, r.event_type)])
        if len(ctrls) < 6:
            continue
        c, nf = charts[pid], natals[pid]
        ev_f = yukchin_year_features(c, nf, sy)
        ctrl_fs = [yukchin_year_features(c, nf, cy) for cy in ctrls]
        rec = {"person_id": pid, "split": r.split}
        for k, v in ev_f.items():
            rec[f"ev_{k}"] = v
            rec[f"ctrl_{k}"] = float(np.mean([cf[k] for cf in ctrl_fs]))
            rec[f"d_{k}"] = v - rec[f"ctrl_{k}"]
        deltas.setdefault(r.event_type, []).append(rec)

    rows = []
    for et, feat, desc in YUKCHIN_HYPS:
        recs = deltas.get(et, [])
        if len(recs) < 50:
            continue
        df_d = pd.DataFrame(recs).groupby(["person_id", "split"], as_index=False)[[f"ev_{feat}", f"ctrl_{feat}", f"d_{feat}"]].mean()
        d_all = df_d[f"d_{feat}"].values
        t_stat, p_val = stats.ttest_1samp(d_all, 0.0)
        te = df_d[df_d["split"] == "test"][f"d_{feat}"].values
        _, p_te = stats.ttest_1samp(te, 0.0)
        rows.append({
            "event_type": et, "feature": feat, "description": desc, "n_people": len(df_d),
            "event_rate": round(float(df_d[f"ev_{feat}"].mean()), 5),
            "control_rate": round(float(df_d[f"ctrl_{feat}"].mean()), 5),
            "diff": round(float(d_all.mean()), 5),
            "p_two_sided": float(p_val), "test_p": float(p_te),
        })
    df_out = pd.DataFrame(rows)
    _, df_out["fdr_q"], _, _ = multipletests(df_out["p_two_sided"].values, method="fdr_bh")
    df_out.to_csv(OUT_DIR / "wave1_yukchin_family.csv", index=False)
    print("\n=== H3: 육친 (Family-Event Timing: Father Death, Mother Death, Child Birth) ===")
    print(df_out[["event_type", "feature", "n_people", "event_rate", "control_rate", "diff", "p_two_sided", "fdr_q", "test_p"]].to_string(index=False))
    print(f"Yukchin family rules surviving FDR q < 0.05: {(df_out['fdr_q'] < 0.05).sum()} / {len(df_out)}")


if __name__ == "__main__":
    main()
