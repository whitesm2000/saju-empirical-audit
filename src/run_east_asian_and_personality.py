"""
Cohort C (East Asian / Korean Public Figures) + Cohort D (Personality, Psych & Yin/Yang Deep Dive).

Closes two key objections:
1. "Saju was calibrated on East Asians (Korea/China/Japan), not Westerners!"
   -> Fetches South Korean, Japanese, Chinese, and Taiwanese public figures from Wikidata
      with dated events (death, marriage, divorce) and distinct occupations, running Design 1
      (Within-Person Timing + Shuffled-Chart Negative Control) and Design 2 (Exact Year-Month-Gender FE
      + ML Ceiling) strictly on East Asians (and South Koreans alone!).
2. "Saju predicts personality/temperament/psychological traits (like Jung & Yang 2015 Yin/Yang), not careers!"
   -> Deep dive on Astro-Databank Rodden AA/A detailed Personality/Mind/Psych/Relationship traits
      (long marriage, late/never married, substance abuse, high education/IQ, beauty, psych diagnoses,
      criminality, sexuality) + direct 30x-scale replication test of Jung & Yang (2015)'s `yang_ratio`.
"""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

import saju_engine as se
import run_design1_timing as d1
import run_design2_ceiling as d2
from build_datasets import DATA_DIR, deterministic_split, parse_wd_date, run_sparql

from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENDER_MAP = {"http://www.wikidata.org/entity/Q6581097": "M", "http://www.wikidata.org/entity/Q6581072": "F"}


def fetch_east_asian_cohort() -> Tuple[pd.DataFrame, pd.DataFrame]:
    p_cache = DATA_DIR / "ea_people.parquet"
    e_cache = DATA_DIR / "ea_events.parquet"
    if p_cache.exists() and e_cache.exists():
        df_p = pd.read_parquet(p_cache)
        df_e = pd.read_parquet(e_cache)
        print(f"[EA] Loaded cached {len(df_p)} East Asian people and {len(df_e)} dated events.")
        return df_p, df_e

    people: Dict[str, Dict] = {}
    events: List[Dict] = []

    def reg(qid: str, bd: Tuple[int, int, int], g: str, country: str, ddate: Optional[Tuple[int, int, int]] = None, occ: Optional[str] = None):
        dd = ddate
        pid = f"ea_{qid}"
        if pid not in people:
            people[pid] = {
                "person_id": pid, "split": deterministic_split(pid), "gender": g,
                "birth_year": bd[0], "birth_month": bd[1], "birth_day": bd[2],
                "country": country,
                "death_year": dd[0] if dd else None,
                "lifespan": (dd[0] - bd[0]) if (dd and 1 <= dd[0] - bd[0] <= 115) else None,
                "occ_group": occ or "other",
            }
        else:
            if dd and people[pid]["death_year"] is None:
                people[pid]["death_year"] = dd[0]
                if 1 <= dd[0] - bd[0] <= 115:
                    people[pid]["lifespan"] = dd[0] - bd[0]
            if occ and people[pid]["occ_group"] == "other":
                people[pid]["occ_group"] = occ

    # 1. East Asian dated events (South Korea Q884, Japan Q17, China Q148, Taiwan Q865)
    # 1a. Deaths (including sudden/all deaths for timing & longevity)
    print("[EA] Fetching South Korean, Japanese, Chinese, Taiwanese public figures with death dates...")
    for cname, cqid in [("KR", "wd:Q884"), ("JP", "wd:Q17"), ("CN", "wd:Q148"), ("TW", "wd:Q865")]:
        q = f"""
        SELECT ?person ?dob ?gender ?dod WHERE {{
          ?person wdt:P31 wd:Q5 ; wdt:P27 {cqid} ; wdt:P21 ?gender ; wdt:P569 ?dob ; wdt:P570 ?dod .
          FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
          FILTER(?dob >= "1880-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "2000-12-31T23:59:59Z"^^xsd:dateTime)
          FILTER(?dod >= "1920-01-02T00:00:00Z"^^xsd:dateTime && ?dod <= "2024-12-31T23:59:59Z"^^xsd:dateTime)
        }} LIMIT 3500
        """
        rows = run_sparql(q)
        print(f"  {cname} deaths: {len(rows)}")
        for r in rows:
            qid = r["person"]["value"].rsplit("/", 1)[-1]
            bd = parse_wd_date(r["dob"]["value"])
            dd = parse_wd_date(r["dod"]["value"])
            g = GENDER_MAP.get(r["gender"]["value"])
            if not bd or not dd or not g or dd[0] <= bd[0] + 10:
                continue
            if (bd[1] == 1 and bd[2] == 1) or (dd[1] == 1 and dd[2] == 1):
                continue
            reg(qid, bd, g, cname, ddate=dd)
            events.append({
                "person_id": f"ea_{qid}", "event_type": "death_all",
                "event_year": dd[0], "event_month": dd[1], "event_day": dd[2],
                "age_at_event": (dd[0] - bd[0]) + (dd[1] - bd[1]) / 12.0,
            })
        time.sleep(0.4)

    # 1b. East Asian marriages & divorces
    print("[EA] Fetching East Asian marriage & divorce dates...")
    q_m = """
    SELECT ?person ?dob ?gender ?country ?dod ?mStart ?mEnd ?cause WHERE {
      VALUES ?country { wd:Q884 wd:Q17 wd:Q148 wd:Q865 }
      ?person wdt:P31 wd:Q5 ; wdt:P27 ?country ; wdt:P21 ?gender ; wdt:P569 ?dob ; p:P26 ?st .
      FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
      FILTER(?dob >= "1900-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "2000-12-31T23:59:59Z"^^xsd:dateTime)
      OPTIONAL { ?st pq:P580 ?mStart . }
      OPTIONAL { ?st pq:P582 ?mEnd . OPTIONAL { ?st pq:P1534 ?cause . } }
      OPTIONAL { ?person wdt:P570 ?dod . }
      FILTER(BOUND(?mStart) || BOUND(?mEnd))
    } LIMIT 6000
    """
    cmap = {
        "http://www.wikidata.org/entity/Q884": "KR",
        "http://www.wikidata.org/entity/Q17": "JP",
        "http://www.wikidata.org/entity/Q148": "CN",
        "http://www.wikidata.org/entity/Q865": "TW",
    }
    rows = run_sparql(q_m)
    print(f"  East Asian spouse rows: {len(rows)}")
    for r in rows:
        qid = r["person"]["value"].rsplit("/", 1)[-1]
        bd = parse_wd_date(r["dob"]["value"])
        g = GENDER_MAP.get(r["gender"]["value"])
        cn = cmap.get(r["country"]["value"], "EA")
        if not bd or not g or (bd[1] == 1 and bd[2] == 1):
            continue
        dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
        reg(qid, bd, g, cn, ddate=dd)
        if "mStart" in r:
            md = parse_wd_date(r["mStart"]["value"])
            if md and md[0] >= bd[0] + 15:
                events.append({
                    "person_id": f"ea_{qid}", "event_type": "marriage",
                    "event_year": md[0], "event_month": md[1], "event_day": md[2],
                    "age_at_event": (md[0] - bd[0]) + (md[1] - bd[1]) / 12.0,
                })
        if "mEnd" in r and "cause" in r and r["cause"]["value"].endswith("/Q93190"):
            dv = parse_wd_date(r["mEnd"]["value"])
            if dv and dv[0] >= bd[0] + 16:
                events.append({
                    "person_id": f"ea_{qid}", "event_type": "divorce",
                    "event_year": dv[0], "event_month": dv[1], "event_day": dv[2],
                    "age_at_event": (dv[0] - bd[0]) + (dv[1] - bd[1]) / 12.0,
                })

    # 2. South Korean & East Asian Occupations (Singer/K-pop, Actor, Athlete, Politician, Writer)
    print("[EA] Fetching South Korean & East Asian occupation cohorts...")
    ea_occs = [
        ("singer", "wd:Q177220"),
        ("actor", "wd:Q33999"),
        ("athlete", "wd:Q937857"),
        ("politician", "wd:Q82955"),
        ("writer", "wd:Q36180"),
    ]
    for oname, oqid in ea_occs:
        for cname, cqid in [("KR", "wd:Q884"), ("JP", "wd:Q17")]:
            q = f"""
            SELECT ?person ?dob ?gender ?dod WHERE {{
              ?person wdt:P31 wd:Q5 ; wdt:P27 {cqid} ; wdt:P106 {oqid} ; wdt:P21 ?gender ; wdt:P569 ?dob .
              FILTER(?gender IN (wd:Q6581097, wd:Q6581072))
              FILTER(?dob >= "1945-01-02T00:00:00Z"^^xsd:dateTime && ?dob <= "2002-12-31T23:59:59Z"^^xsd:dateTime)
              OPTIONAL {{ ?person wdt:P570 ?dod . }}
            }} LIMIT 1500
            """
            rows = run_sparql(q)
            for r in rows:
                qid = r["person"]["value"].rsplit("/", 1)[-1]
                bd = parse_wd_date(r["dob"]["value"])
                g = GENDER_MAP.get(r["gender"]["value"])
                if not bd or not g or (bd[1] == 1 and bd[2] == 1):
                    continue
                dd = parse_wd_date(r["dod"]["value"]) if "dod" in r else None
                reg(qid, bd, g, cname, ddate=dd, occ=oname)
            time.sleep(0.3)

    df_p = pd.DataFrame(list(people.values()))
    df_e = pd.DataFrame(events).drop_duplicates(subset=["person_id", "event_type", "event_year"])
    if len(df_e) > 0:
        df_e = df_e.merge(df_p[["person_id", "split", "gender", "birth_year", "death_year", "country"]], on="person_id", how="inner")
    df_p.to_parquet(p_cache, index=False)
    df_e.to_parquet(e_cache, index=False)
    print(f"[EA] Saved {len(df_p)} East Asian people (KR={(df_p['country']=='KR').sum()}, JP={(df_p['country']=='JP').sum()}, CN={(df_p['country']=='CN').sum()}, TW={(df_p['country']=='TW').sum()}) and {len(df_e)} events.")
    return df_p, df_e


def exact_within_cell_ols(df: pd.DataFrame, target: str, feature: str, gkeys: List[str]) -> Dict:
    st_cnt = df.groupby(gkeys)[target].transform(lambda s: s.nunique())
    sub = df[st_cnt >= 2].copy()
    if len(sub) < 200:
        raise ValueError(f"Insufficient overlap for {target}: {len(sub)} rows")
    y_dm = sub[target] - sub.groupby(gkeys)[target].transform("mean")
    x_dm = sub[feature] - sub.groupby(gkeys)[feature].transform("mean")
    res = sm.OLS(y_dm, x_dm).fit()
    return {
        "n_overlap": len(sub), "n_pos": int(sub[target].sum()),
        "beta_fe": round(float(res.params.iloc[0]), 5), "p_fe": float(res.pvalues.iloc[0]),
    }


def run_east_asian_study():
    df_p, df_e = fetch_east_asian_cohort()
    print("\n=== Cohort C: East Asian / Korean Public Figures — Design 1 Timing ===")
    charts_ea, natal_ea = d1.build_charts_wd(df_p)
    hyp_ea, ml_ea = d1.run_timing_cohort("EastAsia_6Pillar", df_e, charts_ea, natal_ea, has_daeun=False)
    hyp_ea.to_csv(OUT_DIR / "cohortC_ea_timing_hyp.csv", index=False)
    ml_ea.to_csv(OUT_DIR / "cohortC_ea_timing_ml.csv", index=False)
    print("[EA] ML Timing vs Shuffled Negative Control:")
    print(ml_ea.to_string(index=False))
    print(f"[EA] Timing hypotheses surviving FDR q < 0.05: {(hyp_ea['fdr_q'] < 0.05).sum()} / {len(hyp_ea)}")

    # South Korea ONLY timing check
    df_e_kr = df_e[df_e["country"] == "KR"]
    if len(df_e_kr) >= 200:
        hyp_kr, ml_kr = d1.run_timing_cohort("SouthKorea_Only", df_e_kr, charts_ea, natal_ea, has_daeun=False)
        hyp_kr.to_csv(OUT_DIR / "cohortC_kr_timing_hyp.csv", index=False)
        print(f"[South Korea Only] Timing hypotheses surviving FDR q < 0.05: {(hyp_kr['fdr_q'] < 0.05).sum()} / {len(hyp_kr)}")
        if len(ml_kr):
            print(ml_kr.to_string(index=False))

    # East Asian Occupations: Exact (birth_year, birth_month, gender, country) FE traits + ML Ceiling
    occ_df = df_p[df_p["occ_group"] != "other"].copy()
    print(f"\n=== Cohort C: East Asian Occupations (N = {len(occ_df)}; KR={(occ_df['country']=='KR').sum()}, JP={(occ_df['country']=='JP').sum()}) ===")
    print(occ_df["occ_group"].value_counts().to_dict())
    df_feat = d2.build_feature_table(occ_df, is_adb=False)
    ml_rows = []
    fe_rows = []
    specs = [
        ("singer", "has_dohwa", "Dohwa (도화살) -> Singer/K-pop"),
        ("singer", "tgg_1", "Siksang (식상) -> Singer/K-pop"),
        ("actor", "has_dohwa", "Dohwa (도화살) -> Actor"),
        ("actor", "tgg_1", "Siksang (식상) -> Actor"),
        ("athlete", "has_yeokma", "Yeokma (역마살) -> Athlete"),
        ("athlete", "has_yangin", "Yangin (양인살) -> Athlete"),
        ("politician", "tgg_3", "Gwanseong (관성) -> Politician"),
        ("writer", "has_hwagae", "Hwagae (화개살) -> Writer"),
        ("writer", "tgg_4", "Inseong (인성) -> Writer"),
    ]
    for occ in ["singer", "actor", "athlete", "politician", "writer"]:
        col = f"is_occ_{occ}"
        df_feat[col] = (df_feat["occ_group"] == occ).astype(int)
        if df_feat[col].sum() >= 200:
            ml_rows.append(d2.eval_binary_target(df_feat, "EastAsia_6Pillar", f"EA Occ: {occ}", col, has_hour=False))
    for occ, feat_col, desc in specs:
        col = f"is_occ_{occ}"
        if col not in df_feat.columns:
            continue
        gkeys = ["birth_year", "birth_month", "ctrl_gender", "country"]
        # Keep strata with both pos & neg
        st_cnt = df_feat.groupby(gkeys)[col].transform(lambda s: s.nunique())
        sub = df_feat[st_cnt >= 2].copy()
        if len(sub) < 200:
            continue
        fit = exact_within_cell_ols(df_feat, col, feat_col, gkeys)
        fe_rows.append({
            "occ": occ, "feature": feat_col, "desc": desc, "n_strata_rows": fit["n_overlap"],
            "beta_fe": fit["beta_fe"], "p_fe": fit["p_fe"],
        })
    df_ea_ml = pd.DataFrame(ml_rows)
    df_ea_fe = pd.DataFrame(fe_rows)
    if len(df_ea_fe):
        _, df_ea_fe["fdr_q"], _, _ = multipletests(df_ea_fe["p_fe"].values, method="fdr_bh")
    df_ea_ml.to_csv(OUT_DIR / "cohortC_ea_occ_ml.csv", index=False)
    df_ea_fe.to_csv(OUT_DIR / "cohortC_ea_occ_fe.csv", index=False)
    print("\n[EA] Occupation ML Ceiling:")
    print(df_ea_ml[["target", "n_test", "auc_baseline", "auc_base_plus_full", "delta_full", "p_delta_full", "auc_pure_day_hour", "p_pure_day_hour"]].to_string(index=False))
    print("\n[EA] Occupation Exact Fixed-Effects Classical Traits:")
    print(df_ea_fe.to_string(index=False))


def run_personality_deep_dive():
    """Cohort D: Astro-Databank Detailed Personality / Psychological / Relationship Traits + Jung & Yang (2015) Yin/Yang Test."""
    if not adb_available("adb_people.parquet", "c_sample.xml"):
        return
    print("\n=== Cohort D: Astro-Databank Detailed Personality, Psych & Relationship Deep Dive (Full 8-Pillar) ===")
    adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    tree = ET.parse(DATA_DIR / "c_sample.xml")
    extra_flags = {}
    for e in tree.getroot().findall("adb_entry"):
        pid = f"adb_{(e.get('adb_id') or '').strip()}"
        rd = e.find("research_data")
        cats = []
        if rd is not None and rd.find("categories") is not None:
            cats = [(c.text or "").strip() for c in rd.find("categories").findall("category")]
        extra_flags[pid] = {
            "trait_long_marriage": int(any("Marriage more than 15 Yrs" in c for c in cats)),
            "trait_late_never_married": int(any("Married late/never" in c for c in cats)),
            "trait_substance_abuse": int(any("Abuse Alcohol" in c or "Abuse Drugs" in c for c in cats)),
            "trait_high_edu_iq": int(any("Education extensive" in c or "I.Q. high" in c for c in cats)),
            "trait_gorgeous": int(any("Appearance gorgeous" in c for c in cats)),
            "trait_sexuality_lgb": int(any("Sexuality : Gay" in c or "Sexuality : Bi-Sexual" in c for c in cats)),
            "trait_widowed": int(any("Relationship : Widowed" in c for c in cats)),
            "trait_prison_violent": int(any("Prison sentence" in c or "Homicide" in c or "Assault" in c for c in cats)),
        }
    df_ex = pd.DataFrame.from_dict(extra_flags, orient="index").reset_index().rename(columns={"index": "person_id"})
    adb_full = adb_p.merge(df_ex, on="person_id", how="inner")
    df_adb = d2.build_feature_table(adb_full, is_adb=True, use_true_solar=True, ja_mode="classic")

    # 1. Direct 30x-scale replication test of Jung & Yang (2015, Yonsei Med J, N=148) Yin/Yang claim (`yang_ratio`)
    # across ALL personality, psychological, relationship, and vocation traits (N = 4,259)!
    yy_targets = [
        "trait_long_marriage", "trait_late_never_married", "trait_substance_abuse",
        "trait_high_edu_iq", "trait_gorgeous", "trait_sexuality_lgb",
        "trait_prison_violent", "ever_divorced", "has_psych_diag",
        "voc_entertainment", "voc_writers", "voc_politics", "voc_sports", "voc_military", "voc_science_med",
    ]
    yy_specs = [(t, "yang_ratio", f"Jung&Yang(2015) Yin/Yang Ratio -> {t}") for t in yy_targets]
    df_yy = d2.run_classical_trait_tests(df_adb, "ADB_JungYang_Replication", yy_specs)
    df_yy.to_csv(OUT_DIR / "cohortD_jung_yang_yinyang_replication.csv", index=False)
    print("\n[Jung & Yang 2015 Yin/Yang Ratio Replication at N = 4,259 (30x scale)]:")
    print(df_yy[["target", "n_pos", "odds_ratio", "p_two_sided", "fdr_q", "test_p"]].to_string(index=False))
    print(f"Yin/Yang tests surviving FDR q < 0.05: {(df_yy['fdr_q'] < 0.05).sum()} / {len(df_yy)}")

    # 2. Classical Saju rules on detailed personality/relationship/psych traits
    pers_specs = [
        ("trait_gorgeous", "has_dohwa", "Dohwa (도화살) -> Gorgeous Appearance"),
        ("trait_gorgeous", "tgg_1", "Siksang (식상) -> Gorgeous Appearance"),
        ("trait_long_marriage", "natal_day_branch_combine", "Natal Day-Branch Combine -> Marriage > 15 Yrs"),
        ("trait_long_marriage", "natal_day_branch_clash", "Natal Day-Branch Clash -> Marriage > 15 Yrs (expect <1)"),
        ("trait_late_never_married", "natal_day_branch_clash", "Natal Day-Branch Clash -> Late/Never Married"),
        ("trait_late_never_married", "has_hwagae", "Hwagae (화개살/고독) -> Late/Never Married"),
        ("trait_high_edu_iq", "tgg_4", "Inseong (인성/학문) -> Extensive Education / High IQ"),
        ("trait_high_edu_iq", "has_cheoneul", "Cheoneul (천을귀인) -> Extensive Education / High IQ"),
        ("trait_substance_abuse", "elem_water", "Excess Water -> Substance Abuse"),
        ("trait_substance_abuse", "elem_missing_cnt", "Imbalanced/Missing Elements -> Substance Abuse"),
        ("trait_substance_abuse", "natal_branch_clash", "Natal Clashes -> Substance Abuse"),
        ("trait_prison_violent", "has_yangin", "Yangin (양인살) -> Prison/Violent Crime"),
        ("trait_prison_violent", "is_baekho", "Baekho (백호대살) -> Prison/Violent Crime"),
        ("trait_prison_violent", "natal_branch_punish", "Natal Punishment (형살) -> Prison/Violent Crime"),
        ("trait_sexuality_lgb", "yang_ratio", "Yin/Yang Ratio -> LGB Orientation"),
    ]
    df_pers = d2.run_classical_trait_tests(df_adb, "ADB_Personality_Traits", pers_specs)
    df_pers.to_csv(OUT_DIR / "cohortD_personality_traits.csv", index=False)
    print("\n[Detailed Personality / Relationship / Psych Trait Rules (N = 4,259)]:")
    print(df_pers[["target", "feature", "n_pos", "odds_ratio", "p_two_sided", "fdr_q", "test_p"]].to_string(index=False))
    print(f"Personality trait rules surviving FDR q < 0.05: {(df_pers['fdr_q'] < 0.05).sum()} / {len(df_pers)}")

    # 3. ML Upper Bound on Personality / Psych / Relationship traits
    ml_pers = []
    for t in ["trait_long_marriage", "trait_substance_abuse", "trait_high_edu_iq", "trait_gorgeous", "trait_sexuality_lgb", "trait_prison_violent"]:
        ml_pers.append(d2.eval_binary_target(df_adb, "ADB_Personality", t, t, has_hour=True))
    df_mlp = pd.DataFrame(ml_pers)
    df_mlp.to_csv(OUT_DIR / "cohortD_personality_ml.csv", index=False)
    print("\n[Personality / Psych ML Upper Bound (Locked 50% Test Set)]:")
    print(df_mlp[["target", "pos_test", "auc_baseline", "auc_base_plus_full", "delta_full", "p_delta_full", "auc_pure_day_hour", "p_pure_day_hour"]].to_string(index=False))


if __name__ == "__main__":
    run_east_asian_study()
    run_personality_deep_dive()
