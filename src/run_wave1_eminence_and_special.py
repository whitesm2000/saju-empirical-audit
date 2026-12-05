"""
Wave 1 — H1: Eminence ("귀격 / Noble Chart") Enrichment vs. Exact Calendar Null
             + 60 일주론 (Day Pillar) Omnibus Test + Special Classical Stars
             (간여지동, 홍염살, 현침살, 천라지망, 삼기귀인, 종격).

Methodology:
- Compares ALL 74,206 unique Wikidata public figures (6-pillar) AND 4,259 Rodden AA/A famous
  charts (full 8-pillar) against an EXACT analytical/Monte-Carlo calendar null holding each
  person's exact (birth_year, birth_month) constant while sampling uniform calendar days
  (and uniform 24h local solar time for 8-pillar ADB).
- Eliminates survivorship bias: directly answers "Do eminent/famous people have nobler or
  more extreme Saju charts than the general population born in the same years and months?"
- Also tests specific trait claims for 간여지동, 홍염살, 현침살, 천라지망, 삼기귀인, 괴강일주.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import saju_engine as se
import run_design2_ceiling as d2
import gyeokguk_features as d5

from paths import DATA_DIR, adb_available
from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Classical special-star definitions
GANYEO_JIDONG = {(0, 2), (1, 3), (2, 6), (3, 5), (4, 4), (4, 10), (5, 1), (5, 7), (6, 8), (7, 9), (8, 0), (9, 11)}
HONGYEOM_MAP = {0: 6, 1: 6, 2: 2, 3: 7, 4: 4, 5: 4, 6: 10, 7: 9, 8: 0, 9: 8}  # 일간 기준 홍염살 지지
HYEONCHIM_STEMS = {0, 7}       # 갑, 신
HYEONCHIM_BRANCHES = {3, 6, 8} # 묘, 오, 신 (표준 현침살)


def extract_special_features(c: se.SajuChart, nf: Dict[str, float]) -> Dict[str, float]:
    pillars = [c.year, c.month, c.day] + ([c.hour] if c.hour else [])
    stems = [p[0] for p in pillars]
    branches = [p[1] for p in pillars]
    dm_s = c.day[0]
    bset = set(branches)
    sset = set(stems)

    gk = d5.extract_gyeokguk_school_features(c, nf)

    # 삼기귀인 (Three Wonders: 천상 갑무경, 지하 을병정, 인중 신임계 in adjacent/chart stems)
    has_samgi = 1.0 if ({0, 4, 6}.issubset(sset) or {1, 2, 3}.issubset(sset) or {7, 8, 9}.issubset(sset)) else 0.0
    # 간여지동 (Day Pillar stem & branch same element)
    is_ganyeo = 1.0 if c.day in GANYEO_JIDONG else 0.0
    # 홍염살 (charm/passion star by Day Master)
    has_hongyeom = 1.0 if HONGYEOM_MAP[dm_s] in bset else 0.0
    # 현침살 (sharp needle star: medical/surgical/military/writing; count >= 2)
    hyeon_cnt = sum(1 for s in stems if s in HYEONCHIM_STEMS) + sum(1 for b in branches if b in HYEONCHIM_BRANCHES)
    has_hyeonchim = 1.0 if hyeon_cnt >= 2 else 0.0
    # 천라지망 (술+해 or 진+사 in natal branches)
    has_cheolla = 1.0 if ({10, 11}.issubset(bset) or {4, 5}.issubset(bset)) else 0.0
    # 종격 / 극편중 (extreme Day Master strength: very strong > 0.72 or very weak < 0.16)
    is_extreme_jong = 1.0 if (nf["dm_strength"] >= 0.72 or nf["dm_strength"] <= 0.16) else 0.0
    # 귀격 종합 (성격 조합 중 하나 이상 + 투간)
    has_gwigyeok = 1.0 if (gk["gk_net_quality"] >= 2.0) else 0.0

    return {
        "has_cheoneul": nf["has_cheoneul"],
        "has_samgi": has_samgi,
        "has_dohwa": nf["has_dohwa"],
        "has_yeokma": nf["has_yeokma"],
        "has_hwagae": nf["has_hwagae"],
        "is_gwoegang": nf["is_gwoegang"],
        "is_baekho": nf["is_baekho"],
        "has_yangin": nf["has_yangin"],
        "is_ganyeo_jidong": is_ganyeo,
        "has_hongyeom": has_hongyeom,
        "has_hyeonchim": has_hyeonchim,
        "has_cheolla_jimang": has_cheolla,
        "is_extreme_jong": is_extreme_jong,
        "gk_tugan": gk["gk_tugan"],
        "gk_net_quality": gk["gk_net_quality"],
        "has_gwigyeok": has_gwigyeok,
        "elem_entropy": nf["elem_entropy"],
        "elem_missing_cnt": nf["elem_missing_cnt"],
    }


def run_eminence_cohort(cohort_name: str, df: pd.DataFrame, is_adb: bool, n_null_draws: int = 3) -> pd.DataFrame:
    """
    Compare observed eminent cohort against exact calendar-matched synthetic baseline:
    Same exact (birth_year, birth_month), random uniform day of month (excluding day==1 if filtered)
    and random uniform hour of day (for 8-pillar ADB).
    """
    rng = np.random.default_rng(2026)
    # Exclude Jan 1 / day==1 on Wikidata to eliminate date-rounding artifacts
    if not is_adb:
        df = df[(df["birth_day"] != 1)].copy()
    print(f"\n=== H1 Eminence Enrichment: {cohort_name} (N = {len(df)}) ===")

    obs_rows = []
    null_rows = []
    obs_d60, obs_ds, obs_db, obs_hb = [], [], [], []

    for r in df.itertuples(index=False):
        if is_adb:
            c = se.compute_saju_from_jd(r.jd_ut, lon_deg=r.lon, gender=r.gender, has_time=True, use_true_solar=True, ja_mode="classic")
            obs_hb.append(c.hour[1])
        else:
            jd = se.gregorian_to_jd_ut(int(r.birth_year), int(r.birth_month), int(r.birth_day), 12.0)
            c = se.compute_saju_from_jd(jd, has_time=False, use_true_solar=False)
        nf = se.extract_natal_features(c)
        obs_rows.append(extract_special_features(c, nf))
        obs_d60.append(se.sexagenary_index(*c.day))
        obs_ds.append(c.day[0])
        obs_db.append(c.day[1])

        # Exact calendar-matched null draws (same birth_year, birth_month; uniform day & hour)
        y, mo = int(r.birth_year), int(r.birth_month)
        ndays = calendar.monthrange(y, mo)[1]
        min_d = 1 if is_adb else 2  # match day!=1 filter on Wikidata!
        for _ in range(n_null_draws):
            rand_d = int(rng.integers(min_d, ndays + 1))
            if is_adb:
                rand_h = float(rng.uniform(0.0, 24.0))
                jd_n = se.gregorian_to_jd_ut(y, mo, rand_d, rand_h)
                cn = se.compute_saju_from_jd(jd_n, lon_deg=0.0, gender=r.gender, has_time=True, use_true_solar=False, ja_mode="classic")
            else:
                jd_n = se.gregorian_to_jd_ut(y, mo, rand_d, 12.0)
                cn = se.compute_saju_from_jd(jd_n, has_time=False, use_true_solar=False)
            nfn = se.extract_natal_features(cn)
            null_rows.append(extract_special_features(cn, nfn))

    df_obs = pd.DataFrame(obs_rows)
    df_null = pd.DataFrame(null_rows)

    # 1. Omnibus Uniformity Tests on 60 일주 (Day Pillars), 10 Day Stems, 12 Day Branches, 12 Hour Branches
    c60 = np.bincount(obs_d60, minlength=60)
    chi60, p60 = stats.chisquare(c60)
    cds = np.bincount(obs_ds, minlength=10)
    chids, pds = stats.chisquare(cds)
    cdb = np.bincount(obs_db, minlength=12)
    chidb, pdb = stats.chisquare(cdb)
    print(f"  60 일주론 Omnibus Chi2(df=59): chi2={chi60:.2f}, p={p60:.4f}")
    print(f"  10 일간 (Day Stems) Chi2(df=9): chi2={chids:.2f}, p={pds:.4f} | 12 일지 (Day Branches) Chi2(df=11): chi2={chidb:.2f}, p={pdb:.4f}")
    if is_adb:
        chb = np.bincount(obs_hb, minlength=12)
        chihb, phb = stats.chisquare(chb)
        print(f"  12 시지 (Hour Branches) Chi2(df=11): chi2={chihb:.2f}, p={phb:.4f}")

    # 2. Feature-by-feature enrichment vs exact calendar null
    res = []
    for col in df_obs.columns:
        ov = df_obs[col].values
        nv = df_null[col].values
        diff = float(ov.mean() - nv.mean())
        t_stat, p_val = stats.ttest_ind(ov, nv, equal_var=False)
        res.append({
            "cohort": cohort_name, "feature": col, "n_eminent": len(df_obs),
            "eminent_mean": round(float(ov.mean()), 5),
            "calendar_null_mean": round(float(nv.mean()), 5),
            "diff": round(diff, 5),
            "p_two_sided": float(p_val),
        })
    df_res = pd.DataFrame(res)
    _, df_res["fdr_q"], _, _ = multipletests(df_res["p_two_sided"].values, method="fdr_bh")
    print(df_res.sort_values("p_two_sided").head(10).to_string(index=False))
    print(f"  Eminence features surviving FDR q < 0.05: {(df_res['fdr_q'] < 0.05).sum()} / {len(df_res)}")
    return df_res


def run_special_star_trait_tests():
    """Test classical trait claims for 간여지동, 홍염살, 현침살, 천라지망, 괴강일주 on ADB 8-pillar (N=4,259)."""
    if not adb_available("adb_people.parquet"):
        return
    adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    df_adb = d2.build_feature_table(adb_p, is_adb=True, use_true_solar=True, ja_mode="classic")
    sp_rows = []
    for r in df_adb.itertuples(index=False):
        c = se.compute_saju_from_jd(r.jd_ut, lon_deg=r.lon, gender=r.gender, has_time=True, use_true_solar=True, ja_mode="classic")
        nf = se.extract_natal_features(c)
        sp = extract_special_features(c, nf)
        sp["person_id"] = r.person_id
        sp_rows.append(sp)
    df_sp = pd.DataFrame(sp_rows)[["person_id", "is_ganyeo_jidong", "has_hongyeom", "has_hyeonchim", "has_cheolla_jimang", "has_samgi", "is_extreme_jong", "has_gwigyeok"]]
    df_adb = df_adb.merge(df_sp, on="person_id", how="inner")

    specs = [
        ("ever_divorced", "is_ganyeo_jidong", "Ganyeo-Jidong (간여지동 일주) -> Divorce"),
        ("ever_divorced", "is_gwoegang", "Gwoegang (괴강일주) -> Divorce"),
        ("voc_entertainment", "has_hongyeom", "Hongyeom (홍염살) -> Entertainment"),
        ("voc_music", "has_hongyeom", "Hongyeom (홍염살) -> Music"),
        ("voc_science_med", "has_hyeonchim", "Hyeonchim (현침살) -> Science/Medical"),
        ("voc_military", "has_hyeonchim", "Hyeonchim (현침살) -> Military"),
        ("voc_writers", "has_hyeonchim", "Hyeonchim (현침살) -> Writers"),
        ("voc_criminal", "has_cheolla_jimang", "Cheolla-Jimang (천라지망) -> Criminal"),
        ("has_psych_diag", "has_cheolla_jimang", "Cheolla-Jimang (천라지망) -> Psych Diagnosis"),
        ("voc_politics", "has_gwigyeok", "Gwigyeok (귀격 성격/투간) -> Politics"),
        ("voc_politics", "is_gwoegang", "Gwoegang (괴강일주) -> Politics"),
    ]
    df_out = d2.run_classical_trait_tests(df_adb, "ADB_SpecialStars", specs)
    df_out.to_csv(OUT_DIR / "wave1_special_star_traits.csv", index=False)
    print("\n=== H1b Special Classical Star Trait Tests (ADB 8-Pillar, N=4,259) ===")
    print(df_out[["target", "feature", "n_pos", "odds_ratio", "p_two_sided", "fdr_q", "test_p"]].to_string(index=False))
    print(f"Special-star trait rules surviving FDR q < 0.05: {(df_out['fdr_q'] < 0.05).sum()} / {len(df_out)}")


def main():
    wd_p = pd.read_parquet(DATA_DIR / "wd_people.parquet")
    ea_p = pd.read_parquet(DATA_DIR / "ea_people.parquet")

    # Combine unique Wikidata + East Asian people (deduplicated by QID)
    wd_all = pd.concat([
        wd_p[["person_id", "gender", "birth_year", "birth_month", "birth_day"]].assign(qid=wd_p["person_id"].str[3:]),
        ea_p[["person_id", "gender", "birth_year", "birth_month", "birth_day"]].assign(qid=ea_p["person_id"].str[3:]),
    ], ignore_index=True).drop_duplicates(subset=["qid"])

    res_adb = pd.DataFrame()
    if adb_available("adb_people.parquet"):
        adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
        res_adb = run_eminence_cohort("ADB_8Pillar_Eminent", adb_p, is_adb=True, n_null_draws=5)
    res_wd = run_eminence_cohort("Wikidata_6Pillar_Eminent", wd_all, is_adb=False, n_null_draws=2)
    pd.concat([res_adb, res_wd], ignore_index=True).to_csv(OUT_DIR / "wave1_eminence_enrichment.csv", index=False)
    run_special_star_trait_tests()


if __name__ == "__main__":
    main()
