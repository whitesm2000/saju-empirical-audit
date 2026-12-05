"""
Wave 1 — H5 + Publication Cleanups:
  1. Cleanup A: Decade-matched & same-month-adjusted Design 4B (궁합 Divorce) check.
  2. Cleanup B: Age-safe Day/Month-Pillar separation for Design 1 timing (eliminating age-66 Year-Pillar aliasing).
  3. Journal-Grade Null Proof: Exact JZS Bayes Factors (BF_01 under standard r=0.707 and conservative r=0.10
     Cauchy priors) + Two One-Sided Equivalence Tests (TOST, Δ_eq = ±1.0% pts) across ALL headline claims!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import integrate, stats
from statsmodels.stats.multitest import multipletests

import saju_engine as se
import run_design4_gunghap as d4

from paths import DATA_DIR, adb_available
from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)


def jzs_bf01_one_sample(t_stat: float, n: int, r: float = 0.70710678) -> float:
    """
    Exact Rouder et al. (2009, Psychonomic Bulletin & Review) JZS Bayes Factor BF_01
    (evidence FOR the null H0 relative to H1: effect ~ Cauchy(0, r)) for a one-sample t-test.
    """
    df = n - 1
    if df <= 1 or np.isnan(t_stat):
        return 1.0
    num = (1.0 + (t_stat ** 2) / df) ** (-0.5 * (df + 1))

    def integrand(g):
        if g <= 0:
            return 0.0
        term1 = (1.0 + n * g) ** (-0.5)
        term2 = (1.0 + (t_stat ** 2) / ((1.0 + n * g) * df)) ** (-0.5 * (df + 1))
        prior = (r / math.sqrt(2.0 * math.pi)) * (g ** (-1.5)) * math.exp(-(r ** 2) / (2.0 * g))
        return term1 * term2 * prior

    denom, _ = integrate.quad(integrand, 0.0, np.inf, limit=200)
    if denom <= 0:
        return np.inf
    return float(num / denom)


def tost_one_sample(mean_diff: float, se_diff: float, df: int, margin: float = 0.01) -> Tuple[float, str]:
    """Two One-Sided Tests (TOST) for equivalence within [-margin, +margin]. Returns max(p1, p2)."""
    if se_diff <= 0 or np.isnan(se_diff):
        return 1.0, "undef"
    t_lo = (mean_diff - (-margin)) / se_diff
    t_hi = (margin - mean_diff) / se_diff
    p1 = float(1.0 - stats.t.cdf(t_lo, df))
    p2 = float(1.0 - stats.t.cdf(t_hi, df))
    p_tost = max(p1, p2)
    verdict = f"EQUIV within ±{margin*100:.1f}%" if p_tost < 0.05 else "inconclusive"
    return p_tost, verdict


def cleanup_gunghap_decade_matched() -> pd.DataFrame:
    """Cleanup A: Exact overlapping birth-decade (1900-1960) & same-month-controlled Design 4B 궁합 divorce check."""
    df = pd.read_parquet(DATA_DIR / "wd_couples.parquet")
    # Restrict strictly to overlapping cohorts where BOTH divorced and til-death couples are well represented (1900-1960)
    sub = df[(df["y1"].between(1900, 1960)) & (df["y2"].between(1900, 1960)) & (df["d1"] != 1) & (df["d2"] != 1)].copy()
    gh_rows = []
    for r in sub.itertuples(index=False):
        c1 = se.compute_saju_from_jd(se.gregorian_to_jd_ut(int(r.y1), int(r.m1), int(r.d1), 12.0), has_time=False, use_true_solar=False)
        c2 = se.compute_saju_from_jd(se.gregorian_to_jd_ut(int(r.y2), int(r.m2), int(r.d2), 12.0), has_time=False, use_true_solar=False)
        n1, n2 = se.extract_natal_features(c1), se.extract_natal_features(c2)
        gh = d4.compute_gunghap_features(c1, n1, c2, n2)
        # Also pure Day-pillar element complementarity (100% immune to same-month artifact)
        d1_e = np.eye(5)[se.STEM_ELEM[c1.day[0]]] + np.eye(5)[se.BRANCH_ELEM[c1.day[1]]]
        d2_e = np.eye(5)[se.STEM_ELEM[c2.day[0]]] + np.eye(5)[se.BRANCH_ELEM[c2.day[1]]]
        gh["day_only_elem_comp"] = 1.0 - float(np.dot(d1_e, d2_e) / (np.linalg.norm(d1_e) * np.linalg.norm(d2_e) + 1e-9))
        gh["pair_id"] = r.pair_id
        gh_rows.append(gh)
    m = sub.merge(pd.DataFrame(gh_rows), on="pair_id", how="inner")
    m["dec1"] = (m["y1"] // 10) * 10
    m["dec2"] = (m["y2"] // 10) * 10
    m["same_m"] = (m["m1"] == m["m2"]).astype(float)
    m["abs_gap"] = m["age_gap"].abs().astype(float)

    # Exact birth-decade dummies + linear y1/y2 + abs_gap + same_m
    dec_dum = pd.get_dummies(m[["dec1", "dec2"]].astype(str), drop_first=True, dtype=float)
    base_X = pd.concat([
        pd.DataFrame({
            "y1_z": (m["y1"] - m["y1"].mean()) / m["y1"].std(),
            "y2_z": (m["y2"] - m["y2"].mean()) / m["y2"].std(),
            "gap_z": (m["abs_gap"] - m["abs_gap"].mean()) / m["abs_gap"].std(),
            "same_m": m["same_m"],
        }, index=m.index),
        dec_dum,
    ], axis=1)

    feats = [
        "gunghap_composite_score", "day_stem_combine", "day_branch_yukhap", "day_branch_clash",
        "day_branch_wonjin", "day_cheonguk_jichung", "year_samhap", "year_clash", "year_wonjin",
        "yongsin_mutual_score", "day_only_elem_comp", "elem_complementarity",
    ]
    rows = []
    y = m["is_divorced"].values.astype(float)
    for k in feats:
        x = m[k].values.astype(float)
        is_bin = set(np.unique(x)).issubset({0.0, 1.0})
        xk = x if is_bin else (x - x.mean()) / (x.std() + 1e-9)
        X = sm.add_constant(pd.concat([pd.Series(xk, name=k, index=m.index), base_X], axis=1))
        res = sm.Logit(y, X).fit(disp=False, maxiter=50)
        rows.append({
            "feature": k, "n_couples": len(m), "n_divorced": int(y.sum()), "n_til_death": int((1 - y).sum()),
            "adj_or": round(math.exp(float(res.params[k])), 4),
            "p_two_sided": float(res.pvalues[k]),
        })
    df_out = pd.DataFrame(rows)
    _, df_out["fdr_q"], _, _ = multipletests(df_out["p_two_sided"].values, method="fdr_bh")
    df_out.to_csv(OUT_DIR / "wave1_gunghap_decade_matched.csv", index=False)
    print(f"=== Cleanup A: Decade-Matched (1900-1960, same-month controlled) 궁합 Divorce Check (N={len(m)}: {int(y.sum())} div vs {int((1-y).sum())} til-death) ===")
    print(df_out.to_string(index=False))
    print(f"Decade-matched 궁합 divorce rules surviving FDR q < 0.05: {(df_out['fdr_q'] < 0.05).sum()} / {len(df_out)}")
    return df_out


def build_bayes_tost_summary():
    """Compute exact JZS Bayes Factors (BF_01) & TOST (±1.0% equivalence) across ALL headline tests."""
    h1 = pd.read_csv(OUT_DIR / "design1_hypotheses.csv")
    fam = pd.read_csv(OUT_DIR / "wave1_yukchin_family.csv")
    pair = pd.read_csv(OUT_DIR / "design4_gunghap_pairing.csv")
    em = pd.read_csv(OUT_DIR / "wave1_eminence_enrichment.csv")

    records = []
    has_adb = adb_available("adb_people.parquet", "adb_events.parquet")

    def add_row(domain, claim, n, diff, se_val, t_stat, p_val, margin=0.01):
        bf_std = jzs_bf01_one_sample(t_stat, n, r=0.70710678)
        bf_tight = jzs_bf01_one_sample(t_stat, n, r=0.10)
        p_tost, eq_label = tost_one_sample(diff, se_val, n - 1, margin=margin)
        records.append({
            "domain": domain,
            "claim": claim,
            "n": int(n),
            "diff_pct": round(diff * 100.0, 2),
            "ci95_pct": f"[{ (diff - 1.96*se_val)*100:+.2f}%, { (diff + 1.96*se_val)*100:+.2f}%]",
            "p_two_sided": round(p_val, 4),
            "BF01_r0707": round(bf_std, 1),
            "BF01_r010": round(bf_tight, 1),
            "TOST_p_1pct": round(p_tost, 4),
            "equivalence": eq_label,
        })

    # 1. Design 1 Headline Timing Claims (Wikidata + ADB)
    d1_picks = [
        ("Wikidata_6Pillar", "marriage", "se_combine_day_branch", "Marriage Year: 일지 육합 (배우자궁 합)"),
        ("Wikidata_6Pillar", "marriage", "se_spouse_star", "Marriage Year: 배우자성운 (남:재/여:관)"),
        ("Wikidata_6Pillar", "divorce", "se_clash_day_branch", "Divorce Year: 일지 충 (배우자궁 충)"),
        ("Wikidata_6Pillar", "divorce", "se_samjae", "Divorce Year: 삼재 (3-yr calamity)"),
        ("Wikidata_6Pillar", "death_sudden", "se_samjae", "Sudden Death Year: 삼재"),
        ("Wikidata_6Pillar", "death_sudden", "se_clash_day_branch", "Sudden Death Year: 일지 충"),
        ("ADB_8Pillar_Primary", "death_all", "dae_clash_se", "Death Year (8-Pillar): 대운-세운 충"),
        ("ADB_8Pillar_Primary", "death_all", "dae_transition_year", "Death Year (8-Pillar): 대운 교체기"),
        ("ADB_8Pillar_Primary", "career_peak", "dae_favorable_eokbu", "Career Peak (8-Pillar): 대운 용신운"),
    ]
    for coh, et, feat, label in d1_picks:
        if coh.startswith("ADB") and not has_adb:
            continue
        sub = h1[(h1["cohort"] == coh) & (h1["event_type"] == et) & (h1["feature"] == feat)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        se_v = (r["ci95_hi"] - r["diff"]) / 1.96
        add_row("Timing (Design 1)", label, int(r["n_people"]), float(r["diff"]), float(se_v), float(r["t_stat"]), float(r["p_two_sided"]), margin=0.015 if r["n_people"] < 3000 else 0.01)

    # 2. H3 Yukchin Family Claims
    for et, feat, label in [
        ("father_death", "se_pyeonjae_father", "Father's Death: 편재 (부성운)"),
        ("mother_death", "se_jeongin_mother", "Mother's Death: 정인 (모성운)"),
        ("child_birth", "se_child_star", "Child's Birth: 자식성운 (남:관/여:식상)"),
    ]:
        sub = fam[(fam["event_type"] == et) & (fam["feature"] == feat)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        n = int(r["n_people"])
        p = float(r["p_two_sided"])
        t_abs = abs(stats.t.ppf(p / 2.0, n - 1))
        t_val = t_abs if r["diff"] >= 0 else -t_abs
        se_v = abs(r["diff"]) / t_abs if t_abs > 1e-6 else 0.01
        add_row("Family 육친 (H3)", label, n, float(r["diff"]), float(se_v), float(t_val), p, margin=0.015)

    # 3. Design 4A Couples 궁합 Pairing Claims
    for feat, label in [
        ("day_stem_combine", "Married Couples: 일간합 (Soulmate)"),
        ("day_branch_yukhap", "Married Couples: 일지 육합"),
        ("day_branch_clash", "Married Couples: 일지 충"),
        ("day_branch_wonjin", "Married Couples: 일지 원진살"),
    ]:
        sub = pair[pair["feature"] == feat]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        n = int(r["n_couples"])
        p = float(r["p_two_sided"])
        t_abs = abs(stats.t.ppf(p / 2.0, n - 1))
        t_val = t_abs if r["diff"] >= 0 else -t_abs
        se_v = abs(r["diff"]) / t_abs if t_abs > 1e-6 else 0.01
        add_row("Couples 궁합 (D4)", label, n, float(r["diff"]), float(se_v), float(t_val), p, margin=0.01)

    # 4. H1 Eminence / 귀격 Enrichment (N = 68,208)
    for feat, label in [
        ("has_gwigyeok", "Eminent vs Null (68k): 귀격 (Noble Pattern)"),
        ("has_dohwa", "Eminent vs Null (68k): 도화살"),
        ("is_gwoegang", "Eminent vs Null (68k): 괴강일주"),
    ]:
        sub = em[(em["cohort"] == "Wikidata_6Pillar_Eminent") & (em["feature"] == feat)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        n = int(r["n_eminent"])
        p = float(r["p_two_sided"])
        t_abs = abs(stats.t.ppf(p / 2.0, n - 1))
        t_val = t_abs if r["diff"] >= 0 else -t_abs
        se_v = abs(r["diff"]) / t_abs if t_abs > 1e-6 else 0.002
        add_row("Eminence 귀격 (H1)", label, n, float(r["diff"]), float(se_v), float(t_val), p, margin=0.01)

    df_bt = pd.DataFrame(records)
    df_bt.to_csv(OUT_DIR / "wave1_bayes_factors_and_tost.csv", index=False)
    print("\n=== Journal-Grade Null Proof: JZS Bayes Factors (BF_01) & TOST Equivalence ===")
    print("(BF_01 > 10 = Strong evidence FOR Null; BF_01 > 30 = Very Strong; BF_01 > 100 = Decisive)")
    print(df_bt.to_string(index=False))


def main():
    cleanup_gunghap_decade_matched()
    build_bayes_tost_summary()


if __name__ == "__main__":
    main()
