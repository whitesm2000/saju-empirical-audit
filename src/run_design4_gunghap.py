"""
Design 4: Spousal Saju Compatibility (궁합) Study on Real Married & Divorced Couples.

Tests ALL major Korean 궁합 theories (겉궁합 띠 삼합/육합/충/원진, 속궁합 일간합/일지합/일지충/원진/천극지충,
오행 보완, 억부 용신 상호보완, 조후 보완) across two rigorous tests:
  - Test 4A (Assortative Pairing): Do real married couples exhibit better 속궁합 / 오행 보완 than
    exact-birth-year-matched random couples? And is there any discrete excess at 4-yr 삼합 or dip at 6-yr 상충?
  - Test 4B (Divorce Prediction): Among married couples, do classical 궁합 indicators OR an unconstrained
    ML model on both charts predict divorce better than (birth_years, age_gap, marriage_year)?
"""

from __future__ import annotations

import hashlib
import math
import time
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
from build_datasets import DATA_DIR, parse_wd_date, run_sparql

from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)


def couple_split(pair_key: str) -> str:
    h = int(hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:8], 16)
    return "train" if (h % 2 == 0) else "test"


def fetch_couples() -> pd.DataFrame:
    cache_path = DATA_DIR / "wd_couples.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"[Couples] Loaded cached {len(df)} couples ({df['is_divorced'].sum()} divorced).")
        return df

    couples: Dict[str, Dict] = {}

    def ingest_rows(rows: List[Dict], is_divorced_flag: int):
        for r in rows:
            q1 = r["p1"]["value"].rsplit("/", 1)[-1]
            q2 = r["p2"]["value"].rsplit("/", 1)[-1]
            if q1 == q2:
                continue
            b1 = parse_wd_date(r["dob1"]["value"])
            b2 = parse_wd_date(r["dob2"]["value"])
            if not b1 or not b2:
                continue
            # Exclude Jan 1 placeholder dates
            if (b1[1] == 1 and b1[2] == 1) or (b2[1] == 1 and b2[2] == 1):
                continue
            if not (1880 <= b1[0] <= 2000 and 1880 <= b2[0] <= 2000):
                continue
            m_yr = None
            if "mStart" in r:
                md = parse_wd_date(r["mStart"]["value"])
                if md and md[0] >= max(b1[0], b2[0]) + 15:
                    m_yr = md[0]
            e_yr = None
            if "mEnd" in r:
                ed = parse_wd_date(r["mEnd"]["value"])
                if ed:
                    e_yr = ed[0]

            # Canonical ordering: (p1, p2) sorted by QID; track male/female explicitly
            g1 = "M" if r["g1"]["value"].endswith("/Q6581097") else "F"
            g2 = "M" if r["g2"]["value"].endswith("/Q6581097") else "F"
            key = f"{min(q1, q2)}_{max(q1, q2)}"
            if key in couples:
                if is_divorced_flag == 1:
                    couples[key]["is_divorced"] = 1
                if m_yr and couples[key]["marriage_year"] is None:
                    couples[key]["marriage_year"] = m_yr
                continue

            # Order so A is male if M-F pair
            if g1 == "F" and g2 == "M":
                q1, q2, b1, b2, g1, g2 = q2, q1, b2, b1, g2, g1

            couples[key] = {
                "pair_id": key,
                "split": couple_split(key),
                "p1_id": q1, "p2_id": q2,
                "g1": g1, "g2": g2,
                "y1": b1[0], "m1": b1[1], "d1": b1[2],
                "y2": b2[0], "m2": b2[1], "d2": b2[2],
                "age_gap": b2[0] - b1[0],
                "marriage_year": m_yr,
                "end_year": e_yr,
                "is_divorced": is_divorced_flag,
            }

    # Query 1: Confirmed Divorced couples where BOTH spouses have DOB (split into 2 birth-decade slices for speed)
    print("[Couples] Fetching confirmed divorced couples (both DOBs known)...")
    for lo, hi in [(1890, 1955), (1956, 2000)]:
        q_div = f"""
        SELECT ?p1 ?dob1 ?g1 ?p2 ?dob2 ?g2 ?mStart ?mEnd WHERE {{
          ?p1 wdt:P31 wd:Q5 ; wdt:P21 ?g1 ; wdt:P569 ?dob1 ; p:P26 ?st .
          ?st ps:P26 ?p2 ; pq:P1534 wd:Q93190 .
          ?p2 wdt:P31 wd:Q5 ; wdt:P21 ?g2 ; wdt:P569 ?dob2 .
          FILTER(?g1 IN (wd:Q6581097, wd:Q6581072) && ?g2 IN (wd:Q6581097, wd:Q6581072))
          FILTER(?dob1 >= "{lo}-01-01T00:00:00Z"^^xsd:dateTime && ?dob1 <= "{hi}-12-31T23:59:59Z"^^xsd:dateTime)
          OPTIONAL {{ ?st pq:P580 ?mStart . }}
          OPTIONAL {{ ?st pq:P582 ?mEnd . }}
        }} LIMIT 6000
        """
        rows = run_sparql(q_div)
        print(f"  Divorced {lo}-{hi}: {len(rows)} rows")
        ingest_rows(rows, is_divorced_flag=1)
        time.sleep(0.5)

    # Query 2: Married couples with explicit marriage start date (and NOT ended by divorce)
    print("[Couples] Fetching non-divorced married couples (both DOBs known)...")
    for lo, hi in [(1890, 1945), (1946, 1970), (1971, 2000)]:
        q_mar = f"""
        SELECT ?p1 ?dob1 ?g1 ?p2 ?dob2 ?g2 ?mStart WHERE {{
          ?p1 wdt:P31 wd:Q5 ; wdt:P21 ?g1 ; wdt:P569 ?dob1 ; p:P26 ?st .
          ?st ps:P26 ?p2 ; pq:P580 ?mStart .
          ?p2 wdt:P31 wd:Q5 ; wdt:P21 ?g2 ; wdt:P569 ?dob2 .
          FILTER(?g1 IN (wd:Q6581097, wd:Q6581072) && ?g2 IN (wd:Q6581097, wd:Q6581072))
          FILTER(?dob1 >= "{lo}-01-01T00:00:00Z"^^xsd:dateTime && ?dob1 <= "{hi}-12-31T23:59:59Z"^^xsd:dateTime)
          FILTER NOT EXISTS {{ ?st pq:P1534 wd:Q93190 . }}
        }} LIMIT 5000
        """
        rows = run_sparql(q_mar)
        print(f"  Married {lo}-{hi}: {len(rows)} rows")
        ingest_rows(rows, is_divorced_flag=0)
        time.sleep(0.5)

    df = pd.DataFrame(list(couples.values()))
    df.to_parquet(cache_path, index=False)
    print(f"[Couples] Saved {len(df)} unique couples ({df['is_divorced'].sum()} divorced, {(df['is_divorced']==0).sum()} non-divorced).")
    return df


def compute_gunghap_features(c1: se.SajuChart, nf1: Dict[str, float], c2: se.SajuChart, nf2: Dict[str, float]) -> Dict[str, float]:
    """Compute all classical Korean 궁합 (compatibility) indicators between two charts."""
    y1b, y2b = c1.year[1], c2.year[1]
    d1s, d1b = c1.day
    d2s, d2b = c2.day
    m1b, m2b = c1.month[1], c2.month[1]

    f: Dict[str, float] = {}

    # 1. 겉궁합 (Year Branch / 띠 궁합)
    f["year_samhap"] = 1.0 if any({y1b, y2b}.issubset(tri) and y1b != y2b for tri, _ in se.TRIADS) else 0.0
    f["year_yukhap"] = 1.0 if se.BRANCH_SIX_COMBINE.get(y1b) == y2b else 0.0
    f["year_clash"] = 1.0 if se.BRANCH_CLASH.get(y1b) == y2b else 0.0
    f["year_wonjin"] = 1.0 if se.BRANCH_WONJIN.get(y1b) == y2b else 0.0
    f["year_punish"] = 1.0 if (y1b, y2b) in se.PUNISHMENT_PAIRS else 0.0

    # 2. 속궁합 (Day Pillar / 일주 궁합)
    f["day_stem_combine"] = 1.0 if se.STEM_COMBINE.get(d1s) == d2s else 0.0
    f["day_stem_clash"] = 1.0 if se.STEM_CLASH.get(d1s) == d2s else 0.0
    e1, e2 = se.STEM_ELEM[d1s], se.STEM_ELEM[d2s]
    f["day_stem_generate"] = 1.0 if ((e1 + 1) % 5 == e2 or (e2 + 1) % 5 == e1) else 0.0
    f["day_stem_control"] = 1.0 if ((e1 + 2) % 5 == e2 or (e2 + 2) % 5 == e1) else 0.0
    f["day_branch_yukhap"] = 1.0 if se.BRANCH_SIX_COMBINE.get(d1b) == d2b else 0.0
    f["day_branch_samhap"] = 1.0 if any({d1b, d2b}.issubset(tri) and d1b != d2b for tri, _ in se.TRIADS) else 0.0
    f["day_branch_clash"] = 1.0 if se.BRANCH_CLASH.get(d1b) == d2b else 0.0
    f["day_branch_wonjin"] = 1.0 if se.BRANCH_WONJIN.get(d1b) == d2b else 0.0
    f["day_branch_punish"] = 1.0 if (d1b, d2b) in se.PUNISHMENT_PAIRS else 0.0
    f["day_branch_harm"] = 1.0 if se.BRANCH_HARM.get(d1b) == d2b else 0.0
    f["day_cheonguk_jichung"] = 1.0 if (f["day_stem_clash"] == 1.0 and f["day_branch_clash"] == 1.0) else 0.0
    f["day_same_pillar"] = 1.0 if (d1s == d2s and d1b == d2b) else 0.0
    f["month_branch_clash"] = 1.0 if se.BRANCH_CLASH.get(m1b) == m2b else 0.0
    f["month_branch_yukhap"] = 1.0 if se.BRANCH_SIX_COMBINE.get(m1b) == m2b else 0.0

    # 3. 오행 보완 & 억부 용신 상호보완 & 조후 보완
    v1 = np.array([nf1[f"elem_{e}"] for e in se.ELEMENTS])
    v2 = np.array([nf2[f"elem_{e}"] for e in se.ELEMENTS])
    # Complementarity: L1 distance / negative cosine similarity (higher = partner supplies what you lack!)
    cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    f["elem_complementarity"] = 1.0 - cos_sim
    # Combined Five-Element entropy (higher = together they achieve balance across all 5 elements!)
    v_comb = 0.5 * (v1 + v2)
    f["combined_elem_entropy"] = float(-np.sum(v_comb * np.log(v_comb + 1e-12)))
    # Mutual Yongsin match: does partner's strongest element equal my Yongsin?
    dom1 = int(np.argmax(v1))
    dom2 = int(np.argmax(v2))
    ys1 = int(nf1["yongsin_elem"])
    ys2 = int(nf2["yongsin_elem"])
    f["yongsin_mutual_score"] = (1.0 if dom2 == ys1 else 0.0) + (1.0 if dom1 == ys2 else 0.0)
    f["yongsin_elem_supply"] = float(v2[ys1] + v1[ys2])
    # Johu (climate) complement: winter-born paired with summer-born
    f["johu_complement"] = float(nf1["is_winter_birth"] * nf2["is_summer_birth"] + nf1["is_summer_birth"] * nf2["is_winter_birth"])

    # Composite traditional 궁합 score
    f["gunghap_composite_score"] = (
        1.5 * f["day_stem_combine"] + 1.5 * f["day_branch_yukhap"] + 1.0 * f["day_branch_samhap"]
        + 0.8 * f["year_samhap"] + 0.8 * f["year_yukhap"] + 1.0 * f["yongsin_mutual_score"]
        + 0.5 * f["day_stem_generate"] + 0.5 * f["johu_complement"]
        - 1.5 * f["day_branch_clash"] - 1.5 * f["day_branch_wonjin"] - 2.0 * f["day_cheonguk_jichung"]
        - 1.0 * f["day_branch_punish"] - 0.8 * f["year_clash"] - 0.8 * f["year_wonjin"]
    )
    return f


def main():
    df = fetch_couples()
    if len(df) < 200:
        print("Not enough couples fetched!")
        return

    # Compute Saju charts for both spouses
    charts_1, nf_1 = [], []
    charts_2, nf_2 = [], []
    gh_rows = []
    for row in df.itertuples(index=False):
        jd1 = se.gregorian_to_jd_ut(int(row.y1), int(row.m1), int(row.d1), 12.0)
        jd2 = se.gregorian_to_jd_ut(int(row.y2), int(row.m2), int(row.d2), 12.0)
        c1 = se.compute_saju_from_jd(jd1, lon_deg=0.0, gender=row.g1, has_time=False, use_true_solar=False)
        c2 = se.compute_saju_from_jd(jd2, lon_deg=0.0, gender=row.g2, has_time=False, use_true_solar=False)
        n1 = se.extract_natal_features(c1)
        n2 = se.extract_natal_features(c2)
        charts_1.append(c1); nf_1.append(n1)
        charts_2.append(c2); nf_2.append(n2)
        gh = compute_gunghap_features(c1, n1, c2, n2)
        gh["pair_id"] = row.pair_id
        gh["d1_s"], gh["d1_b"], gh["d2_s"], gh["d2_b"] = c1.day[0], c1.day[1], c2.day[0], c2.day[1]
        gh["m1_b"], gh["m2_b"], gh["y1_b"], gh["y2_b"] = c1.month[1], c2.month[1], c1.year[1], c2.year[1]
        gh_rows.append(gh)

    df_gh = df.merge(pd.DataFrame(gh_rows), on="pair_id", how="inner")

    # =========================================================================
    # TEST 4A: Assortative Pairing — Real Couples vs Birth-Year-Matched Random Couples
    # =========================================================================
    print(f"\n=== Test 4A: Assortative Marriage Pairing (N = {len(df_gh)} Real Couples vs 10x Birth-Year-Matched Controls) ===")
    # Group partner 2 indices by exact birth year y2 so matched controls preserve EXACT (y1, y2) age-gap distribution!
    rng = np.random.default_rng(42)
    by_y2: Dict[int, List[int]] = {}
    for idx, y2 in enumerate(df_gh["y2"].values):
        by_y2.setdefault(int(y2), []).append(idx)

    pairing_feats = [
        ("day_stem_combine", "Day Stem Combine (일간합 — classic soulmate)"),
        ("day_branch_yukhap", "Day Branch 6-Combine (일지 육합 — 배우자궁 합)"),
        ("day_branch_samhap", "Day Branch Triad (일지 삼합)"),
        ("day_branch_clash", "Day Branch Clash (일지 충 — 배우자궁 충)"),
        ("day_branch_wonjin", "Day Branch Wonjin (일지 원진살)"),
        ("day_branch_punish", "Day Branch Punishment (일지 형살)"),
        ("day_cheonguk_jichung", "Day Cheonguk-Jichung (일주 천극지충)"),
        ("day_stem_generate", "Day Stem Generating (일간 상생)"),
        ("day_stem_control", "Day Stem Controlling (일간 상극)"),
        ("elem_complementarity", "Five-Element Complementarity (오행 보완)"),
        ("combined_elem_entropy", "Combined Five-Element Balance Entropy"),
        ("yongsin_mutual_score", "Mutual Yongsin Match (억부 용신 상호보완)"),
        ("yongsin_elem_supply", "Partner Supply of Yongsin Element"),
        ("johu_complement", "Seasonal Johu Complement (조후 보완)"),
        ("gunghap_composite_score", "Composite 궁합 Score"),
    ]

    # Compute 10 matched-year random partners per couple
    ctrl_means = {k: np.zeros(len(df_gh)) for k, _ in pairing_feats}
    valid_mask = np.zeros(len(df_gh), dtype=bool)
    for i in range(len(df_gh)):
        y2 = int(df_gh["y2"].iloc[i])
        pool = by_y2.get(y2, [])
        if len(pool) < 15:
            continue
        valid_mask[i] = True
        picks = rng.choice(pool, size=10, replace=True)
        # Avoid self-match
        picks = [p if p != i else pool[(pool.index(i) + 1) % len(pool)] for p in picks]
        tmp = [compute_gunghap_features(charts_1[i], nf_1[i], charts_2[p], nf_2[p]) for p in picks]
        for k, _ in pairing_feats:
            ctrl_means[k][i] = float(np.mean([t[k] for t in tmp]))

    pair_results = []
    for k, desc in pairing_feats:
        real_v = df_gh[k].values[valid_mask]
        ctrl_v = ctrl_means[k][valid_mask]
        diff = real_v - ctrl_v
        t_stat, p_val = stats.ttest_1samp(diff, 0.0)
        pair_results.append({
            "feature": k, "description": desc, "n_couples": int(valid_mask.sum()),
            "real_mean": round(float(real_v.mean()), 5),
            "matched_ctrl_mean": round(float(ctrl_v.mean()), 5),
            "diff": round(float(diff.mean()), 5),
            "p_two_sided": float(p_val),
        })
    df_pair = pd.DataFrame(pair_results)
    _, df_pair["fdr_q"], _, _ = multipletests(df_pair["p_two_sided"].values, method="fdr_bh")
    df_pair.to_csv(OUT_DIR / "design4_gunghap_pairing.csv", index=False)
    print(df_pair[["feature", "n_couples", "real_mean", "matched_ctrl_mean", "diff", "p_two_sided", "fdr_q"]].to_string(index=False))
    print(f"Pairing rules surviving FDR q < 0.05: {(df_pair['fdr_q'] < 0.05).sum()} / {len(df_pair)}")

    # Discrete age-gap check for Korean 4살 차이 (삼합) & 6살 차이 (상충):
    # Compare |age_gap| == 4 vs average of |age_gap| == 3 and 5; |age_gap| == 6 vs average of 5 and 7!
    ag = df_gh["age_gap"].abs().value_counts()
    n3, n4, n5, n6, n7 = [int(ag.get(g, 0)) for g in (3, 4, 5, 6, 7)]
    exp4 = 0.5 * (n3 + n5)
    exp6 = 0.5 * (n5 + n7)
    print(f"\n[겉궁합 Age-Gap Check] |gap|=3:{n3}, |gap|=4(삼합):{n4} (interp={exp4:.1f}), |gap|=5:{n5}, |gap|=6(상충):{n6} (interp={exp6:.1f}), |gap|=7:{n7}")

    # =========================================================================
    # TEST 4B: Divorce Prediction (Does 궁합 predict divorce among married couples?)
    # =========================================================================
    print(f"\n=== Test 4B: Divorce Prediction Among Real Couples (Divorced={df_gh['is_divorced'].sum()}, Non-Divorced={(df_gh['is_divorced']==0).sum()}) ===")
    div_feats = pairing_feats + [
        ("year_samhap", "Year Branch Triad (띠 삼합 / 4살 차이)"),
        ("year_yukhap", "Year Branch 6-Combine (띠 육합)"),
        ("year_clash", "Year Branch Clash (띠 상충 / 6살 차이)"),
        ("year_wonjin", "Year Branch Wonjin (띠 원진살)"),
        ("year_punish", "Year Branch Punishment (띠 형살)"),
    ]
    div_rows = []
    # Covariate-adjusted logistic regression controlling for y1, y2, abs(age_gap), same_sex
    df_gh["abs_gap"] = df_gh["age_gap"].abs()
    df_gh["y1_z"] = (df_gh["y1"] - df_gh["y1"].mean()) / (df_gh["y1"].std() + 1e-9)
    df_gh["y2_z"] = (df_gh["y2"] - df_gh["y2"].mean()) / (df_gh["y2"].std() + 1e-9)
    df_gh["gap_z"] = (df_gh["abs_gap"] - df_gh["abs_gap"].mean()) / (df_gh["abs_gap"].std() + 1e-9)
    ctrl_cols = ["y1_z", "y2_z", "gap_z"]

    for k, desc in div_feats:
        x = df_gh[k].values.astype(float)
        is_bin = set(np.unique(x)).issubset({0.0, 1.0})
        X = df_gh[[k] + ctrl_cols].copy()
        if not is_bin:
            X[k] = (X[k] - X[k].mean()) / (X[k].std() + 1e-9)
        X = sm.add_constant(X)
        y = df_gh["is_divorced"].values.astype(float)
        res = sm.Logit(y, X).fit(disp=False, maxiter=50)
        or_all = math.exp(float(res.params[k]))
        p_all = float(res.pvalues[k])
        # Locked 50% test set check
        te = df_gh["split"] == "test"
        res_te = sm.Logit(y[te], X[te]).fit(disp=False, maxiter=50)
        div_rows.append({
            "feature": k, "description": desc,
            "divorce_rate_when_1": round(float(df_gh[df_gh[k] == 1]["is_divorced"].mean()), 4) if is_bin else np.nan,
            "divorce_rate_when_0": round(float(df_gh[df_gh[k] == 0]["is_divorced"].mean()), 4) if is_bin else np.nan,
            "adj_or": round(or_all, 4),
            "p_two_sided": p_all,
            "test_or": round(math.exp(float(res_te.params[k])), 4),
            "test_p": float(res_te.pvalues[k]),
        })
    df_div = pd.DataFrame(div_rows)
    _, df_div["fdr_q"], _, _ = multipletests(df_div["p_two_sided"].values, method="fdr_bh")
    df_div.to_csv(OUT_DIR / "design4_gunghap_divorce.csv", index=False)
    print(df_div.sort_values("p_two_sided")[["feature", "divorce_rate_when_1", "divorce_rate_when_0", "adj_or", "p_two_sided", "fdr_q", "test_p"]].to_string(index=False))
    print(f"Divorce 궁합 rules surviving FDR q < 0.05: {(df_div['fdr_q'] < 0.05).sum()} / {len(df_div)}")

    # Model-Free ML Ceiling on Divorce Prediction (Locked 50% Test Set)
    tr = df_gh[df_gh["split"] == "train"]
    te = df_gh[df_gh["split"] == "test"]
    base_cols = ["y1", "y2", "age_gap", "abs_gap", "m1", "m2"]
    saju_cols = [k for k, _ in div_feats] + ["d1_s", "d1_b", "d2_s", "d2_b", "m1_b", "m2_b", "y1_b", "y2_b"]
    pure_gh_cols = [k for k, _ in pairing_feats] + ["d1_s", "d1_b", "d2_s", "d2_b"]

    def fit_auc(cols):
        m = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
        m.fit(tr[cols], tr["is_divorced"].values)
        return m.predict_proba(te[cols])[:, 1]

    p_b = fit_auc(base_cols)
    p_f = fit_auc(base_cols + saju_cols)
    p_gh = fit_auc(pure_gh_cols)
    y_te = te["is_divorced"].values
    auc_b = roc_auc_score(y_te, p_b)
    auc_f = roc_auc_score(y_te, p_f)
    auc_gh = roc_auc_score(y_te, p_gh)
    # Bootstrap ΔAUC
    deltas = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_te), size=len(y_te))
        deltas.append(roc_auc_score(y_te[idx], p_f[idx]) - roc_auc_score(y_te[idx], p_b[idx]))
    d_arr = np.array(deltas)
    lo, hi = np.percentile(d_arr, [2.5, 97.5])
    p_boot = float(min(1.0, 2.0 * min(np.mean(d_arr <= 0), np.mean(d_arr >= 0))))
    print(f"\n[Test 4B ML Ceiling] Divorce Test AUC (N_test={len(te)}, divorced={int(y_te.sum())}):")
    print(f"  Baseline (birth years + age gap):  {auc_b:.4f}")
    print(f"  Baseline + Full 궁합 Saju:         {auc_f:.4f} (Δ = {auc_f - auc_b:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], p = {p_boot:.4f})")
    print(f"  Pure 속궁합 + Day Pillars ONLY:    {auc_gh:.4f}")
    pd.DataFrame([{
        "cohort": "Wikidata_Couples", "n_train": len(tr), "n_test": len(te),
        "auc_baseline": auc_b, "auc_full": auc_f, "delta_auc": auc_f - auc_b,
        "ci95_lo": lo, "ci95_hi": hi, "p": p_boot,
    }]).to_csv(OUT_DIR / "design4_gunghap_ml_ceiling.csv", index=False)


if __name__ == "__main__":
    main()
