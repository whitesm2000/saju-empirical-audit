"""
Design 2a + 2b: Model-Free ML Upper Bound & Pre-Registered Classical Trait Audit.

Methodology:
- Evaluates whether ANY nonlinear function of Saju pillars (8-pillar on Astro-Databank AA/A,
  6-pillar on Wikidata) adds predictive power over a smooth non-Saju baseline:
  `Baseline = (birth_year, sin/cos(day_of_year, 1st & 2nd harmonics), gender, country)`.
- Tests 4 nested feature sets on the locked 50% `test` split with 1,000-draw paired bootstrap
  95% CIs and p-values for ΔAUC (or ΔR² for lifespan):
    1. Baseline (non-Saju controls only)
    2. Baseline + Orthogonal Saju (Day & Hour pillars + Ten Gods + Shensha + Clashes)
    3. Baseline + Full Saju (All raw pillars + all derived classical features)
    4. Pure Orthogonal Saju ONLY (Day + Hour pillars alone — naturally orthogonal to season/cohort)
- Also runs covariate-adjusted pre-registered classical trait tests (도화->연예, 역마->스포츠/군/정치,
  화개->예술/문학, 일지충->이혼, 귀문관살->정신건강/예술, 양인/괴강/백호->군/범죄/스포츠,
  식상->예술/연예, 관성->정치/군, 재성->사업, 인성->학문) with Benjamini-Hochberg FDR correction.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

import saju_engine as se

DATA_DIR = Path("/Users/jpark/Documents/saju-study/data")
OUT_DIR = Path("/Users/jpark/Documents/saju-study/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def day_of_year(year: int, month: int, day: int) -> int:
    # Fast exact day-of-year (1..366)
    days_before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    leap = 1 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 0
    return days_before[month - 1] + day + (leap if month > 2 else 0)


def build_feature_table(
    df_people: pd.DataFrame,
    is_adb: bool,
    use_true_solar: bool = True,
    ja_mode: str = "classic",
    exclude_boundaries: bool = False,
) -> pd.DataFrame:
    rows = []
    # Top 15 countries -> integer bucket
    top_countries = set(df_people["country"].value_counts().head(15).index)
    country_to_id = {c: i + 1 for i, c in enumerate(sorted(top_countries))}

    for row in df_people.itertuples(index=False):
        if is_adb:
            c = se.compute_saju_from_jd(
                row.jd_ut, lon_deg=row.lon, gender=row.gender, has_time=True,
                use_true_solar=use_true_solar, ja_mode=ja_mode, lat_deg=row.lat,
            )
            if exclude_boundaries:
                if c.min_to_nearest_jieqi < 30.0:
                    continue
                if c.min_to_midnight_or_23h is not None and c.min_to_midnight_or_23h < 20.0:
                    continue
        else:
            jd_noon = se.gregorian_to_jd_ut(int(row.birth_year), int(row.birth_month), int(row.birth_day), 12.0)
            c = se.compute_saju_from_jd(jd_noon, lon_deg=0.0, gender=row.gender, has_time=False, use_true_solar=False)

        nf = se.extract_natal_features(c)
        doy = day_of_year(int(row.birth_year), int(row.birth_month), int(row.birth_day))
        ang = 2.0 * math.pi * doy / 365.25
        base = {
            "person_id": row.person_id,
            "split": row.split,
            "ctrl_birth_year": float(row.birth_year),
            "ctrl_sin1": math.sin(ang),
            "ctrl_cos1": math.cos(ang),
            "ctrl_sin2": math.sin(2.0 * ang),
            "ctrl_cos2": math.cos(2.0 * ang),
            "ctrl_gender": 1.0 if row.gender == "M" else 0.0,
            "ctrl_country": float(country_to_id.get(row.country, 0)),
        }
        rows.append({**base, **nf})

    df_feat = pd.DataFrame(rows)
    return df_people.merge(df_feat, on=["person_id", "split"], how="inner")


def paired_bootstrap_delta_auc(y_true: np.ndarray, p_base: np.ndarray, p_full: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float, float]:
    """Return (delta_auc, ci95_lo, ci95_hi, two_sided_p) via paired bootstrap on test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs_delta = roc_auc_score(y_true, p_full) - roc_auc_score(y_true, p_base)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            deltas[b] = 0.0
            continue
        deltas[b] = roc_auc_score(yt, p_full[idx]) - roc_auc_score(yt, p_base[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided p-value
    p_pos = np.mean(deltas <= 0.0)
    p_neg = np.mean(deltas >= 0.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return float(obs_delta), float(lo), float(hi), p_two


def eval_binary_target(
    df: pd.DataFrame,
    cohort_name: str,
    target_name: str,
    y_col: str,
    has_hour: bool,
) -> Dict:
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    y_tr = tr[y_col].values.astype(int)
    y_te = te[y_col].values.astype(int)

    ctrl_cols = ["ctrl_birth_year", "ctrl_sin1", "ctrl_cos1", "ctrl_sin2", "ctrl_cos2", "ctrl_gender", "ctrl_country"]
    ortho_raw = ["d_stem", "d_branch", "d_pillar60"] + (["h_stem", "h_branch", "h_pillar60"] if has_hour else [])
    ortho_derived = [
        "dm_strength", "is_singang", "yongsin_elem", "gyeokguk_tg", "stage12_day",
        "natal_branch_clash", "natal_branch_combine", "natal_branch_punish", "natal_gwimun",
        "natal_day_branch_clash", "has_dohwa", "has_yeokma", "has_hwagae", "has_cheoneul",
        "has_yangin", "is_gwoegang", "is_baekho", "has_gongmang", "yang_ratio", "elem_entropy",
    ] + [f"tg_{i}" for i in range(10)] + [f"tgg_{i}" for i in range(5)]
    SAJU_PREFIXES = (
        "y_", "m_", "d_", "h_", "elem_", "tg_", "tgg_", "dm_", "yongsin",
        "johu", "gyeokguk", "stage12", "natal_", "yang_ratio",
    )
    SAJU_EXACT = {
        "is_singang", "is_winter_birth", "is_summer_birth", "is_gwoegang", "is_baekho",
        "has_dohwa", "has_yeokma", "has_hwagae", "has_cheoneul", "has_yangin", "has_gongmang",
    }
    all_saju_cols = [c for c in df.columns if c.startswith(SAJU_PREFIXES) or c in SAJU_EXACT]

    def fit_pred(cols: List[str]) -> np.ndarray:
        model = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=35,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        model.fit(tr[cols], y_tr)
        return model.predict_proba(te[cols])[:, 1]

    p_base = fit_pred(ctrl_cols)
    p_ortho = fit_pred(ctrl_cols + ortho_raw + ortho_derived)
    p_full = fit_pred(ctrl_cols + all_saju_cols)
    p_pure_dh = fit_pred(ortho_raw)

    auc_base = float(roc_auc_score(y_te, p_base))
    auc_ortho = float(roc_auc_score(y_te, p_ortho))
    auc_full = float(roc_auc_score(y_te, p_full))
    auc_pure_dh = float(roc_auc_score(y_te, p_pure_dh))

    d_full, lo_full, hi_full, p_val_full = paired_bootstrap_delta_auc(y_te, p_base, p_full)
    d_ortho, lo_ortho, hi_ortho, p_val_ortho = paired_bootstrap_delta_auc(y_te, p_base, p_ortho)
    # Bootstrap pure Day+Hour vs 0.500
    rng = np.random.default_rng(42)
    dh_boots = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_te), size=len(y_te))
        if y_te[idx].min() < y_te[idx].max():
            dh_boots.append(roc_auc_score(y_te[idx], p_pure_dh[idx]))
    dh_arr = np.array(dh_boots)
    p_dh = float(min(1.0, 2.0 * min(np.mean(dh_arr <= 0.5), np.mean(dh_arr >= 0.5))))

    return {
        "cohort": cohort_name,
        "target": target_name,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "pos_test": int(y_te.sum()),
        "auc_baseline": round(auc_base, 4),
        "auc_base_plus_ortho": round(auc_ortho, 4),
        "delta_ortho": round(d_ortho, 4),
        "p_delta_ortho": round(p_val_ortho, 4),
        "auc_base_plus_full": round(auc_full, 4),
        "delta_full": round(d_full, 4),
        "ci95_delta_full": f"[{lo_full:+.4f}, {hi_full:+.4f}]",
        "p_delta_full": round(p_val_full, 4),
        "auc_pure_day_hour": round(auc_pure_dh, 4),
        "p_pure_day_hour": round(p_dh, 4),
    }


def eval_lifespan_target(df: pd.DataFrame, cohort_name: str, max_birth_year: int, has_hour: bool) -> Dict:
    sub = df[(df["birth_year"] <= max_birth_year) & df["lifespan"].notna()].copy()
    tr = sub[sub["split"] == "train"]
    te = sub[sub["split"] == "test"]
    y_tr = tr["lifespan"].values.astype(float)
    y_te = te["lifespan"].values.astype(float)

    ctrl_cols = ["ctrl_birth_year", "ctrl_sin1", "ctrl_cos1", "ctrl_sin2", "ctrl_cos2", "ctrl_gender", "ctrl_country"]
    ortho_raw = ["d_stem", "d_branch", "d_pillar60"] + (["h_stem", "h_branch", "h_pillar60"] if has_hour else [])
    SAJU_PREFIXES = (
        "y_", "m_", "d_", "h_", "elem_", "tg_", "tgg_", "dm_", "yongsin",
        "johu", "gyeokguk", "stage12", "natal_", "yang_ratio",
    )
    SAJU_EXACT = {
        "is_singang", "is_winter_birth", "is_summer_birth", "is_gwoegang", "is_baekho",
        "has_dohwa", "has_yeokma", "has_hwagae", "has_cheoneul", "has_yangin", "has_gongmang",
    }
    all_saju_cols = [c for c in sub.columns if c.startswith(SAJU_PREFIXES) or c in SAJU_EXACT]

    def fit_reg(cols: List[str]) -> np.ndarray:
        m = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=35,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        m.fit(tr[cols], y_tr)
        return m.predict(te[cols])

    p_base = fit_reg(ctrl_cols)
    p_full = fit_reg(ctrl_cols + all_saju_cols)
    p_dh = fit_reg(ortho_raw)

    r2_base = float(r2_score(y_te, p_base))
    r2_full = float(r2_score(y_te, p_full))
    r2_dh = float(r2_score(y_te, p_dh))
    mae_base = float(np.mean(np.abs(y_te - p_base)))
    mae_full = float(np.mean(np.abs(y_te - p_full)))

    # Paired t-test on squared errors
    se_diff = (y_te - p_base) ** 2 - (y_te - p_full) ** 2
    _, p_mse = stats.ttest_1samp(se_diff, 0.0)

    return {
        "cohort": cohort_name,
        "target": f"lifespan_born<={max_birth_year}",
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "r2_baseline": round(r2_base, 4),
        "r2_base_plus_full": round(r2_full, 4),
        "delta_r2": round(r2_full - r2_base, 4),
        "mae_baseline_yrs": round(mae_base, 2),
        "mae_full_yrs": round(mae_full, 2),
        "p_mse_improve": round(float(p_mse), 4),
        "r2_pure_day_hour": round(r2_dh, 4),
    }


def run_classical_trait_tests(df: pd.DataFrame, cohort_name: str, specs: List[Tuple[str, str, str]]) -> pd.DataFrame:
    """
    Covariate-adjusted logistic regression for pre-registered classical Saju trait rules:
    logit(P(target=1)) = b0 + b1 * saju_feature + controls(birth_year, sin1, cos1, sin2, cos2, gender)
    Evaluated on full sample AND locked 50% test set.
    """
    ctrl_cols = ["ctrl_birth_year", "ctrl_sin1", "ctrl_cos1", "ctrl_sin2", "ctrl_cos2", "ctrl_gender"]
    out = []
    for target_col, feat_col, desc in specs:
        if target_col not in df.columns or feat_col not in df.columns:
            continue
        sub = df[[target_col, feat_col, "split"] + ctrl_cols].dropna()
        if len(sub) < 100 or sub[target_col].sum() < 30:
            continue

        # Standardize continuous features so odds ratios are comparable; keep binary 0/1 as-is
        x_vals = sub[feat_col].values.astype(float)
        is_bin = set(np.unique(x_vals)).issubset({0.0, 1.0})

        def fit_logit(dsub: pd.DataFrame) -> Tuple[float, float, float]:
            X = dsub[[feat_col] + ctrl_cols].copy()
            if not is_bin:
                X[feat_col] = (X[feat_col] - X[feat_col].mean()) / (X[feat_col].std() + 1e-9)
            X["ctrl_birth_year"] = (X["ctrl_birth_year"] - X["ctrl_birth_year"].mean()) / (X["ctrl_birth_year"].std() + 1e-9)
            X = sm.add_constant(X)
            y = dsub[target_col].values.astype(float)
            try:
                res = sm.Logit(y, X).fit(disp=False, maxiter=50)
                coef = float(res.params[feat_col])
                pval = float(res.pvalues[feat_col])
                return coef, math.exp(coef), pval
            except Exception:
                return 0.0, 1.0, 1.0

        coef_all, or_all, p_all = fit_logit(sub)
        coef_te, or_te, p_te = fit_logit(sub[sub["split"] == "test"])

        out.append({
            "cohort": cohort_name,
            "target": target_col,
            "feature": feat_col,
            "description": desc,
            "n_total": int(len(sub)),
            "n_pos": int(sub[target_col].sum()),
            "odds_ratio": round(or_all, 4),
            "p_two_sided": p_all,
            "test_or": round(or_te, 4),
            "test_p": p_te,
        })

    df_out = pd.DataFrame(out)
    if len(df_out) > 0:
        _, q_all, _, _ = multipletests(df_out["p_two_sided"].values, method="fdr_bh")
        df_out["fdr_q"] = q_all
        _, q_te, _, _ = multipletests(df_out["test_p"].values, method="fdr_bh")
        df_out["test_fdr_q"] = q_te
    return df_out


def main():
    ml_results = []
    life_results = []
    trait_results = []

    # 1. Cohort A: Astro-Databank Full 8-Pillar
    print("=== Design 2: Cohort A (Astro-Databank Rodden AA/A — Full 8-Pillar) ===")
    adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    df_adb = build_feature_table(adb_p, is_adb=True, use_true_solar=True, ja_mode="classic")
    print(f"Built 8-pillar feature table: N = {len(df_adb)}")

    adb_targets = [
        ("Entertainment", "voc_entertainment"),
        ("Music", "voc_music"),
        ("Writers", "voc_writers"),
        ("Politics", "voc_politics"),
        ("Sports", "voc_sports"),
        ("Business", "voc_business"),
        ("Military", "voc_military"),
        ("Science/Med/Edu", "voc_science_med"),
        ("Art", "voc_art"),
        ("Criminal", "voc_criminal"),
        ("Ever Divorced", "ever_divorced"),
        ("Psych Diagnosis", "has_psych_diag"),
    ]
    for label, col in adb_targets:
        res = eval_binary_target(df_adb, "ADB_8Pillar", label, col, has_hour=True)
        ml_results.append(res)

    life_results.append(eval_lifespan_target(df_adb, "ADB_8Pillar", max_birth_year=1925, has_hour=True))

    adb_trait_specs = [
        ("voc_entertainment", "has_dohwa", "Dohwa (도화살) -> Entertainment"),
        ("voc_music", "has_dohwa", "Dohwa (도화살) -> Music"),
        ("voc_entertainment", "tgg_1", "Siksang/Output (식상) -> Entertainment"),
        ("voc_writers", "tgg_1", "Siksang/Output (식상) -> Writers"),
        ("voc_writers", "tgg_4", "Inseong/Resource (인성) -> Writers"),
        ("voc_art", "has_hwagae", "Hwagae (화개살) -> Art"),
        ("voc_writers", "has_hwagae", "Hwagae (화개살) -> Writers"),
        ("voc_music", "has_hwagae", "Hwagae (화개살) -> Music"),
        ("voc_sports", "has_yeokma", "Yeokma (역마살) -> Sports"),
        ("voc_sports", "has_yangin", "Yangin (양인살) -> Sports"),
        ("voc_sports", "tgg_0", "Bigeop/Self (비겁) -> Sports"),
        ("voc_politics", "tgg_3", "Gwanseong/Authority (관성) -> Politics"),
        ("voc_military", "tgg_3", "Gwanseong/Authority (관성) -> Military"),
        ("voc_military", "has_yangin", "Yangin (양인살) -> Military"),
        ("voc_military", "is_gwoegang", "Gwoegang (괴강살) -> Military"),
        ("voc_military", "is_baekho", "Baekho (백호대살) -> Military"),
        ("voc_business", "tgg_2", "Jaeseong/Wealth (재성) -> Business"),
        ("voc_science_med", "tgg_4", "Inseong/Resource (인성) -> Science/Med/Edu"),
        ("voc_criminal", "has_yangin", "Yangin (양인살) -> Criminal"),
        ("voc_criminal", "natal_branch_punish", "Natal Punishment (원국 형살) -> Criminal"),
        ("ever_divorced", "natal_day_branch_clash", "Natal Day-Branch Clash (원국 일지충) -> Divorce"),
        ("ever_divorced", "natal_branch_clash", "Natal Branch Clash count -> Divorce"),
        ("ever_divorced", "tgg_1", "Siksang/Output (식상) -> Divorce"),
        ("has_psych_diag", "natal_gwimun", "Gwimun (귀문관살) -> Psych Diagnosis"),
        ("has_psych_diag", "elem_missing_cnt", "Missing Elements count -> Psych Diagnosis"),
    ]
    trait_results.append(run_classical_trait_tests(df_adb, "ADB_8Pillar", adb_trait_specs))

    # 2. Cohort B: Wikidata Large-N 6-Pillar (use birth-year-balanced occupation cohort if present!)
    wd_p_path = DATA_DIR / "wd_people.parquet"
    wd_bal_path = DATA_DIR / "wd_occ_balanced.parquet"
    if wd_p_path.exists():
        print("\n=== Design 2: Cohort B (Wikidata Public Figures — Large-N 6-Pillar) ===")
        wd_p = pd.read_parquet(wd_p_path)
        if wd_bal_path.exists():
            wd_occ = pd.read_parquet(wd_bal_path)
            print(f"Using birth-year-balanced Wikidata occupation cohort: N = {len(wd_occ)}")
        else:
            wd_occ = wd_p[wd_p["occ_group"] != "other"].copy()
        if len(wd_occ) >= 1000:
            df_wd = build_feature_table(wd_occ, is_adb=False)
            print(f"Built Wikidata 6-pillar occupation table: N = {len(df_wd)}")
            for occ in ["athlete", "politician", "scientist", "actor", "writer", "composer_musician"]:
                col = f"is_occ_{occ}"
                df_wd[col] = (df_wd["occ_group"] == occ).astype(int)
                if df_wd[col].sum() >= 200:
                    ml_results.append(eval_binary_target(df_wd, "Wikidata_6Pillar", f"Occ: {occ}", col, has_hour=False))

            wd_trait_specs = [
                ("is_occ_actor", "has_dohwa", "Dohwa (도화살) -> Actor"),
                ("is_occ_actor", "tgg_1", "Siksang (식상) -> Actor"),
                ("is_occ_composer_musician", "has_hwagae", "Hwagae (화개살) -> Composer/Musician"),
                ("is_occ_writer", "has_hwagae", "Hwagae (화개살) -> Writer"),
                ("is_occ_writer", "tgg_4", "Inseong (인성) -> Writer"),
                ("is_occ_athlete", "has_yeokma", "Yeokma (역마살) -> Athlete"),
                ("is_occ_athlete", "has_yangin", "Yangin (양인살) -> Athlete"),
                ("is_occ_athlete", "tgg_0", "Bigeop (비겁) -> Athlete"),
                ("is_occ_politician", "tgg_3", "Gwanseong (관성) -> Politician"),
                ("is_occ_scientist", "tgg_4", "Inseong (인성) -> Scientist"),
            ]
            trait_results.append(run_classical_trait_tests(df_wd, "Wikidata_6Pillar", wd_trait_specs))

        # Lifespan on ALL Wikidata people born <= 1925
        wd_life = wd_p[(wd_p["birth_year"] <= 1925) & wd_p["lifespan"].notna()].copy()
        if len(wd_life) >= 500:
            df_wd_l = build_feature_table(wd_life, is_adb=False)
            life_results.append(eval_lifespan_target(df_wd_l, "Wikidata_6Pillar", max_birth_year=1925, has_hour=False))

    df_ml = pd.DataFrame(ml_results)
    df_life = pd.DataFrame(life_results)
    df_traits = pd.concat(trait_results, ignore_index=True)

    df_ml.to_csv(OUT_DIR / "design2_ml_ceiling.csv", index=False)
    df_life.to_csv(OUT_DIR / "design2_lifespan.csv", index=False)
    df_traits.to_csv(OUT_DIR / "design2_classical_traits.csv", index=False)

    print("\n=== Design 2a: Model-Free ML Ceiling (Locked 50% Test Set) ===")
    print(df_ml.to_string(index=False))
    print("\n=== Design 2a: Lifespan Regression (Uncensored Cohort) ===")
    print(df_life.to_string(index=False))
    print("\n=== Design 2b: Covariate-Adjusted Classical Saju Trait Tests (Top 15 by p-value) ===")
    print(df_traits.sort_values("p_two_sided").head(15)[
        ["cohort", "target", "feature", "n_pos", "odds_ratio", "p_two_sided", "fdr_q", "test_or", "test_p"]
    ].to_string(index=False))
    sig = df_traits[df_traits["fdr_q"] < 0.05]
    print(f"\nTotal classical trait tests surviving FDR q < 0.05: {len(sig)} / {len(df_traits)}")


if __name__ == "__main__":
    main()
