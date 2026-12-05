"""
Design 1: Within-Person Event Timing Study (대운 · 세운 · 충/형 · 삼재 · 용신).

Methodology:
- Exact within-person case-crossover design: each event's Saju solar year (cut at 입춘 Feb 4)
  is compared against the SAME person's own 11 non-event control years forming a complete
  12-year Earthly Branch cycle (so every branch appears once, controlling for natal chart,
  birth year, season, country, sex, and notoriety automatically).
- Pre-registered classical hypotheses tested with paired within-person effect size (Δ = event - control),
  exact permutation/t-test p-values, and Benjamini-Hochberg FDR correction.
- Hypothesis-free ML upper bound: LightGBM trained on 50% `train` split using ONLY relative
  Saju timing interactions (zero age/calendar-year leakage), evaluated by within-person AUC
  on the locked 50% `test` split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

import saju_engine as se

from paths import DATA_DIR, adb_available
from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Pre-registered (event_type, feature, expected_direction) hypotheses
PREREG_HYPOTHESES = [
    # Marriage
    ("marriage", "se_spouse_star", +1, "Spouse star year (남:재성, 여:관성)"),
    ("marriage", "se_spouse_star_exact", +1, "Exact spouse star (남:정재, 여:정관)"),
    ("marriage", "se_combine_day_branch", +1, "Day Branch 6-Combine (일지합/배우자궁합)"),
    ("marriage", "se_stem_combine_dm", +1, "Day Master Stem Combine (일간 천간합)"),
    ("marriage", "se_clash_day_branch", +1, "Day Branch Clash (배우자궁 동함/충)"),
    ("marriage", "se_dohwa", +1, "Peach Blossom year (도화운)"),
    ("marriage", "se_favorable_eokbu", +1, "Favorable Eokbu luck (억부 용신운)"),
    # Divorce
    ("divorce", "se_clash_day_branch", +1, "Day Branch Clash (일지충/배우자궁충)"),
    ("divorce", "se_punish_day", +1, "Day Branch Punishment (일지형)"),
    ("divorce", "se_cheonguk_jichung_day", +1, "Day Pillar Stem+Branch Clash (일주 천극지충)"),
    ("divorce", "se_sanggwan", +1, "Hurting Officer year (상관운)"),
    ("divorce", "se_geopjae", +1, "Rob Wealth year (겁재운)"),
    ("divorce", "se_samjae", +1, "Samjae 3-yr calamity (삼재)"),
    ("divorce", "dae_clash_day", +1, "Daewun clashes Day Branch (대운 일지충)"),
    # Death (All)
    ("death_all", "se_cheonguk_jichung_any", +1, "Stem+Branch Clash any pillar (천극지충)"),
    ("death_all", "se_cheonguk_jichung_day", +1, "Day Pillar Stem+Branch Clash (일주 천극지충)"),
    ("death_all", "se_clash_day_branch", +1, "Day Branch Clash (일지충)"),
    ("death_all", "se_clash_any", +1, "Any Natal Branch Clash (원국충)"),
    ("death_all", "se_punish_any", +1, "Natal Branch Punishment (형살)"),
    ("death_all", "se_samjae", +1, "Samjae (삼재)"),
    ("death_all", "se_gongmang", +1, "Gongmang year (공망년)"),
    ("death_all", "se_stage12_bad", +1, "12-Stage Weak (병·사·묘·절)"),
    ("death_all", "se_favorable_eokbu", -1, "Favorable Eokbu (억부 용신운, expect lower)"),
    ("death_all", "dae_clash_se", +1, "Daewun-Seun Clash (대운-세운 충)"),
    ("death_all", "dae_cheonguk_se", +1, "Daewun-Seun Cheonguk-Jichung (대운-세운 천극지충)"),
    ("death_all", "dae_transition_year", +1, "Daewun Transition ±1yr (대운 교체기)"),
    # Sudden Death (Accident / Homicide / Suicide / Heart Attack)
    ("death_sudden", "se_cheonguk_jichung_any", +1, "Stem+Branch Clash any pillar (천극지충)"),
    ("death_sudden", "se_clash_day_branch", +1, "Day Branch Clash (일지충)"),
    ("death_sudden", "se_clash_any", +1, "Any Natal Branch Clash (원국충)"),
    ("death_sudden", "se_punish_any", +1, "Natal Branch Punishment (형살)"),
    ("death_sudden", "se_chilsal", +1, "Seven Killings year (편관/칠살운)"),
    ("death_sudden", "se_samjae", +1, "Samjae (삼재)"),
    ("death_sudden", "se_favorable_eokbu", -1, "Favorable Eokbu (억부 용신운, expect lower)"),
    ("death_sudden", "dae_clash_se", +1, "Daewun-Seun Clash (대운-세운 충)"),
    ("death_sudden", "dae_transition_year", +1, "Daewun Transition ±1yr (대운 교체기)"),
    # Career Peak / Major Awards
    ("career_peak", "se_favorable_eokbu", +1, "Favorable Eokbu (억부 용신운)"),
    ("career_peak", "se_yongsin_year", +1, "Yongsin Element year (용신 오행년)"),
    ("career_peak", "se_favorable_johu", +1, "Favorable Johu climate (조후운)"),
    ("career_peak", "se_officer_star", +1, "Officer/Honor star (관성운)"),
    ("career_peak", "se_wealth_star", +1, "Wealth star (재성운)"),
    ("career_peak", "se_cheoneul", +1, "Heavenly Nobleman (천을귀인운)"),
    ("career_peak", "se_stage12_good", +1, "12-Stage Strong (장생·관대·건록·제왕)"),
    ("career_peak", "dae_favorable_eokbu", +1, "Favorable Daewun (대운 용신운)"),
    # Career Shift / New Job / Release
    ("career_shift", "se_yeokma", +1, "Post Horse / Movement year (역마운)"),
    ("career_shift", "se_clash_month_branch", +1, "Month/Career Palace Clash (월지충)"),
    ("career_shift", "dae_transition_year", +1, "Daewun Transition ±1yr (대운 교체기)"),
    # Crisis / Loss (family death, criminal trial)
    ("crisis_loss", "se_samjae", +1, "Samjae (삼재)"),
    ("crisis_loss", "se_clash_any", +1, "Any Natal Branch Clash (원국충)"),
    ("crisis_loss", "se_punish_any", +1, "Natal Branch Punishment (형살)"),
    ("crisis_loss", "se_cheonguk_jichung_any", +1, "Stem+Branch Clash (천극지충)"),
    ("crisis_loss", "se_favorable_eokbu", -1, "Favorable Eokbu (억부 용신운, expect lower)"),
]


def event_solar_year(year: int, month: int, day: int) -> int:
    """Convert Gregorian event date to Saju solar year (cut at 입춘 ~ Feb 4)."""
    if month == 1 or (month == 2 and day < 4):
        return year - 1
    return year


def build_charts_adb(
    df_people: pd.DataFrame,
    use_true_solar: bool = True,
    ja_mode: str = "classic",
    southern_flip: bool = False,
    exclude_boundaries: bool = False,
) -> Tuple[Dict[str, se.SajuChart], Dict[str, Dict[str, float]]]:
    charts = {}
    natal_map = {}
    for row in df_people.itertuples(index=False):
        c = se.compute_saju_from_jd(
            row.jd_ut, lon_deg=row.lon, gender=row.gender, has_time=True,
            use_true_solar=use_true_solar, ja_mode=ja_mode,
            southern_hemisphere_flip=southern_flip, lat_deg=row.lat,
        )
        if exclude_boundaries:
            if c.min_to_nearest_jieqi < 30.0:
                continue
            if c.min_to_midnight_or_23h is not None and c.min_to_midnight_or_23h < 20.0:
                continue
        charts[row.person_id] = c
        natal_map[row.person_id] = se.extract_natal_features(c)
    return charts, natal_map


def build_charts_wd(df_people: pd.DataFrame, exclude_boundaries: bool = False) -> Tuple[Dict[str, se.SajuChart], Dict[str, Dict[str, float]]]:
    charts = {}
    natal_map = {}
    for row in df_people.itertuples(index=False):
        jd_noon = se.gregorian_to_jd_ut(int(row.birth_year), int(row.birth_month), int(row.birth_day), 12.0)
        c = se.compute_saju_from_jd(jd_noon, lon_deg=0.0, gender=row.gender, has_time=False, use_true_solar=False)
        if exclude_boundaries and c.min_to_nearest_jieqi < 720.0:  # within 12h of solar term (date-only ambiguity)
            continue
        charts[row.person_id] = c
        natal_map[row.person_id] = se.extract_natal_features(c)
    return charts, natal_map


def control_years_for_event(
    saju_ev_year: int,
    event_type: str,
    birth_year: int,
    death_year: Optional[float],
    other_ev_years: set,
) -> List[int]:
    """
    Construct a 12-year exact Earthly Branch cycle control set for the same person.
    - For death events: the 11 immediately preceding years [ev-11 .. ev-1] (complete 12-yr cycle).
    - For non-death events: centered 12-year window [ev-6 .. ev+5] clipped to alive/adult life,
      shifted to preserve 11 control years whenever possible, excluding any other event year of same type.
    """
    if event_type in ("death_all", "death_sudden"):
        cand = [y for y in range(saju_ev_year - 11, saju_ev_year) if y >= birth_year + 1]
    else:
        max_yr = int(death_year) if (death_year is not None and not np.isnan(death_year)) else 2024
        min_yr = birth_year + 15
        lo = saju_ev_year - 6
        hi = saju_ev_year + 5
        if hi > max_yr:
            shift = hi - max_yr
            lo -= shift
            hi -= shift
        if lo < min_yr:
            shift = min_yr - lo
            lo += shift
            hi = min(max_yr, hi + shift)
        cand = [y for y in range(lo, hi + 1) if y != saju_ev_year and min_yr <= y <= max_yr and y not in other_ev_years]
    return cand


def run_timing_cohort(
    cohort_name: str,
    df_events: pd.DataFrame,
    charts: Dict[str, se.SajuChart],
    natal_map: Dict[str, Dict[str, float]],
    has_daeun: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run:
    1. Pre-registered within-person paired hypothesis tests (full cohort + train/test breakdown).
    2. Hypothesis-free ML timing upper bound (train on 50% train, evaluate within-person AUC on 50% test).
    """
    # Group event years per (person, event_type) to avoid contaminating controls with repeat events
    person_ev_years: Dict[Tuple[str, str], set] = {}
    for row in df_events.itertuples(index=False):
        sy = event_solar_year(int(row.event_year), int(row.event_month), int(row.event_day))
        person_ev_years.setdefault((row.person_id, row.event_type), set()).add(sy)

    # Collect per-event paired delta records AND ML panel rows
    event_deltas: Dict[str, List[Dict]] = {}
    ml_rows_by_type: Dict[str, List[Dict]] = {}

    for row in df_events.itertuples(index=False):
        pid = row.person_id
        if pid not in charts:
            continue
        et = row.event_type
        sy = event_solar_year(int(row.event_year), int(row.event_month), int(row.event_day))
        ctrl_yrs = control_years_for_event(sy, et, int(row.birth_year), row.death_year, person_ev_years[(pid, et)])
        if len(ctrl_yrs) < 6:
            continue

        chart = charts[pid]
        nf = natal_map[pid]
        ev_age = float(row.age_at_event) if has_daeun else None
        ev_f = se.extract_year_timing_features(chart, nf, sy, age_at_event=ev_age)

        ctrl_fs = []
        for cy in ctrl_yrs:
            c_age = (ev_age + (cy - sy)) if ev_age is not None else None
            ctrl_fs.append(se.extract_year_timing_features(chart, nf, cy, age_at_event=c_age))

        # Paired delta for every numeric feature
        delta_rec = {"person_id": pid, "split": row.split, "event_year": sy}
        for k, v in ev_f.items():
            c_mean = float(np.mean([cf[k] for cf in ctrl_fs]))
            delta_rec[f"ev_{k}"] = float(v)
            delta_rec[f"ctrl_{k}"] = c_mean
            delta_rec[f"d_{k}"] = float(v) - c_mean
        event_deltas.setdefault(et, []).append(delta_rec)

        # ML panel: 1 positive (event year) + all matched control years (strictly NO age/year features!)
        base_ml = {"person_id": pid, "split": row.split, "event_group_id": f"{pid}_{et}_{sy}"}
        ml_rows_by_type.setdefault(et, []).append({**base_ml, "y": 1, **ev_f})
        for cf in ctrl_fs:
            ml_rows_by_type[et].append({**base_ml, "y": 0, **cf})

    # 1. Evaluate pre-registered hypotheses
    hyp_results = []
    for et, feat, exp_dir, desc in PREREG_HYPOTHESES:
        if feat.startswith("dae_") and not has_daeun:
            continue
        recs = event_deltas.get(et, [])
        if len(recs) < 30:
            continue
        df_d = pd.DataFrame(recs)
        if f"d_{feat}" not in df_d.columns:
            continue

        # Aggregate to person level first (in case a person had 2 marriages/awards) so observations are strictly independent!
        per_person = df_d.groupby(["person_id", "split"], as_index=False)[[f"ev_{feat}", f"ctrl_{feat}", f"d_{feat}"]].mean()
        d_all = per_person[f"d_{feat}"].values
        ev_mean = float(per_person[f"ev_{feat}"].mean())
        ctrl_mean = float(per_person[f"ctrl_{feat}"].mean())
        mean_diff = float(d_all.mean())
        se_diff = float(d_all.std(ddof=1) / np.sqrt(len(d_all)))
        t_stat, p_two = stats.ttest_1samp(d_all, 0.0)
        if np.isnan(p_two):
            p_two = 1.0
            t_stat = 0.0

        # Check locked test split separately
        test_sub = per_person[per_person["split"] == "test"][f"d_{feat}"].values
        t_test, p_test = stats.ttest_1samp(test_sub, 0.0) if len(test_sub) >= 15 else (0.0, 1.0)
        if np.isnan(p_test):
            p_test = 1.0

        hyp_results.append({
            "cohort": cohort_name,
            "event_type": et,
            "feature": feat,
            "description": desc,
            "expected_dir": "+" if exp_dir > 0 else "-",
            "n_people": int(len(per_person)),
            "event_rate": round(ev_mean, 5),
            "control_rate": round(ctrl_mean, 5),
            "diff": round(mean_diff, 5),
            "ci95_lo": round(mean_diff - 1.96 * se_diff, 5),
            "ci95_hi": round(mean_diff + 1.96 * se_diff, 5),
            "t_stat": round(float(t_stat), 3),
            "p_two_sided": float(p_two),
            "test_n": int(len(test_sub)),
            "test_diff": round(float(test_sub.mean()), 5) if len(test_sub) else np.nan,
            "test_p": float(p_test),
        })

    df_hyp = pd.DataFrame(hyp_results)
    if len(df_hyp) > 0:
        _, q_vals, _, _ = multipletests(df_hyp["p_two_sided"].values, method="fdr_bh")
        df_hyp["fdr_q"] = q_vals
        _, q_test, _, _ = multipletests(df_hyp["test_p"].values, method="fdr_bh")
        df_hyp["test_fdr_q"] = q_test

    # 2. Hypothesis-free ML timing upper bound (LightGBM on ALL Saju timing features -> locked 50% test set)
    ml_summary = []
    leakage_rows = []
    for et, rows in ml_rows_by_type.items():
        df_m = pd.DataFrame(rows)
        train_df = df_m[df_m["split"] == "train"]
        test_df = df_m[df_m["split"] == "test"]
        n_test_ev = int((test_df["y"] == 1).sum())
        if n_test_ev < 40:
            continue

        # Strictly exclude absolute calendar-year stem/branch (se_stem, se_branch) AND pure age%12
        # (se_b_rel_y_b, se_clash_year_branch) so ML cannot exploit historical war spikes or age%12!
        drop_cols = {"person_id", "split", "event_group_id", "y", "se_stem", "se_branch", "se_b_rel_y_b", "se_clash_year_branch"}
        feat_cols = [c for c in df_m.columns if c not in drop_cols]
        X_tr, y_tr = train_df[feat_cols], train_df["y"].values
        X_te, y_te = test_df[feat_cols], test_df["y"].values

        model = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        model.fit(X_tr, y_tr)
        preds = model.predict_proba(X_te)[:, 1]
        overall_auc = float(roc_auc_score(y_te, preds))

        # Within-person ranking concordance (fraction of control years ranked strictly below actual event year)
        test_eval = test_df[["event_group_id", "y"]].copy()
        test_eval["pred"] = preds
        within_aucs = []
        for _, grp in test_eval.groupby("event_group_id"):
            pos = grp[grp["y"] == 1]["pred"].values
            neg = grp[grp["y"] == 0]["pred"].values
            if len(pos) == 1 and len(neg) >= 5:
                wins = (pos[0] > neg).sum() + 0.5 * (pos[0] == neg).sum()
                within_aucs.append(wins / len(neg))
        w_arr = np.array(within_aucs)
        w_mean = float(w_arr.mean())
        w_se = float(w_arr.std(ddof=1) / np.sqrt(len(w_arr)))
        _, w_p = stats.ttest_1samp(w_arr, 0.5)

        # Shuffled-Chart Negative Control: randomly permute natal charts across people while keeping
        # EXACT event years & control years! Any signal that persists on shuffled charts is a non-Saju
        # historical/calendar-year artifact (e.g. WWII 1942-1945 element skew).
        rng = np.random.default_rng(42)
        all_pids = list(charts.keys())
        shuf_pids = list(all_pids)
        rng.shuffle(shuf_pids)
        shuf_map = dict(zip(all_pids, shuf_pids))
        shuf_rows = []
        sub_ev = df_events[df_events["event_type"] == et]
        for r_ev in sub_ev.itertuples(index=False):
            if r_ev.person_id not in charts:
                continue
            spid = shuf_map[r_ev.person_id]
            sy = event_solar_year(int(r_ev.event_year), int(r_ev.event_month), int(r_ev.event_day))
            ctrl_yrs = control_years_for_event(sy, et, int(r_ev.birth_year), r_ev.death_year, person_ev_years[(r_ev.person_id, et)])
            if len(ctrl_yrs) < 6:
                continue
            sc, snf = charts[spid], natal_map[spid]
            ev_age = float(r_ev.age_at_event) if has_daeun else None
            gid = f"{r_ev.person_id}_{et}_{sy}"
            shuf_rows.append({"split": r_ev.split, "event_group_id": gid, "y": 1, **se.extract_year_timing_features(sc, snf, sy, age_at_event=ev_age)})
            for cy in ctrl_yrs:
                c_age = (ev_age + (cy - sy)) if ev_age is not None else None
                shuf_rows.append({"split": r_ev.split, "event_group_id": gid, "y": 0, **se.extract_year_timing_features(sc, snf, cy, age_at_event=c_age)})
        df_sh = pd.DataFrame(shuf_rows)
        tr_s, te_s = df_sh[df_sh["split"] == "train"], df_sh[df_sh["split"] == "test"]
        m_s = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        m_s.fit(tr_s[feat_cols], tr_s["y"].values)
        p_s = m_s.predict_proba(te_s[feat_cols])[:, 1]
        te_s_eval = te_s[["event_group_id", "y"]].copy()
        te_s_eval["pred"] = p_s
        shuf_w = []
        for _, grp in te_s_eval.groupby("event_group_id"):
            pos = grp[grp["y"] == 1]["pred"].values
            neg = grp[grp["y"] == 0]["pred"].values
            if len(pos) == 1 and len(neg) >= 5:
                wins = (pos[0] > neg).sum() + 0.5 * (pos[0] == neg).sum()
                shuf_w.append(wins / len(neg))
        shuf_mean = float(np.mean(shuf_w))
        diff_vs_shuf = w_mean - shuf_mean
        # Paired comparison on matched event groups
        _, p_vs_shuf = stats.ttest_ind(w_arr, np.array(shuf_w), equal_var=False)

        ml_summary.append({
            "cohort": cohort_name,
            "event_type": et,
            "train_events": int((train_df["y"] == 1).sum()),
            "test_events": n_test_ev,
            "test_within_auc_real": round(w_mean, 4),
            "test_within_auc_shuffled": round(shuf_mean, 4),
            "delta_real_minus_shuf": round(diff_vs_shuf, 4),
            "p_real_vs_shuf": round(float(p_vs_shuf), 4),
        })

        if cohort_name == "Wikidata_6Pillar":
            leakage_rows.append({
                "cohort": cohort_name, "event_type": et, "model": "main_no_calendar",
                "test_within_auc_real": w_mean, "test_within_auc_shuffled": shuf_mean,
                "delta": diff_vs_shuf, "p_real_vs_shuf": float(p_vs_shuf),
                "p_real_vs_chance": float(w_p),
            })
            calendar_cols = ["se_stem", "se_branch", "se_b_rel_y_b", "se_clash_year_branch"]
            leaky_cols = feat_cols + calendar_cols
            rankings = []
            for train_panel, test_panel in [(train_df, test_df), (tr_s, te_s)]:
                leaky_model = lgb.LGBMClassifier(
                    n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                    subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
                )
                leaky_model.fit(train_panel[leaky_cols], train_panel["y"].values)
                evaluation = test_panel[["event_group_id", "y"]].copy()
                evaluation["pred"] = leaky_model.predict_proba(test_panel[leaky_cols])[:, 1]
                concordance = []
                for _, group in evaluation.groupby("event_group_id"):
                    positive = group.loc[group.y == 1, "pred"].values
                    negative = group.loc[group.y == 0, "pred"].values
                    if len(positive) == 1 and len(negative) >= 5:
                        concordance.append(((positive[0] > negative).sum() + 0.5 * (positive[0] == negative).sum()) / len(negative))
                rankings.append(np.asarray(concordance))
            real_leaky, shuffled_leaky = rankings
            leakage_rows.append({
                "cohort": cohort_name, "event_type": et, "model": "leaky_with_calendar",
                "test_within_auc_real": float(real_leaky.mean()),
                "test_within_auc_shuffled": float(shuffled_leaky.mean()),
                "delta": float(real_leaky.mean() - shuffled_leaky.mean()),
                "p_real_vs_shuf": float(stats.ttest_ind(real_leaky, shuffled_leaky, equal_var=False).pvalue),
                "p_real_vs_chance": float(stats.ttest_1samp(real_leaky, 0.5).pvalue),
            })
    if leakage_rows:
        leakage = pd.DataFrame(leakage_rows)
        leakage.to_csv(OUT_DIR / "design1_calendar_leakage.csv", index=False)
        print("Calendar-leakage demonstration (locked test split, unchanged model settings):")
        print(leakage.to_string(index=False))
    return df_hyp, pd.DataFrame(ml_summary)


def main():
    all_hyp = []
    all_ml = []

    # Cohort A: Astro-Databank Full 8-Pillar (Primary: True Solar + Classic)
    if adb_available("adb_people.parquet", "adb_events.parquet"):
        print("=== Design 1: Cohort A (Astro-Databank Rodden AA/A — Full 8-Pillar + Daewun) ===")
        adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
        adb_e = pd.read_parquet(DATA_DIR / "adb_events.parquet")
        charts_adb, natal_adb = build_charts_adb(adb_p, use_true_solar=True, ja_mode="classic")
        hyp_a, ml_a = run_timing_cohort("ADB_8Pillar_Primary", adb_e, charts_adb, natal_adb, has_daeun=True)
        all_hyp.append(hyp_a)
        all_ml.append(ml_a)
        print("\n[ADB] ML Within-Person Timing Upper Bound (Locked Test Set):")
        print(ml_a.to_string(index=False))

        # Sensitivity check on ADB: strict AA only + exclude ±30m solar-term & ±20m ja boundaries + 야자시
        adb_aa = adb_p[adb_p["rodden"] == "AA"]
        charts_aa, natal_aa = build_charts_adb(adb_aa, use_true_solar=True, ja_mode="midnight", exclude_boundaries=True)
        hyp_aa, ml_aa = run_timing_cohort("ADB_AA_Strict_Yajasi", adb_e[adb_e["rodden"] == "AA"], charts_aa, natal_aa, has_daeun=True)
        all_hyp.append(hyp_aa)
        all_ml.append(ml_aa)

    # Cohort B: Wikidata Large-N 6-Pillar Replication
    wd_p_path = DATA_DIR / "wd_people.parquet"
    wd_e_path = DATA_DIR / "wd_events.parquet"
    if wd_p_path.exists() and wd_e_path.exists():
        print("\n=== Design 1: Cohort B (Wikidata Public Figures — High-Power 6-Pillar) ===")
        wd_p = pd.read_parquet(wd_p_path)
        wd_e = pd.read_parquet(wd_e_path)
        if len(wd_e) > 0:
            charts_wd, natal_wd = build_charts_wd(wd_p, exclude_boundaries=False)
            hyp_b, ml_b = run_timing_cohort("Wikidata_6Pillar", wd_e, charts_wd, natal_wd, has_daeun=False)
            all_hyp.append(hyp_b)
            all_ml.append(ml_b)
            print("\n[Wikidata] ML Within-Person Timing Upper Bound (Locked Test Set):")
            print(ml_b.to_string(index=False))

    df_hyp_all = pd.concat(all_hyp, ignore_index=True)
    df_ml_all = pd.concat(all_ml, ignore_index=True)
    df_hyp_all.to_csv(OUT_DIR / "design1_hypotheses.csv", index=False)
    df_ml_all.to_csv(OUT_DIR / "design1_ml_ceiling.csv", index=False)

    print("\n=== Top Lowest-p Hypotheses Across Cohorts (Check FDR q < 0.05!) ===")
    print(df_hyp_all.sort_values("p_two_sided").head(20)[
        ["cohort", "event_type", "feature", "n_people", "event_rate", "control_rate", "diff", "p_two_sided", "fdr_q", "test_p"]
    ].to_string(index=False))
    sig = df_hyp_all[df_hyp_all["fdr_q"] < 0.05]
    print(f"\nTotal hypotheses surviving FDR q < 0.05: {len(sig)} / {len(df_hyp_all)}")
    if len(sig) > 0:
        print(sig[["cohort", "event_type", "feature", "n_people", "diff", "p_two_sided", "fdr_q", "test_diff", "test_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
