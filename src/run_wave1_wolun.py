"""
Wave 1 — H2: 월운 (Monthly Solar-Pillar) Within-Person Event Timing Study.

Tests whether verifiable dated life shocks (marriage, divorce, sudden death, all deaths,
major awards) cluster in the exact SOLAR MONTH (월운, cut at astronomical 절기!) predicted
by Saju rules, compared against:
  1. The SAME person's other 11 solar months of the SAME solar year (12-branch cycle), AND
  2. A Shuffled-Person Negative Control (subtracting out real human calendar seasonality like
     June weddings and winter mortality spikes!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import saju_engine as se
import run_design1_timing as d1

from paths import DATA_DIR, adb_available
from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)

WOLUN_HYPOTHESES = [
    ("marriage", "wol_combine_day_branch", +1, "Monthly Branch 6-Combine with Day Branch (월운 일지합)"),
    ("marriage", "wol_stem_combine_dm", +1, "Monthly Stem Combine with Day Master (월운 천간합)"),
    ("marriage", "wol_spouse_star", +1, "Monthly Spouse Star (월운 배우자성)"),
    ("marriage", "wol_dohwa", +1, "Monthly Peach Blossom (월운 도화)"),
    ("divorce", "wol_clash_day_branch", +1, "Monthly Branch Clash with Day Branch (월운 일지충)"),
    ("divorce", "wol_punish_day", +1, "Monthly Punishment with Day Branch (월운 일지형)"),
    ("divorce", "wol_cheonguk_jichung_day", +1, "Monthly Day-Pillar Stem+Branch Clash (월운 일주 천극지충)"),
    ("death_all", "wol_clash_day_branch", +1, "Monthly Branch Clash with Day Branch (월운 일지충)"),
    ("death_all", "wol_cheonguk_jichung_day", +1, "Monthly Day-Pillar Stem+Branch Clash (월운 일주 천극지충)"),
    ("death_all", "wol_punish_day", +1, "Monthly Punishment with Day Branch (월운 일지형)"),
    ("death_all", "wol_favorable_eokbu", -1, "Monthly Favorable Eokbu (월운 용신월, expect lower)"),
    ("death_sudden", "wol_clash_day_branch", +1, "Monthly Branch Clash with Day Branch (월운 일지충)"),
    ("death_sudden", "wol_cheonguk_jichung_day", +1, "Monthly Day-Pillar Stem+Branch Clash (월운 일주 천극지충)"),
    ("death_sudden", "wol_punish_day", +1, "Monthly Punishment with Day Branch (월운 일지형)"),
    ("death_sudden", "wol_favorable_eokbu", -1, "Monthly Favorable Eokbu (월운 용신월, expect lower)"),
    ("career_peak", "wol_favorable_eokbu", +1, "Monthly Favorable Eokbu (월운 용신월)"),
    ("career_peak", "wol_officer_star", +1, "Monthly Officer/Honor Star (월운 관성)"),
    ("career_peak", "wol_cheoneul", +1, "Monthly Heavenly Nobleman (월운 천을귀인)"),
]


def event_month_pillar(year: int, month: int, day: int) -> Tuple[int, int, int]:
    """Return exact astronomical (saju_year, wol_stem, wol_branch) for an event date."""
    jd = se.gregorian_to_jd_ut(year, month, day, 12.0)
    lon = se.solar_longitude_deg(jd)
    saju_yr = year if not (month == 1 or (month == 2 and day < 4)) else year - 1
    y_stem = (saju_yr - 4) % 10
    m_offset = int(((lon - 315.0) % 360.0) // 30.0)
    m_branch = (m_offset + 2) % 12
    m_stem = ((y_stem % 5) * 2 + 2 + m_offset) % 10
    return saju_yr, m_stem, m_branch


def wolun_features(c: se.SajuChart, nf: Dict[str, float], w_s: int, w_b: int) -> Dict[str, float]:
    dm_s, dm_b = c.day
    yb = c.year[1]
    tg_s = se.ten_god_idx(dm_s, w_s)
    tg_b = se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[w_b])
    grp_s, grp_b = tg_s // 2, tg_b // 2
    fav_groups = {1, 2, 3} if nf["is_singang"] > 0.5 else {0, 4}

    spouse = 0.0
    if c.gender == "M":
        spouse = 1.0 if (grp_s == 2 or grp_b == 2) else 0.0
    elif c.gender == "F":
        spouse = 1.0 if (grp_s == 3 or grp_b == 3) else 0.0

    return {
        "wol_clash_day_branch": 1.0 if se.BRANCH_CLASH.get(dm_b) == w_b else 0.0,
        "wol_combine_day_branch": 1.0 if se.BRANCH_SIX_COMBINE.get(dm_b) == w_b else 0.0,
        "wol_stem_combine_dm": 1.0 if se.STEM_COMBINE.get(dm_s) == w_s else 0.0,
        "wol_punish_day": 1.0 if (dm_b, w_b) in se.PUNISHMENT_PAIRS else 0.0,
        "wol_cheonguk_jichung_day": 1.0 if (se.STEM_CLASH.get(dm_s) == w_s and se.BRANCH_CLASH.get(dm_b) == w_b) else 0.0,
        "wol_spouse_star": spouse,
        "wol_dohwa": 1.0 if (w_b == se.DOHWA_MAP[yb] or w_b == se.DOHWA_MAP[dm_b]) else 0.0,
        "wol_favorable_eokbu": (1.0 if grp_s in fav_groups else 0.0) * 0.4 + (1.0 if grp_b in fav_groups else 0.0) * 0.6,
        "wol_officer_star": 1.0 if (grp_s == 3 or grp_b == 3) else 0.0,
        "wol_cheoneul": 1.0 if w_b in se.CHEONEUL_MAP[dm_s] else 0.0,
    }


def eval_wolun_cohort(cohort_name: str, df_e: pd.DataFrame, charts: Dict[str, se.SajuChart], natals: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    # Exclude day == 1 (common month/year placeholder dates in Wikidata!)
    df_clean = df_e[df_e["event_day"] != 1].copy()
    rng = np.random.default_rng(42)
    pids = list(charts.keys())
    shuf = list(pids)
    rng.shuffle(shuf)
    shuf_map = dict(zip(pids, shuf))

    # For each event, compute exact delta = event_month - mean(other 11 months of SAME solar year)
    # BOTH for the real person AND for a randomly shuffled person (captures exact calendar-month seasonality!)
    deltas_real: Dict[str, List[Dict]] = {}
    deltas_shuf: Dict[str, List[Dict]] = {}

    for r in df_clean.itertuples(index=False):
        pid = r.person_id
        if pid not in charts:
            continue
        syr, ws, wb = event_month_pillar(int(r.event_year), int(r.event_month), int(r.event_day))
        y_stem = (syr - 4) % 10
        # All 12 solar months of the exact same solar year
        all12 = [(((y_stem % 5) * 2 + 2 + mo) % 10, (mo + 2) % 12) for mo in range(12)]
        others = [p for p in all12 if p != (ws, wb)]

        for target_dict, use_pid in [(deltas_real, pid), (deltas_shuf, shuf_map[pid])]:
            c, nf = charts[use_pid], natals[use_pid]
            ev_f = wolun_features(c, nf, ws, wb)
            ctrl_fs = [wolun_features(c, nf, ows, owb) for ows, owb in others]
            rec = {"person_id": pid}
            for k, v in ev_f.items():
                rec[f"ev_{k}"] = v
                rec[f"ctrl_{k}"] = float(np.mean([cf[k] for cf in ctrl_fs]))
                rec[f"d_{k}"] = v - rec[f"ctrl_{k}"]
            target_dict.setdefault(r.event_type, []).append(rec)

    rows = []
    for et, feat, exp_dir, desc in WOLUN_HYPOTHESES:
        r_recs = deltas_real.get(et, [])
        if len(r_recs) < 50:
            continue
        df_r = pd.DataFrame(r_recs).groupby("person_id", as_index=False)[[f"ev_{feat}", f"ctrl_{feat}", f"d_{feat}"]].mean()
        df_s = pd.DataFrame(deltas_shuf[et]).groupby("person_id", as_index=False)[[f"d_{feat}"]].mean()
        m = df_r.merge(df_s, on="person_id", suffixes=("_real", "_shuf"))
        # Seasonality-adjusted within-person excess: (real_ev - real_ctrl) - (shuf_ev - shuf_ctrl)
        net = m[f"d_{feat}_real"].values - m[f"d_{feat}_shuf"].values
        t_raw, p_raw = stats.ttest_1samp(m[f"d_{feat}_real"].values, 0.0)
        t_net, p_net = stats.ttest_1samp(net, 0.0)
        rows.append({
            "cohort": cohort_name, "event_type": et, "feature": feat, "description": desc,
            "n_people": len(m),
            "event_rate": round(float(m[f"ev_{feat}"].mean()), 5),
            "control_rate": round(float(m[f"ctrl_{feat}"].mean()), 5),
            "raw_diff": round(float(m[f"d_{feat}_real"].mean()), 5),
            "shuf_season_diff": round(float(m[f"d_{feat}_shuf"].mean()), 5),
            "net_diff_adj": round(float(net.mean()), 5),
            "p_raw": float(p_raw),
            "p_season_adj": float(p_net),
        })
    df_out = pd.DataFrame(rows)
    if len(df_out):
        _, df_out["fdr_q_adj"], _, _ = multipletests(df_out["p_season_adj"].values, method="fdr_bh")
    return df_out


def main():
    res_a = pd.DataFrame()
    if adb_available("adb_people.parquet", "adb_events.parquet"):
        adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
        adb_e = pd.read_parquet(DATA_DIR / "adb_events.parquet")
        c_adb, n_adb = d1.build_charts_adb(adb_p, use_true_solar=True, ja_mode="classic")
        res_a = eval_wolun_cohort("ADB_8Pillar", adb_e, c_adb, n_adb)

    wd_p = pd.read_parquet(DATA_DIR / "wd_people.parquet")
    wd_e = pd.read_parquet(DATA_DIR / "wd_events.parquet")
    c_wd, n_wd = d1.build_charts_wd(wd_p)
    res_w = eval_wolun_cohort("Wikidata_6Pillar", wd_e, c_wd, n_wd)

    ea_p = pd.read_parquet(DATA_DIR / "ea_people.parquet")
    ea_e = pd.read_parquet(DATA_DIR / "ea_events.parquet")
    c_ea, n_ea = d1.build_charts_wd(ea_p)
    res_e = eval_wolun_cohort("EastAsia_6Pillar", ea_e, c_ea, n_ea)

    df_all = pd.concat([res_a, res_w, res_e], ignore_index=True)
    df_all.to_csv(OUT_DIR / "wave1_wolun_monthly.csv", index=False)
    print("=== H2: 월운 (Monthly Solar Pillar) Within-Person Timing (Seasonality-Adjusted) ===")
    print(df_all.sort_values("p_season_adj").head(18)[
        ["cohort", "event_type", "feature", "n_people", "event_rate", "control_rate", "net_diff_adj", "p_season_adj", "fdr_q_adj"]
    ].to_string(index=False))
    print(f"Total 월운 hypotheses surviving FDR q < 0.05: {(df_all['fdr_q_adj'] < 0.05).sum()} / {len(df_all)}")


if __name__ == "__main__":
    main()
