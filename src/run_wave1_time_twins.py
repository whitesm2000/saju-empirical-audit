"""
Wave 1 — H4: Unrelated "Saju Time Twins" Similarity Test (Replicating Dean & Kelly 2003 for Saju).

1. Wikidata 6-Pillar Time Twins: Finds all unrelated same-gender pairs born on the EXACT SAME
   Gregorian day (identical 연·월·일주, excluding day==1) and compares:
   - Exact occupation match rate (among 6 occupations)
   - Absolute lifespan difference |lifespan_A - lifespan_B| (uncensored deceased cohort)
   against 10x matched non-twin controls (same gender, exact same birth year & birth month,
   born on different days!).
2. Astro-Databank 8-Pillar Exact/Day+Hour Twins: Finds same-gender Rodden AA/A pairs sharing
   identical Day+Hour pillars (same 일주 + 시주) and compares vocation cosine similarity &
   lifespan difference against matched same-birth-year/gender controls!
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

import saju_engine as se

from paths import DATA_DIR, adb_available
from paths import OUT_DIR, adb_available
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_wd_time_twins():
    wd_p = pd.read_parquet(DATA_DIR / "wd_people.parquet")
    ea_p = pd.read_parquet(DATA_DIR / "ea_people.parquet")
    # 1. Occupation similarity among same-day twins (6 Wikidata occupations)
    occ = wd_p[(wd_p["occ_group"] != "other") & (wd_p["birth_day"] != 1)].copy()
    rng = np.random.default_rng(42)

    twin_matches = []
    ctrl_matches = []
    # Group by (gender, birth_year, birth_month) for exact matched non-twin controls
    by_ym = {k: g for k, g in occ.groupby(["gender", "birth_year", "birth_month"])}
    for (g, y, m, d), grp in occ.groupby(["gender", "birth_year", "birth_month", "birth_day"]):
        if len(grp) < 2:
            continue
        occs = grp["occ_group"].values
        ym_pool = by_ym[(g, y, m)]
        diff_day_pool = ym_pool[ym_pool["birth_day"] != d]["occ_group"].values
        if len(diff_day_pool) < 5:
            continue
        # Cap pairs per day to avoid 1 huge date dominating
        n = min(len(occs), 15)
        for i in range(n):
            for j in range(i + 1, n):
                twin_matches.append(int(occs[i] == occs[j]))
                # 10 matched same-year/month/gender non-twin controls for person i
                picks = rng.choice(diff_day_pool, size=10, replace=True)
                ctrl_matches.append(float(np.mean(picks == occs[i])))

    tm = np.array(twin_matches)
    cm = np.array(ctrl_matches)
    t_occ, p_occ = stats.ttest_1samp(tm - cm, 0.0)
    print(f"=== H4A: Wikidata 6-Pillar Saju Time Twins — Occupation Match (N = {len(tm)} exact same-day pairs) ===")
    print(f"  Exact Same-Saju Twins match rate: {tm.mean()*100:.2f}% vs Same-Year/Month/Gender Controls: {cm.mean()*100:.2f}% (diff={(tm.mean()-cm.mean())*100:+.2f}%, p={p_occ:.4f})")

    # 2. Lifespan similarity among same-day deceased twins (uncensored born <= 1925)
    all_p = pd.concat([
        wd_p[["person_id", "gender", "birth_year", "birth_month", "birth_day", "lifespan"]].assign(qid=wd_p["person_id"].str[3:]),
        ea_p[["person_id", "gender", "birth_year", "birth_month", "birth_day", "lifespan"]].assign(qid=ea_p["person_id"].str[3:]),
    ], ignore_index=True).drop_duplicates(subset=["qid"])
    dec = all_p[(all_p["birth_year"] <= 1925) & all_p["lifespan"].notna() & (all_p["birth_day"] != 1)].copy()
    by_ym_d = {k: g for k, g in dec.groupby(["gender", "birth_year", "birth_month"])}

    twin_ldiff = []
    ctrl_ldiff = []
    for (g, y, m, d), grp in dec.groupby(["gender", "birth_year", "birth_month", "birth_day"]):
        if len(grp) < 2:
            continue
        ls = grp["lifespan"].values
        ym_pool = by_ym_d[(g, y, m)]
        diff_pool = ym_pool[ym_pool["birth_day"] != d]["lifespan"].values
        if len(diff_pool) < 5:
            continue
        n = min(len(ls), 15)
        for i in range(n):
            for j in range(i + 1, n):
                twin_ldiff.append(abs(ls[i] - ls[j]))
                picks = rng.choice(diff_pool, size=10, replace=True)
                ctrl_ldiff.append(float(np.mean(np.abs(picks - ls[i]))))

    tl = np.array(twin_ldiff)
    cl = np.array(ctrl_ldiff)
    t_l, p_l = stats.ttest_1samp(tl - cl, 0.0)
    print(f"\n=== H4B: Wikidata 6-Pillar Saju Time Twins — Lifespan Similarity (N = {len(tl)} exact same-day deceased pairs) ===")
    print(f"  Mean |Lifespan Diff|: Twins = {tl.mean():.2f} yrs vs Same-Year/Month/Gender Controls = {cl.mean():.2f} yrs (diff={tl.mean()-cl.mean():+.2f} yrs, p={p_l:.4f})")

    return [
        {"test": "WD_SameDay_OccMatch", "n_pairs": len(tm), "twin_metric": round(float(tm.mean()), 5), "ctrl_metric": round(float(cm.mean()), 5), "diff": round(float(tm.mean() - cm.mean()), 5), "p_two_sided": float(p_occ)},
        {"test": "WD_SameDay_LifespanDiffYrs", "n_pairs": len(tl), "twin_metric": round(float(tl.mean()), 3), "ctrl_metric": round(float(cl.mean()), 3), "diff": round(float(tl.mean() - cl.mean()), 3), "p_two_sided": float(p_l)},
    ]


def run_adb_day_hour_twins():
    """Astro-Databank Rodden AA/A: same-gender pairs with IDENTICAL Day Pillar + Hour Pillar (exact 일주+시주)."""
    if not adb_available("adb_people.parquet"):
        return []
    adb = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    dh_keys = []
    for r in adb.itertuples(index=False):
        c = se.compute_saju_from_jd(r.jd_ut, lon_deg=r.lon, gender=r.gender, has_time=True, use_true_solar=True, ja_mode="classic")
        dh_keys.append(f"{c.day[0]}_{c.day[1]}_{c.hour[0]}_{c.hour[1]}")
    adb["dh_key"] = dh_keys
    voc_cols = [c for c in adb.columns if c.startswith("voc_")]
    V = adb[voc_cols].values.astype(float)
    rng = np.random.default_rng(42)

    twin_sim, ctrl_sim = [], []
    by_g = {g: adb[adb["gender"] == g].index.values for g in ("M", "F")}
    for (g, dhk), grp in adb.groupby(["gender", "dh_key"]):
        if len(grp) < 2:
            continue
        idxs = grp.index.values
        pool = by_g[g]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a, b = idxs[i], idxs[j]
                va, vb = V[a], V[b]
                if va.sum() == 0 or vb.sum() == 0:
                    continue
                sim = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
                twin_sim.append(sim)
                # 10 random same-gender controls with non-empty vocations
                cs = []
                for _ in range(15):
                    p = int(rng.choice(pool))
                    if p != a and V[p].sum() > 0:
                        cs.append(float(np.dot(va, V[p]) / (np.linalg.norm(va) * np.linalg.norm(V[p]))))
                    if len(cs) == 10:
                        break
                ctrl_sim.append(float(np.mean(cs)))

    ts, cs = np.array(twin_sim), np.array(ctrl_sim)
    _, p_s = stats.ttest_1samp(ts - cs, 0.0)
    print(f"\n=== H4C: Astro-Databank 8-Pillar Identical Day+Hour Pillar Twins (N = {len(ts)} same-gender pairs) ===")
    print(f"  Vocation Cosine Similarity: Twins = {ts.mean():.4f} vs Same-Gender Controls = {cs.mean():.4f} (diff={ts.mean()-cs.mean():+.4f}, p={p_s:.4f})")
    return [{"test": "ADB_SameDayHour_VocSim", "n_pairs": len(ts), "twin_metric": round(float(ts.mean()), 5), "ctrl_metric": round(float(cs.mean()), 5), "diff": round(float(ts.mean() - cs.mean()), 5), "p_two_sided": float(p_s)}]


def run_independent_time_twins():
    rows = []
    notes = (
        "One same-gender pair per exact date; Jan 1 excluded; seed 20261205. "
        "Family links unavailable, relatives cannot be excluded. "
        "Controls are two other people with different birth days, matched on gender/year/month; "
        "controls may recur across dates. Outcome-complete matched quadruplets only; "
        "no birth-year cutoff; occupation includes other; paired two-sided t-test."
    )
    for cohort, filename in [("Wikidata", "wd_people.parquet"), ("EastAsia", "ea_people.parquet")]:
        rng = np.random.default_rng(20261205)
        people = pd.read_parquet(DATA_DIR / filename).drop_duplicates("person_id")
        people = people[~((people.birth_month == 1) & (people.birth_day == 1))]
        pools = {key: group for key, group in people.groupby(["gender", "birth_year", "birth_month"])}
        metrics = {"lifespan_diff_years": [], "occupation_match": []}
        for (year, month, day), date_group in people.groupby(["birth_year", "birth_month", "birth_day"]):
            candidates = [group for _, group in date_group.groupby("gender") if len(group) >= 2]
            if not candidates:
                continue
            group = candidates[int(rng.integers(len(candidates)))]
            twins = group.iloc[rng.choice(len(group), size=2, replace=False)]
            pool = pools[(twins.iloc[0].gender, year, month)]
            pool = pool[pool.birth_day != day]
            by_day = [group for _, group in pool.groupby("birth_day")]
            if len(by_day) < 2:
                continue
            day_indices = rng.choice(len(by_day), size=2, replace=False)
            controls = [by_day[index].iloc[int(rng.integers(len(by_day[index])))] for index in day_indices]
            members = [twins.iloc[0], twins.iloc[1], *controls]
            if all(pd.notna(member.lifespan) for member in members):
                metrics["lifespan_diff_years"].append((
                    abs(members[0].lifespan - members[1].lifespan),
                    abs(members[2].lifespan - members[3].lifespan),
                ))
            if all(pd.notna(member.occ_group) for member in members):
                metrics["occupation_match"].append((
                    float(members[0].occ_group == members[1].occ_group),
                    float(members[2].occ_group == members[3].occ_group),
                ))
        for outcome, pairs in metrics.items():
            values = np.asarray(pairs, dtype=float).reshape(-1, 2)
            twin_mean, ctrl_mean = values.mean(axis=0) if len(values) else (np.nan, np.nan)
            p_value = stats.ttest_rel(values[:, 0], values[:, 1]).pvalue if len(values) >= 2 else np.nan
            rows.append({
                "cohort": cohort, "outcome": outcome, "n_pairs": len(values),
                "twin_metric": twin_mean, "ctrl_metric": ctrl_mean,
                "diff": twin_mean - ctrl_mean, "p_two_sided": p_value, "notes": notes,
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "wave1_time_twins_indep.csv", index=False)
    print(result.to_string(index=False))
    return result


def main():
    rows = run_wd_time_twins() + run_adb_day_hour_twins()
    pd.DataFrame(rows).to_csv(OUT_DIR / "wave1_time_twins.csv", index=False)
    run_independent_time_twins()


if __name__ == "__main__":
    main()
