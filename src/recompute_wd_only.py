"""Recompute headline numbers for the Wikidata-only (no Astro-Databank) revision.
Same pre-registered test set as the original 282-test omnibus, minus every ADB-derived family."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from paths import OUT_DIR
R = OUT_DIR
rd = lambda f: pd.read_csv(R / f)

fam = {}  # family name -> p array (non-ADB only)
d1 = rd("design1_hypotheses.csv")
fam["design1_timing_WD"] = d1.query("cohort == 'Wikidata_6Pillar'")["p_two_sided"].values
fam["design2_WD_exactFE"] = rd("design2_wikidata_exact_fe.csv")["p_fe"].values
fam["gunghap_pairing"] = rd("design4_gunghap_pairing.csv")["p_two_sided"].values
fam["gunghap_decade_divorce"] = rd("wave1_gunghap_decade_matched.csv")["p_two_sided"].values
fam["EA_occ_FE"] = rd("cohortC_ea_occ_fe.csv")["p_fe"].values
fam["eminence_WD"] = rd("wave1_eminence_enrichment.csv").query("cohort == 'Wikidata_6Pillar_Eminent'")["p_two_sided"].values
wol = rd("wave1_wolun_monthly.csv")
fam["wolun_WD"] = wol.query("cohort == 'Wikidata_6Pillar'")["p_season_adj"].values
fam["wolun_EA"] = wol.query("cohort == 'EastAsia_6Pillar'")["p_season_adj"].values
fam["yukchin_family"] = rd("wave1_yukchin_family.csv")["p_two_sided"].values

out = {"families": {}}
allp = []
for k, p in fam.items():
    p = p[~np.isnan(p)]
    q = multipletests(p, method="fdr_bh")[1]
    out["families"][k] = {"n": int(len(p)), "fdr_sig": int((q < 0.05).sum()), "min_q": round(float(q.min()), 3), "min_p": float(p.min())}
    allp.append(p)
p = np.concatenate(allp)
qp = multipletests(p, method="fdr_bh")[1]
ks = stats.kstest(np.clip(p, 1e-12, 1), "uniform")
out["omnibus"] = {"n_tests": int(len(p)), "fdr_sig_within_family": sum(v["fdr_sig"] for v in out["families"].values()),
                  "fdr_sig_pooled": int((qp < 0.05).sum()), "min_q_pooled": round(float(qp.min()), 3),
                  "raw_p_lt_05": int((p < 0.05).sum()), "raw_pct": round(float((p < 0.05).mean() * 100), 1),
                  "median_p": round(float(np.median(p)), 3), "ks_D": round(float(ks.statistic), 4), "ks_p": round(float(ks.pvalue), 4)}

bt = rd("wave1_bayes_factors_and_tost.csv")
bt_wd = bt[~bt["claim"].str.contains("8-Pillar")]
out["bayes"] = {"n_claims": int(len(bt_wd)), "BF01_r0707_range": [float(bt_wd.BF01_r0707.min()), float(bt_wd.BF01_r0707.max())],
                "BF01_r010_range": [float(bt_wd.BF01_r010.min()), float(bt_wd.BF01_r010.max())],
                "dropped_claims": bt[bt["claim"].str.contains("8-Pillar")]["claim"].tolist()}
equiv = bt_wd[bt_wd["equivalence"].str.startswith("EQUIV")]
out["bayes"]["equiv_claims_BF_range"] = [float(equiv.BF01_r0707.min()), float(equiv.BF01_r0707.max())]
out["bayes"]["equiv_claims_BF010_range"] = [float(equiv.BF01_r010.min()), float(equiv.BF01_r010.max())]

ml = pd.concat([rd("design1_ml_ceiling.csv").query("cohort == 'Wikidata_6Pillar'"), rd("cohortC_ea_timing_ml.csv")])
out["timing_ml"] = {"n_pairs": int(len(ml)), "n_sig": int((ml.p_real_vs_shuf < 0.05).sum()), "min_p": round(float(ml.p_real_vs_shuf.min()), 3),
                    "max_p": round(float(ml.p_real_vs_shuf.max()), 3)}
d2 = rd("design2_ml_ceiling.csv").query("cohort == 'Wikidata_6Pillar'")
ea = rd("cohortC_ea_occ_ml.csv")
both = pd.concat([d2, ea])
out["cross_ml"] = {"n_binary_targets": int(len(both)), "n_sig_positive": int(((both.p_delta_ortho < 0.05) & (both.delta_ortho > 0)).sum()),
                   "WD_delta_full_range": [round(float(d2.delta_full.min()), 4), round(float(d2.delta_full.max()), 4)], "WD_mean": round(float(d2.delta_full.mean()), 4),
                   "EA_mean": round(float(ea.delta_full.mean()), 4)}
em = rd("wave1_eminence_enrichment.csv").query("cohort == 'Wikidata_6Pillar_Eminent'")
out["eminence_WD_first_rows"] = em.head(8)[["feature", "eminent_mean", "calendar_null_mean", "p_two_sided"]].round(4).to_dict("records")
out["counts"] = {"unique_individuals": 88351, "dated_events": 36799 + 12783 + 18054, "couples": 4327}
print(json.dumps(out, indent=1, ensure_ascii=False))
(R / "wd_only_numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
