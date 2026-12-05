"""
Wikidata-only revision (no Astro-Databank data): generate 3 publication-grade 300-DPI figures
(PNG + PDF vector) directly from the verified result CSVs.

Fig 1: omnibus QQ-plot of the 129 non-ADB pre-registered tests + 12 headline Bayes/TOST claims
Fig 2: within-person ML timing ceiling (WD + East Asia) + cross-sectional per-target dAUC
Fig 3: spousal compatibility (Gunghap): assortative pairing + decade-matched divorce odds
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from paths import OUT_DIR, REPO
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
})


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.png & .pdf")


def omnibus_pvalues() -> np.ndarray:
    """The 129 non-ADB tests of the original 282-test omnibus set (ADB families removed)."""
    rd = lambda f: pd.read_csv(OUT_DIR / f)
    wol = rd("wave1_wolun_monthly.csv")
    p_all = np.concatenate([
        rd("design1_hypotheses.csv").query("cohort == 'Wikidata_6Pillar'")["p_two_sided"].values,
        rd("design2_wikidata_exact_fe.csv")["p_fe"].values,
        rd("design4_gunghap_pairing.csv")["p_two_sided"].values,
        rd("wave1_gunghap_decade_matched.csv")["p_two_sided"].values,
        rd("cohortC_ea_occ_fe.csv")["p_fe"].values,
        rd("wave1_eminence_enrichment.csv").query("cohort == 'Wikidata_6Pillar_Eminent'")["p_two_sided"].values,
        wol.query("cohort in ['Wikidata_6Pillar', 'EastAsia_6Pillar']")["p_season_adj"].values,
        rd("wave1_yukchin_family.csv")["p_two_sided"].values,
    ])
    return np.clip(p_all[~np.isnan(p_all)], 1e-12, 1.0)


def make_fig1_omnibus_and_bayes():
    p_all = omnibus_pvalues()
    n = len(p_all)
    assert n == 129, n
    p_sorted = np.sort(p_all)
    ranks = np.arange(1, n + 1)
    exp_p = (ranks - 0.5) / n
    ci_lo = stats.beta.ppf(0.025, ranks, n - ranks + 1)
    ci_hi = stats.beta.ppf(0.975, ranks, n - ranks + 1)
    ks_d, ks_p = stats.kstest(p_all, "uniform")

    bt = pd.read_csv(OUT_DIR / "wave1_bayes_factors_and_tost.csv")
    pick_claims = [
        "Eminent vs Null (68k): 귀격 (Noble Pattern)",
        "Eminent vs Null (68k): 도화살",
        "Eminent vs Null (68k): 괴강일주",
        "Sudden Death Year: 삼재",
        "Marriage Year: 일지 육합 (배우자궁 합)",
        "Marriage Year: 배우자성운 (남:재/여:관)",
        "Divorce Year: 일지 충 (배우자궁 충)",
        "Father's Death: 편재 (부성운)",
        "Mother's Death: 정인 (모성운)",
        "Child's Birth: 자식성운 (남:관/여:식상)",
        "Married Couples: 일간합 (Soulmate)",
        "Married Couples: 일지 원진살",
    ]
    clean_labels = [
        "Eminence: Noble Pattern (Gwigyeok, n=68,208)",
        "Eminence: Peach Blossom (Dohwa, n=68,208)",
        "Eminence: Gwoegang Day Pillar (n=68,208)",
        "Sudden Death: Samjae 3-yr Cycle (n=18,209)",
        "Marriage Year: Day-Branch Combine (n=9,375)",
        "Marriage Year: Spouse Star (n=9,375)",
        "Divorce Year: Day-Branch Clash (n=5,429)",
        "Father's Death: Father Star (n=5,642)",
        "Mother's Death: Mother Star (n=5,812)",
        "Child's Birth: Child Star (n=6,018)",
        "Married Couples: Day-Stem Combine (n=4,213)",
        "Married Couples: Day-Branch Wonjin (n=4,213)",
    ]
    sub = bt.set_index("claim").loc[pick_claims].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.45]})

    x_exp = -np.log10(exp_p)
    y_obs = -np.log10(p_sorted)
    lim = max(2.6, float(x_exp.max()) + 0.15)
    ax1.fill_between(x_exp, -np.log10(ci_hi), -np.log10(ci_lo), color="#d6eaf8", alpha=0.7, label="95% Null Confidence Band")
    ax1.plot([0, lim], [0, lim], color="#c0392b", ls="--", lw=1.4, label="Exact Uniform(0,1) Null")
    ax1.scatter(x_exp, y_obs, s=18, color="#1b4f72", alpha=0.85, zorder=3, label=f"Observed ({n} tests; 0 FDR sig)")
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel("Expected −log₁₀(p) under Pure Chance")
    ax1.set_ylabel("Observed −log₁₀(p)")
    ax1.set_title(f"a   Omnibus Null Calibration ({n} Pre-Registered Tests)", loc="left", pad=8)
    ax1.text(0.05, 0.80, f"KS D = {ks_d:.4f}, p = {ks_p:.3f}\nMedian p = {np.median(p_all):.3f} (exp. 0.500)\nRaw p < 0.05: {(p_all<0.05).sum()}/{n} ({(p_all<0.05).mean()*100:.1f}%)\nFDR q < 0.05: 0/{n}",
             transform=ax1.transAxes, fontsize=8.3, bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9f9", ec="#d5dbdb"))
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.2)

    y_pos = np.arange(len(sub))[::-1]
    diffs = sub["diff_pct"].values
    lo_vals = [float(s.split(",")[0].strip("[ %")) for s in sub["ci95_pct"]]
    hi_vals = [float(s.split(",")[1].strip("] %")) for s in sub["ci95_pct"]]
    err_lo = diffs - np.array(lo_vals)
    err_hi = np.array(hi_vals) - diffs

    ax2.axvspan(-1.0, 1.0, color="#eafaf1", alpha=0.85, label="±1.0% Equivalence Zone (TOST)")
    ax2.axvline(0.0, color="#c0392b", ls="--", lw=1.2)
    ax2.errorbar(diffs, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#1b4f72", ecolor="#5d6d7e", capsize=3, ms=5, lw=1.3, zorder=3)
    for y_i, bf in zip(y_pos, sub["BF01_r0707"].values):
        ax2.text(2.15, y_i, f"BF₀₁ = {bf:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1e8449")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_labels, fontsize=8.2)
    ax2.set_xlim(-2.2, 3.35)
    ax2.set_ylim(-1.2, len(sub) - 0.3)
    ax2.set_xlabel("Observed Effect Size vs. Matched Control (% points, 95% CI)")
    ax2.set_title("b   Headline Classical Claims: Tight Null Bounds & Bayes Factors", loc="left", pad=8)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    save_fig(fig, "fig1_omnibus_and_bayes")


def make_fig2_timing_and_ml_ceiling():
    d1_ml = pd.read_csv(OUT_DIR / "design1_ml_ceiling.csv")
    ea_ml = pd.read_csv(OUT_DIR / "cohortC_ea_timing_ml.csv")
    timing_all = pd.concat([d1_ml[d1_ml["cohort"] == "Wikidata_6Pillar"], ea_ml], ignore_index=True)
    label_map = {
        ("Wikidata_6Pillar", "death_sudden"): "WD Sudden Death (n=9,066)",
        ("Wikidata_6Pillar", "marriage"): "WD Marriage (n=5,233)",
        ("Wikidata_6Pillar", "divorce"): "WD Divorce (n=3,369)",
        ("Wikidata_6Pillar", "career_peak"): "WD Major Award (n=649)",
        ("EastAsia_6Pillar", "death_all"): "East Asia Death (n=4,564)",
        ("EastAsia_6Pillar", "marriage"): "East Asia Marriage (n=1,495)",
        ("EastAsia_6Pillar", "divorce"): "East Asia Divorce (n=235)",
    }
    t_rows = []
    for (coh, et), lbl in label_map.items():
        s = timing_all[(timing_all["cohort"] == coh) & (timing_all["event_type"] == et)]
        r = s.iloc[0]
        t_rows.append({"label": lbl, "real": r["test_within_auc_real"], "shuf": r["test_within_auc_shuffled"], "p": r["p_real_vs_shuf"]})
    df_t = pd.DataFrame(t_rows)

    d2 = pd.read_csv(OUT_DIR / "design2_ml_ceiling.csv").query("cohort == 'Wikidata_6Pillar'")
    ea_occ = pd.read_csv(OUT_DIR / "cohortC_ea_occ_ml.csv")
    pretty = lambda t: t.replace("EA Occ: ", "").replace("Occ: ", "").replace("composer_musician", "composer/musician").capitalize()
    b_items = [(f"Wikidata: {pretty(r.target)} (n={r.n_test:,})", r.delta_full, "#2e86c1") for r in d2.itertuples()]
    b_items += [(f"East Asia: {pretty(r.target)} (n={r.n_test:,})", r.delta_full, "#1b4f72") for r in ea_occ.itertuples()]
    couples = pd.read_csv(OUT_DIR / "design4_gunghap_ml_ceiling.csv").iloc[0]
    b_items.append((f"Couples: Gunghap -> Divorce (n={int(couples.n_test):,})", couples.delta_auc, "#ca6f1e"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})

    y1 = np.arange(len(df_t))[::-1]
    ax1.axvline(0.50, color="#7f8c8d", ls=":", lw=1.1, label="Random Chance (0.50)")
    for yi, r in zip(y1, df_t.itertuples()):
        ax1.plot([r.shuf, r.real], [yi, yi], color="#aab7b8", lw=1.5, zorder=1)
        ax1.text(0.548, yi, f"p = {r.p:.2f}", va="center", ha="left", fontsize=7.8, color="#566573")
    ax1.scatter(df_t["shuf"], y1, color="#e67e22", marker="s", s=42, zorder=3, label="Shuffled-Chart Negative Control")
    ax1.scatter(df_t["real"], y1, color="#1f618d", marker="o", s=46, zorder=4, label="Real Natal Chart (Held-Out Test)")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(df_t["label"], fontsize=8.2)
    ax1.set_xlim(0.48, 0.562)
    ax1.set_ylim(-1.6, len(df_t) - 0.3)
    ax1.set_xlabel("Within-Person Ranking AUC (Locked 50% Test Set)")
    ax1.set_title("a   ML Event-Timing Ceiling vs. Shuffled Negative Control", loc="left", pad=8)
    ax1.legend(loc="lower left", fontsize=7.6)
    ax1.grid(axis="x", alpha=0.2)

    y2 = np.arange(len(b_items))[::-1]
    vals = [x[1] for x in b_items]
    ax2.axvline(0.0, color="#c0392b", ls="--", lw=1.3)
    ax2.barh(y2, vals, color=[x[2] for x in b_items], height=0.62, alpha=0.88)
    for yi, v in zip(y2, vals):
        ax2.text(v + (0.0004 if v >= 0 else -0.0004), yi, f"{v:+.4f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in b_items], fontsize=8.2)
    ax2.set_xlim(-0.0085, 0.0125)
    ax2.set_xlabel("Held-Out Test ΔAUC Over Non-Saju Controls (Full Saju Features)")
    ax2.set_title("b   Cross-Sectional ML Ceiling by Target", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    save_fig(fig, "fig2_timing_and_ml_ceiling")


def make_fig3_gunghap():
    pair = pd.read_csv(OUT_DIR / "design4_gunghap_pairing.csv")
    div = pd.read_csv(OUT_DIR / "wave1_gunghap_decade_matched.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0]})

    # Panel A: real couples vs 10x birth-year-matched synthetic couples (binary pairing indicators)
    keep_pair = [
        ("day_stem_combine", "Day-Stem Combine (Ilgan-hap)"),
        ("day_branch_yukhap", "Day-Branch 6-Combine (Ilji-yukhap)"),
        ("day_branch_samhap", "Day-Branch Triad (Ilji-samhap)"),
        ("day_branch_clash", "Day-Branch Clash (Ilji-chung)"),
        ("day_branch_wonjin", "Day-Branch Wonjin (Ilji-wonjin)"),
        ("day_branch_punish", "Day-Branch Punishment (Ilji-hyeong)"),
        ("day_cheonguk_jichung", "Day Stem+Branch Clash (Cheonguk-Jichung)"),
        ("day_stem_generate", "Day-Stem Generating (Sangsaeng)"),
        ("day_stem_control", "Day-Stem Controlling (Sanggeuk)"),
        ("johu_complement", "Seasonal Johu Complement"),
    ]
    psub = pair.set_index("feature").loc[[k for k, _ in keep_pair]].reset_index()
    y1 = np.arange(len(psub))[::-1]
    real = psub["real_mean"].values * 100
    ctrl = psub["matched_ctrl_mean"].values * 100
    for yi, a, b in zip(y1, ctrl, real):
        ax1.plot([a, b], [yi, yi], color="#aab7b8", lw=1.5, zorder=1)
    ax1.scatter(ctrl, y1, color="#e67e22", marker="s", s=40, zorder=3, label="Birth-Year-Matched Synthetic Couples (10×)")
    ax1.scatter(real, y1, color="#1f618d", marker="o", s=44, zorder=4, label="Real Couples (n=4,213)")
    for yi, b, q in zip(y1, np.maximum(real, ctrl), psub["fdr_q"].values):
        ax1.text(b + 1.2, yi, f"q = {q:.2f}", va="center", ha="left", fontsize=7.8, color="#566573")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, lbl in keep_pair], fontsize=8.2)
    ax1.set_xlim(0, 52)
    ax1.set_ylim(-1.8, len(psub) - 0.3)
    ax1.set_xlabel("Share of Couples With Indicator (%)")
    ax1.set_title("a   Assortative Pairing: Real vs. Matched Couples (0/15 FDR Sig)", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.grid(axis="x", alpha=0.2)

    # Panel B: decade-matched divorce adjusted OR (approx. 95% CI back-derived from two-sided p)
    keep_div = [
        ("gunghap_composite_score", "Composite Gunghap Score (per SD)"),
        ("day_stem_combine", "Day-Stem Combine (Ilgan-hap)"),
        ("day_branch_yukhap", "Day-Branch 6-Combine (Ilji-yukhap)"),
        ("day_branch_clash", "Day-Branch Clash (Ilji-chung)"),
        ("day_branch_wonjin", "Day-Branch Wonjin (Ilji-wonjin)"),
        ("day_cheonguk_jichung", "Day Stem+Branch Clash (Cheonguk-Jichung)"),
        ("year_samhap", "Year Triad / 4-yr Gap (Samhap)"),
        ("year_clash", "Year Clash / 6-yr Gap (Sangchung)"),
        ("year_wonjin", "Year Wonjin (Tti-wonjin)"),
        ("yongsin_mutual_score", "Mutual Useful-God Match (Yongsin)"),
        ("day_only_elem_comp", "Day-Pillar Element Complementarity"),
        ("elem_complementarity", "Five-Element Complementarity"),
    ]
    dsub = div.set_index("feature").loc[[k for k, _ in keep_div]].reset_index()
    y2 = np.arange(len(dsub))[::-1]
    ors = dsub["adj_or"].values
    lo_or, hi_or = [], []
    for or_v, p_v in zip(ors, dsub["p_two_sided"].values):
        b = np.log(or_v)
        z = abs(stats.norm.ppf(max(p_v, 1e-9) / 2.0))
        se_b = abs(b) / z if z > 0.05 else 0.15
        lo_or.append(or_v - np.exp(b - 1.96 * se_b))
        hi_or.append(np.exp(b + 1.96 * se_b) - or_v)
    ax2.axvline(1.0, color="#c0392b", ls="--", lw=1.3, label="Null Odds Ratio (OR = 1.0)")
    ax2.errorbar(ors, y2, xerr=[lo_or, hi_or], fmt="o", color="#1b4f72", ecolor="#7f8c8d", capsize=3, ms=5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in keep_div], fontsize=8.2)
    ax2.set_xlim(0.45, 2.6)
    ax2.set_xlabel("Adjusted Divorce Odds Ratio (1900–1960 Decade-Matched, N=2,475)")
    ax2.set_title("b   Gunghap & Divorce Risk (0/12 FDR Sig)", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    save_fig(fig, "fig3_gunghap_pairing_and_divorce")


if __name__ == "__main__":
    make_fig1_omnibus_and_bayes()
    make_fig2_timing_and_ml_ceiling()
    make_fig3_gunghap()
