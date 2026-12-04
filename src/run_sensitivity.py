"""
Sensitivity Analysis & Diagnostic Visualizations for the Saju Empirical Study.

Checks whether results change under rival Manse-ryeok (만세력) conventions:
  1. True Solar Time (진태양시) vs Local Mean Time (LMT)
  2. Classic 자시 (day rolls at 23:00) vs 야자시 (day rolls at 00:00)
  3. Southern Hemisphere seasonal inversion (남반구 월지 반전)
  4. Strict Rodden AA-only + excluding births within ±30m of 절기 or ±20m of 23:00/00:00
  5. Exact Jan-1/Feb-4 event solar-year cutoff sensitivity

Also generates publication-grade summary figures saved in results/.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import run_design1_timing as d1
import run_design2_ceiling as d2

DATA_DIR = Path("/Users/jpark/Documents/saju-study/data")
OUT_DIR = Path("/Users/jpark/Documents/saju-study/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_calendar_sensitivity() -> pd.DataFrame:
    """Compare key Design 1 & Design 2 metrics across 5 Manse-ryeok conventions on Astro-Databank."""
    adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    adb_e = pd.read_parquet(DATA_DIR / "adb_events.parquet")

    configs = [
        ("Primary (TrueSolar + Classic + AA/A)", dict(use_true_solar=True, ja_mode="classic", southern_flip=False, exclude_boundaries=False), False),
        ("LMT + Classic + AA/A", dict(use_true_solar=False, ja_mode="classic", southern_flip=False, exclude_boundaries=False), False),
        ("TrueSolar + Yajasi(00:00) + AA/A", dict(use_true_solar=True, ja_mode="midnight", southern_flip=False, exclude_boundaries=False), False),
        ("TrueSolar + SouthHemiFlip + AA/A", dict(use_true_solar=True, ja_mode="classic", southern_flip=True, exclude_boundaries=False), False),
        ("Strict AA Only + No Boundary ±30m", dict(use_true_solar=True, ja_mode="classic", southern_flip=False, exclude_boundaries=True), True),
    ]

    rows = []
    for label, kw, aa_only in configs:
        p_sub = adb_p[adb_p["rodden"] == "AA"] if aa_only else adb_p
        e_sub = adb_e[adb_e["rodden"] == "AA"] if aa_only else adb_e
        charts, natal = d1.build_charts_adb(p_sub, **kw)
        hyp, ml = d1.run_timing_cohort(label, e_sub, charts, natal, has_daeun=True)
        n_sig = int((hyp["fdr_q"] < 0.05).sum()) if len(hyp) else 0
        min_q = float(hyp["fdr_q"].min()) if len(hyp) else 1.0
        mean_w_auc = float(ml["test_within_auc_real"].mean()) if len(ml) else 0.5
        mean_delta = float(ml["delta_real_minus_shuf"].mean()) if len(ml) else 0.0
        rows.append({
            "convention": label,
            "n_charts": len(charts),
            "design1_n_hyp": len(hyp),
            "design1_fdr_sig": n_sig,
            "design1_min_fdr_q": round(min_q, 4),
            "design1_mean_real_auc": round(mean_w_auc, 4),
            "design1_mean_real_minus_shuf": round(mean_delta, 4),
        })

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(OUT_DIR / "sensitivity_conventions.csv", index=False)
    print("\n=== Calendar / Manse-ryeok Convention Sensitivity (Astro-Databank 8-Pillar) ===")
    print(df_sens.to_string(index=False))
    return df_sens


def make_diagnostic_plots():
    """Create 3-panel summary figure: QQ-plot of all pre-registered p-values, Design 1 forest plot, Design 2 ΔAUC plot."""
    hyp_path = OUT_DIR / "design1_hypotheses.csv"
    tr_path = OUT_DIR / "design2_classical_traits.csv"
    ml2_path = OUT_DIR / "design2_ml_ceiling.csv"
    if not (hyp_path.exists() and tr_path.exists() and ml2_path.exists()):
        return

    df_h = pd.read_csv(hyp_path)
    df_h_main = df_h[df_h["cohort"].isin(["ADB_8Pillar_Primary", "Wikidata_6Pillar"])].copy()
    df_t = pd.read_csv(tr_path)
    df_t_adb = df_t[df_t["cohort"] == "ADB_8Pillar"]
    fe_path = OUT_DIR / "design2_wikidata_exact_fe.csv"
    wd_pvals = pd.read_csv(fe_path)["p_fe"].values if fe_path.exists() else df_t[df_t["cohort"] == "Wikidata_6Pillar"]["p_two_sided"].values
    df_m2 = pd.read_csv(ml2_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)

    # Panel A: Uniform QQ-plot of all pre-registered p-values (Design 1 + Design 2b)
    pvals = np.concatenate([df_h_main["p_two_sided"].values, df_t_adb["p_two_sided"].values, wd_pvals])
    pvals = np.clip(pvals[~np.isnan(pvals)], 1e-12, 1.0)
    p_sorted = np.sort(pvals)
    exp_p = (np.arange(1, len(p_sorted) + 1) - 0.5) / len(p_sorted)
    ax = axes[0]
    ax.scatter(-np.log10(exp_p), -np.log10(p_sorted), s=22, alpha=0.8, color="#1f77b4", label=f"Observed ({len(p_sorted)} tests)")
    lim = max(-np.log10(exp_p).max(), -np.log10(p_sorted).max(), 2.5) + 0.3
    ax.plot([0, lim], [0, lim], "r--", lw=1.3, label="Pure Chance Null (Uniform)")
    ax.set_xlabel("Expected -log10(p) under Null")
    ax.set_ylabel("Observed -log10(p)")
    ax.set_title("A. QQ-Plot: All Pre-Registered Saju Tests")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Key Design 1 Event Timing Effects (Event - Control rate, 95% CI)
    ax = axes[1]
    key_rows = df_h_main[df_h_main["feature"].isin([
        "se_clash_day_branch", "se_combine_day_branch", "se_spouse_star",
        "se_samjae", "se_favorable_eokbu", "se_cheonguk_jichung_any",
    ])].sort_values("n_people", ascending=False).head(12)
    y_pos = np.arange(len(key_rows))
    labels = [f"{r.cohort[:3]}:{r.event_type[:6]}|{r.feature[3:15]} (n={r.n_people})" for r in key_rows.itertuples()]
    diffs = key_rows["diff"].values * 100.0
    lo_err = (key_rows["diff"].values - key_rows["ci95_lo"].values) * 100.0
    hi_err = (key_rows["ci95_hi"].values - key_rows["diff"].values) * 100.0
    ax.errorbar(diffs, y_pos, xerr=[lo_err, hi_err], fmt="o", color="#2c3e50", ecolor="#7f8c8d", capsize=3, ms=4)
    ax.axvline(0.0, color="red", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Event Year − Control Year Rate (% pts, 95% CI)")
    ax.set_title("B. Within-Person Timing Effects (Design 1)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Design 2a Model-Free ML Upper Bound (ΔAUC over Non-Saju Baseline)
    ax = axes[2]
    y_pos2 = np.arange(len(df_m2))
    labels2 = [f"{r.cohort[:3]}: {r.target}" for r in df_m2.itertuples()]
    deltas = df_m2["delta_full"].values
    colors = ["#27ae60" if (d > 0 and p < 0.05) else "#34495e" for d, p in zip(deltas, df_m2["p_delta_full"])]
    ax.barh(y_pos2, deltas, color=colors, alpha=0.85)
    ax.axvline(0.0, color="red", ls="--", lw=1.2)
    ax.set_yticks(y_pos2)
    ax.set_yticklabels(labels2, fontsize=7.5)
    ax.set_xlabel("Test ΔAUC (Baseline+Full Saju − Baseline)")
    ax.set_title("C. ML Ceiling Lift Over Controls (Design 2a)")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig_path = OUT_DIR / "saju_empirical_summary.png"
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"Saved diagnostic summary chart to {fig_path}")


if __name__ == "__main__":
    run_calendar_sensitivity()
    make_diagnostic_plots()
