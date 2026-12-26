"""Figures 1-3 from the result tables."""
from common import *
import matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({"font.family": "Helvetica", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.linewidth": .6, "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919", "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
B, O, A, GY = "#257de0", "#f47230", "#00b894", "#9c9c9c"; OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
def save(f, n): f.savefig(OUT / f"{n}.pdf", bbox_inches="tight"); f.savefig(OUT / f"{n}.png", dpi=300, bbox_inches="tight"); plt.close(f)
dot = dict(ms=6, mec="white", mew=.8, ls="none")
NM = {"athlete": "Athlete", "politician": "Politician", "scientist": "Scientist", "actor": "Actor", "writer": "Writer", "composer_musician": "Composer"}
def fig1():
    from occ_common import truncated, complete
    T, C = truncated(), complete(); f = plt.figure(figsize=(7, 5.6)); G = f.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=.5, wspace=.3); b = np.arange(1920, 1996, 1)
    for i, o in enumerate(("politician", "writer")):
        ax = f.add_subplot(G[0, i])
        for d, c, l in ((C, GY, "Complete"), (T, B, "Row-limited query")): y = d.birth_year[d["o_" + o] == 1]; h = np.histogram(y, b)[0] / len(y) * 100; ax.stairs(h, b, color=c, lw=1.6, label=f"{l} (n = {len(y):,})")
        ax.set(xlabel="Birth year", ylabel="Share of sample (%)", title=f"{'ab'[i]}  {NM[o]}s", xlim=(1919, 1996)); ax.legend(frameon=False, loc="upper right")
    ax = f.add_subplot(G[1, 0]); q = pd.read_csv(RES / "placebo_crosssection.csv"); y = np.arange(6)[::-1]
    ax.axvline(5, color="#666666", lw=.8, ls=(0, (3, 3)))
    for k, (s, col, c, m, l) in enumerate((("capped, as returned", "logit", O, "s", "Row-limited, smooth covariates"), ("random order, same cap", "logit", B, "o", "Random sample, smooth covariates"), ("capped, as returned", "fe", A, "D", "Row-limited, exact strata"))):
        v = q[q["sample"] == s].set_index("occupation")[col].reindex(list(NM)) * 100; ax.plot(v, y + (0, .2, -.2)[k], marker=m, color=c, label=l, **dot)
    ax.set(yticks=y, yticklabels=list(NM.values()), xlim=(0, 68), xlabel="Arbitrary rules with p < .05 (%)", title="c  False-positive rate, 1,000 arbitrary rules"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.42, -.2), handletextpad=.2)
    ax = f.add_subplot(G[1, 1]); t = pd.read_csv(RES / "truncation_curve.csv")
    for n, col, c, m, l in (("date order", "fpr_smooth", O, "s", "Date order, smooth covariates"), ("random order", "fpr_smooth", B, "o", "Random order, smooth covariates"), ("date order", "fpr_strata", A, "D", "Date order, exact strata")):
        v = t[t.order == n].sort_values("K"); ax.plot(v.K, v[col] * 100, color=c, lw=1.6, marker=m, ms=5.5, mec="white", mew=.8, label=l)
    ax.axhline(5, color="#666666", lw=.8, ls=(0, (3, 3))); ax.set_xscale("log"); ax.set_xticks([1000, 2000, 4000, 8000, 16000], ["1,000", "2,000", "4,000", "8,000", "16,000"]); ax.minorticks_off(); ax.set(ylim=(0, 68), xlabel="Row limit per occupation", ylabel="Arbitrary rules with p < .05 (%)", title="d  Simulated row limits"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.2), handletextpad=.4)
    save(f, "fig1_truncation")
def fig2(mode):
    R = pd.read_csv(RES / f"timing_ml_{mode}.csv"); R = R[(R.model != "placebo") & (R.referent == "original")]; ev = [("WD", "death_sudden", "Sudden death"), ("WD", "marriage", "Marriage"), ("WD", "divorce", "Divorce"), ("WD", "career_peak", "Major award"), ("EA", "death_all", "Death, East Asia"), ("EA", "marriage", "Marriage, East Asia"), ("EA", "divorce", "Divorce, East Asia")]; f, X = plt.subplots(1, 2, figsize=(7, 3.1), gridspec_kw=dict(wspace=.28, width_ratios=[1.15, 1])); ax = X[0]; ax.axvline(.5, color="#666666", lw=.8, ls=(0, (3, 3)))
    for i, (c, e, l) in enumerate(ev):
        y = 6 - i; d = R[(R.cohort == c) & (R.event == e)]; s = d[(d.model == "relational") & (d.seed > 0)].auc; ax.plot([s.min(), s.max()], [y - .13] * 2, color=O, lw=5, alpha=.45, solid_capstyle="round", label="20 shuffled charts (range)" if i == 0 else None); ax.plot(d[(d.model == "relational") & (d.seed == 0)].auc, [y - .13], marker="o", color=B, label="Own chart, relational features" if i == 0 else None, **dot); ax.plot(d[d.model == "calendar only"].auc, [y + .2], marker="D", color=A, label="Calendar year only, no chart" if i == 0 else None, **dot)
    ax.set(yticks=range(7), yticklabels=[l for *_, l in ev][::-1], xlabel="Held-out within-person concordance", title="a  Observed events"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.35, -.2))
    ax = X[1]; q = pd.read_csv(RES / "clustering_simulation.csv"); g = q[q.referent == "stratified"].groupby(["model", "spike_share"]).auc.mean()
    for m, c, k, l in (("calendar only", A, "D", "Calendar year only, no chart"), ("relational, shuffled", O, "s", "Shuffled chart"), ("relational, own chart", B, "o", "Own chart")): v = g[m]; ax.plot(v.index * 100, v, color=c, marker=k, lw=1.6, ms=5.5, mec="white", mew=.8, label=l)
    ax.axhline(.5, color="#666666", lw=.8, ls=(0, (3, 3))); ax.set(xlabel="Events falling in one four-year spike (%)", ylabel="Concordance", title="b  Simulated events, no chart effect", ylim=(.48, .68)); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.2)); save(f, "fig2_calendar")
def fig3():
    f, X = plt.subplots(1, 2, figsize=(7.4, 4.3), gridspec_kw=dict(wspace=.8, width_ratios=[1, 1.05])); ax = X[0]; e = pd.read_csv(RES / "omnibus_complete_envelope.csv"); L = lambda v: -np.log10(np.clip(v, 1e-12, 1)); x = L(e["rank"] / (len(e) + 1)); ax.fill_between(x, L(e.hi_sim), L(e.lo_sim), color="#efefef", lw=0, label="Simultaneous 95% band"); ax.fill_between(x, L(e.hi_point), L(e.lo_point), color="#d4d4d4", lw=0, label="Pointwise 95% band"); ax.plot(x, L(e["median"]), color="#666666", lw=.9, label="Permutation median"); ax.plot(x, L(e.p_obs), marker="o", color=B, ms=4, mec="white", mew=.5, ls="none", label=f"{len(e)} rules")
    ax.set(xlabel="Expected $-$log$_{10}$ p (uniform)", ylabel="Observed $-$log$_{10}$ p", title="a  All rules", ylim=(0, 5)); ax.legend(frameon=False, loc="upper left")
    ax = X[1]; h = pd.read_csv(RES / "headline_complete.csv"); h = h.iloc[::-1].reset_index(drop=True); y = np.arange(len(h)); ax.barh(y, 2 * h.margin_pp, left=-h.margin_pp, height=.82, color="#efefef", label="Equivalence margin"); ax.axvline(0, color="#666666", lw=.8); ax.hlines(y, h.lo, h.hi, color=B, lw=1.6); ax.plot(h.est_pp, y, marker="o", color=B, label="Estimate, 95% CI", **dot); ax.set(yticks=y, yticklabels=h.claim.str.replace(' with day branch', '\nwith day branch'), xlabel="Difference from reference (percentage points)", title="b  Sixteen headline claims", ylim=(-.6, len(h) - .4)); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, -.12)); save(f, "fig3_rules")
if __name__ == "__main__":
    for a in sys.argv[1:] or ["fig1", "fig2", "fig3"]: (fig2("complete") if a == "fig2" else fig2("capped") if a == "fig2c" else globals()[a]())
