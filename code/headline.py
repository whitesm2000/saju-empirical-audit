"""The sixteen headline claims: effect in percentage points, base rate, equivalence test at the claim's own margin,
Bayes factors with every prior scale expressed in percentage points. usage: headline.py {capped|complete}"""
from common import *
from scipy import integrate, special
MODE = sys.argv[1]; T = pd.read_csv(RES / f"omnibus_{MODE}_tests.csv")
C = [("Eminence","eminence","-","has_gwigyeok","Noble pattern (Gwigyeok)",1.0,"+"),("Eminence","eminence","-","has_dohwa","Peach Blossom (Dohwa)",1.0,"+"),("Eminence","eminence","-","is_gwoegang","Gwoegang day pillar",1.0,"+"),
 ("Annual timing","annual WD","marriage","se_combine_day_branch","Marriage: year combines with day branch",1.0,"+"),("Annual timing","annual WD","marriage","se_spouse_star","Marriage: spouse-star year",1.0,"+"),
 ("Annual timing","annual WD","divorce","se_clash_day_branch","Divorce: year clashes with day branch",1.0,"+"),("Annual timing","annual WD","divorce","se_samjae","Divorce: Samjae year",1.0,"+"),
 ("Annual timing","annual WD","death_sudden","se_samjae","Sudden death: Samjae year",1.0,"+"),("Annual timing","annual WD","death_sudden","se_clash_day_branch","Sudden death: year clashes with day branch",1.0,"+"),
 ("Family events","annual FAM","father_death","se_pyeonjae_father","Father's death: father-star year",1.5,"+"),("Family events","annual FAM","mother_death","se_jeongin_mother","Mother's death: mother-star year",1.5,"+"),("Family events","annual FAM","child_birth","se_child_star","Child's birth: child-star year",1.5,"+"),
 ("Couples","pairing","-","day_stem_combine","Spouses: day stems combine",1.0,"+"),("Couples","pairing","-","day_branch_yukhap","Spouses: day branches combine",1.0,"+"),("Couples","pairing","-","day_branch_clash","Spouses: day branches clash",1.0,"-"),("Couples","pairing","-","day_branch_wonjin","Spouses: day branches in Wonjin",1.0,"-")]
def jzs(t, n, r):
    v = n - 1; f = lambda d: stats.nct.pdf(t, v, d * np.sqrt(n)) * stats.cauchy.pdf(d, 0, r)
    g = lambda u: (1 + n * u * r * r) ** -.5 * (1 + t * t / ((1 + n * u * r * r) * v)) ** (-(v + 1) / 2) * (2 * np.pi) ** -.5 * u ** -1.5 * np.exp(-1 / (2 * u))
    return (1 + t * t / v) ** (-(v + 1) / 2) / integrate.quad(g, 0, np.inf, limit=400)[0]
o = []
for dom, fam, oc, rule, lab, mg, sg in C:
    r = T[(T.family == fam) & (T.outcome == oc) & (T.rule.str.replace("^yk_", "", regex=True) == rule)]
    if len(r) != 1: print("!!", fam, oc, rule, T[(T.family == fam) & (T.outcome == oc)].rule.tolist()); continue
    r = r.iloc[0]; d, se = 100 * r.est, 100 * r.se; t = d / se; sd = se * np.sqrt(r.n); q = stats.norm
    w = 3; pr = stats.norm(0, w * mg); v = 1 / (1 / se**2 + 1 / (w * mg)**2); po = stats.norm(v * d / se**2, v**.5)
    o.append(dict(domain=dom, claim=lab, predicted=sg, n=r.n, reference_pp=100 * (r.reference if fam == 'eminence' else r.null_mean), est_pp=d, se_pp=se, lo=d - 1.96 * se, hi=d + 1.96 * se, p=r.p, q_family=r.q_family, margin_pp=mg, p_tost=max(q.sf((d + mg) / se), q.cdf((d - mg) / se)),
        prior_scale_pp_r707=.7071 * sd, prior_scale_pp_r10=.1 * sd, BF01_r707=jzs(t, r.n, .7071), BF01_r10=jzs(t, r.n, .1), BF01_margin_prior=np.exp(stats.norm.logpdf(d, 0, se) - stats.norm.logpdf(d, 0, np.hypot(se, mg))), post_prob_inside=po.cdf(mg) - po.cdf(-mg), prior_prob_inside=pr.cdf(mg) - pr.cdf(-mg)))
o = pd.DataFrame(o); o["equivalent"] = o.p_tost < .05; o.to_csv(RES / f"headline_{MODE}.csv", index=False); print(o.round(3).to_string()); print("equivalent", o.equivalent.sum(), "of", len(o))
