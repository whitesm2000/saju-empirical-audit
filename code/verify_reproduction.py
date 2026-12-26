"""Check the vectorised pipeline against the archived rule-test tables."""
from common import *
def go(c, df, etc="event_type", pre=""):
    worst = 0
    for et, g in df.groupby(etc):
        e, k = c.delta([pre + f for f in g.feature], et); p, _ = tp(e - k)
        worst = max(worst, np.abs(p - g.p_two_sided.to_numpy()).max()); assert len(e) == g.iloc[0].get("n_people"), (et, len(e))
    return worst
G = Cohort("wd_people.parquet", "wd_events.parquet"); print("global", go(G, pd.read_csv(OLD / "annual_global.csv")), len(G.E), G.all_events)
A = Cohort("ea_people.parquet", "ea_events.parquet"); print("ea", go(A, pd.read_csv(OLD / "annual_east_asia.csv")), len(A.E), A.all_events)
F = Cohort("wd_family_people.parquet", "wd_family_events.parquet"); print("family", go(F, pd.read_csv(OLD / "family.csv"), pre="yk_"), len(F.E), F.all_events)
