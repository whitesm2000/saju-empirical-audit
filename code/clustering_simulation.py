"""Simulated event histories without any chart effect: how event-year clustering drives apparent timing AUC."""
import timing_artifacts as ta
from timing_artifacts import *
def make(w, seed, n=16000):
    g = np.random.default_rng(seed); ey = np.where(g.random(n) < w, g.integers(1942, 1946, n), g.integers(1924, 2020, n)); b = np.clip(ey - g.integers(18, 80, n), 1881, 1999); days = np.array([D.date(int(y), 1, 1).toordinal() for y in b]) + g.integers(0, 365, n); dt = [D.date.fromordinal(int(x)) for x in days]
    P = pd.DataFrame({"person_id": [f"s{i}" for i in range(n)], "gender": np.where(g.random(n) < .5, "F", "M"), "birth_year": [x.year for x in dt], "birth_month": [x.month for x in dt], "birth_day": [x.day for x in dt], "death_year": np.nan}); P["split"] = np.where(g.random(n) < .5, "train", "test")
    E = P[["person_id", "split", "gender", "birth_year", "death_year"]].assign(event_type="death_sudden", event_year=ey, event_month=7, event_day=1); return P, E
def job2(a):
    w, sd = a; o = []
    for ref in ("original", "bidirectional", "stratified"):
        c = Cohort(*make(w, sd), referent=ref); cal = lambda r, y: np.column_stack([(y - 1984) % 10, (y - 1984) % 12]).astype(np.float32)
        for m, f in (("calendar only", cal), ("relational, own chart", chartfeat(c, SH, 0)), ("relational, shuffled", chartfeat(c, SH, 7))): o.append((w, sd, ref, m, auc(c, "death_sudden", f).mean()))
    return o
if __name__ == "__main__":
    with Pool(6) as p: r = pd.DataFrame(sum(p.map(job2, [(w, s) for w in (0, .05, .1, .2, .4) for s in range(4)], chunksize=1), []), columns=["spike_share", "seed", "referent", "model", "auc"])
    r.to_csv(RES / "clustering_simulation.csv", index=False); print(r.groupby(["referent", "model", "spike_share"]).auc.agg(["mean", "std"]).round(4).unstack().to_string())
