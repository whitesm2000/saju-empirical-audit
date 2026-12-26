"""Pre-compute natal and timing feature tables once per unique birth date with the calendar engine."""
import sys, datetime as D
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent; ROOT = HERE

import calendar_engine as se
from rules import wolun_features, yukchin_year_features, extract_special_features
DATA = ROOT / "data"
def chart(d, g): return se.compute_saju_from_jd(se.gregorian_to_jd_ut(d.year, d.month, d.day, 12.0), gender=g, has_time=False, use_true_solar=False)
def natal(o):
    d = D.date.fromordinal(o); c = chart(d, "M"); nf = se.extract_natal_features(c)
    return o, nf, extract_special_features(c, nf), (*c.year, *c.month, *c.day)
def timing(o):
    d = D.date.fromordinal(o); out = []
    for g in "MF":
        c = chart(d, g); nf = se.extract_natal_features(c)
        out.append([[*se.extract_year_timing_features(c, nf, 1984 + k).values(), *yukchin_year_features(c, nf, 1984 + k).values()] for k in range(60)])
        out.append([[*wolun_features(c, nf, k % 10, k % 12).values()] for k in range(60)])
    f = lambda x: np.rint(np.array(x) * 10).astype(np.uint8)
    return f([out[0], out[2]]), f([out[1], out[3]])
if __name__ == "__main__":
    allo = list(range(D.date(1879, 12, 1).toordinal(), D.date(2025, 12, 31).toordinal())); u = [o for o in allo if o < D.date(2006, 1, 1).toordinal()]
    c0 = chart(D.date(1950, 5, 5), "M"); nf0 = se.extract_natal_features(c0)
    fy = [*se.extract_year_timing_features(c0, nf0, 1984), *["yk_" + k for k in yukchin_year_features(c0, nf0, 1984)]]
    fm = list(wolun_features(c0, nf0, 0, 0))
    with Pool(8) as p:
        na = p.map(natal, allo, chunksize=300); tm = p.map(timing, u, chunksize=100)
    N = pd.DataFrame([{"ord": o, **nf, **{"sp_" + k: v for k, v in sp.items()}} for o, nf, sp, _ in na])
    N[["ys", "yb", "ms", "mb", "ds", "db"]] = [x[3] for x in na]
    N.to_parquet(HERE / "data/natal.parquet", index=False)
    np.savez(HERE / "data/timing.npz", ords=np.array(u), Y=np.stack([a for a, _ in tm]), M=np.stack([b for _, b in tm]), fy=np.array(fy), fm=np.array(fm))
    print(len(N), len(u), len(fy), len(fm))
