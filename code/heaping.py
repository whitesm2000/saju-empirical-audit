"""Recorded birth dates are not uniform over the days of a month: observed over expected by day of month and weekday, everyone in the complete data."""
from omnibus import *
from omnibus import _ym, _dm, _d
w = np.bincount(frames("complete")["people_ord"] - O0, minlength=len(NAT)); e = (np.bincount(_ym - MO, w) / (ML - 1))[_ym - MO] * (_dm != 1); wd = np.array([d.weekday() for d in _d]); o = [("day", k, w[_dm == k].sum() / e[_dm == k].sum()) for k in range(2, 32)] + [("weekday", k, w[wd == k].sum() / e[wd == k].sum()) for k in range(7)]
pd.DataFrame(o, columns=["kind", "value", "ratio"]).to_csv(RES / "heaping.csv", index=False); print(pd.DataFrame(o).round(3).to_string())
