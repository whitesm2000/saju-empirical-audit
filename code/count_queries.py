"""Uncapped row counts for each original query (serial, with back-off)."""
import time, pandas as pd
from pathlib import Path
import fetch_complete_cohorts as f
rows = []
for k, (lim, q) in f.COUNTS.items():
    q = q.replace("AS ?n)", "AS ?total)"); v = err = None
    for a in range(6):
        try: v = int(f.run(q).iloc[0, 0].split("^")[0].strip('"')); err = ""; break
        except Exception as e: err = str(e)[:40]; time.sleep(6 * (a + 1))
    rows.append((k, lim, v, err)); time.sleep(1.5)
d = pd.DataFrame(rows, columns=["query", "limit", "uncapped_rows", "error"]); d["hits_cap"] = d.uncapped_rows > d.limit
d.to_csv(f.HERE / "results/query_caps.csv", index=False); print(d.to_string())
