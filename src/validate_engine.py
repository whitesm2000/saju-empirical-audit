from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from lunar_python import Solar

import saju_engine as se
from paths import OUT_DIR


def pillar_hanja(pillar):
    return se.STEMS_HANJA[pillar[0]] + se.BRANCHES_HANJA[pillar[1]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = datetime(2024, 2, 4, 8, 26, 53, tzinfo=timezone.utc)
    target_jd = se.gregorian_to_jd_ut(2024, 2, 4, 8 + 26 / 60 + 53 / 3600)
    engine_jd = se.find_solar_term_jd(se.gregorian_to_jd_ut(2024, 2, 4, 12), 315.0)
    error_seconds = (engine_jd - target_jd) * 86400
    engine_instant = target + timedelta(seconds=error_seconds)
    pd.DataFrame([{
        "reference_utc": target.isoformat(), "engine_utc": engine_instant.isoformat(),
        "error_seconds": error_seconds,
    }]).to_csv(OUT_DIR / "engine_lichun_validation.csv", index=False)
    print(f"2024 Lichun: {engine_instant.isoformat()}, error_seconds={error_seconds:.6f}")
    rng = np.random.default_rng(20261205)
    start = datetime(1900, 1, 1)
    end = datetime(2025, 1, 1)
    seconds = rng.integers(0, int((end - start).total_seconds()), size=500)
    rows = []
    for offset in seconds:
        local = (start + timedelta(seconds=int(offset))).replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        utc = local.astimezone(timezone.utc)
        jd = se.gregorian_to_jd_ut(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60 + utc.second / 3600)
        chart = se.compute_saju_from_jd(
            jd, lon_deg=local.utcoffset().total_seconds() / 3600 * 15,
            has_time=False, use_true_solar=False,
        )
        lunar = Solar.fromYmdHms(local.year, local.month, local.day, local.hour, local.minute, local.second).getLunar()
        row = {"local_timestamp": local.isoformat(), "timezone": "Asia/Shanghai", "utc_timestamp": utc.isoformat(),
               "day_boundary": "midnight (Wikidata date-only convention)"}
        for name, expected in [("year", lunar.getYearInGanZhiExact()),
                               ("month", lunar.getMonthInGanZhiExact()),
                               ("day", lunar.getDayInGanZhiExact2())]:
            actual = pillar_hanja(getattr(chart, name))
            row[f"engine_{name}"] = actual
            row[f"lunar_{name}"] = expected
            row[f"match_{name}"] = actual == expected
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "engine_validation.csv", index=False)
    mismatches = {name: int((~result[f"match_{name}"]).sum()) for name in ("year", "month", "day")}
    print(f"Mismatch counts (n=500): {mismatches}")
    print(f"Any pillar mismatch: {(~result[['match_year', 'match_month', 'match_day']].all(axis=1)).sum()}/500")


if __name__ == "__main__":
    main()
