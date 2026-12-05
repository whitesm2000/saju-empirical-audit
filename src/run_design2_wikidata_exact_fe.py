from __future__ import annotations

import pandas as pd
from statsmodels.stats.multitest import multipletests

from paths import DATA_DIR, OUT_DIR
from run_design2_ceiling import build_feature_table
from run_east_asian_and_personality import exact_within_cell_ols


def regenerate() -> pd.DataFrame:
    traits = pd.read_csv(OUT_DIR / "design2_classical_traits.csv")
    specs = traits.loc[traits["cohort"] == "Wikidata_6Pillar"]
    if len(specs) != 10 or specs.duplicated(["target", "feature"]).any():
        raise ValueError("Expected ten unique Wikidata classical trait tests")
    # Pin the cohort to distributed wd_people; the balanced cache is not distributed.
    people = pd.read_parquet(DATA_DIR / "wd_people.parquet")
    people = people.loc[people["occ_group"] != "other"].copy()
    print("Occupation input: wd_people.parquet, excluding occ_group=other")
    features = build_feature_table(people, is_adb=False)
    gkeys = ["birth_year", "birth_month", "ctrl_gender"]
    print("FE cells: (birth_year, birth_month, gender); no country")
    rows = []
    for spec in specs.itertuples(index=False):
        if not spec.target.startswith("is_occ_"):
            raise ValueError(f"Unexpected occupation target: {spec.target}")
        occupation = spec.target.removeprefix("is_occ_")
        features[spec.target] = (features["occ_group"] == occupation).astype(int)
        fit = exact_within_cell_ols(features, spec.target, spec.feature, gkeys)
        rows.append({"target": spec.target, "feature": spec.feature, "desc": spec.description, **fit})
    result = pd.DataFrame(rows)
    result["fdr_q_fe"] = multipletests(result["p_fe"].values, method="fdr_bh")[1]
    return result


def main():
    result = regenerate()
    output = OUT_DIR / "design2_wikidata_exact_fe.csv"
    result.to_csv(output, index=False)
    print("Full canonical CSV:")
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
