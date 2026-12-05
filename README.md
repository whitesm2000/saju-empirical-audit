# Empirical Evaluation of Four Pillars of Destiny (사주명리학 / BaZi) Across 88,351 Individuals

This repository contains the reproducible Python analysis pipeline, astronomical Manse-ryeok (만세력) engine, aggregate result tables, and publication figures accompanying the manuscript:

> **Large-Scale Empirical Audit of Four Pillars of Destiny (Saju / BaZi) Across 88,351 Individuals Reveals Null Predictive Validity**

## Key Results at a Glance

* **Total sample:** 88,351 unique CC0 Wikidata public figures (including 22,501 East Asians and 7,820 South Koreans), 67,636 dated life events, and 4,327 real married/divorced couples. Wikidata records birth dates but not birth times, so the six date-based characters (Year, Month, Day pillars) are tested.
* **Omnibus classical rules:** **0 / 129** pre-registered classical Saju rules survived Benjamini–Hochberg FDR correction (`q < 0.05`), within families or pooled (pooled minimum `q = 0.378`). The 129 p-values are consistent with the Uniform(0,1) null (**Kolmogorov–Smirnov D = 0.077, p = 0.403**; median `p = 0.522`).
* **Positive Bayesian & equivalence evidence for the null:** JZS Bayes factors across 16 headline claims range from **BF01 = 13.3 to 213.5**, with 12 of 16 claims statistically equivalent to zero within **±1.0–1.5 percentage points** (TOST).
* **Model-free ML ceilings:** LightGBM extracted no predictive signal beyond smooth non-Saju `(birth_year, day_of_year, gender, country)` controls for 11 occupational targets or lifespan, and real natal charts never beat shuffled strangers' charts in within-person event timing (0/7).

## Repository Structure

```text
├── src/                # Deterministic Manse-ryeok engine & study scripts
├── results/            # Aggregate statistical result CSVs (no individual records)
├── figures/            # 300-DPI PNG and vector PDF manuscript figures
├── requirements.txt    # Pinned Python dependencies
├── LICENSE             # MIT License (code) / CC0 (aggregate tables)
└── README.md
```

## Data Availability

* Every cohort (events, East Asian/Korean cohort, family 육친 events, and 4,327 couples) is **CC0 public domain** and reproduces directly via live Wikidata SPARQL queries in `src/build_datasets.py`, `src/fetch_wd_marriage.py`, `src/fetch_til_death_couples.py`, `src/run_east_asian_and_personality.py`, and `src/run_wave1_yukchin_family.py`.
* No third-party licensed records are used or redistributed.

## Quick Reproduction

The exact-FE generator requires `data/wd_people.parquet` from `src/build_datasets.py` and the committed `results/design2_classical_traits.csv` test specifications.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/saju_engine.py          # astronomical verification
python src/validate_engine.py
python src/run_design2_wikidata_exact_fe.py
python src/recompute_wd_only.py    # omnibus FDR, KS, Bayes-factor and ML summary numbers
python src/generate_pub_figures.py # regenerate Figures 1-3 from results/*.csv
```
