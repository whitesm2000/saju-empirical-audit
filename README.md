# Code and data for "Calendar confounding and truncated queries in biographical knowledge graphs"

Ju-un (Julian) Park, Independent Researcher, United States

Code and data for the manuscript "Calendar confounding and truncated queries in biographical knowledge graphs: a negative-control audit using astrology".

This version replaces the earlier contents of this repository. The earlier analysis used queries that had been cut off by row limits and read year-only dates as 1 January, and its results should not be used. The manuscript explains the errors and the corrections.

All personal records come from Wikidata (CC0) and are identified by Wikidata item number. They contain no names.

## Contents
- `data/`: row-limited retrieval of 4 December 2026 (people, events, families, couples)
- `raw/`: complete query results from a dump last modified on 27 November 2026 (`provenance.json`)
- `code/`: analysis scripts; `calendar_engine.py` computes the pillars, `rules.py` the additional rules
- `archived_tables/`: rule lists and results of the earlier row-limited analysis
- `results/`, `figures/`: outputs used in the paper

## Reproduction
Python 3.12 with `requirements.txt`. From `code/`:

1. `python build_tables.py` (writes `data/natal.parquet` and `data/timing.npz`; needed first)
2. `python verify_reproduction.py` (checks the pipeline against the archived tables)
3. `python occupation.py`, `placebo_crosssection.py`, `truncation_curve.py`, `occupation_ml.py`, `day_pillar_joint.py`, `day_cycle_scan.py [weekday]`, `actor_probe.py`, `weekday_occupation.py`, `same_date_pairs.py`
4. `python omnibus.py capped 5000` and `python omnibus.py complete 5000`; `python headline.py capped` and `complete`; `python placebo_families.py capped 1000` and `complete 1000`; `python heaping.py`; `python divorce_replication.py`. `results/omnibus_complete_*_uniform_day.csv` are from an earlier version of `omnibus.py` that gave every day of the birth month equal probability (Section 3.3)
5. `python timing_artifacts.py capped` and `complete`; `python clustering_simulation.py`
6. `python flow.py`; `python figures.py`

`fetch_complete_cohorts.py`, `count_queries.py` and `fetch_complete_events.py` repeat the retrieval. The endpoint serves the latest dump, so later runs will return different rows; use the files in `raw/` to reproduce the paper. "Capped" in file names means row-limited.
