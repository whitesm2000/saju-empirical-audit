# Empirical Evaluation of Four Pillars of Destiny (사주명리학 / BaZi) Across 92,610 Individuals and Frontier AI Models

This repository contains the complete, reproducible Python analysis pipeline, astronomical Manse-ryeok (만세력) engine, aggregate result tables, and publication figures accompanying the manuscript:

> **No Predictive Signal in Four Pillars of Destiny (Saju / BaZi) Across 92,610 Individuals, and How LLMs Hallucinate Accuracy via Date-Decoding Contamination**

## Key Results at a Glance

* **Total sample:** 92,610 unique individuals (88,351 CC0 Wikidata public figures + 4,259 birth-certificate/civil-registry verified Rodden AA/A 8-pillar records), 72,300 dated life events, and 4,327 real married/divorced couples.
* **Omnibus classical rules:** **0 / 282** pre-registered classical Saju rules survived Benjamini–Hochberg FDR correction (`q < 0.05`). The 282 p-values closely match the pure-chance Uniform(0,1) null (**Kolmogorov–Smirnov D = 0.0318, p = 0.9296**; median `p = 0.481`).
* **Positive Bayesian & equivalence proof of the null:** JZS Bayes factors across headline claims range from **$BF_{01} = 20.6$ to $213.5$** (Strong to Decisive evidence *for* the null), with Two One-Sided Equivalence Tests (TOST) bounding true effects within **±1.0–1.5% points**.
* **Model-free ML ceilings & 5-school shootout:** Neither LightGBM, L2-regularized Logistic Regression, nor a 340-dim One-Hot + Pairwise-Modular Neural MLP extracted predictive signal beyond smooth non-Saju `(birth_year, day_of_year, gender, country)` controls. All 5 major Korean Saju schools (억부, 격국/자평진전, 조후/궁통보감, 신살/12운성, 합충형파해) showed negative mean out-of-sample ΔAUC.
* **LLM Forensic Contamination Discovery:** In blinded 1-vs-4 chart matching (chance = 20.0%), online frontier LLMs achieved **57–59%** overall (**97.8%** on recognized high-confidence figures) by recognizing biographies, looking up birthdates, and reverse-converting them into Hanja Saju pillars. Strictly offline on non-Wikipedia subjects with exact-same-birth-year decoys, pooled accuracy across 3 frontier readers (OpenAI `gpt-6.1-sol`, OpenAI `gpt-6.2-astra`, Google Gemini Neon) collapsed to **45 / 210 = 21.4%** (`p = 0.328`), even while `sol` and `astra` agreed on the Saju rules **62.5%** of the time (`κ = +0.531`).

## Repository Structure

```text
release_repo/
├── src/                # Deterministic Manse-ryeok engine & all study scripts
├── results/            # Aggregate statistical result CSVs (zero individual PII/ADB records)
├── figures/            # 300-DPI PNG and vector PDF manuscript figures
├── requirements.txt    # Exact pinned Python dependencies
├── LICENSE             # MIT License (code) / CC0 (aggregate tables)
└── README.md
```

## Licensing & Data Availability Note

* **Zero restricted third-party records are redistributed in this repository.** Specifically, no Astro-Databank XML exports, individual birth records, or biographies are included.
* The full **88,351-person Wikidata cohort** (events, East Asian/Korean cohort, family 육친 events, and 4,327 couples) is 100% **CC0 public domain** and reproduces directly via live Wikidata SPARQL queries in `src/build_datasets.py`, `src/fetch_wd_marriage.py`, `src/fetch_til_death_couples.py`, `src/run_east_asian_and_personality.py`, and `src/run_wave1_yukchin_family.py`.
* Researchers wishing to reproduce the optional 8-pillar Rodden AA/A validation arm should obtain an official research XML export directly from Astrodienst AG (`https://www.astro.com/astro-databank`).

## Quick Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/saju_engine.py          # astronomical verification
python src/generate_pub_figures.py # regenerate Figures 1-4 from results/*.csv
```
