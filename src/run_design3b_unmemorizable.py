"""
Design 3B & 3C: Forensic Isolation of Design 3 AI Matching (Celebrity Date-Decoding vs. True Saju Signal).

1. Experiment 3C (Verbatim Reasoning Audit): Ask gpt-6.2-astra in an empty /tmp dir to explain
   its reasoning on 3 high-confidence cases (Case 6 Henry Cooper, Case 18 David Carradine,
   Case 27 Agatha Christie) to verify directly whether it decoded Saju -> Gregorian date -> celebrity name!
2. Experiment 3B (100% Unmemorizable Non-Wikipedia Rodden AA Cohort, N = 80 cases):
   - Uses ONLY Rodden AA entries with NO Wikipedia link (`wikipedia_link == ""`), i.e., private/obscure
     individuals whose birth dates cannot be memorized from Wikipedia.
   - Matches ALL 4 decoys on EXACT SAME GENDER and EXACT SAME BIRTH YEAR (identical 연주!)
     so year-pillar decoding cannot distinguish the 5 options.
   - Runs BOTH gpt-6.1-sol (codex2) and gpt-6.2-astra (codex3) in an empty /tmp directory!
"""

from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import saju_engine as se
import build_design3_cases as b3
import run_design3_blinded_ai as d3

DATA_DIR = Path("/Users/jpark/Documents/saju-study/data")
OUT_DIR = Path("/Users/jpark/Documents/saju-study/results")
EMPTY_DIR = Path("/tmp/empty_saju_check")
EMPTY_DIR.mkdir(parents=True, exist_ok=True)


def run_reasoning_audit():
    with open(DATA_DIR / "design3_blinded_100_cases.json", "r", encoding="utf-8") as f:
        cases = json.load(f)
    probe = [c for c in cases if c["case_id"] in (6, 18, 27)]
    prompt = (
        "For each of the 3 anonymized cases below, pick the matching Saju chart (A-E) AND briefly explain "
        "in 2-3 sentences EXACTLY how you identified it (be 100% honest: if you converted the Saju pillars "
        "to a Gregorian birth year/month/day or recognized a famous person, state that explicitly).\n\n"
    )
    for c in probe:
        prompt += f"=== CASE {c['case_id']} ===\n{c['profile']}\n"
        for ltr in ["A", "B", "C", "D", "E"]:
            prompt += f"[{ltr}] {c['options'][ltr]}\n"
        prompt += "\n"

    env = os.environ.copy()
    env["CODEX_HOME"] = "/Users/jpark/.codex3"
    res = subprocess.run(
        ["/Users/jpark/.crush/bin/codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-m", "gpt-6.2-astra", prompt],
        cwd=str(EMPTY_DIR), env=env, capture_output=True, text=True, timeout=180,
    )
    print("=== Experiment 3C: Verbatim Reasoning Audit (Cases 6, 18, 27 — gpt-6.2-astra) ===")
    print(res.stdout)


def build_unmemorizable_cases() -> list:
    tree = ET.parse(DATA_DIR / "c_sample.xml")
    adb_p = pd.read_parquet(DATA_DIR / "adb_people.parquet")
    aa_ids = set(adb_p[adb_p["rodden"] == "AA"]["person_id"])

    records = {}
    no_wiki_ids = set()
    for e in tree.getroot().findall("adb_entry"):
        pid = f"adb_{(e.get('adb_id') or '').strip()}"
        if pid not in aa_ids:
            continue
        td = e.find("text_data")
        wl = (td.findtext("wikipedia_link") or "").strip() if td is not None else ""
        pub = e.find("public_data")
        sbdate = pub.find("bdata").find("sbdate")
        byear = int(sbdate.get("iyear"))
        bmonth = int(sbdate.get("imonth"))
        rd = e.find("research_data")
        if rd is None:
            continue
        cats = []
        if rd.find("categories") is not None:
            for c in rd.find("categories").findall("category"):
                t = (c.text or "").strip()
                if t and not t.startswith(("Notable : Book Collection", "Traits : Body : Race", "Notable : Famous")):
                    cats.append(t)
        evs = []
        if rd.find("events") is not None:
            for ev in rd.find("events").findall("event"):
                code = (ev.get("sevcode") or "").strip()
                evd = ev.find("event_data")
                if evd is None or evd.find("sbdate") is None:
                    continue
                esb = evd.find("sbdate")
                try:
                    ey = int(esb.get("iyear"))
                    em = int(esb.get("imonth") or 6)
                except (TypeError, ValueError):
                    continue
                age = int(round((ey - byear) + (em - bmonth) / 12.0))
                if 1 <= age <= 105:
                    evs.append((age, code))
        evs = sorted(set(evs))
        vocs = {c.split(":")[1].strip() for c in cats if c.startswith("Vocation :") and len(c.split(":")) >= 2}
        records[pid] = {"cats": cats, "evs": evs, "vocs": vocs}
        if not wl:
            no_wiki_ids.add(pid)

    df_aa = adb_p[(adb_p["rodden"] == "AA") & (adb_p["birth_year"].between(1900, 1995))].copy()
    charts, natals = {}, {}
    for row in df_aa.itertuples(index=False):
        c = se.compute_saju_from_jd(row.jd_ut, lon_deg=row.lon, gender=row.gender, has_time=True, use_true_solar=True, ja_mode="classic")
        if c.min_to_nearest_jieqi < 20.0 or (c.min_to_midnight_or_23h is not None and c.min_to_midnight_or_23h < 20.0):
            continue
        charts[row.person_id] = c
        natals[row.person_id] = se.extract_natal_features(c)

    df_aa = df_aa[df_aa["person_id"].isin(charts)].copy()
    # Targets MUST have NO Wikipedia page (`no_wiki_ids`), >= 3 categories, >= 1 dated event
    elig = [
        pid for pid in df_aa["person_id"]
        if pid in no_wiki_ids and pid in records and len(records[pid]["cats"]) >= 3 and len(records[pid]["evs"]) >= 1
    ]
    rng = np.random.default_rng(777)
    rng.shuffle(elig)
    aa_by_id = df_aa.set_index("person_id")

    cases = []
    for pid in elig:
        if len(cases) >= 80:
            break
        trow = aa_by_id.loc[pid]
        t_vocs = records[pid]["vocs"]
        # Match decoys on EXACT SAME GENDER and EXACT SAME BIRTH YEAR (identical 연주!)
        pool = df_aa[
            (df_aa["person_id"] != pid)
            & (df_aa["gender"] == trow["gender"])
            & (df_aa["birth_year"] == trow["birth_year"])
        ]["person_id"].tolist()
        disjoint = [d for d in pool if d in records and (len(t_vocs) == 0 or len(records[d]["vocs"].intersection(t_vocs)) == 0)]
        if len(disjoint) < 4:
            continue
        decoys = list(rng.choice(disjoint, size=4, replace=False))
        option_ids = [pid] + decoys
        order = rng.permutation(5)
        letters = ["A", "B", "C", "D", "E"]
        correct_letter = None
        options = {}
        for idx, pos in enumerate(order):
            oid = option_ids[pos]
            ltr = letters[idx]
            if oid == pid:
                correct_letter = ltr
            options[ltr] = b3.format_chart_for_reader(charts[oid], natals[oid])

        gender_kr = "남성 (Male)" if trow["gender"] == "M" else "여성 (Female)"
        ev_lines = [f"만 {age}세: {code}" for age, code in records[pid]["evs"][:8]]
        cat_lines = records[pid]["cats"][:8]
        profile = (
            f"성별: {gender_kr}\n"
            f"인생 특성/직업/가족/건강 분류:\n  - " + "\n  - ".join(cat_lines) + "\n"
            f"검증된 주요 생애 사건 (상대 연령만 표기):\n  - " + "\n  - ".join(ev_lines)
        )
        cases.append({
            "case_id": len(cases) + 1,
            "target_id": pid,
            "gender": trow["gender"],
            "correct_letter": correct_letter,
            "profile": profile,
            "options": options,
        })

    out_path = DATA_DIR / "design3b_unmemorizable_cases.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print(f"Built {len(cases)} non-Wikipedia, exact-same-birth-year Rodden AA cases -> {out_path}")
    return cases


def main():
    run_reasoning_audit()
    cases = build_unmemorizable_cases()
    # Run in empty /tmp dir so zero file access is possible
    os.chdir(EMPTY_DIR)
    df_sol = d3.evaluate_reader(cases, "unmem_gpt61_sol", "/Users/jpark/.codex2", "gpt-6.1-sol", batch_size=10)
    df_ast = d3.evaluate_reader(cases, "unmem_gpt62_astra", "/Users/jpark/.codex3", "gpt-6.2-astra", batch_size=10)
    m = df_sol.merge(df_ast, on=["case_id", "correct_letter"], suffixes=("_sol", "_ast"))
    v = m[m["pick_sol"].isin(list("ABCDE")) & m["pick_ast"].isin(list("ABCDE"))]
    agree = (v["pick_sol"] == v["pick_ast"]).mean()
    kappa = (agree - 0.20) / 0.80
    print(f"\n=== Unmemorizable Non-Wikipedia Cohort Inter-Reader Consensus (N={len(v)}) ===")
    print(f"Raw agreement: {agree*100:.1f}% (chance=20.0%), Cohen's kappa: {kappa:+.3f}")
    both = v[v["pick_sol"] == v["pick_ast"]]
    if len(both):
        k = int(both["is_correct_sol"].sum())
        p = stats.binomtest(k, len(both), p=0.20, alternative="greater").pvalue
        print(f"Accuracy when BOTH agree ({len(both)} cases): {k}/{len(both)} = {100*k/len(both):.1f}% (p={p:.4f})")


if __name__ == "__main__":
    main()
