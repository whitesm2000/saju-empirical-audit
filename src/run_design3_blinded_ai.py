"""
Design 3: Blinded 1-vs-4 Holistic AI Saju Chart Matching ("Saju Clearer Thinking Test").

Evaluates independent frontier AI Saju readers on 100 zero-leakage anonymized Rodden AA cases
(1 true full 8-pillar Saju chart + 4 same-gender, ±3-year birth-matched maximally distinct decoys).
Random chance = 20.0% (20 / 100).

Readers:
  1. OpenAI gpt-6.1-sol (CODEX_HOME=~/.codex2, read-only)
  2. OpenAI gpt-6.2-astra (CODEX_HOME=~/.codex3, read-only)
  (Plus answer-key-stripped JSON exported for an independent Gemini subagent reader!)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path("/Users/jpark/Documents/saju-study/data")
OUT_DIR = Path("/Users/jpark/Documents/saju-study/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_batch_prompt(batch: List[Dict]) -> str:
    header = (
        "당신은 한국 전통 사주명리학(자평 억부론, 격국론, 조후론, 신살론, 12운성, 대운 흐름)의 최고 권위자입니다.\n"
        "아래 각 문제에는 익명화된 실존 인물 1명의 성별, 직업·성향 분류, 그리고 상대 연령별 검증된 생애 사건이 주어집니다.\n"
        "그리고 같은 성별·유사한 출생연도의 실제 출생증명서(Rodden AA) 기반 8글자 사주팔자 및 대운 명식 5개(A, B, C, D, E)가 제시됩니다.\n"
        "5개 중 실제 해당 인물의 사주는 정확히 1개이며 나머지 4개는 다른 직군·삶을 산 인물의 사주입니다.\n\n"
        "명리학적 원리(일간/십성 구조, 격국 성패, 억부/조후, 신살, 그리고 생애 사건 시기의 대운 흐름)를 종합적으로 판단하여,\n"
        "각 문제마다 가장 일치하는 사주 1개(A~E)와 확신도(1~5)를 고르세요.\n"
        "반드시 아래 JSON 배열 형식만 출력하세요 (다른 설명 금지):\n"
        '[{"case_id": 1, "pick": "A", "confidence": 3}, ...]\n\n'
    )
    parts = [header]
    for c in batch:
        parts.append(f"=== CASE {c['case_id']} ===")
        parts.append(c["profile"])
        parts.append("후보 사주 5개:")
        for ltr in ["A", "B", "C", "D", "E"]:
            parts.append(f"[{ltr}] {c['options'][ltr]}")
        parts.append("")
    return "\n".join(parts)


def parse_json_picks(text: str) -> Dict[int, Tuple[str, int]]:
    # Extract JSON array from model response
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return {}
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return {}
    out = {}
    for item in arr:
        try:
            cid = int(item["case_id"])
            pick = str(item["pick"]).strip().upper()[0]
            conf = int(item.get("confidence", 3))
            if pick in ("A", "B", "C", "D", "E"):
                out[cid] = (pick, conf)
        except Exception:
            continue
    return out


def run_codex_batch(batch: List[Dict], codex_home: str, model: str) -> Dict[int, Tuple[str, int]]:
    prompt = build_batch_prompt(batch)
    env = os.environ.copy()
    env["CODEX_HOME"] = codex_home
    cmd = [
        "/Users/jpark/.crush/bin/codex", "exec",
        "--skip-git-repo-check", "--sandbox", "read-only",
        "-m", model, prompt,
    ]
    for attempt in range(2):
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
            picks = parse_json_picks(res.stdout)
            if len(picks) >= len(batch) - 1:
                return picks
        except Exception as exc:
            print(f"  [{model}] batch error ({exc}), retry {attempt+1}...")
    return {}


def evaluate_reader(cases: List[Dict], reader_name: str, codex_home: str, model: str, batch_size: int = 10) -> pd.DataFrame:
    cache_path = OUT_DIR / f"design3_preds_{reader_name}.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        if len(df) >= 95:
            print(f"[{reader_name}] Loaded cached {len(df)} predictions.")
            return df

    batches = [cases[i:i + batch_size] for i in range(0, len(cases), batch_size)]
    all_picks: Dict[int, Tuple[str, int]] = {}
    print(f"[{reader_name}] Running {len(batches)} batches of {batch_size} cases ({model})...")
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_codex_batch, b, codex_home, model): idx for idx, b in enumerate(batches)}
        for fut in as_completed(futs):
            bidx = futs[fut]
            res = fut.result()
            all_picks.update(res)
            print(f"  [{reader_name}] batch {bidx+1}/{len(batches)} parsed {len(res)}/{len(batches[bidx])} picks")

    rows = []
    for c in cases:
        cid = c["case_id"]
        pick, conf = all_picks.get(cid, ("?", 0))
        rows.append({
            "case_id": cid,
            "reader": reader_name,
            "correct_letter": c["correct_letter"],
            "pick": pick,
            "confidence": conf,
            "is_correct": int(pick == c["correct_letter"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    valid = df[df["pick"].isin(["A", "B", "C", "D", "E"])]
    k = int(valid["is_correct"].sum())
    n = len(valid)
    p_bin = stats.binomtest(k, n, p=0.20, alternative="greater").pvalue
    # Confidence calibration check
    corr_conf = valid["confidence"].corr(valid["is_correct"]) if valid["confidence"].nunique() > 1 else 0.0
    print(f"==> [{reader_name}] Accuracy: {k}/{n} = {100.0*k/n:.1f}% (chance=20.0%, exact binomial p={p_bin:.4f}, conf-acc r={corr_conf:+.3f})")
    return df


def main():
    with open(DATA_DIR / "design3_blinded_100_cases.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    # Export answer-key-stripped questions for Cases 1-50 so an independent Gemini subagent can evaluate blindly!
    stripped = [
        {"case_id": c["case_id"], "profile": c["profile"], "options": c["options"]}
        for c in cases[:50]
    ]
    with open(DATA_DIR / "design3_blinded_questions_1_50_nokey.json", "w", encoding="utf-8") as f:
        json.dump(stripped, f, ensure_ascii=False, indent=2)

    df_sol = evaluate_reader(cases, "openai_gpt61_sol", "/Users/jpark/.codex2", "gpt-6.1-sol", batch_size=10)
    df_astra = evaluate_reader(cases, "openai_gpt62_astra", "/Users/jpark/.codex3", "gpt-6.2-astra", batch_size=10)

    # Inter-reader agreement (Cohen's kappa) between the two AI Saju masters!
    merged = df_sol.merge(df_astra, on=["case_id", "correct_letter"], suffixes=("_sol", "_astra"))
    valid = merged[merged["pick_sol"].isin(list("ABCDE")) & merged["pick_astra"].isin(list("ABCDE"))]
    agree = (valid["pick_sol"] == valid["pick_astra"]).mean()
    # Expected agreement by chance = 0.20 (uniform)
    kappa = (agree - 0.20) / (1.0 - 0.20)
    print(f"\n=== Inter-Reader Consensus (gpt-6.1-sol vs gpt-6.2-astra, N={len(valid)}) ===")
    print(f"Raw agreement: {agree*100:.1f}% (chance=20.0%), Cohen's kappa vs uniform: {kappa:+.3f}")
    # Accuracy when BOTH readers agree on the same chart!
    both_agree = valid[valid["pick_sol"] == valid["pick_astra"]]
    if len(both_agree) > 0:
        acc_agree = both_agree["is_correct_sol"].mean()
        p_ag = stats.binomtest(int(both_agree["is_correct_sol"].sum()), len(both_agree), p=0.20, alternative="greater").pvalue
        print(f"Accuracy when BOTH models agree ({len(both_agree)} cases): {int(both_agree['is_correct_sol'].sum())}/{len(both_agree)} = {acc_agree*100:.1f}% (p={p_ag:.4f})")


if __name__ == "__main__":
    main()
