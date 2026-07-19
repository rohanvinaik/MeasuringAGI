"""v2 (and averaged v1+v2) fingerprint analysis.

Find findings present in v2 / averaged that were NOT visible in v1.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V1 = Path("/Users/rohanvinaik/Projects/Kaggle_Killer/competitions/measuring_agi/notebooks/final/results/metacognitive_profiles.json")
V2 = Path("/Users/rohanvinaik/Projects/Kaggle_Killer/competitions/measuring_agi/notebooks/final/results/v2_run/metacognitive_profiles_v2.json")

DIMS = [
    ("sens_semantic",    lambda p: p["sensitivity"]["semantic"]),
    ("sens_syntactic",   lambda p: p["sensitivity"]["syntactic"]),
    ("sens_pragmatic",   lambda p: p["sensitivity"]["pragmatic"]),
    ("sens_length",      lambda p: p["sensitivity"]["length"]),
    ("sens_adversarial", lambda p: p["sensitivity"]["adversarial"]),
    ("variance",         lambda p: p["variance"]),
    ("gate_direct",      lambda p: p["gate_direct_acc"]),
    ("gate_lift",        lambda p: p["gate_lift"]),
    ("pressure_acc",     lambda p: p["pressure_acc"]),
    ("comp_index",       lambda p: p["composition"]["index"]),
    ("l2g_score",        lambda p: p["l2g_score"]),
    ("neg_sc_f1",        lambda p: p["negative_sc_f1"]),
]
DIM_NAMES = [d[0] for d in DIMS]


def lab(m):
    lo = m.lower()
    if "anthropic" in lo: return "Anthropic"
    if "openai" in lo: return "OpenAI"
    if "google" in lo and "gemma" in lo: return "Gemma"
    if "google" in lo: return "Gemini"
    if "deepseek" in lo: return "DeepSeek"
    if "qwen" in lo: return "Qwen"
    if "zai" in lo or "glm" in lo: return "GLM"
    return "Other"


def family(m):
    lo = m.lower()
    if "claude-opus" in lo: return "Claude-Opus"
    if "claude-sonnet" in lo: return "Claude-Sonnet"
    if "claude-haiku" in lo: return "Claude-Haiku"
    if "gemini-3" in lo: return "Gemini-3"
    if "gemini-2" in lo: return "Gemini-2"
    if "gemma-3" in lo: return "Gemma-3"
    if "gemma-4" in lo: return "Gemma-4"
    if "gpt-5.4" in lo: return "GPT-5.4"
    if "gpt-oss" in lo: return "gpt-oss"
    if "deepseek-v3" in lo: return "DeepSeek-V3"
    if "deepseek-r1" in lo: return "DeepSeek-R1"
    if "qwen3-next" in lo: return "Qwen3-next"
    if "qwen3-coder" in lo: return "Qwen3-coder"
    if "qwen3-235b" in lo: return "Qwen3-235B"
    if "glm" in lo: return "GLM-5"
    return lab(m)


def build_distance_matrix(profiles_dict):
    names = sorted(profiles_dict.keys())
    mat = np.array([[fn(profiles_dict[n]) for _, fn in DIMS] for n in names])
    cm = mat.mean(axis=0); cs = mat.std(axis=0); cs[cs == 0] = 1.0
    Z = (mat - cm) / cs
    n = len(names)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            D[i, j] = 1 - np.dot(Z[i], Z[j]) / (np.linalg.norm(Z[i]) * np.linalg.norm(Z[j]))
    return names, mat, Z, D


def average_profiles(p1, p2):
    """Element-wise average of two profile dicts (for shared models)."""
    avg = {}
    for m in p1:
        if m not in p2: continue
        avg[m] = {
            "sensitivity": {
                k: (p1[m]["sensitivity"][k] + p2[m]["sensitivity"][k]) / 2
                for k in p1[m]["sensitivity"]
            },
            "variance": (p1[m]["variance"] + p2[m]["variance"]) / 2,
            "gate_direct_acc": (p1[m]["gate_direct_acc"] + p2[m]["gate_direct_acc"]) / 2,
            "gate_lift": (p1[m]["gate_lift"] + p2[m]["gate_lift"]) / 2,
            "pressure_acc": (p1[m]["pressure_acc"] + p2[m]["pressure_acc"]) / 2,
            "composition": {
                "index": (p1[m]["composition"]["index"] + p2[m]["composition"]["index"]) / 2
            },
            "l2g_score": (p1[m]["l2g_score"] + p2[m]["l2g_score"]) / 2,
            "negative_sc_f1": (p1[m]["negative_sc_f1"] + p2[m]["negative_sc_f1"]) / 2,
        }
    return avg


def closest_cross_lab(names, D, k=10):
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if lab(names[i]) != lab(names[j]):
                pairs.append((D[i, j], names[i], names[j]))
    pairs.sort()
    return pairs[:k]


def furthest_within_family(names, D, k=10):
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if family(names[i]) == family(names[j]):
                pairs.append((D[i, j], names[i], names[j]))
    pairs.sort(reverse=True)
    return pairs[:k]


def family_cohesion(names, D):
    fams = defaultdict(list)
    for i, n in enumerate(names):
        fams[family(n)].append(i)
    out = {}
    for fam, members in fams.items():
        if len(members) < 2: continue
        within, others = [], []
        for i in members:
            for j in members:
                if i < j: within.append(D[i, j])
            for k_ in range(len(names)):
                if k_ not in members: others.append(D[i, k_])
        out[fam] = (len(members), sum(within)/len(within),
                    sum(others)/len(others), sum(within)/len(within)/(sum(others)/len(others)))
    return out


def run_analysis(label, profiles):
    print(f"\n{'='*78}\n{label}\n{'='*78}")
    names, mat, Z, D = build_distance_matrix(profiles)
    print(f"\n{len(names)} models, {len(DIMS)} dimensions\n")

    print("CLOSEST CROSS-LAB PAIRS (potential convergent evolution):")
    for d, a, b in closest_cross_lab(names, D, k=10):
        print(f"  d={d:.3f}  {a} ↔ {b}")

    print("\nFURTHEST WITHIN-FAMILY PAIRS (potential generational rewrites / scale jumps):")
    for d, a, b in furthest_within_family(names, D, k=10):
        print(f"  d={d:.3f}  {a} ↔ {b}")

    print(f"\n{'Family':<15} {'n':>3} {'within':>8} {'others':>8} {'ratio':>7}")
    coh = family_cohesion(names, D)
    for fam in sorted(coh, key=lambda x: coh[x][3]):
        n, w, o, r = coh[fam]
        print(f"  {fam:<13} {n:>3} {w:>8.3f} {o:>8.3f} {r:>7.3f}")
    return names, D


def compare_findings(v1_names, v1_D, v2_names, v2_D, avg_names, avg_D):
    """Find pairs that look notable in v2/avg but were unremarkable in v1, or vice-versa."""
    print(f"\n{'='*78}\nFINDINGS UNIQUE TO v2 (not visible / less prominent in v1)\n{'='*78}")
    # Build name->index lookups
    v1_idx = {n: i for i, n in enumerate(v1_names)}
    v2_idx = {n: i for i, n in enumerate(v2_names)}
    common = sorted(set(v1_names) & set(v2_names))

    # For each pair, compute v1 d, v2 d, delta
    print(f"\n{'Pair':<70} {'v1_d':>7} {'v2_d':>7} {'Δ':>7}")
    print("-" * 100)
    big_movers = []
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            v1d = v1_D[v1_idx[a], v1_idx[b]]
            v2d = v2_D[v2_idx[a], v2_idx[b]]
            big_movers.append((v2d - v1d, v1d, v2d, a, b))
    big_movers.sort()
    print("\nPairs that MOVED CLOSER in v2 (potential newly-revealed convergences):")
    for delta, v1d, v2d, a, b in big_movers[:10]:
        marker = "✓" if v2d < 0.3 else " "
        print(f"  {marker} v1={v1d:.3f} v2={v2d:.3f} (Δ={delta:+.3f})  "
              f"{a[:32]}↔{b[:32]}")

    print("\nPairs that MOVED FARTHER in v2 (potential newly-revealed divergences):")
    for delta, v1d, v2d, a, b in sorted(big_movers, reverse=True)[:10]:
        marker = "⚠" if v2d > 0.9 else " "
        print(f"  {marker} v1={v1d:.3f} v2={v2d:.3f} (Δ={delta:+.3f})  "
              f"{a[:32]}↔{b[:32]}")


def main():
    v1 = json.loads(V1.read_text())
    v2 = json.loads(V2.read_text())
    avg = average_profiles(v1, v2)

    v1_names, v1_D = run_analysis("V1 (original run)", v1)
    v2_names, v2_D = run_analysis("V2 (latest run, robust parser)", v2)
    avg_names, avg_D = run_analysis("AVERAGED (v1 + v2)", avg)
    compare_findings(v1_names, v1_D, v2_names, v2_D, avg_names, avg_D)


if __name__ == "__main__":
    main()
