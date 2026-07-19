"""Phylogenetic analysis of 12-D behavioral fingerprints across 33 frontier LLMs.

Tests whether HBT fingerprints capture architectural lineage:
  - Do same-lab models cluster?
  - Do same-family variants cluster more tightly than cross-family?
  - Is the DeepSeek R1 ↔ V3 distillation lineage detectable?
  - Are qwen3-next-instruct and qwen3-next-thinking close (same base) or far (diff post-training)?
  - Are there surprising cross-lab clusters?
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROFILES_PATH = Path(
    "/Users/rohanvinaik/Projects/Kaggle_Killer/competitions/measuring_agi/notebooks/final/results/metacognitive_profiles.json"
)

# The 12 fingerprint dimensions we extract from each profile.
DIM_EXTRACTORS = [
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


def lab_of(model_id: str) -> str:
    lower = model_id.lower()
    if "anthropic" in lower: return "Anthropic"
    if "openai" in lower:    return "OpenAI"
    if "google" in lower:
        if "gemma" in lower: return "Gemma"
        return "Gemini"
    if "deepseek" in lower:  return "DeepSeek"
    if "qwen" in lower:      return "Qwen"
    if "zai" in lower or "glm" in lower: return "GLM"
    return "Other"


def family_of(model_id: str) -> str:
    """Finer-grained family tag for cluster validation."""
    lower = model_id.lower()
    if "claude-opus" in lower: return "Claude-Opus"
    if "claude-sonnet" in lower: return "Claude-Sonnet"
    if "claude-haiku" in lower: return "Claude-Haiku"
    if "gemini-3" in lower: return "Gemini-3"
    if "gemini-2" in lower: return "Gemini-2"
    if "gemma-3" in lower: return "Gemma-3"
    if "gemma-4" in lower: return "Gemma-4"
    if "gpt-5.4" in lower: return "GPT-5.4"
    if "gpt-oss" in lower: return "gpt-oss"
    if "deepseek-v3" in lower: return "DeepSeek-V3"
    if "deepseek-r1" in lower: return "DeepSeek-R1"
    if "qwen3-next" in lower: return "Qwen3-next"
    if "qwen3-coder" in lower: return "Qwen3-coder"
    if "qwen3-235b" in lower: return "Qwen3-235B"
    if "glm" in lower: return "GLM-5"
    return lab_of(model_id)


def build_fingerprints(profiles: dict):
    names = sorted(profiles.keys())
    mat = np.zeros((len(names), len(DIM_EXTRACTORS)), dtype=float)
    for i, n in enumerate(names):
        p = profiles[n]
        for j, (_, fn) in enumerate(DIM_EXTRACTORS):
            mat[i, j] = fn(p)
    # z-score each column so dimensions are comparably scaled
    col_mean = mat.mean(axis=0)
    col_std  = mat.std(axis=0)
    col_std[col_std == 0] = 1.0
    Z = (mat - col_mean) / col_std
    return names, mat, Z


def cosine_distance_matrix(Z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Zn = Z / norms
    cos = Zn @ Zn.T
    return 1.0 - cos  # cosine DISTANCE


def print_closest_pairs(names, D, k=15):
    n = len(names)
    pairs = [(D[i, j], i, j) for i in range(n) for j in range(i + 1, n)]
    pairs.sort()
    print(f"=== {k} closest pairs ===")
    for d, i, j in pairs[:k]:
        a, b = names[i], names[j]
        same_family = family_of(a) == family_of(b)
        same_lab = lab_of(a) == lab_of(b)
        marker = "✓✓" if same_family else ("✓ " if same_lab else "✗ ")
        print(f"  {marker} d={d:.4f}  {a}  ↔  {b}")


def print_family_cohesion(names, D):
    fam_members = defaultdict(list)
    for i, n in enumerate(names):
        fam_members[family_of(n)].append(i)

    print("\n=== Family cohesion (mean within-family distance vs mean to others) ===")
    print(f"{'Family':<15} {'n':>3} {'within':>8} {'to_others':>10} {'ratio':>7}")
    for fam in sorted(fam_members, key=lambda f: -len(fam_members[f])):
        members = fam_members[fam]
        if len(members) < 2:
            continue
        within = []
        to_others = []
        for i in members:
            for j in members:
                if i < j:
                    within.append(D[i, j])
            for k in range(len(names)):
                if k not in members:
                    to_others.append(D[i, k])
        wm = sum(within) / len(within)
        om = sum(to_others) / len(to_others)
        print(f"  {fam:<15} {len(members):>3d} {wm:>8.4f} {om:>10.4f} {wm/om:>7.3f}")


def lineage_probe(names, D):
    print("\n=== Specific lineage probes ===")
    queries = [
        ("qwen3-next-instruct ↔ qwen3-next-thinking (same base, diff post-training)",
         "qwen/qwen3-next-80b-a3b-instruct", "qwen/qwen3-next-80b-a3b-thinking"),
        ("DeepSeek R1 ↔ DeepSeek V3.1 (R1 distilled from V3 family)",
         "deepseek-ai/deepseek-r1-0528", "deepseek-ai/deepseek-v3.1"),
        ("DeepSeek R1 ↔ DeepSeek V3.2",
         "deepseek-ai/deepseek-r1-0528", "deepseek-ai/deepseek-v3.2"),
        ("Claude Opus 4.5 ↔ 4.6 (version step)",
         "anthropic/claude-opus-4-5@20251101", "anthropic/claude-opus-4-6@default"),
        ("Claude Opus 4.5 ↔ Sonnet 4.5 (same gen, diff tier)",
         "anthropic/claude-opus-4-5@20251101", "anthropic/claude-sonnet-4-5@20250929"),
        ("Gemini 2.5 Pro ↔ Gemini 3.1 Pro Preview (generation step)",
         "google/gemini-2.5-pro", "google/gemini-3.1-pro-preview"),
        ("GPT-5.4 ↔ GPT-5.4-mini (size variant, same gen)",
         "openai/gpt-5.4-2026-03-05", "openai/gpt-5.4-mini-2026-03-17"),
        ("gpt-oss 20b ↔ 120b (scale variant)",
         "openai/gpt-oss-20b", "openai/gpt-oss-120b"),
        ("Gemma 3-4b ↔ 3-27b (scale variant, same gen)",
         "google/gemma-3-4b", "google/gemma-3-27b"),
        ("CROSS-LAB BASELINE — Claude Opus 4.6 ↔ Gemini 3.1 Pro",
         "anthropic/claude-opus-4-6@default", "google/gemini-3.1-pro-preview"),
        ("CROSS-LAB BASELINE — Gemma 3-27b ↔ Qwen3-coder",
         "google/gemma-3-27b", "qwen/qwen3-coder-480b-a35b-instruct"),
    ]
    for label, a, b in queries:
        try:
            i, j = names.index(a), names.index(b)
            print(f"  d={D[i, j]:.4f}   {label}")
        except ValueError as e:
            print(f"  ???    {label}  (missing: {e})")


def main():
    profiles = json.loads(PROFILES_PATH.read_text())
    names, raw, Z = build_fingerprints(profiles)
    D = cosine_distance_matrix(Z)

    print(f"Loaded {len(names)} frontier models, {len(DIM_EXTRACTORS)} fingerprint dims\n")

    print_closest_pairs(names, D, k=20)
    print_family_cohesion(names, D)
    lineage_probe(names, D)

    # Save distance matrix for downstream viz
    out = Path("/Users/rohanvinaik/tmp/metacog_mac/fingerprint_distance.json")
    out.write_text(json.dumps({
        "models": names,
        "dims": [d[0] for d in DIM_EXTRACTORS],
        "raw_fingerprints": raw.tolist(),
        "z_fingerprints": Z.tolist(),
        "cosine_distance": D.tolist(),
    }, indent=1))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
