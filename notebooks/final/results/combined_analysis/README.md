# Combined-data analysis (v1 + v2 averaged)

Working artifact for the metacognition benchmark project. Separate from the competition submission (which lives at `SUBMISSION/writeup.md` and uses v1 numbers).

## Why this exists

Two independent runs of the benchmark were completed:
- **v1**: 2026-04-13, original NSC parser
- **v2**: 2026-04-16, robust 4-tier NSC parser + raw-response logging

This directory keeps both runs and the element-wise averaged profile around so future analysis isn't gated on re-running ($15, ~8 hours of API calls).

## Contents

```
combined_analysis/
├── README.md                  # this file
├── writeup_combined.md        # long-form averaged-data writeup, no word cap
├── data/
│   ├── v1_profiles.json                        # 33 frontier models, run 1
│   ├── v2_profiles.json                        # 33 frontier models, run 2
│   ├── averaged_profiles.json                  # element-wise average
│   ├── v1_fingerprint_distance.json            # z-scored + cosine distances
│   ├── v2_fingerprint_distance.json
│   ├── averaged_fingerprint_distance.json
│   └── v2_nsc_raw_responses.jsonl              # 340 raw probe responses
└── analysis/
    ├── phylogeny.py                            # distance-matrix builder
    └── v2_vs_v1_analysis.py                    # run comparator
```

## Key findings (averaged-data)

1. **gpt-oss 20b ↔ 120b** — d = 0.63 (v1: 0.88, v2: 0.43). Compositional/pressure trade-off at smaller parameter budget.
2. **qwen3-next instruct ↔ thinking** — d = 1.24 (v1: 1.17, v2: 1.04). Post-training behavioral split.
3. **Claude Sonnet 4 ↔ DeepSeek V3.2** — d = 0.107 (v1: 0.086, v2: 0.234). **Closest cross-lab pair in every analysis.** Most robust finding.
4. **Gemini 2.0-flash-lite ↔ 2.5-pro** — d = 1.68 (v1: 1.65, v2: 1.60). Largest within-family distance — generational rewrite hidden by version label.

**Plus a new finding from averaged data**: GPT-5.4 family + qwen3-next-thinking + Gemini 2.5 Pro form a cross-lab cluster around d ≈ 0.18–0.24 — convergent metacognitive phenotype across reasoning-tuned models from different labs.

## Methodological note

API non-determinism shifted many per-pair distances by Δd > 0.5 between runs. The benchmark is designed for this: anytime-valid Empirical-Bernstein confidence sequences trade per-probe determinism for compute efficiency. Direction-preservation across runs is the validation; numerical reproducibility requires tighter α-spending and more compute.

## Reproducing

```bash
cd analysis/
python3 phylogeny.py            # rebuilds distance matrix from data/v1_profiles.json
python3 v2_vs_v1_analysis.py    # full comparison report
```

The two scripts read from `data/` paths inline; edit if you move files.
