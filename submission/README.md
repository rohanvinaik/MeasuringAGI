# Submission Packet — *When Accuracy Benchmarks Say Two Models Are The Same — And They're Not*

Kaggle hackathon: *Measuring Progress Toward AGI — Cognitive Abilities* · **Metacognition track**

## Contents

```
SUBMISSION/
├── writeup.md                            ← final writeup (1,323 words)
├── writeup_confabulation_draft.md        ← superseded earlier draft, kept for diff
├── code/
│   ├── final_benchmark.ipynb             ← Kaggle benchmark-task kernel
│   ├── source.py                         ← single-source for the notebook (CELL markers)
│   └── build_ipynb.py                    ← converts source.py → final_benchmark.ipynb
├── figures/
│   ├── fig1_gpt_oss_divergence.png       ← hero: per-dim decomposition of gpt-oss 20b↔120b
│   ├── fig2_saturation_vs_signal.png     ← 5 ceiling dims vs 7 continuous dims
│   ├── fig3_fingerprint_heatmap.png      ← 33×33 pairwise cosine-distance heatmap
│   ├── fig4_four_findings_panel.png      ← 2×2: each finding's per-dim breakdown
│   └── make_figures.py                   ← regenerates all four figures
└── data/
    ├── frontier_profiles.json            ← 33 frontier models, 12-D profiles (Kaggle run)
    ├── local_profiles.json               ← 11 open-weight models (Colab NSC-only cohort)
    ├── merged_profiles.json              ← union of the above
    ├── fingerprint_distance.json         ← z-scored profiles + pairwise cosine-distance matrix
    └── reparse_nsc.py                    ← post-hoc NSC parser with tiered extraction
```

## Figure ↔ writeup mapping

| Fig | Purpose | Writeup section |
|---|---|---|
| 1 | Per-dimension decomposition of gpt-oss-20b vs gpt-oss-120b — shows comp_index + pressure_acc + sens_adversarial drive the d=0.88 divergence | Results §1 (lead finding) |
| 2 | Saturation vs continuous-signal scatter — 5 ceiling dims (red) measure standard-benchmark axes; 7 continuous dims (blue) carry engineering signal | Results opening ("saturation is real and directly measurable") |
| 3 | 33×33 pairwise fingerprint heatmap, lab-ordered; highlights the three notable pairs (Sonnet↔V3.2 convergent, gpt-oss divergent, qwen3-next split) | Results §1–3 summary view |
| 4 | 2×2 panel: per-dim breakdown for each of the four findings (gpt-oss, qwen3-next, Sonnet↔V3.2, Gemini-2.0↔2.5) | Results §1–4 |

## How to reproduce

### Kaggle benchmark run (33 frontier models)
Open `code/final_benchmark.ipynb` as a Kaggle benchmark-task kernel (uses `kaggle_benchmarks` SDK and the `kbench.llm` proxy). Output file: `metacognitive_profiles.json`.

### Figures
```bash
cd figures/
python3 make_figures.py
```
Reads `../data/fingerprint_distance.json` and writes 4 PNGs to the same directory.

### Fingerprint distance matrix (if rebuilding from raw profiles)
```bash
# Produces data/fingerprint_distance.json from data/frontier_profiles.json
python3 ~/tmp/metacog_mac/phylogeny.py
```

## Submission checklist

- [ ] Upload `final_benchmark.ipynb` as a Kaggle benchmark-task kernel, set to private
- [ ] Create Writeup on Kaggle; paste `writeup.md` body; title + subtitle as at the top of the file
- [ ] Attach benchmark as project link in the writeup
- [ ] Upload `fig1` through `fig4` in the Media Gallery
- [ ] Select track: **Metacognition**
- [ ] Submit before **2026-04-16 23:59 UTC**
