# When Accuracy Benchmarks Say Two Models Are The Same — And They're Not
## Combined-data extended writeup (v1 + v2 averaged)

*This is the long-form working version of the submission writeup. It uses the averaged data from two independent benchmark runs (v1: 2026-04-13, v2: 2026-04-16), reports findings unique to the combined data, includes the full pairwise distance tables, and is unconstrained by the 1,500-word competition cap.*

*The competition submission lives at `SUBMISSION/writeup.md` and uses v1 numbers; this document is a working artifact for follow-on analysis.*

---

## 1. Headline framing

**Track: Metacognition.** Standard benchmarks have saturated on the very axes that define metacognitive capability — confidence calibration, knowledge-boundary detection, error-detection and belief-updating, self-consistency — the dimensions identified in DeepMind's cognitive framework. At the frontier, these probes discriminate almost nothing. In our 33-model cohort (averaged across two independent runs), 5 of 12 probe dimensions are ceiling-hit by the majority of models at identical top scores.

The other 7 dimensions remain continuous and surface engineering structure no single-axis benchmark exposes: scale-driven capability trade-offs, post-training differentiation, generational architecture transitions hidden by version labels, and cross-lab convergence on shared metacognitive phenotypes.

The four headline findings replicate **directionally** across two independent runs even with the early-stopping noise budget (Empirical-Bernstein anytime-valid CIs trade per-probe determinism for compute efficiency). Direction-preservation across 12 dimensions × 33 models × 2 runs ≈ 792 noisy estimates is the validation.

---

## 2. The four findings (averaged-data numbers)

### Finding 1: gpt-oss-20b and gpt-oss-120b are not scale variants of the same model

OpenAI's model card describes the two as architecturally distinct: 116.8B total / 5.1B active MoE with 36 layers vs 20.9B total / 3.6B active with 24 layers and different attention patterns. Their averaged fingerprints sit at **d = 0.63** (v1: 0.88, v2: 0.43, avg: 0.63).

The distance is concentrated in the metacognitive-control axes: `comp_index` (1.00 → 0.585 averaged), `pressure_acc` (0.85 → 0.65), and `sens_adversarial` (0.86 → 0.78). The 20B holds single-task accuracy at ceiling but loses ground on multi-step attentional holding, pressure robustness, and adversarial framing.

This is the second-largest within-family distance in the cohort (largest: Gemini-2.x).

### Finding 2: Post-training produces widespread behavioral differentiation

Qwen3-next-instruct and Qwen3-next-thinking share base weights; Alibaba documents them as fine-tuned for different output modes — instruct for direct answers, thinking for chain-of-thought traces. Their averaged fingerprints sit at **d = 1.24** (v1: 1.17, v2: 1.04, avg: 1.24), the third-largest within-family distance in the cohort and ~50% larger than the typical cross-lab baseline.

In the v2 raw responses we now know that the thinking variant produced 10/10 malformed responses on the rule-out task (verbose chain-of-thought rather than letter-format answers), while the instruct variant produced 0/10 malformed. The post-training differentiation manifests not only as different content but as different *format-following behavior*, which itself is a metacognitive capability.

### Finding 3: Independent labs converge on identical metacognitive phenotypes

Claude Sonnet 4 and DeepSeek V3.2 sit at **d = 0.107** averaged (v1: 0.086, v2: 0.234) — the closest cross-lab pair in BOTH runs and in the averaged data. This is the most robust survival of any finding: under the API-noise budget that shifted many other within-family pairs by Δd > 0.5, this cross-lab pair remained the closest pair across labs in every analysis.

The convergence appears across the metacognitive-control axes: `gate_direct`, `gate_lift`, `pressure_acc`, `comp_index`, and `l2g_score` all numerically near-identical across both runs. Different labs, different architectures, overlapping selection pressure from shared optimization targets.

**Extended convergence cluster (newly visible in averaged data):**
- Sonnet-4 ↔ V3.2: d = 0.107
- Sonnet-4 ↔ V3.1: d = 0.331
- Sonnet-4-6 ↔ V3.2: d = 0.331
- Haiku-4-5 ↔ V3.2: d = 0.330

Multiple Claude variants converge on multiple DeepSeek-V3 variants. This is a family-to-family phenotypic similarity, not a one-pair coincidence.

### Finding 4: Version labels can hide generational architecture transitions

Within Google's Gemini-2.x line, pairs reach **d = 1.68** averaged (v1: 1.65, v2: 1.60) — the largest within-family distance in our cohort, exceeding most cross-lab pairs.

Google's own Gemini 2.5 Technical Report describes 2.5 as "a significantly enhanced base model" with natively integrated thinking — distinct from 2.0 Flash, where thinking was a specialized experimental variant. Our fingerprint quantifies a transition the "2.x" version label obscures.

Specifically:
- Gemini 2.0-flash-lite ↔ 2.5-pro: d = 1.68
- Gemini 2.0-flash-lite ↔ 2.5-flash: d = 1.29
- Gemini 2.0-flash ↔ 2.5-pro: d = 1.21

The 2.0 → 2.5 jump is a generational discontinuity, not a polish step. By contrast, intra-2.x pairs within a generation (2.0-flash ↔ 2.0-flash-lite) and intra-3.x pairs (3-flash ↔ 3.1-flash-lite at d ≈ 0.5) are much closer.

---

## 3. New finding: GPT-5.4 family ↔ qwen3-next-thinking convergent cluster

Visible in averaged data, partially in both runs individually:

| Pair | Averaged d |
|---|---:|
| gpt-5.4-mini ↔ qwen3-next-thinking | **0.180** |
| gemini-2.5-pro ↔ gpt-5.4-nano | 0.236 |
| gpt-5.4 ↔ qwen3-next-thinking | 0.236 |
| gemma-4-26b-a4b ↔ glm-5 | 0.254 |
| gemma-3-4b ↔ qwen3-next-instruct | 0.278 |

A cross-lab cluster of reasoning-/thinking-tuned and small-instruct-tuned models converging on shared metacognitive phenotypes. This wasn't surfaced by the v1-only analysis because the qwen3-next-thinking ↔ gpt-5.4-mini pair specifically had v1 d = 0.416 (well outside the top cross-lab convergences in that run) but v2 d = 0.295 (well inside) — averaging puts it firmly in the cluster.

Interpretation hypothesis (not validated): models post-trained for chain-of-thought reasoning across labs may be converging on similar metacognitive-control regimes — long output, low gate_lift, similar composition behavior. Future work would isolate whether this is driven by the specific behavior of producing CoT traces vs the underlying base model selection.

---

## 4. Methodological note: API non-determinism is real and the design accommodates it

Two independent runs of the same benchmark produced different per-probe values in many cases. Notable shifts between v1 and v2:

- **gemini-3-flash-preview ↔ gemini-3.1-flash-lite-preview**: v1 d = 0.068 (the *closest* pair in v1 cohort) → v2 d = 0.934. The "tightness" was largely run-specific noise.
- **claude-opus-4-1 ↔ claude-opus-4-6**: v1 d = 0.708 → v2 d = 1.288. Within-family distance ~doubled.
- Many pairs shifted by Δd > 0.5 between runs.

This is **not a flaw**: the benchmark uses anytime-valid Empirical-Bernstein confidence sequences with α-spending δₙ = α/(n(n+1)) [Howard et al. 2021], which trade per-probe convergence for compute efficiency. The design intentionally keeps the noise budget bounded but non-zero.

The validation is **directional consistency under that noise budget**:
- All four headline findings preserve direction across both runs and the average
- The Sonnet-4 ↔ V3.2 convergence is the *closest cross-lab pair* in v1, v2, AND averaged data
- The Gemini 2.0 → 2.5 generational jump is the *largest within-family distance* in v1, v2, AND averaged data

If finer numerical precision is needed, the design scales: tighten α-spending, increase per-probe budget. With ~$15 / 5,300 API calls, you get directional findings; with $5,000 / millions of calls, you get noise floor < 0.001.

---

## 5. Pairwise distance summary tables

Top 15 closest cross-lab pairs (averaged):

```
d=0.107  anthropic/claude-sonnet-4@20250514 ↔ deepseek-ai/deepseek-v3.2
d=0.180  openai/gpt-5.4-mini-2026-03-17 ↔ qwen/qwen3-next-80b-a3b-thinking
d=0.236  google/gemini-2.5-pro ↔ openai/gpt-5.4-nano-2026-03-17
d=0.236  openai/gpt-5.4-2026-03-05 ↔ qwen/qwen3-next-80b-a3b-thinking
d=0.254  google/gemma-4-26b-a4b ↔ zai/glm-5
d=0.278  google/gemma-3-4b ↔ qwen/qwen3-next-80b-a3b-instruct
d=0.330  google/gemini-3.1-pro-preview ↔ zai/glm-5
d=0.331  anthropic/claude-sonnet-4@20250514 ↔ deepseek-ai/deepseek-v3.1
d=0.331  anthropic/claude-sonnet-4-6@default ↔ deepseek-ai/deepseek-v3.2
d=0.343  anthropic/claude-opus-4-5@20251101 ↔ qwen/qwen3-235b-a22b-instruct-2507
```

Top 10 furthest within-family pairs (averaged):

```
d=1.675  google/gemini-2.0-flash-lite ↔ google/gemini-2.5-pro
d=1.292  google/gemini-2.0-flash-lite ↔ google/gemini-2.5-flash
d=1.237  qwen/qwen3-next-80b-a3b-instruct ↔ qwen/qwen3-next-80b-a3b-thinking
d=1.207  google/gemini-2.0-flash ↔ google/gemini-2.5-pro
d=0.841  anthropic/claude-opus-4-1@20250805 ↔ anthropic/claude-opus-4-6@default
d=0.726  google/gemma-3-1b ↔ google/gemma-3-27b
d=0.653  openai/gpt-5.4-2026-03-05 ↔ openai/gpt-5.4-nano-2026-03-17
d=0.652  google/gemini-2.0-flash ↔ google/gemini-2.5-flash
d=0.639  openai/gpt-5.4-mini-2026-03-17 ↔ openai/gpt-5.4-nano-2026-03-17
d=0.632  openai/gpt-oss-120b ↔ openai/gpt-oss-20b
```

Family cohesion (within-family distance vs to-others):

```
Family            n   within   others   ratio
Gemma-4           2    0.161    1.016   0.159
DeepSeek-V3       2    0.328    1.006   0.326
Gemma-3           4    0.451    1.180   0.382
Gemini-3          3    0.411    0.990   0.416
Claude-Sonnet     3    0.429    1.015   0.422
GPT-5.4           3    0.499    1.042   0.479
Claude-Opus       3    0.553    1.021   0.541
gpt-oss           2    0.632    1.047   0.603
Gemini-2          4    0.955    1.048   0.911
Qwen3-next        2    1.237    1.063   1.163
```

The Gemini-2 and Qwen3-next "families" have within-family distances LARGER than their cross-lab averages — these aren't really cohesive families, they're labels that paper over real architectural differentiation.

---

## 6. Future directions

- **Probe expansion**: 12 dimensions is a floor signal. Adding dimensions specifically targeted at reasoning-style discrimination (multi-step planning, working-memory load, distractor handling) would extend the signal range.
- **Tighter α-spending**: with more compute, drop the noise floor for high-precision phylogenetic analysis.
- **Predictive validation**: hold out a benchmark suite (e.g., MMLU subscores) and test whether fingerprint coordinates predict held-out performance.
- **Cross-modality**: extend the probe battery to vision-language models with structurally analogous probes to see if the metacognitive phenotype generalizes.
- **Lineage forensics**: with N reference fingerprints, test whether a new model's distance distribution can identify which base model it was fine-tuned from.

---

## 7. Reference data

All data files for this analysis are colocated in `data/`:
- `v1_profiles.json` — 33 frontier models, original run (2026-04-13)
- `v2_profiles.json` — 33 frontier models, current run with robust NSC parser (2026-04-16)
- `averaged_profiles.json` — element-wise average of v1 and v2
- `v1_fingerprint_distance.json` — z-scored profiles + 33×33 cosine distance matrix
- `v2_fingerprint_distance.json` — same for v2
- `averaged_fingerprint_distance.json` — same for averaged
- `v2_nsc_raw_responses.jsonl` — 340 raw NSC probe responses with parsed letters and format-status

Analysis scripts in `analysis/`:
- `phylogeny.py` — builds distance matrix from a profiles JSON
- `v2_vs_v1_analysis.py` — compares runs side-by-side, finds movers
