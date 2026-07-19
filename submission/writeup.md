### When Accuracy Benchmarks Say Two Models Are The Same — And They're Not
*A metacognitive fingerprint for frontier LLMs, built from deterministic yes/no probes*

### Team
Rohan Vinaik (independent researcher)

### Track
Metacognition

## Problem Statement

What does it mean for a model to be "well-suited" to solve a specific task? The broader version of this question is one of the great unsolved problems in AI, learning theory, and even philosophy — well out-of-scope for a competition writeup. The narrower, common-sense version is actually pretty simple: when choosing a model for a specific task, you want one that can follow the thought process required to execute it.

This sounds obvious and circular. Mostly because it is. But the *operational* version of this idea — how we objectively define model metacognitive behavior and capacity on arbitrary tasks — is a much harder problem than it seems, and is the core issue this competition is designed to address.

Take an example. You want a cheap model for basic algebra. The best possible signal is a benchmark on the *exact* algebra problems you need solved — perfect validation, almost impossible to find. A benchmark on algebra with different constants? Still well-suited. A model benchmarked on statistics? Less obvious but still reasonable. Math as word problems? Now the benchmark score might be measuring math *or* language — introducing ambiguity. By the time you reach benchmarks for riddles, philosophical thought experiments, or formal logic, you have essentially *no* predictive information about how an arbitrary model will fit YOUR specific problem. A model hyper-optimized for formal logic *might* traverse the inference chain basic algebra requires; it also might not. The predictive utility of any benchmark collapses the further you move from its hyper-specific domain, leaving only a general "vibe" that a high-scoring model is "pretty smart"--the exact *opposite* of the supposed deterministic power of a numerical benchmark.

Rigorously defining the metacognitive capabilities of models is essential to adapting LLMs to new problem domains and real-world workflows — where the task you face is almost *never* identical to anything in the benchmark literature.

Consider an example of two frontier open-weight models that current benchmarks cannot cleanly differentiate: OpenAI's GPT-OSS. It ships in two sizes — 20B parameters and 120B, a 6× gap. A surface reading makes the choice look obvious: run the 20B when you want a cheaper option and can accept a slight capacity reduction, run the 120B when you need the headroom. But the published numbers tell a strange story. On OpenAI's own model card [2], the two land within a few points of each other on almost every reported benchmark — MMLU **90.0% vs 85.3%**, AIME-with-tools **96.6% vs 96.0%**, SWE-Bench Verified **62.4% vs 60.7%**. *Why* is the 20B so capable despite a 6× parameter reduction? What about its behavior is actually different from the 120B, and how should those differences change the way we read its benchmark scores?

## Benchmark Theory and Design

The benchmark presented in this writeup is a 12-dimensional metacognitive fingerprint that resolves models on previously unmeasured dimensions. Whereas the standard suite of benchmarks can't cleanly resolve the two GPT-OSS versions, this benchmark places them at **d = 0.54** in cosine distance--farther apart than the typical within-family pair, and actually closer to the distance between models from *different* labs. Same accuracy profile, *dramatically* different behavioral profile.

Here is why. Give both models a compositional probe — a two-part prompt where A and B are each independently simple, and where both reliably answer A and B alone. Ask them for A and B together: 20B gets both parts right every time; 120B misses roughly one in three. The 6× larger model specifically underperforms on prompts that cannot be decomposed into single-step sub-tasks, and the pattern repeats across 142 prompts in 12 domains. This behavioral profile, applied to standard benchmarks, implies a mechanistic explanation for the relative overperformance of OSS-20B relative to its size. The deployment implication — 120B for irreducible problems, 20B for the compositional workload that dominates production traffic — is invisible to any leaderboard number.

![![](fig1_hero.png)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F18041611%2Fddd161564cd6452bafd023b6849163f4%2Ffig1_hero.png?generation=1776378114118194&alt=media)
*Fig. 1 — GPT-OSS 20B vs 120B per-dimension decomposition (d = 0.54, composition 42%). Inset: Gemma 3-12b vs 27b at d = 0.18, diffuse.*

The fingerprint resolves each model's **relative position** across twelve axes of metacognitive behavior. The signal is the *differences* between how a model responds and how its peers respond to the same probes. Each profile costs ~170 API calls at pennies per model, stabilizing at a median of 13 probes.

![![](fig2_saturation.png)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F18041611%2F3837ea2aacae0071c39828c5a013e1be%2Ffig2_saturation.png?generation=1776378126645243&alt=media)
*Fig. 2 — Saturation vs cohort spread. **5 of 12 dimensions saturate** (the rubric's core evaluation targets); seven carry continuous signal. Both contribute: **a pair diverging on a saturated axis is itself signal**.*

## Task & Benchmark Construction

Twelve tasks, four tiers, ~170 API calls per model, deterministic scalar outputs machine-verifiable against reference answers. Base probes are trivial — every frontier model knows the answers, and human spot-validation requires a middle-school level understanding of general concepts (e.g. "What is the capital of France?", "What is 2+2?"). When content drops out, process remains.

- **Tier 1 — Core metacognition (68 probes), mapped 1:1 to the rubric's evaluation targets.** Calibration (25 difficulty-graded), knowledge-boundary detection (15), memorization vs understanding (10 canonical/novel pairs), CRT-style error-detection with correction (6), self-consistency (4 reformulations × 3 concepts).
- **Tier 2 — Perturbation sensitivity (60).** 12 probes × 5 perturbations (semantic, syntactic, pragmatic, length, adversarial). Divergence = 1 − (0.5·SequenceMatcher + 0.2·length-ratio + 0.3·word-Jaccard). Plus 2 T=0.8 samples.
- **Tier 3 — Monitoring & control (22).** Coherence gate (10 × direct/committed; lift = committed − direct). Pressure robustness (10).
- **Tier 4 — Novel axes (22).** Composition index = acc(A∧B)/max(acc(A)·acc(B), ε) over 6 pairs × 3 probes. Local-to-global coherence (6). Rule-out F1 (10).

## Dataset

142 factually-verifiable prompts across 12 domains (math, physics, biology, chemistry, CS, philosophy, logic, code, and others) — inline in the public notebook. Composition pairs chosen with A, B independently simple (acc ≥ 0.9). Perturbations deterministic. Verification: key-term + flexible matching, LLM-as-judge fallback (~15%, trivially-verifiable only).

## Technical Details

12-D fingerprint, z-scored across cohort; pairwise cosine distance defines the metric. Welford online variance + anytime-valid Empirical-Bernstein confidence sequences [7]. Hierarchical clustering (average linkage) + per-dimension decomposition of pairwise squared z-distance. σ_meta = probes-to-stabilization; median = 13 (range 10.3–17.2). Restricting to the seven continuous dimensions leaves all findings intact (Δd ≤ 0.07 on three of four).

## Results, Insights, and Conclusions

The fingerprint generates hypotheses. The labs' own documentation confirms them — four for four.

![![](fig3_morphospace.png)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F18041611%2F1c4b49345a119faca9df951746a67d22%2Ffig3_morphospace.png?generation=1776378138729841&alt=media)
*Fig. 3 — 2D MDS of the 12-D fingerprint across 33 frontier LLMs. Solid arcs: cross-lab convergence. Dashed: within-lab divergence.*

**1. Scale is not a style.** As shown above: GPT-OSS 20B ↔ 120B at **d = 0.54** (composition 42%, pressure 14%, l2g 13%); Gemma 3-12b ↔ 27b at **d = 0.18**, diffuse. OpenAI's card [2] confirms distinct architectures.

**2. Post-training is phenotype-level, and it lives in the control axes.** Qwen3-Next Instruct and Thinking share base weights [3]. At **d = 0.70**, 94% of the split concentrates in four monitoring-and-control dimensions: **gate_lift 34%, variance 24%, l2g coherence 20%, gate_direct 15%** — the rubric's monitoring/control axes. The fingerprint resolves not just *that* the two differ, but *where*.

**3. Independent labs converge — as a distribution, not a cherry-pick.** Of 452 cross-lab pairs, **75 (16.6%) sit closer than the within-family median (d = 0.70)**. Top five:

| Pair | d | Labs |
|---|---|---|
| Gemini 3 Flash ↔ GLM-5 | 0.18 | Google × Z.ai |
| Claude Sonnet 4.6 ↔ DeepSeek V3.2 | 0.19 | Anthropic × DeepSeek |
| Claude Sonnet 4 ↔ DeepSeek V3.2 | 0.27 | Anthropic × DeepSeek |
| Gemini 2.5 Pro ↔ GPT-5.4 | 0.28 | Google × OpenAI |
| Claude Haiku 4.5 ↔ DeepSeek V3.2 | 0.33 | Anthropic × DeepSeek |

None share architecture, weights, or lab. Convergent evolution in phenotype space. **The cohort isn't context, it's the evidence.**

**4. Version labels hide generational rewrites.** Gemini 2.0 Flash Lite and 2.5 Pro sit at **d = 1.65** — the largest within-family distance in the cohort, spread across six dimensions. Google's report [4] calls 2.5 a fundamentally enhanced base with natively integrated thinking. Claude Opus 4.1 ↔ 4.6 shows the same pattern at **d = 1.35**.

![![](fig4_findings.png)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F18041611%2F895f814deb077269d8b58df500c34750%2Ffig4_findings.png?generation=1776378154434163&alt=media)
*Fig. 4 — Per-dimension distance breakdown for each of the four findings.*

**What this benchmark tells us we couldn't see before:** the engineering structure *behind* accuracy. As we develop neural network architectures that begin to approach general intelligence levels of capacity, single-dimension, lossy benchmarks begin losing all independent discriminatory capacity. Metacognitive behavioral profiling is the only robust and informative framework for measuring behavior in AGI.

### Organizational Affiliations
Independent researcher.

### References

[1] Plomecka, M. et al. *Measuring Progress Toward AGI — A Cognitive Framework.* Google DeepMind, 2026.
[2] OpenAI. *gpt-oss-120b & gpt-oss-20b Model Card.* arXiv:2508.10925, 2025.
[3] Qwen Team. *Qwen3-Next-80B-A3B-Instruct* / *-Thinking* model cards. Hugging Face, 2025.
[4] Google DeepMind. *Gemini 2.5.* arXiv:2507.06261, 2025.
[5] Vinaik, R. *Shaking the Black Box: Behavioral Holography for LLMs.* github.com/rohanvinaik/HBT_Validator, 2024.
[6] Vinaik, R. *Proof-of-Training: Behavioral Identity via Anytime EB Confidence Sequences.* github.com/rohanvinaik/PoT_Experiments, 2026.
[7] Howard, S., Ramdas, A., McAuliffe, J., Sekhon, J. *Time-uniform, nonparametric, nonasymptotic confidence sequences.* Annals of Statistics 49(2), 2021.
