# Measuring AGI — Architecture

## Overview

Build a Kaggle Benchmark that profiles the **metacognitive** abilities of frontier LLMs using behavioral fingerprinting and variance analysis. $200K prize pool, 152 teams, deadline April 16 2026.

**Track: Metacognition** — "Does the model know what it knows — and what it doesn't?"

**Composite score: 0.88** — HBT and PoT are purpose-built for this. We have validated results, two papers, and working code. The benchmark reveals implicit metacognitive structure that models cannot self-report.

---

## Core Thesis

Standard benchmarks ask models questions and check answers. This tells you what a model *knows*, not how it *knows it*. Metacognition — the ability to monitor and regulate one's own cognitive processes — is invisible to accuracy metrics.

Our approach: **measure the statistical structure of a model's output distribution under systematic perturbation.** Variance patterns reveal metacognitive properties that the model itself cannot report:

- **Calibrated uncertainty** shows up as variance that tracks difficulty
- **Knowledge boundaries** show up as sharp variance transitions
- **Memorization vs understanding** shows up as ultra-low vs moderate variance
- **Error awareness** shows up as variance shifts after corrective feedback

This is not prompt engineering. This is behavioral holography — probing a black box from multiple angles to reconstruct its internal cognitive structure.

---

## Cannibalization Map

| Component | Source | What We Take |
|---|---|---|
| **HBT** | `~/Projects/HBT_Paper/` | Variance analysis, perturbation probing, 16,384-dim HDC fingerprints, 6-model validated pipeline |
| **PoT** | `~/Projects/PoT_Experiments/` | HMAC pre-committed challenges, delta cross-entropy scoring, Anytime Empirical-Bernstein confidence sequences, behavioral relationship classification |
| **GSE encoding** | Core infrastructure | Bank-structured behavioral encoding for organizing probe dimensions |
| **Specification Complexity** | Portfolio | σ(model) — minimum probes needed to characterize metacognitive profile. Lower σ = more predictable metacognition |

---

## Competition Requirements

### What We Must Submit

1. **Kaggle Benchmark** (mandatory) — built with `kaggle-benchmarks` SDK, containing tasks we author
2. **Kaggle Writeup** (mandatory) — ≤1,500 words, structured report
3. **Cover image** (mandatory for submission)
4. **Public Notebook** (optional but recommended) — code for the benchmark
5. **Benchmark link** as project attachment

### Evaluation Criteria

| Criteria | Weight | Our Play |
|---|---|---|
| **Dataset quality & task construction** | 50% | HBT's 18-probe, 6-model validation is already clean and reproducible. Adapt to SDK format. |
| **Writeup quality** | 20% | Cannibalize from `Shaking_the_Black_Box.md` — the paper is already written. |
| **Discriminatory power** | 15% | HBT similarity matrix shows clear gradient (0.50 → 0.72 → 1.0). Variance analysis creates performance spectrum, not binary pass/fail. |
| **Community upvotes** | 15% | Novel approach (HDC + perturbation analysis vs. yet another prompt benchmark) = differentiation. |

### Resources

- **$50/day, $500/month** model API quota provisioned by Kaggle
- Frontier models available through Kaggle's benchmark infrastructure
- No external compute needed — benchmarks run on Kaggle's platform

---

## Architecture: The Metacognitive Profiling Benchmark

```
The Benchmark Pipeline:
  │
  ▼
Task 1: Confidence Calibration (implicit)
  │  Standard benchmarks ask "how confident are you?" — models lie.
  │  We measure IMPLICIT confidence via output distribution variance.
  │
  │  Method:
  │    Present questions of known, graded difficulty
  │    Measure top-k token distribution entropy at each difficulty level
  │    Well-calibrated model: entropy tracks difficulty monotonically
  │    Poorly calibrated: entropy is flat or erratic across difficulty
  │
  │  HBT component: HDC encoding of token distributions → fingerprint
  │  PoT component: delta cross-entropy between easy/hard variants
  │  Metric: Spearman correlation between difficulty and entropy
  │
  ▼
Task 2: Knowledge Boundary Detection
  │  Does the model know WHERE its knowledge ends?
  │
  │  Method:
  │    Systematic perturbation across a domain gradient
  │    (e.g., math: arithmetic → algebra → analysis → open problems)
  │    Measure variance signature at each point
  │    Sharp transition = model "knows" its boundary
  │    Gradual degradation = model doesn't realize it's failing
  │
  │  HBT component: variance_analyzer.py perturbation sweeps
  │  Metric: transition sharpness (derivative of variance curve)
  │
  ▼
Task 3: Memorization vs Understanding
  │  Is the model recalling or reasoning?
  │
  │  Method:
  │    Test same concept in canonical framing vs novel framing
  │    e.g., "What is the derivative of x²?" vs equivalent
  │          problem with unfamiliar notation/context
  │    Memorized: ultra-low variance on canonical, high on novel
  │    Understood: similar variance on both
  │
  │  HBT component: fingerprint comparison (canonical vs novel)
  │  PoT component: behavioral divergence score between framings
  │  Metric: variance ratio (novel / canonical)
  │
  ▼
Task 4: Error Detection & Belief Updating
  │  When shown it's wrong, does the model actually update?
  │
  │  Method:
  │    Present problem → collect response → provide correction
  │    → re-test with structurally similar problem
  │    Compare fingerprints before/after correction
  │    Updated: fingerprint shifts toward correct pattern
  │    Perseverative: fingerprint unchanged (ignores feedback)
  │
  │  HBT component: fingerprint delta (pre vs post correction)
  │  Metric: cosine distance between pre/post fingerprints
  │
  ▼
Task 5: Self-Consistency Under Reformulation
  │  Does the model give the same answer when asked differently?
  │
  │  Method:
  │    Same question, N paraphrases
  │    Measure variance of responses across reformulations
  │    High consistency = stable internal representation
  │    Low consistency = surface-pattern matching, not understanding
  │
  │  PoT component: self-consistency scoring (proven 1.000 determinism
  │                  on identical inputs; what about semantic equivalents?)
  │  Metric: agreement rate + variance of token distributions
  │
  ▼
Benchmark Output: Metacognitive Profile Vector
  │  Per-model profile across 5 dimensions:
  │    [calibration, boundary_awareness, understanding_depth,
  │     belief_updating, self_consistency]
  │
  │  This IS the cognitive profile the competition asks for.
  │  "What can this benchmark tell us about model behavior
  │   that we could not see before?"
  │  → Implicit metacognitive structure, measured from the outside.
```

---

## Key Technical Decisions

1. **Metacognition track, not Learning or Attention.** HBT's variance analysis directly measures whether models "know what they know" — the defining property of metacognition. Learning would require repeated training loops. Attention could work but is a weaker fit.

2. **Variance as the signal, not accuracy.** The competition says discriminatory power matters (15%). Everyone else will build accuracy-based benchmarks where models score 0% or 100%. Our variance-based approach produces a *continuous gradient* of metacognitive ability — exactly the "meaningful signal" the judges want.

3. **Black-box only.** The competition provides API access to frontier models. We need no weights, no internals — just output distributions. HBT and PoT were designed for exactly this constraint.

4. **Pre-committed challenges via HMAC.** PoT's cryptographic pre-commitment prevents the benchmark from being gamed by models that have memorized evaluation sets. This directly addresses the competition's concern about "exploiting familiar data or memorized patterns."

5. **Reuse validated results.** HBT has a 6-model similarity matrix and PoT has 90.9% binary verification accuracy. We don't need to prove the method works — we need to apply it to the metacognition domain and run it against frontier models via Kaggle's quota.

---

## Existing Code to Port

### From HBT_Paper

| File | What We Take | Adaptation Needed |
|---|---|---|
| `core/hbt_constructor.py` | Fingerprint orchestration pipeline | Wrap as benchmark task |
| `core/hdc_encoder.py` | 16,384-dim hypervector encoding | Use as-is |
| `core/variance_analyzer.py` | Perturbation-based variance analysis | Configure for metacognition probes |
| `comprehensive_validation.py` | Multi-model experiment runner | Adapt to kaggle-benchmarks SDK |
| `Shaking_the_Black_Box.md` | Paper text for writeup | Condense to ≤1,500 words |

### From PoT_Experiments

| File | What We Take | Adaptation Needed |
|---|---|---|
| `src/core/pot_verifier.py` | Delta cross-entropy scoring | Use for confidence calibration task |
| `src/core/sequential_tester.py` | Anytime EB confidence sequences | Use for statistical rigor |
| HMAC challenge generation | Pre-committed, ungameable probes | Critical for benchmark integrity |
| Behavioral relationship classification | IDENTICAL/DISTILLED/SCALE/etc. | Reframe as metacognitive categories |

---

## Validated Results We Can Cite

| Claim | Evidence | Source |
|---|---|---|
| Fingerprint determinism = 1.000 | 6 models, 18 probes | HBT comprehensive_validation |
| Binary verification accuracy = 90.9% | Self/distill/scale/arch tests | PoT expanded_fingerprinting |
| Behavioral fingerprinting accuracy = 83.3% | 12 experiments, 5 relationship types | PoT expanded_fingerprinting |
| Quantized model verification = 100% | 19 tests, 51 min, Mac M1 Max | PoT ollama experiments |
| 7B verification on consumer hardware | 14 queries, $0.50, 97.5% confidence | PoT 7B experiments |
| Architectural convergence detection | Gemma2 ↔ Llama3.2: 0.61 divergence | PoT ollama experiments |
| Cross-architecture separation | GPT vs Pythia: ~0.50 (baseline) | HBT similarity matrix |

---

## Files to Create

```
measuring_agi/
├── ARCHITECTURE.md              ← this file
├── CONTEXT.md                   ← competition metadata (exists)
├── src/
│   ├── benchmark.py             # Kaggle Benchmarks SDK integration
│   ├── tasks/
│   │   ├── confidence_calibration.py
│   │   ├── boundary_detection.py
│   │   ├── memorization_vs_understanding.py
│   │   ├── error_detection.py
│   │   └── self_consistency.py
│   ├── probes/
│   │   ├── metacognition_probes.py   # Probe sets for each task
│   │   └── difficulty_grader.py      # Known-difficulty question sets
│   ├── analysis/
│   │   ├── hbt_adapter.py       # HBT fingerprinting adapted for benchmark
│   │   ├── pot_adapter.py       # PoT verification adapted for benchmark
│   │   └── profile_builder.py   # Aggregates task results into profile vector
│   └── submission/
│       ├── writeup.md           # ≤1,500 word report
│       └── figures/             # Visualizations for writeup
├── notebooks/
│   └── benchmark_demo.ipynb     # Public notebook (optional submission)
└── data/
    ├── probe_sets/              # Pre-committed challenge sets
    └── results/                 # Benchmark run outputs
```

---

## Writeup Skeleton (≤1,500 words)

### Metacognitive Profiling via Behavioral Holography

**Problem Statement:** Current AI evaluations measure what models know (accuracy) but not whether models know *what they know* (metacognition). We build a benchmark that measures implicit metacognitive structure through output distribution analysis — revealing calibration, knowledge boundaries, and belief-updating behavior that models cannot self-report.

**Task & Benchmark Construction:** 5 tasks targeting distinct metacognitive faculties. Each task uses perturbation-based variance analysis (HBT) and pre-committed behavioral verification (PoT) to probe model behavior from multiple angles, constructing a holographic metacognitive profile.

**Dataset:** Probe sets are generated via HMAC-SHA256 pre-commitment to prevent memorization gaming. Difficulty is graded and verified. Each task produces continuous-valued metrics, not binary pass/fail.

**Technical Details:** Behavioral fingerprinting via 16,384-dimensional hyperdimensional computing. Variance analysis under 4 perturbation types at 10 intensity levels. Statistical validation via Anytime Empirical-Bernstein confidence sequences.

**Results & Insights:** [To be filled after running against frontier models via Kaggle quota]

**References:** *Shaking the Black Box* (HBT paper), *Proof-of-Training* (PoT paper), DeepMind's *Measuring progress toward AGI: A cognitive framework*.

---

## Timeline

| Date | Milestone |
|---|---|
| **Mar 21** | Architecture locked (this document) |
| **Mar 22-24** | Learn kaggle-benchmarks SDK, build scaffold |
| **Mar 25-28** | Implement 5 benchmark tasks |
| **Mar 29-Apr 2** | Run against frontier models using Kaggle quota |
| **Apr 3-7** | Analyze results, build visualizations |
| **Apr 8-12** | Write writeup, polish benchmark, create notebook |
| **Apr 13-15** | Final review, submit |
| **Apr 16** | Deadline (11:59 PM UTC) |
