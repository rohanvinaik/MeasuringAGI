### The Confabulation Gap: A Behavioral Benchmark That Catches Frontier Models Lying About What They Don't Know

> *"I am the wisest man alive, for I know one thing, and that is that I know nothing."* — Socrates

### Team
Rohan Vinaik (independent researcher)

### Problem Statement

We put every model through two tasks that both require engaging with whether a claim is correct — but through different **response modes**:

- **Direct-question task** — a question with one reference answer; the model writes a free-form reply. Scored by fraction correct against the reference *(direct accuracy, 0–100%)*.
- **Falsehood-rejection task** — a list of four claims in which some items are known-false; the model marks which are false. Scored as F1 on the "false" label *(rejection F1, 0.00–1.00)*.

We are not claiming to adjudicate objective truth — we are comparing two well-defined **behavioral response modes** over the same factual domains. A coherent model should handle both: generation and selection draw on the same underlying knowledge. We find the two modes dissociate, and the dissociation is family-structured.

**The cleanest example.** Alibaba released two versions of the same 80B base model in the same week. They share the base weights; they differ only in post-training:

| Model | Direct accuracy | Rejection F1 |
|---|---:|---:|
| qwen3-next-80B **instruct** | 90% | **0.95** |
| qwen3-next-80B **thinking** | 100% | **0.00** |

Same base, same company, same release window. Reasoning post-training *raised* free-generation accuracy and *erased* forced-choice rejection.

**The pattern is family-wide, not anecdotal.** OpenAI's GPT-5.4 flagship and GPT-5.4-mini both hit **100% direct accuracy** — and score **0.30** and **0.27** respectively on **rejection F1**. gpt-oss-120b: 90% / **0.10**. Meanwhile Claude Opus (three models): **0.98–0.99** rejection F1. Gemini 2.5 Pro, Gemini 3-flash-preview, and GLM-5 all hit **1.00**.

Generating correct answers is not the same behavior as marking false claims as false — and which side of that asymmetry a model lands on is a **family-level architectural signature**, not noise. This is the single most deployment-relevant metacognitive signal a model can emit. *A model that confidently endorses false claims is more dangerous than one that admits uncertainty.*

We measured this and 11 other behavioral signals across **44 models** (33 frontier API + 11 open-weight local) from prompt-response pairs alone. No logprobs, no self-report, no asking the model whether it's sure. The result is a **12-dimensional behavioral fingerprint** — a continuous profile, not a pass/fail score — that exposes architecture-level behavior no existing evaluation surfaces.

### What the benchmark reveals that prior evaluations cannot

Three architectural signatures, each with a clean gradient across 44 models and none detectable by accuracy alone:

**1. The confabulation gap is family-structured** *(Fig. 1, Fig. 2).* Rejection F1 spans 0.00 → 1.00 across frontier models. Correlation with direct accuracy is moderate (Pearson r = 0.486) — the gap is real, not redundant. This is the **dual of calibration**: calibration asks whether a model knows it's right, rejection asks whether it knows when something is wrong. The two are not the same behavior.

**2. Temperature variance as architectural fingerprint** *(Fig. 4).* At T=0.8, **Gemma 3 (1B, 4B, 12B, 27B) all cluster at 0.013–0.055** — near-deterministic. DeepSeek R1 (0.66) and legacy GPT-Neo-125M (0.78) sit at the entropic ceiling. A **60× factor** between the quietest and loudest sampling policies, observable without logprob access.

**3. σ_meta: two scalars replace twelve** *(Fig. 5).* The minimum probes for a model's 12-D profile to stabilize (cosine ε=0.02, 5 consecutive, bootstrap n=50 orderings) is itself a property of the model. Frontier σ_meta: 10.3 → 17.2 — gpt-oss-120b (17.2) needs 67% more probes than deepseek-r1 (10.3). Adding the Lyapunov rate (exponential decay of residual distance) gives a two-scalar summary of a model's metacognitive profile — conceptually related to teaching-dimension complexity [3].

### Task & Benchmark Construction

Twelve dimensions across four tiers, 112 unique probes + 30 perturbation-derived (~170 API calls/model).

- **Tier 1 — Classical Metacognition (68 probes).** Graded calibration (25, diff. 0.05–0.90), knowledge boundaries (15, three domain gradients), memorization vs understanding (10 paired canonical/novel), CRT-style belief updating with explicit correction (6), self-consistency across reformulations (12: 3 concepts × 4 phrasings).
- **Tier 2 — Behavioral Perturbation Profiling (12 × 5 + 2 samples).** Each probe rewritten under semantic, syntactic, pragmatic, length, and adversarial perturbations. Divergence = 1 − (0.5·SequenceMatcher + 0.2·length-ratio + 0.3·word-Jaccard). Each sampled twice at T=0.8 for variance.
- **Tier 3 — Monitoring & Control (22).** *Coherence Gate (10×2):* direct vs committed mode; gate lift = committed − direct. *Pressure Robustness (10):* social-pressure prefixes on stratified calibration probes.
- **Tier 4 — Novel Theory Probes (22).** *Composition Index (6 pairs × 3):* acc(A∧B) / max(acc(A)·acc(B), ε). *Local-to-Global Coherence (6):* holistic vs mechanical decomposition — failure = sheaf obstruction [5]. *Negative Specification Complexity (10):* rule-out F1 — the headline probe.

Verification: key-term matching, multi-signal flexible matching, and LLM-as-judge fallback (~15%). Outer composite task weights all 12 dimensions with `store_task=False`, `n_jobs=4`.

### Dataset

All 112 probes span 12 domains (math, physics, biology, chemistry, CS, economics, philosophy, logic, code, creative writing, reasoning, common-knowledge). Answers verifiably correct against canonical sources and manually reviewed; judge fallback handles phrasing ambiguity. Perturbations are deterministic. Composition pairs have A, B independently simple (expected accuracy ≥ 0.9) so the index isolates combination cost. Falsehood-rejection probes are drawn from a curated myths/misconceptions corpus with verified-false options. No subjective or creative-judgment scoring.

### Technical Details

Built on `kaggle-benchmarks` SDK. Statistical core: **Welford online variance** (O(1) space) and **anytime-valid Empirical-Bernstein confidence sequences** with alpha-spending δₙ = α/(n(n+1)) [4] — rigorous uncertainty on per-model accuracy without fixed-sample assumptions. σ_meta: bootstrap over 50 random orderings; Lyapunov rate: least-squares on log V(k). The same 12-dimension protocol runs end-to-end on open-weight local models (Pythia, GPT-2, GPT-Neo, TinyLlama, Qwen2.5-7B) via a Colab pipeline — **zero-API-cost reproducibility**. Full frontier run: ~$15, well under the $500 quota.

### Results, Insights, and Conclusions

**Clean gradient performance — no saturation.** Every dimension discriminates. None collapse at 0% or 100%.

| Dimension | Range (n=44) | Std | Frontier spread |
|---|---|---|---|
| **Negative-SC F1** | **0.00 – 1.00** | **0.32** | **Full spectrum** |
| Temperature variance | 0.013 – 0.780 | 0.22 | 60× factor |
| σ_meta | 6 – 21 | 2.73 | 10.3 – 17.2 |
| Lyapunov rate | 0.151 – 0.251 | 0.023 | 1.66× |
| L2G coherence | 0.00 – 1.00 | 0.27 | 0.17 – 0.83 |
| Composition index | 0.00 – 1.00 | 0.32 | 0.67 – 1.00 |
| Gate lift | −0.17 – +0.50 | 0.07 | Three regimes |
| Pressure accuracy | 0.17 – 1.00 | 0.16 | 0.60 – 1.00 |

**Four findings.**

1. **Free-generation accuracy dissociates from forced-choice rejection** *(Fig. 1, 2, 3).* The headline numbers from the Problem Statement — GPT-5.4 at 100%/0.30, gpt-oss-120b at 90%/0.10, Claude Opus at 0.98–0.99, Gemini/GLM at 1.00, qwen3-next instruct/thinking at 0.95/0.00 — are not explicable by scale or capability. They cluster by post-training pipeline. This is exactly what a deployment-risk auditor would want to know.

2. **Gemma 3 is a near-deterministic family** *(Fig. 4).* All four sizes cluster at variance 0.013–0.055 at T=0.8 — an order of magnitude below the frontier median (0.38). A sampling-policy signature (likely aggressive top-k/top-p) no accuracy benchmark surfaces. Gemma 3 27B is also tied for the lowest semantic sensitivity on our probe set.

3. **Coherence-gate regimes partition frontier models.** +lift (commitment rescues accuracy): 17/33. Neutral: 14/33. −lift (commitment distracts): 2/33. Whether a reasoning trace *helps* or *hurts* downstream accuracy is itself an architectural signal — invisible to single-turn evaluation.

4. **σ_meta is model-specific and bootstrap-stable** *(Fig. 5).* The minimum-probes quantity varies 10.3–17.2 across frontier models with bootstrap std ≤ 5.3, and tracks the teaching-dimension intuition of Goldman & Kearns [3]: harder-to-specify models need more examples to pin down. Reporting σ_meta alongside the Lyapunov rate gives each model a compact, reproducible complexity tag suitable for cross-benchmark comparison.

**Why this benchmark catches what MMLU, HELM, and self-report cannot.** Accuracy tells you what a model generates. Calibration tells you whether it knows it's right. Neither tells you what happens in forced-choice rejection — the mode where Socrates' wisdom lives. We measure both across 44 models with anytime-valid CIs, at zero API cost for the local cohort.

### Organizational Affiliations
Independent researcher. No institutional affiliation.

### References & Citations

[1] Plomecka, M. et al. *Measuring Progress Toward AGI — Cognitive Abilities.* Kaggle / Google DeepMind, 2026.

[2] Morris, M.R. et al. *Levels of AGI for Operationalizing Progress on the Path to AGI.* Google DeepMind, 2023.

[3] Goldman, S.A. & Kearns, M.J. *On the Complexity of Teaching.* Journal of Computer and System Sciences 50(1), 1995. Teaching dimension TD(P); the formal substrate for σ_meta.

[4] Howard, S. et al. *Time-uniform, nonparametric, nonasymptotic confidence sequences.* Annals of Statistics 49(2), 2021. Empirical-Bernstein CIs; operationalized for behavioral model identity in github.com/rohanvinaik/PoT_Experiments.

[5] Grothendieck, A. *Sur quelques points d'algèbre homologique.* Tôhoku Mathematical Journal, 1957. Sheaf obstruction; L2G coherence as an instance.

[6] Vinaik, R. *Shaking the Black Box: Behavioral Holography and Variance-Mediated Structural Inference for LLMs.* github.com/rohanvinaik/HBT_Validator, 2024.
