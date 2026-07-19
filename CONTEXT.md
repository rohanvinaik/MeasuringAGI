# measuring_agi Context

Build a Kaggle Benchmark (using kaggle-benchmarks SDK) that isolates and measures metacognitive abilities of frontier LLMs. The benchmark must reveal something about model behavior that existing evaluations cannot see. Specifically: can a model accurately assess its own confidence, detect its knowledge boundaries, distinguish memorization from understanding, update beliefs after correction, and maintain self-consistency across reformulations? This is for the Google DeepMind 'Measuring Progress Toward AGI' hackathon, Metacognition track.

Architecture: Prior work: (1) HBT paper 'Shaking the Black Box: Behavioral Holography and Variance-Mediated Structural Inference for LLMs' — our own published work on behavioral fingerprinting via perturbation analysis. (2) PoT paper on behavioral model identity verification using HMAC pre-committed challenges and delta cross-entropy scoring. (3) Google DeepMind's 'Measuring progress toward AGI: A cognitive framework' — the paper this competition is based on, which defines the 5 cognitive faculty tracks. (4) COEC 7-tuple formalization provides the theoretical backbone for parameterizing constraint spaces (used in probe design). (5) Specification Complexity σ(P,μ) — minimum observations to characterize capability, applied here as minimum probes to characterize metacognitive profile.

Forbidden:
- proposed_rules
- existing_rule_count
- directives_analyzed
- already_covered
