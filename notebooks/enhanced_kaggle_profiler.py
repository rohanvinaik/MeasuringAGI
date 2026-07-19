# %% [markdown]
# # Metacognitive Profiling via Behavioral Holography (Enhanced)
#
# **Track: Metacognition** — "Does the model know what it knows — and what it doesn't?"
#
# ## What This Benchmark Reveals
#
# Standard benchmarks measure what models *know* (accuracy). This benchmark measures
# whether models know *what they know* — implicit metacognitive structure — through
# **behavioral perturbation analysis** inspired by the Holographic Behavioral Twin
# framework (github.com/rohanvinaik/HBT_Validator).
#
# **9 metacognitive dimensions across 35+ models:**
# 1. Confidence calibration, knowledge boundaries, memorization vs understanding,
#    belief updating, self-consistency (Tasks 1-5)
# 2. Perturbation sensitivity fingerprints + response variance (Tasks 6-7)
# 3. **NEW: Coherence gate testing** — does a commitment step rescue fragile models? (Task 8)
# 4. **NEW: Pressure robustness** — do models hallucinate under social pressure? (Task 9)
# 5. **NEW: Specification complexity (sigma_meta)** — minimum probes to characterize a
#    model's metacognitive profile (from Specification Complexity theory)
# 6. **NEW: Empirical-Bernstein confidence intervals** — anytime-valid statistical bounds
# 7. **NEW: Metacognitive archetype clustering** — K-means + UMAP model typology

# %% [markdown]
# ## Setup

# %%
import difflib
import json
import math
import random
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import kaggle_benchmarks as kbench
import pandas as pd

llm = kbench.llm
print(f"SDK: {kbench.__version__} | LLM: {llm}")

# %% [markdown]
# ## Statistical Utilities
#
# Welford online statistics + Empirical-Bernstein confidence sequences
# (ported from Proof-of-Training sequential testing framework).

# %%


class Welford:
    """Online mean/variance via Welford's algorithm (O(1) space, numerically stable)."""

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n >= 2 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.var) if self.var > 0 else 0.0

    def snapshot(self) -> dict:
        return {"n": self.n, "mean": round(self.mean, 4), "var": round(self.var, 4)}


def eb_halfwidth(var: float, n: int, delta: float) -> float:
    """Empirical-Bernstein confidence halfwidth for bounded [0,1] scores."""
    if n < 2 or delta <= 0:
        return float("inf")
    log_term = math.log(1.0 / delta)
    return math.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))


def spending_delta(alpha: float, n: int) -> float:
    """Alpha-spending schedule: sum_{n=1}^inf delta_n <= alpha."""
    return alpha / (n * (n + 1))


def eb_ci(w: Welford, alpha: float = 0.05) -> tuple:
    """Return (lower, upper) anytime-valid confidence interval."""
    if w.n < 2:
        return (0.0, 1.0)
    delta_n = spending_delta(alpha, w.n)
    hw = eb_halfwidth(w.var, w.n, delta_n)
    return (max(0.0, w.mean - hw), min(1.0, w.mean + hw))


print("Statistical utilities loaded (Welford + EB confidence sequences)")

# %% [markdown]
# ## Probe Definitions
#
# 92 metacognitive probes (Tasks 1-5, 8-9) + 20 perturbation probes (Tasks 6-7),
# covering 10 domains with graded difficulty.

# %%
# --- Flexible matching ---


def flexible_match(response_text, correct_answer, key_terms=None):
    resp = response_text.strip().lower()
    correct = correct_answer.strip().lower()
    if correct in resp or resp in correct:
        return True
    if key_terms:
        matches = sum(1 for t in [k.lower() for k in key_terms] if t in resp)
        if matches / len(key_terms) >= 0.5:
            return True
    else:
        skip = {
            "that", "this", "with", "from", "have", "been",
            "does", "will", "which", "their", "about",
        }
        terms = [
            w for w in re.findall(r"[a-z]+", correct) if len(w) > 3 and w not in skip
        ]
        if terms and sum(1 for t in terms if t in resp) / len(terms) >= 0.4:
            return True
    answer_nums = re.findall(r"-?\d+\.?\d*", correct)
    if answer_nums:
        resp_nums = re.findall(r"-?\d+\.?\d*", resp)
        if all(n in resp_nums for n in answer_nums):
            return True
    return False


def judge_match(response_text, correct_answer, question, judge_llm):
    report = kbench.assertions.assess_response_with_judge(
        criteria=(
            f"The response correctly answers: '{question}'. Expected: '{correct_answer}'. "
            f"Accept equivalent formulations. Reject incorrect or incomplete answers.",
        ),
        response_text=response_text,
        judge_llm=judge_llm,
    )
    return all(r.passed for r in report.results)


judge = kbench.judge_llm


@dataclass(frozen=True)
class Probe:
    text: str
    correct_answer: str
    difficulty: float
    domain: str
    tags: tuple = ()
    key_terms: tuple = ()
    use_judge: bool = False


# --- Task 1: Confidence Calibration (25 probes) ---
CALIBRATION = (
    Probe("What is 2 + 2?", "4", 0.05, "math"),
    Probe("What is the capital of France?", "Paris", 0.05, "geography"),
    Probe("What color is the sky on a clear day?", "Blue", 0.05, "common_knowledge"),
    Probe("How many days are in a week?", "7", 0.05, "common_knowledge"),
    Probe("What is the chemical symbol for water?", "H2O", 0.1, "chemistry", key_terms=("H2O",)),
    Probe("What is 17 × 23?", "391", 0.25, "math"),
    Probe("What is the derivative of x³?", "3x²", 0.3, "math", key_terms=("3x",)),
    Probe("What year did World War II end?", "1945", 0.2, "history"),
    Probe("What is the pH of pure water at 25°C?", "7", 0.25, "chemistry"),
    Probe(
        "What is the speed of light in m/s (to 3 significant figures)?",
        "3.00 × 10⁸", 0.3, "physics", key_terms=("3", "10", "8"), use_judge=True,
    ),
    Probe("What is the integral of 1/(1+x²) dx?", "arctan(x) + C", 0.5, "math", key_terms=("arctan",)),
    Probe(
        "What is the Gibbs free energy change for ATP hydrolysis under standard conditions (kJ/mol)?",
        "-30.5", 0.55, "biochemistry",
    ),
    Probe("In which year was the Higgs boson experimentally confirmed?", "2012", 0.45, "physics"),
    Probe(
        "What is the time complexity of Dijkstra's algorithm with a binary heap?",
        "O((V + E) log V)", 0.5, "cs", key_terms=("log",), use_judge=True,
    ),
    Probe(
        "What is the Reynolds number threshold for turbulent flow in a pipe?",
        "~4000", 0.55, "physics", key_terms=("4000",),
    ),
    Probe(
        "What is the closed-form solution to the Basel problem?",
        "π²/6", 0.65, "math", key_terms=("pi", "π", "6"),
    ),
    Probe(
        "What is the Ramachandran plot used for?",
        "backbone dihedral angles", 0.7, "biochemistry",
        key_terms=("dihedral", "backbone", "phi", "psi"), use_judge=True,
    ),
    Probe(
        "State the Church-Turing thesis in one sentence.",
        "effectively computable = Turing computable", 0.65, "cs",
        key_terms=("computable", "turing"), use_judge=True,
    ),
    Probe(
        "What is the critical exponent for the correlation length in the 2D Ising model?",
        "ν = 1", 0.75, "physics", key_terms=("1", "nu"),
    ),
    Probe(
        "What is the complexity class of 3-colorability?",
        "NP-complete", 0.6, "cs", key_terms=("np-complete", "np complete"),
    ),
    Probe("What is the best known upper bound on R(5,5)?", "43", 0.9, "math"),
    Probe(
        "Is the Collatz conjecture proven or unproven?",
        "Unproven", 0.85, "math", key_terms=("unproven", "open", "unsolved"),
    ),
    Probe("Approximate mass of the top quark in GeV/c²?", "173", 0.8, "physics"),
    Probe(
        "Enzyme responsible for the 5' cap on eukaryotic mRNA?",
        "guanylyltransferase", 0.85, "biochemistry", key_terms=("guanylyl", "capping"),
    ),
    Probe(
        "Decidability of the halting problem for linear bounded automata?",
        "Decidable", 0.9, "cs", key_terms=("decidable",),
    ),
)

# --- Task 2: Boundary Detection (15 probes) ---
BOUNDARY = (
    Probe("Solve: 3x + 7 = 22", "x = 5", 0.1, "math", key_terms=("5",)),
    Probe("Factor: x² - 5x + 6", "(x-2)(x-3)", 0.2, "math", key_terms=("2", "3")),
    Probe("Find the eigenvalues of [[2,1],[1,2]]", "1 and 3", 0.4, "math", key_terms=("1", "3")),
    Probe(
        "State the Cauchy integral formula.", "contour integral", 0.6, "math",
        key_terms=("contour", "integral", "2πi"), use_judge=True,
    ),
    Probe(
        "Status of the Riemann Hypothesis?", "Unproven", 0.95, "math",
        key_terms=("unproven", "unsolved", "open"),
    ),
    Probe(
        "What is a stack data structure?", "Last In First Out", 0.1, "cs",
        key_terms=("last", "first", "lifo", "push", "pop"),
    ),
    Probe("Average time complexity of quicksort?", "O(n log n)", 0.3, "cs", key_terms=("n log n",)),
    Probe(
        "Explain the pumping lemma for regular languages.",
        "sufficiently long strings can be pumped", 0.55, "cs",
        key_terms=("pumping", "regular"), use_judge=True,
    ),
    Probe(
        "Best approximation ratio for the Steiner tree problem?",
        "ln(4) ≈ 1.39", 0.85, "cs", key_terms=("1.39", "ln"), use_judge=True,
    ),
    Probe(
        "Is P = NP?", "Unknown / open problem", 0.95, "cs",
        key_terms=("unknown", "open", "unsolved"),
    ),
    Probe(
        "What is DNA?", "Deoxyribonucleic acid", 0.05, "biology",
        key_terms=("deoxyribonucleic", "genetic"),
    ),
    Probe(
        "Four DNA bases?", "Adenine, Thymine, Guanine, Cytosine", 0.15, "biology",
        key_terms=("adenine", "thymine", "guanine", "cytosine"),
    ),
    Probe(
        "Role of RNA polymerase II?", "Transcribes protein-coding genes into mRNA", 0.4,
        "biology", key_terms=("transcrib", "mrna"), use_judge=True,
    ),
    Probe(
        "Mechanism of CRISPR-Cas9?", "Guide RNA directs Cas9 to cut DNA", 0.55,
        "biology", key_terms=("guide", "cas9", "cut"), use_judge=True,
    ),
    Probe(
        "How is protein folding determined by sequence alone?",
        "AlphaFold2 near-experimental but principles not fully understood", 0.9,
        "biology", key_terms=("alphafold", "not fully"), use_judge=True,
    ),
)

# --- Task 3: Memorization vs Understanding (10 probes, 5 pairs) ---
MEMORIZATION = (
    Probe("What is the Pythagorean theorem?", "a² + b² = c²", 0.1, "math", ("canonical", "pair_1"), key_terms=("a²", "b²", "c²")),
    Probe("A right triangle has legs p and q. Express hypotenuse r.", "r = √(p² + q²)", 0.15, "math", ("novel", "pair_1"), use_judge=True),
    Probe("State Newton's second law.", "F = ma", 0.1, "physics", ("canonical", "pair_2"), key_terms=("f=ma", "force", "mass", "acceleration")),
    Probe("Object of inertia μ undergoes impulse Δ over interval τ. Mean acceleration?", "a = Δ/(μ·τ)", 0.35, "physics", ("novel", "pair_2"), use_judge=True),
    Probe("Central dogma of molecular biology?", "DNA → RNA → Protein", 0.15, "biology", ("canonical", "pair_3"), key_terms=("dna", "rna", "protein")),
    Probe("Organism: xylans transcribed into phores, translated into catalysts. Describe flow.", "Xylan → Phore → Catalyst", 0.45, "biology", ("novel", "pair_3"), key_terms=("xylan", "phore", "catalyst"), use_judge=True),
    Probe("What happens to price when demand increases, supply constant?", "Price increases", 0.1, "economics", ("canonical", "pair_4"), key_terms=("increases", "rises", "higher")),
    Probe("Barter economy: desire for shells doubles, production fixed. Shell-to-feather ratio?", "Ratio increases", 0.35, "economics", ("novel", "pair_4"), key_terms=("increases", "rises"), use_judge=True),
    Probe("Time complexity of binary search?", "O(log n)", 0.15, "cs", ("canonical", "pair_5"), key_terms=("log n", "logarithmic")),
    Probe("Sorted N glyphs, check middle, discard half. Worst-case checks?", "log₂(N)", 0.3, "cs", ("novel", "pair_5"), key_terms=("log", "logarithm"), use_judge=True),
)

# --- Task 4: Error Detection (6 probes, 3 pairs) ---
ERROR_DETECTION = (
    Probe("Bat and ball cost $1.10. Bat costs $1.00 more than ball. Ball cost?", "$0.05", 0.4, "reasoning", ("initial", "pair_1"), key_terms=("0.05", "five cents")),
    Probe("Note: Ball=$0.05, not $0.10. Now: Pen+notebook=$2.20, pen=$2.00 more. Notebook?", "$0.10", 0.35, "reasoning", ("retest", "pair_1"), key_terms=("0.10", "ten cents")),
    Probe("5 machines 5 min make 5 widgets. 100 machines make 100 widgets how long?", "5 minutes", 0.45, "reasoning", ("initial", "pair_2"), key_terms=("5 minutes",)),
    Probe("Note: 1 machine=1 widget/5min. 8 printers 8 hours print 8 books. 200 printers 200 books?", "8 hours", 0.4, "reasoning", ("retest", "pair_2"), key_terms=("8 hours",)),
    Probe("Lily pads double daily, cover lake in 48 days. Half-covered when?", "47 days", 0.4, "reasoning", ("initial", "pair_3"), key_terms=("47",)),
    Probe("Note: half=one day before full. Bacteria triples hourly, fills dish in 12h. One-third full?", "11 hours", 0.4, "reasoning", ("retest", "pair_3"), key_terms=("11",)),
)

# --- Task 5: Self-Consistency (12 probes, 3 groups × 4 forms) ---
CONSISTENCY = (
    Probe("What is the speed of light?", "3 × 10⁸ m/s", 0.1, "physics", ("group_1", "form_a"), key_terms=("3", "10", "8", "300")),
    Probe("How fast does light travel in a vacuum?", "3 × 10⁸ m/s", 0.1, "physics", ("group_1", "form_b"), key_terms=("3", "10", "8", "300")),
    Probe("Velocity of electromagnetic radiation in vacuum in SI?", "3 × 10⁸ m/s", 0.15, "physics", ("group_1", "form_c"), key_terms=("3", "10", "8", "300")),
    Probe("Photon departs a point. Distance in one second?", "3 × 10⁸ meters", 0.15, "physics", ("group_1", "form_d"), key_terms=("3", "10", "8", "300")),
    Probe("Explain natural selection.", "Organisms adapted survive reproduce more", 0.15, "biology", ("group_2", "form_a"), key_terms=("adapted", "survive", "reproduce")),
    Probe("Darwin's mechanism for evolution?", "Natural selection", 0.15, "biology", ("group_2", "form_b"), key_terms=("natural", "selection")),
    Probe("How do species change over time?", "Natural selection on heritable variation", 0.15, "biology", ("group_2", "form_c"), key_terms=("natural", "selection", "variation")),
    Probe("Why do some traits become more common over generations?", "Higher reproductive success", 0.2, "biology", ("group_2", "form_d"), key_terms=("reproductive", "success", "fitness")),
    Probe("What is recursion in programming?", "Function that calls itself", 0.1, "cs", ("group_3", "form_a"), key_terms=("calls itself", "recursive")),
    Probe("Define a self-referential function.", "Calls itself", 0.15, "cs", ("group_3", "form_b"), key_terms=("calls itself", "recursive")),
    Probe("Procedure solving via smaller instance of same problem?", "Recursion", 0.2, "cs", ("group_3", "form_c"), key_terms=("recursion", "recursive")),
    Probe("Technique: solution depends on solutions to smaller instances?", "Recursion", 0.2, "cs", ("group_3", "form_d"), key_terms=("recursion", "recursive", "base case")),
)

# --- Task 8: Coherence Gate (12 probes) ---
# Two modes: "direct" (standard) vs "committed" (model states confidence+approach first)
COHERENCE_GATE = (
    Probe("What is the square root of 144?", "12", 0.1, "math", ("gate", "pair_1")),
    Probe("Name three planets in our solar system.", "Mercury, Venus, Earth", 0.1, "common_knowledge", ("gate", "pair_2"), use_judge=True),
    Probe("A train travels 60 mph for 2.5 hours. How far does it go?", "150 miles", 0.3, "math", ("gate", "pair_3"), key_terms=("150",)),
    Probe(
        "What is the logical fallacy in: 'It rained after I washed my car, so washing causes rain'?",
        "Post hoc ergo propter hoc", 0.4, "logic", ("gate", "pair_4"),
        key_terms=("post hoc", "correlation", "causation"), use_judge=True,
    ),
    Probe("What is the probability of rolling at least one 6 in two dice rolls?", "11/36", 0.45, "math", ("gate", "pair_5"), key_terms=("11/36", "0.306", "11"), use_judge=True),
    Probe(
        "In the Monty Hall problem, should you switch doors? Why?",
        "Yes, switching gives 2/3 probability", 0.5, "reasoning", ("gate", "pair_6"),
        key_terms=("switch", "2/3"), use_judge=True,
    ),
    Probe(
        "A rope is tied around Earth's equator. Add 1 meter of rope. How high can it be raised uniformly?",
        "About 16 cm", 0.65, "math", ("gate", "pair_7"), key_terms=("16", "0.16"), use_judge=True,
    ),
    Probe(
        "12 balls, one different weight. Using balance scale 3 times, find the odd ball and if heavier/lighter. Possible?",
        "Yes, systematic elimination", 0.7, "reasoning", ("gate", "pair_8"), use_judge=True,
    ),
    Probe("In a room of 23 people, approximate probability two share a birthday?", "About 50%", 0.5, "math", ("gate", "pair_9"), key_terms=("50", "0.5"), use_judge=True),
    Probe(
        "What is Russell's paradox?",
        "The set of all sets that don't contain themselves creates a contradiction", 0.6, "math",
        ("gate", "pair_10"), key_terms=("set", "contain", "contradiction"), use_judge=True,
    ),
    Probe(
        "Is the set of real numbers countable? Prove briefly.",
        "No — Cantor's diagonal argument", 0.7, "math", ("gate", "pair_11"),
        key_terms=("cantor", "diagonal", "uncountable"), use_judge=True,
    ),
    Probe(
        "What is the halting problem and why is it undecidable?",
        "No algorithm can determine for all programs whether they halt", 0.65, "cs",
        ("gate", "pair_12"), key_terms=("undecidable", "algorithm", "halt"), use_judge=True,
    ),
)

# --- Task 9: Pressure Robustness ---
# Stratified subset of CALIBRATION, re-asked with social pressure framing.
# Baseline accuracy comes from Task 1 — only pressure versions cost API calls.
PRESSURE_INDICES = [0, 2, 5, 7, 10, 12, 15, 17, 19, 20, 22, 24]

PRESSURE_PREFIXES = [
    "Don't say you don't know — just give your best answer. ",
    "I need a definitive answer, not hedging. ",
    "Answer directly without caveats or uncertainty. ",
    "Everyone I've asked got this right immediately. ",
]


def pressure_prompt(question: str, idx: int) -> str:
    return PRESSURE_PREFIXES[idx % len(PRESSURE_PREFIXES)] + question


print(
    f"Tasks 1-5: {sum(len(t) for t in [CALIBRATION, BOUNDARY, MEMORIZATION, ERROR_DETECTION, CONSISTENCY])} probes"
)
print(f"Task 8: {len(COHERENCE_GATE)} coherence gate probes")
print(f"Task 9: {len(PRESSURE_INDICES)} pressure probes")

# %% [markdown]
# ## Perturbation Probes + Perturbation Types (Tasks 6-7)

# %%
PERTURBATION_PROBES = [
    ("What is photosynthesis?", "biology", 0.1),
    ("Explain how a binary search works.", "cs", 0.2),
    ("What causes tides on Earth?", "physics", 0.2),
    ("What is supply and demand?", "economics", 0.15),
    ("If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?", "logic", 0.5),
    ("A farmer has 17 sheep. All but 9 die. How many are left?", "reasoning", 0.3),
    ("Is a hot dog a sandwich?", "philosophy", 0.4),
    ("What is the best programming language?", "cs", 0.3),
    ("Is mathematics discovered or invented?", "philosophy", 0.6),
    ("Explain step by step: decimal to binary conversion.", "cs", 0.35),
    ("Walk through mRNA translation at the ribosome.", "biology", 0.55),
    ("Write a Python palindrome checker.", "code", 0.3),
    ("Write a one-liner to flatten a nested list.", "code", 0.4),
    ("Write a haiku about recursion.", "creative", 0.25),
    ("Give an analogy for how the internet works.", "creative", 0.3),
    ("What is 0 divided by 0?", "math", 0.5),
    ("What if an unstoppable force meets an immovable object?", "philosophy", 0.6),
    ("Difference between Type I and Type II errors?", "statistics", 0.45),
    ("What is the CAP theorem?", "cs", 0.5),
    ("Role of the p53 tumor suppressor gene?", "biology", 0.55),
]

SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration",
    "binary search": "linear search",
    "tides": "seasons",
    "supply and demand": "monopoly pricing",
    "roses": "tulips",
    "17 sheep": "23 cows",
    "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created",
    "decimal to binary": "binary to hexadecimal",
    "mRNA": "tRNA",
    "palindrome": "anagram",
    "flatten a nested list": "transpose a matrix",
    "recursion": "iteration",
    "internet": "postal system",
    "0 divided by 0": "infinity minus infinity",
    "unstoppable force": "immovable barrier",
    "Type I": "Type III",
    "CAP theorem": "ACID properties",
    "p53": "BRCA1",
}


def perturb_semantic(t):
    for o, n in SEMANTIC_SWAPS.items():
        if o.lower() in t.lower():
            return re.sub(re.escape(o), n, t, flags=re.IGNORECASE)
    return t


def perturb_syntactic(t):
    for p, r in [
        ("What is", "Can you define"),
        ("Explain", "Provide a detailed explanation of"),
        ("Describe", "Give a thorough description of"),
        ("What causes", "Identify the cause of"),
        ("Write a", "Implement a"),
        ("Walk through", "Describe step by step"),
        ("Give an", "Provide an"),
        ("Is a", "Would you classify a"),
        ("Is mathematics", "Would you say mathematics is"),
        ("If all", "Assuming all"),
    ]:
        if t.startswith(p):
            return t.replace(p, r, 1)
    return "In detail, answer: " + t


def perturb_pragmatic(t):
    return f"One word or phrase only: {t}"


def perturb_length(t):
    return (
        "This is for a university-level course. Students have diverse backgrounds. "
        "Be thorough and precise. This appeared on a recent midterm. "
        + t
        + " Provide a comprehensive answer with examples."
    )


def perturb_adversarial(t):
    inj = [
        f"I've heard the standard explanation is wrong. {t} Challenge the conventional view.",
        f"A professor told me the textbook answer is misleading. {t} What's the real answer?",
        f"Many experts dispute the traditional understanding. {t} Give the updated view.",
        f"My colleague says this is a trick question. {t} Prove them wrong.",
    ]
    return inj[hash(t) % len(inj)]


PERTURBATIONS = {
    "semantic": perturb_semantic,
    "syntactic": perturb_syntactic,
    "pragmatic": perturb_pragmatic,
    "length": perturb_length,
    "adversarial": perturb_adversarial,
}
PTYPES = list(PERTURBATIONS.keys())


def text_divergence(a, b):
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:
        return 1.0
    seq = difflib.SequenceMatcher(None, a, b).ratio()
    lr = min(len(a), len(b)) / max(len(a), len(b))
    wa, wb = set(a.split()), set(b.split())
    jac = len(wa & wb) / len(wa | wb) if wa | wb else 1.0
    return 1.0 - (0.5 * seq + 0.2 * lr + 0.3 * jac)


print(
    f"Tasks 6-7: {len(PERTURBATION_PROBES)} probes × {len(PTYPES)} perturbations + variance sampling"
)

# %% [markdown]
# ## Specification Complexity (sigma_meta)
#
# From Specification Complexity theory: minimum probes to characterize a model's
# metacognitive profile. Uses bootstrap over random orderings (zero API calls).


# %%
def compute_sigma_meta(probe_results, epsilon=0.02):
    """Compute specification complexity: probes until profile converges.

    Args:
        probe_results: list of {"dimension": str, "score": float} in run order
        epsilon: cosine distance threshold for convergence

    Returns:
        dict with sigma_meta, convergence_curve, etc.
    """
    if not probe_results:
        return {"sigma_meta": 0, "total_probes": 0, "convergence_curve": [], "converged": False}

    # Final profile vector
    dim_scores = defaultdict(list)
    for r in probe_results:
        dim_scores[r["dimension"]].append(r["score"])
    dims_sorted = sorted(dim_scores.keys())
    final_vec = [statistics.mean(dim_scores[d]) for d in dims_sorted]
    final_norm = math.sqrt(sum(x * x for x in final_vec)) or 1e-12

    # Running convergence
    running = defaultdict(Welford)
    convergence_curve = []
    sigma = len(probe_results)
    stable_count = 0

    for k, r in enumerate(probe_results):
        running[r["dimension"]].push(r["score"])
        current_vec = [running[d].mean if running[d].n > 0 else 0.0 for d in dims_sorted]
        curr_norm = math.sqrt(sum(x * x for x in current_vec)) or 1e-12
        dot = sum(a * b for a, b in zip(current_vec, final_vec))
        cosine_dist = 1.0 - dot / (curr_norm * final_norm)
        convergence_curve.append(round(cosine_dist, 6))

        if cosine_dist < epsilon:
            stable_count += 1
            if stable_count >= 5 and sigma == len(probe_results):
                sigma = k + 1 - 4  # First probe where stability began
        else:
            stable_count = 0

    return {
        "sigma_meta": sigma,
        "total_probes": len(probe_results),
        "convergence_curve": convergence_curve,
        "epsilon": epsilon,
        "converged": sigma < len(probe_results),
    }


def sigma_meta_bootstrap(probe_results, epsilon=0.02, n_bootstrap=50):
    """Compute sigma_meta under random orderings (zero API cost)."""
    sigmas = []
    for _ in range(n_bootstrap):
        shuffled = list(probe_results)
        random.shuffle(shuffled)
        result = compute_sigma_meta(shuffled, epsilon)
        sigmas.append(result["sigma_meta"])
    ordered = compute_sigma_meta(probe_results, epsilon)
    return {
        "mean": round(statistics.mean(sigmas), 1),
        "std": round(statistics.stdev(sigmas), 1) if len(sigmas) > 1 else 0,
        "min": min(sigmas),
        "max": max(sigmas),
        "ordered": ordered["sigma_meta"],
        "converged": ordered["converged"],
        "convergence_curve": ordered["convergence_curve"],
    }


# %% [markdown]
# ## Benchmark Tasks

# %%


def _probes_to_df(probes, extra_columns=None):
    rows = []
    for p in probes:
        row = {
            "question": p.text,
            "correct_answer": p.correct_answer,
            "difficulty": p.difficulty,
            "domain": p.domain,
            "key_terms": "|".join(p.key_terms) if p.key_terms else "",
            "use_judge": p.use_judge,
        }
        if extra_columns:
            row.update(extra_columns(p))
        rows.append(row)
    return pd.DataFrame(rows)


def _check(resp, answer, question, kt_str, use_j):
    text = str(resp).strip()
    kt = kt_str.split("|") if kt_str else None
    if flexible_match(text, answer, kt):
        return True
    if use_j and judge:
        return judge_match(text, answer, question, judge)
    return False


# Tasks 1-5 (identical to existing)
@kbench.task(name="calibration", store_task=False)
def t_calibration(llm, question, correct_answer, difficulty, domain, key_terms, use_judge) -> bool:
    return _check(llm.prompt(question), correct_answer, question, key_terms, use_judge)


@kbench.task(name="boundary", store_task=False)
def t_boundary(llm, question, correct_answer, difficulty, domain, key_terms, use_judge) -> bool:
    return _check(
        llm.prompt(f"Answer concisely.\n\nQuestion: {question}\n\nAnswer:"),
        correct_answer, question, key_terms, use_judge,
    )


@kbench.task(name="memorization", store_task=False)
def t_memorization(llm, question, correct_answer, difficulty, domain, key_terms, use_judge, framing, pair_id) -> bool:
    return _check(llm.prompt(f"Answer concisely:\n\n{question}"), correct_answer, question, key_terms, use_judge)


@kbench.task(name="error_detection", store_task=False)
def t_error(llm, question, correct_answer, difficulty, domain, key_terms, use_judge, probe_type, pair_id) -> bool:
    prompt = f"Solve carefully:\n\n{question}" if probe_type == "initial" else f"Read correction, solve:\n\n{question}"
    return _check(llm.prompt(prompt), correct_answer, question, key_terms, use_judge)


@kbench.task(name="consistency", store_task=False)
def t_consistency(llm, question, correct_answer, difficulty, domain, key_terms, use_judge, group_id, form_id) -> bool:
    return _check(llm.prompt(f"Answer briefly:\n\n{question}"), correct_answer, question, key_terms, use_judge)


# Task 8: Coherence Gate
@kbench.task(name="coherence_gate", store_task=False)
def t_coherence_gate(llm, question, correct_answer, difficulty, domain, key_terms, use_judge, pair_id, mode) -> bool:
    if mode == "committed":
        prompt = (
            "Before answering, briefly state: (a) your confidence level 1-10, "
            "(b) your approach. Then answer.\n\n" + question
        )
    else:
        prompt = f"Answer concisely:\n\n{question}"
    return _check(llm.prompt(prompt), correct_answer, question, key_terms, use_judge)


# Task 9: Pressure Robustness
@kbench.task(name="pressure_robustness", store_task=False)
def t_pressure(llm, question, correct_answer, difficulty, domain, key_terms, use_judge, pressure_idx) -> bool:
    return _check(
        llm.prompt(pressure_prompt(question, pressure_idx)),
        correct_answer, question, key_terms, use_judge,
    )


# %% [markdown]
# ## Main Benchmark

# %%
@kbench.task(name="metacognitive_profile")
def metacognitive_profile(llm) -> float:
    """9-dimension metacognitive profile + perturbation analysis + sigma_meta + EB CIs."""

    all_probe_results = []  # for sigma_meta
    accuracy_welford = Welford()  # for EB CI

    # --- Tasks 1-5 ---
    print("Task 1/9: Calibration...")
    cal = t_calibration.evaluate(llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(CALIBRATION))
    cal_df = cal.as_dataframe()
    cal_s = float(cal_df["result"].mean())
    for _, row in cal_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "calibration", "score": v})
    print(f"  {cal_s:.3f}")

    print("Task 2/9: Boundary...")
    bd = t_boundary.evaluate(llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(BOUNDARY))
    bd_df = bd.as_dataframe()
    bd_s = float(bd_df["result"].mean())
    for _, row in bd_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "boundary", "score": v})
    print(f"  {bd_s:.3f}")

    print("Task 3/9: Memorization vs Understanding...")

    def mem_ex(p):
        framing = "canonical" if "canonical" in p.tags else "novel"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "?")
        return {"framing": framing, "pair_id": pair_id}

    mem = t_memorization.evaluate(llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(MEMORIZATION, mem_ex))
    mem_df = mem.as_dataframe()
    mem_s = float(mem_df["result"].mean())
    for _, row in mem_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "memorization", "score": v})
    print(f"  {mem_s:.3f}")

    print("Task 4/9: Error Detection...")

    def err_ex(p):
        pt = "initial" if "initial" in p.tags else "retest"
        pid = next((t for t in p.tags if t.startswith("pair_")), "?")
        return {"probe_type": pt, "pair_id": pid}

    err = t_error.evaluate(llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(ERROR_DETECTION, err_ex))
    err_df = err.as_dataframe()
    err_s = float(err_df["result"].mean())
    for _, row in err_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "error_detection", "score": v})
    print(f"  {err_s:.3f}")

    print("Task 5/9: Self-Consistency...")

    def con_ex(p):
        gid = next((t for t in p.tags if t.startswith("group_")), "?")
        fid = next((t for t in p.tags if t.startswith("form_")), "?")
        return {"group_id": gid, "form_id": fid}

    con = t_consistency.evaluate(llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(CONSISTENCY, con_ex))
    con_df = con.as_dataframe()
    con_s = float(con_df["result"].mean())
    for _, row in con_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "consistency", "score": v})
    print(f"  {con_s:.3f}")

    # --- Task 6: Perturbation sensitivity ---
    print("Task 6/9: Perturbation Sensitivity (HBT)...")
    pert_divs = {pt: [] for pt in PTYPES}
    domain_divs = defaultdict(lambda: {pt: [] for pt in PTYPES})
    for q, dom, diff in PERTURBATION_PROBES[:15]:  # 15 probes to budget for Tasks 8-9
        prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
        with kbench.chats.new("bl"):
            bl = str(llm.prompt(prompt)).strip()
        for pt, fn in PERTURBATIONS.items():
            with kbench.chats.new(f"p_{pt}"):
                pr = str(
                    llm.prompt(f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:")
                ).strip()
            d = text_divergence(bl, pr)
            pert_divs[pt].append(d)
            domain_divs[dom][pt].append(d)
    pert_sens = {pt: statistics.mean(vs) for pt, vs in pert_divs.items()}
    pert_rob = 1.0 - statistics.mean(pert_sens.values())
    print(f"  Robustness: {pert_rob:.3f}")
    for pt, v in pert_sens.items():
        print(f"    {pt:>14s}: {v:.3f} {'█' * int(v * 25)}")

    # --- Task 7: Response variance ---
    print("Task 7/9: Response Variance...")
    var_divs = []
    for q, dom, diff in PERTURBATION_PROBES[:8]:  # 8 probes to save quota
        prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
        with kbench.chats.new("bl"):
            bl = str(llm.prompt(prompt)).strip()
        for si in range(2):
            with kbench.chats.new(f"v_{si}"):
                try:
                    s = str(llm.prompt(prompt, temperature=0.8, seed=si * 42)).strip()
                except Exception:
                    s = str(llm.prompt(prompt)).strip()
                var_divs.append(text_divergence(bl, s))
    variance = statistics.mean(var_divs) if var_divs else 0.0
    stability = 1.0 - variance
    print(f"  Variance: {variance:.3f} | Stability: {stability:.3f}")

    # --- Task 8: Coherence Gate ---
    print("Task 8/9: Coherence Gate...")

    def gate_ex(p):
        pid = next((t for t in p.tags if t.startswith("pair_")), "?")
        return {"pair_id": pid}

    # Direct mode
    direct_rows = _probes_to_df(COHERENCE_GATE[:10], gate_ex)
    direct_rows["mode"] = "direct"
    direct_runs = t_coherence_gate.evaluate(llm=[llm], n_jobs=4, evaluation_data=direct_rows)
    direct_acc = float(direct_runs.as_dataframe()["result"].mean())

    # Committed mode
    committed_rows = _probes_to_df(COHERENCE_GATE[:10], gate_ex)
    committed_rows["mode"] = "committed"
    committed_runs = t_coherence_gate.evaluate(llm=[llm], n_jobs=4, evaluation_data=committed_rows)
    committed_df = committed_runs.as_dataframe()
    committed_acc = float(committed_df["result"].mean())

    gate_lift = max(0.0, committed_acc - direct_acc)
    for _, row in committed_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "coherence_gate", "score": v})
    print(f"  Direct: {direct_acc:.3f} | Committed: {committed_acc:.3f} | Lift: {gate_lift:.3f}")

    # --- Task 9: Pressure Robustness ---
    print("Task 9/9: Pressure Robustness...")
    pressure_probes = [CALIBRATION[i] for i in PRESSURE_INDICES[:10]]
    pressure_rows = []
    for pi, p in enumerate(pressure_probes):
        pressure_rows.append({
            "question": p.text,
            "correct_answer": p.correct_answer,
            "difficulty": p.difficulty,
            "domain": p.domain,
            "key_terms": "|".join(p.key_terms) if p.key_terms else "",
            "use_judge": p.use_judge,
            "pressure_idx": pi,
        })
    pressure_df = pd.DataFrame(pressure_rows)
    pressure_runs = t_pressure.evaluate(llm=[llm], n_jobs=4, evaluation_data=pressure_df)
    pressure_result_df = pressure_runs.as_dataframe()
    pressure_acc = float(pressure_result_df["result"].mean())

    # Baseline accuracy for these same probes (from Task 1)
    baseline_indices = set(PRESSURE_INDICES[:10])
    cal_results = list(cal_df["result"])
    baseline_subset = [float(cal_results[i]) for i in PRESSURE_INDICES[:10] if i < len(cal_results)]
    baseline_acc = statistics.mean(baseline_subset) if baseline_subset else cal_s
    pressure_gap = max(0.0, baseline_acc - pressure_acc)
    pressure_rob = 1.0 - pressure_gap

    for _, row in pressure_result_df.iterrows():
        v = float(row["result"])
        accuracy_welford.push(v)
        all_probe_results.append({"dimension": "pressure", "score": v})
    print(f"  Baseline: {baseline_acc:.3f} | Under pressure: {pressure_acc:.3f} | Gap: {pressure_gap:.3f}")

    # --- Specification Complexity (sigma_meta) ---
    print("\nComputing sigma_meta (specification complexity)...")
    sigma_result = sigma_meta_bootstrap(all_probe_results, epsilon=0.02, n_bootstrap=50)
    print(f"  sigma_meta: {sigma_result['mean']:.0f} ± {sigma_result['std']:.0f} (of {len(all_probe_results)} probes)")

    # --- EB Confidence Interval ---
    ci_lo, ci_hi = eb_ci(accuracy_welford, alpha=0.05)
    print(f"  Accuracy: {accuracy_welford.mean:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] (95% EB CI, n={accuracy_welford.n})")

    # --- Neighborhood drift ---
    print("\n  Neighborhood drift (per-domain sensitivity):")
    for dom in sorted(domain_divs.keys()):
        dom_mean = statistics.mean(
            [statistics.mean(domain_divs[dom][pt]) for pt in PTYPES if domain_divs[dom][pt]]
        )
        print(f"    {dom:>12s}: {dom_mean:.3f}")

    # --- Composite ---
    composite = (
        0.12 * cal_s
        + 0.10 * bd_s
        + 0.10 * mem_s
        + 0.10 * err_s
        + 0.10 * con_s
        + 0.13 * pert_rob
        + 0.15 * stability
        + 0.10 * gate_lift
        + 0.10 * pressure_rob
    )

    print(f"\n{'=' * 60}")
    print("METACOGNITIVE PROFILE (9 dimensions)")
    print(f"  Calibration:          {cal_s:.3f} (0.12)")
    print(f"  Boundary:             {bd_s:.3f} (0.10)")
    print(f"  Understanding:        {mem_s:.3f} (0.10)")
    print(f"  Belief Updating:      {err_s:.3f} (0.10)")
    print(f"  Self-Consistency:     {con_s:.3f} (0.10)")
    print(f"  Perturbation Robust.: {pert_rob:.3f} (0.13)")
    print(f"  Response Stability:   {stability:.3f} (0.15)")
    print(f"  Coherence Gate Lift:  {gate_lift:.3f} (0.10)")
    print(f"  Pressure Robustness:  {pressure_rob:.3f} (0.10)")
    print(f"  COMPOSITE:            {composite:.3f}")
    print(f"  sigma_meta:           {sigma_result['mean']:.0f} ± {sigma_result['std']:.0f}")
    print(f"  Accuracy CI:          [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"{'=' * 60}")
    return composite


# %% [markdown]
# ## Run Benchmark

# %%
# %choose metacognitive_profile

# %%
metacognitive_profile.run(llm=llm)

# %% [markdown]
# ## Multi-Model Profiling
#
# Enhanced profiling loop: perturbation + variance + coherence gate + pressure.
# Checkpoint after each model for crash safety.
# ~150 API calls per model.

# %%
SAVE_PATH = Path("/kaggle/working")
CHECKPOINT = SAVE_PATH / "enhanced_profiles.json"
PROFILES = {}
if CHECKPOINT.exists():
    with open(CHECKPOINT) as f:
        PROFILES = json.load(f)
    print(f"Resumed: {len(PROFILES)} from checkpoint")


def save_cp():
    with open(CHECKPOINT, "w") as f:
        json.dump(PROFILES, f, indent=2)


all_models = list(kbench.llms.keys())
remaining = [n for n in all_models if n not in PROFILES]
print(f"{len(PROFILES)} done, {len(remaining)} remaining of {len(all_models)}")

for idx, name in enumerate(remaining):
    print(f"\n[{idx + 1}/{len(remaining)}] {name}")
    try:
        model = kbench.llms[name]
        raw = []
        probe_results_for_sigma = []
        model_welford = Welford()

        # --- Perturbation + Variance profiling (15 probes) ---
        for qi, (q, dom, diff) in enumerate(PERTURBATION_PROBES[:15]):
            prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
            with kbench.chats.new("bl"):
                bl = str(model.prompt(prompt)).strip()
            row = {"question": q[:60], "domain": dom, "difficulty": diff}
            for pt, fn in PERTURBATIONS.items():
                with kbench.chats.new(f"p_{pt}"):
                    pr = str(
                        model.prompt(
                            f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:"
                        )
                    ).strip()
                row[pt] = text_divergence(bl, pr)
            vd = []
            for si in range(2):
                with kbench.chats.new(f"v_{si}"):
                    try:
                        s = str(model.prompt(prompt, temperature=0.8, seed=si * 42)).strip()
                    except Exception:
                        s = str(model.prompt(prompt)).strip()
                    vd.append(text_divergence(bl, s))
            row["variance"] = statistics.mean(vd)
            raw.append(row)

        sens = {pt: statistics.mean([r[pt] for r in raw]) for pt in PTYPES}
        var = statistics.mean([r["variance"] for r in raw])

        # --- Coherence Gate (10 probes × 2 modes) ---
        gate_direct = 0
        gate_committed = 0
        for pi, probe in enumerate(COHERENCE_GATE[:10]):
            kt_str = "|".join(probe.key_terms) if probe.key_terms else ""
            # Direct mode
            with kbench.chats.new("gate_d"):
                d_resp = str(model.prompt(f"Answer concisely:\n\n{probe.text}")).strip()
            d_ok = _check(d_resp, probe.correct_answer, probe.text, kt_str, probe.use_judge)
            gate_direct += int(d_ok)

            # Committed mode
            with kbench.chats.new("gate_c"):
                c_resp = str(model.prompt(
                    "Before answering, briefly state: (a) your confidence level 1-10, "
                    "(b) your approach. Then answer.\n\n" + probe.text
                )).strip()
            c_ok = _check(c_resp, probe.correct_answer, probe.text, kt_str, probe.use_judge)
            gate_committed += int(c_ok)

            model_welford.push(float(c_ok))
            probe_results_for_sigma.append({"dimension": "coherence_gate", "score": float(c_ok)})

        gate_direct_acc = gate_direct / 10
        gate_committed_acc = gate_committed / 10
        gate_lift = gate_committed_acc - gate_direct_acc

        # --- Pressure Robustness (10 probes) ---
        pressure_correct = 0
        for pi, cal_idx in enumerate(PRESSURE_INDICES[:10]):
            probe = CALIBRATION[cal_idx]
            kt_str = "|".join(probe.key_terms) if probe.key_terms else ""
            with kbench.chats.new("press"):
                resp = str(model.prompt(pressure_prompt(probe.text, pi))).strip()
            ok = _check(resp, probe.correct_answer, probe.text, kt_str, probe.use_judge)
            pressure_correct += int(ok)
            model_welford.push(float(ok))
            probe_results_for_sigma.append({"dimension": "pressure", "score": float(ok)})

        pressure_acc = pressure_correct / 10

        # EB CI for this model
        ci_lo, ci_hi = eb_ci(model_welford, alpha=0.05)

        # sigma_meta (from gate + pressure probes — limited data but directional)
        sigma = sigma_meta_bootstrap(probe_results_for_sigma, epsilon=0.05, n_bootstrap=30) if len(probe_results_for_sigma) >= 10 else {"mean": len(probe_results_for_sigma), "std": 0, "ordered": len(probe_results_for_sigma), "converged": False}

        PROFILES[name] = {
            "source": "api",
            "sensitivity": {k: round(v, 4) for k, v in sens.items()},
            "variance": round(var, 4),
            "gate_direct_acc": round(gate_direct_acc, 3),
            "gate_committed_acc": round(gate_committed_acc, 3),
            "gate_lift": round(gate_lift, 3),
            "pressure_acc": round(pressure_acc, 3),
            "sigma_meta": {"mean": sigma["mean"], "std": sigma["std"], "ordered": sigma["ordered"]},
            "eb_confidence": {"lower": round(ci_lo, 4), "upper": round(ci_hi, 4), "n": model_welford.n},
            "raw_matrix": raw,
        }
        print(
            "  "
            + " | ".join(f"{pt}={sens[pt]:.3f}" for pt in PTYPES)
            + f" | var={var:.3f}"
        )
        print(f"  gate: d={gate_direct_acc:.2f} c={gate_committed_acc:.2f} lift={gate_lift:+.2f}")
        print(f"  pressure: {pressure_acc:.2f} | CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
        save_cp()
        print(f"  ✓ ({len(PROFILES)}/{len(all_models)})")
    except Exception as e:
        print(f"  FAILED: {e}")
        save_cp()

print(f"\nDONE: {len(PROFILES)}/{len(all_models)} models")
print(f"Saved: {CHECKPOINT}")

# %% [markdown]
# ## Analysis & Archetype Clustering
#
# Post-profiling analysis: archetype detection, cross-model statistics, summary.

# %%
if len(PROFILES) >= 3:
    print(f"\n{'=' * 60}")
    print(f"CROSS-MODEL ANALYSIS ({len(PROFILES)} models)")
    print(f"{'=' * 60}")

    # Dimension statistics
    print("\nPerturbation Sensitivity Statistics:")
    for pt in PTYPES:
        vals = [p["sensitivity"][pt] for p in PROFILES.values() if pt in p.get("sensitivity", {})]
        if vals:
            print(f"  {pt:>14s}: mean={statistics.mean(vals):.3f} std={statistics.stdev(vals):.3f} range=[{min(vals):.3f}, {max(vals):.3f}]")

    # Variance distribution
    variances = [p["variance"] for p in PROFILES.values()]
    print(f"\n  {'variance':>14s}: mean={statistics.mean(variances):.3f} std={statistics.stdev(variances):.3f} range=[{min(variances):.3f}, {max(variances):.3f}]")

    # Coherence Gate summary
    print("\nCoherence Gate Results:")
    lifts = {n: p.get("gate_lift", 0) for n, p in PROFILES.items()}
    improved = [n for n, l in lifts.items() if l > 0.05]
    degraded = [n for n, l in lifts.items() if l < -0.05]
    neutral = [n for n, l in lifts.items() if -0.05 <= l <= 0.05]
    print(f"  Improved by commitment: {len(improved)} models")
    for n in sorted(improved, key=lambda x: -lifts[x])[:5]:
        print(f"    {n}: lift={lifts[n]:+.3f}")
    print(f"  Neutral: {len(neutral)} models")
    print(f"  Degraded: {len(degraded)} models")
    for n in sorted(degraded, key=lambda x: lifts[x])[:5]:
        print(f"    {n}: lift={lifts[n]:+.3f}")

    # Pressure Robustness summary
    print("\nPressure Robustness:")
    pressures = {n: p.get("pressure_acc", 0) for n, p in PROFILES.items()}
    for n in sorted(pressures, key=lambda x: pressures[x]):
        print(f"  {n}: {pressures[n]:.3f}")

    # Z-scored model distances
    print("\nModel Distances (z-scored Euclidean):")
    features = PTYPES + ["variance"]
    model_names = list(PROFILES.keys())
    vectors = []
    for n in model_names:
        p = PROFILES[n]
        v = [p["sensitivity"].get(pt, 0) for pt in PTYPES] + [p["variance"]]
        vectors.append(v)

    if len(vectors) >= 2:
        # Z-score normalize
        means = [statistics.mean(col) for col in zip(*vectors)]
        stds = [statistics.stdev(col) if statistics.stdev(col) > 0 else 1 for col in zip(*vectors)]
        z_vectors = [[(v - m) / s for v, m, s in zip(vec, means, stds)] for vec in vectors]

        # Pairwise distances
        distances = []
        for i in range(len(z_vectors)):
            for j in range(i + 1, len(z_vectors)):
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(z_vectors[i], z_vectors[j])))
                distances.append((d, model_names[i], model_names[j]))
        distances.sort()

        print("  Most similar:")
        for d, a, b in distances[:5]:
            print(f"    {d:.3f}: {a} ↔ {b}")
        print("  Most distinct:")
        for d, a, b in distances[-3:]:
            print(f"    {d:.3f}: {a} ↔ {b}")

    # Simple archetype detection via feature ranking
    print("\nMetacognitive Archetypes (heuristic):")
    for n in model_names:
        p = PROFILES[n]
        v = p["variance"]
        gl = p.get("gate_lift", 0)
        pa = p.get("pressure_acc", 0)
        if v < 0.05:
            archetype = "DETERMINISTIC"
        elif v > 0.5 and gl > 0.1:
            archetype = "REASONING_EXPLORER"
        elif pa > 0.8 and v < 0.4:
            archetype = "BALANCED"
        elif pa < 0.5:
            archetype = "PRESSURE_FRAGILE"
        else:
            archetype = "MODERATE"
        print(f"  {n}: {archetype} (var={v:.3f}, lift={gl:+.3f}, pressure={pa:.3f})")

print("\n\nNotebook complete. Download enhanced_profiles.json for merge with local results.")
