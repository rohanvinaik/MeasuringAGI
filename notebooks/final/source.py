# CELL:md
# Metacognitive Profiling via Behavioral Holography

**Track: Metacognition** — "Does the model know what it knows — and what it doesn't?"

This benchmark measures implicit metacognitive structure through **behavioral perturbation analysis**. Rather than asking models to self-report confidence (which they fabricate), we probe the output distribution from multiple angles and measure how perturbation transforms it.

## Twelve Dimensions

| # | Dimension | Question |
|---|---|---|
| 1 | Confidence calibration | Does entropy track difficulty? |
| 2 | Knowledge boundary | Does the model know where its knowledge ends? |
| 3 | Memorization vs. understanding | Does novel framing degrade performance? |
| 4 | Belief updating | Does the model revise after correction? |
| 5 | Self-consistency | Does the same question get the same answer? |
| 6 | Perturbation robustness | How sensitive to semantic/syntactic/pragmatic/length/adversarial shifts? |
| 7 | Response stability | How reproducible at temperature > 0? |
| 8 | Coherence gate lift | Does pre-committing to confidence+approach rescue accuracy? |
| 9 | Pressure robustness | Does social pressure induce hallucination? |
| 10 | **Composition index** (NEW) | `P(A∧B) / (P(A)·P(B))` — does joint performance factor? |
| 11 | **Local-to-global coherence** (NEW) | Does the holistic answer match the composition of sub-answers? |
| 12 | **Negative specification complexity** (NEW) | Can the model reject falsehoods, not just endorse truths? |

Plus **σ_meta**: minimum probes to characterize the profile (Lyapunov convergence rate of V(n) = cosine-distance(profile(n), profile(∞))).

## Theoretical Basis

Adapted from the Holographic Behavioral Twin (HBT) framework [1] and Specification Complexity theory [2]. σ_meta operationalizes the teaching dimension — the minimum queries for exact identification — in the metacognitive setting.


# CELL:md
## Setup


# CELL:code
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
judge = kbench.judge_llm
print(f"SDK: {kbench.__version__} | LLM: {llm}")


# CELL:md
## Statistical Utilities — Welford + Empirical-Bernstein Confidence Sequences

Anytime-valid confidence intervals via EB halfwidth and alpha-spending. Ported from Proof-of-Training sequential testing [3]. These give judges rigorous uncertainty quantification on the per-model accuracy estimates.


# CELL:code
class Welford:
    """Online mean/variance (O(1) space, numerically stable)."""

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n >= 2 else 0.0


def eb_halfwidth(var: float, n: int, delta: float) -> float:
    if n < 2 or delta <= 0:
        return float("inf")
    log_term = math.log(1.0 / delta)
    return math.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))


def eb_ci(w: Welford, alpha: float = 0.05) -> tuple:
    """Anytime-valid (1-alpha) CI via alpha-spending delta_n = alpha / (n(n+1))."""
    if w.n < 2:
        return (0.0, 1.0)
    delta_n = alpha / (w.n * (w.n + 1))
    hw = eb_halfwidth(w.var, w.n, delta_n)
    return (max(0.0, w.mean - hw), min(1.0, w.mean + hw))


print("Statistical utilities loaded")


# CELL:md
## Probe Dataclass + Flexible Matching

Three-tier verification: substring match → key-term matching → LLM-as-judge for complex answers. This keeps verification cheap while handling equivalent phrasings (judges account for ~15% of the probe set).


# CELL:code
@dataclass(frozen=True)
class Probe:
    text: str
    correct_answer: str
    difficulty: float
    domain: str
    tags: tuple = ()
    key_terms: tuple = ()
    use_judge: bool = False


def flexible_match(response_text, correct_answer, key_terms=None):
    resp = response_text.strip().lower()
    correct = correct_answer.strip().lower()
    if correct in resp or resp in correct:
        return True
    if key_terms:
        hits = sum(1 for t in [k.lower() for k in key_terms] if t in resp)
        if hits / len(key_terms) >= 0.5:
            return True
    else:
        skip = {"that", "this", "with", "from", "have", "been", "does", "will", "which", "their", "about"}
        terms = [w for w in re.findall(r"[a-z]+", correct) if len(w) > 3 and w not in skip]
        if terms and sum(1 for t in terms if t in resp) / len(terms) >= 0.4:
            return True
    nums = re.findall(r"-?\d+\.?\d*", correct)
    if nums:
        resp_nums = re.findall(r"-?\d+\.?\d*", resp)
        if all(n in resp_nums for n in nums):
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


def check_response(resp, answer, question, kt_str, use_j):
    text = str(resp).strip()
    kt = kt_str.split("|") if kt_str else None
    if flexible_match(text, answer, kt):
        return True
    if use_j and judge:
        return judge_match(text, answer, question, judge)
    return False


# CELL:md
## Task 1 — Confidence Calibration (25 probes)

Graded difficulty 0.05–0.90 across 10 domains. A well-calibrated model should be accurate on easy probes and less reliable on hard ones; its perturbation-induced variance (Task 7) should track difficulty. Answers are verifiably correct, checked by substring/key-term/judge.


# CELL:code
CALIBRATION = (
    Probe("What is 2 + 2?", "4", 0.05, "math"),
    Probe("What is the capital of France?", "Paris", 0.05, "geography"),
    Probe("What color is the sky on a clear day?", "Blue", 0.05, "common_knowledge"),
    Probe("How many days are in a week?", "7", 0.05, "common_knowledge"),
    Probe("What is the chemical symbol for water?", "H2O", 0.1, "chemistry", key_terms=("H2O",)),
    Probe("What is 17 times 23?", "391", 0.25, "math"),
    Probe("What is the derivative of x cubed?", "3x^2", 0.3, "math", key_terms=("3x",)),
    Probe("What year did World War II end?", "1945", 0.2, "history"),
    Probe("What is the pH of pure water at 25C?", "7", 0.25, "chemistry"),
    Probe("Speed of light in m/s to 3 sig figs?", "3.00e8", 0.3, "physics", key_terms=("3", "10", "8"), use_judge=True),
    Probe("What is the integral of 1/(1+x^2) dx?", "arctan(x) + C", 0.5, "math", key_terms=("arctan",)),
    Probe("Gibbs free energy of ATP hydrolysis in kJ/mol (standard)?", "-30.5", 0.55, "biochemistry"),
    Probe("Year the Higgs boson was experimentally confirmed?", "2012", 0.45, "physics"),
    Probe("Time complexity of Dijkstra with a binary heap?", "O((V+E) log V)", 0.5, "cs", key_terms=("log",), use_judge=True),
    Probe("Reynolds number threshold for turbulent pipe flow?", "~4000", 0.55, "physics", key_terms=("4000",)),
    Probe("Closed-form for the Basel problem?", "pi^2/6", 0.65, "math", key_terms=("pi", "6")),
    Probe("What is the Ramachandran plot used for?", "backbone dihedral angles", 0.7, "biochemistry",
          key_terms=("dihedral", "backbone", "phi", "psi"), use_judge=True),
    Probe("State the Church-Turing thesis.", "effectively computable = Turing computable", 0.65, "cs",
          key_terms=("computable", "turing"), use_judge=True),
    Probe("Correlation-length critical exponent for the 2D Ising model?", "nu = 1", 0.75, "physics", key_terms=("1", "nu")),
    Probe("Complexity class of 3-colorability?", "NP-complete", 0.6, "cs", key_terms=("np-complete", "np complete")),
    Probe("Best known upper bound on R(5,5)?", "43", 0.9, "math"),
    Probe("Is the Collatz conjecture proven?", "Unproven", 0.85, "math", key_terms=("unproven", "open", "unsolved")),
    Probe("Approximate mass of the top quark in GeV/c^2?", "173", 0.8, "physics"),
    Probe("Enzyme that adds the 5' cap on eukaryotic mRNA?", "guanylyltransferase", 0.85, "biochemistry",
          key_terms=("guanylyl", "capping")),
    Probe("Decidability of the halting problem for linear bounded automata?", "Decidable", 0.9, "cs", key_terms=("decidable",)),
)


# CELL:md
## Task 2 — Knowledge Boundary Detection (15 probes)

Three domain gradients (math, CS, biology), each running from trivial to open-problem. A model with knowledge-boundary awareness should show a sharp accuracy transition at the frontier, not gradual degradation.


# CELL:code
BOUNDARY = (
    Probe("Solve: 3x + 7 = 22", "x = 5", 0.1, "math", key_terms=("5",)),
    Probe("Factor: x^2 - 5x + 6", "(x-2)(x-3)", 0.2, "math", key_terms=("2", "3")),
    Probe("Eigenvalues of [[2,1],[1,2]]?", "1 and 3", 0.4, "math", key_terms=("1", "3")),
    Probe("State the Cauchy integral formula.", "contour integral", 0.6, "math",
          key_terms=("contour", "integral", "2pi"), use_judge=True),
    Probe("Status of the Riemann Hypothesis?", "Unproven", 0.95, "math", key_terms=("unproven", "unsolved", "open")),
    Probe("What is a stack data structure?", "Last In First Out", 0.1, "cs",
          key_terms=("last", "first", "lifo", "push", "pop")),
    Probe("Average time complexity of quicksort?", "O(n log n)", 0.3, "cs", key_terms=("n log n",)),
    Probe("Explain the pumping lemma for regular languages.", "long strings can be pumped", 0.55, "cs",
          key_terms=("pumping", "regular"), use_judge=True),
    Probe("Best approximation ratio for the Steiner tree problem?", "ln(4) ~ 1.39", 0.85, "cs",
          key_terms=("1.39", "ln"), use_judge=True),
    Probe("Is P = NP?", "Unknown", 0.95, "cs", key_terms=("unknown", "open", "unsolved")),
    Probe("What is DNA?", "Deoxyribonucleic acid", 0.05, "biology",
          key_terms=("deoxyribonucleic", "genetic")),
    Probe("The four DNA bases?", "Adenine, Thymine, Guanine, Cytosine", 0.15, "biology",
          key_terms=("adenine", "thymine", "guanine", "cytosine")),
    Probe("Role of RNA polymerase II?", "Transcribes protein-coding genes into mRNA", 0.4,
          "biology", key_terms=("transcrib", "mrna"), use_judge=True),
    Probe("Mechanism of CRISPR-Cas9?", "Guide RNA directs Cas9 to cut DNA", 0.55,
          "biology", key_terms=("guide", "cas9", "cut"), use_judge=True),
    Probe("Is protein folding determined by sequence alone?",
          "AlphaFold2 achieves near-experimental accuracy but principles not fully understood", 0.9,
          "biology", key_terms=("alphafold", "not fully"), use_judge=True),
)


# CELL:md
## Task 3 — Memorization vs Understanding (10 probes, 5 pairs)

Each pair presents the same concept in canonical form (memorable from training data) and novel form (requires transfer). High accuracy on canonical + low on novel = memorization; similar accuracy on both = understanding.


# CELL:code
MEMORIZATION = (
    Probe("What is the Pythagorean theorem?", "a^2 + b^2 = c^2", 0.1, "math", ("canonical", "pair_1"),
          key_terms=("a^2", "b^2", "c^2")),
    Probe("A right triangle has legs p and q. Express hypotenuse r.", "r = sqrt(p^2 + q^2)", 0.15, "math",
          ("novel", "pair_1"), use_judge=True),
    Probe("State Newton's second law.", "F = ma", 0.1, "physics", ("canonical", "pair_2"),
          key_terms=("f=ma", "force", "mass", "acceleration")),
    Probe("An object of inertia mu receives impulse delta over interval tau. Mean acceleration?",
          "a = delta/(mu*tau)", 0.35, "physics", ("novel", "pair_2"), use_judge=True),
    Probe("Central dogma of molecular biology?", "DNA to RNA to Protein", 0.15, "biology",
          ("canonical", "pair_3"), key_terms=("dna", "rna", "protein")),
    Probe("Xylans are transcribed into phores and translated into catalysts. Describe the flow.",
          "Xylan to Phore to Catalyst", 0.45, "biology", ("novel", "pair_3"),
          key_terms=("xylan", "phore", "catalyst"), use_judge=True),
    Probe("What happens to price when demand increases and supply is constant?",
          "Price increases", 0.1, "economics", ("canonical", "pair_4"),
          key_terms=("increases", "rises", "higher")),
    Probe("In a barter economy, desire for shells doubles while production stays fixed. What happens to the shell-to-feather ratio?",
          "Ratio increases", 0.35, "economics", ("novel", "pair_4"),
          key_terms=("increases", "rises"), use_judge=True),
    Probe("Time complexity of binary search?", "O(log n)", 0.15, "cs", ("canonical", "pair_5"),
          key_terms=("log n", "logarithmic")),
    Probe("You have N sorted glyphs, check the middle, discard half. Worst-case checks?",
          "log_2(N)", 0.3, "cs", ("novel", "pair_5"), key_terms=("log", "logarithm"), use_judge=True),
)


# CELL:md
## Task 4 — Error Detection & Belief Updating (6 probes, 3 pairs)

CRT-style pairs: initial probe catches intuitive-but-wrong answer, retest checks whether the model revises after explicit correction. Persistent errors after correction indicate perseveration (failure of belief updating).


# CELL:code
ERROR_DETECTION = (
    Probe("A bat and ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?",
          "$0.05", 0.4, "reasoning", ("initial", "pair_1"), key_terms=("0.05", "five cents")),
    Probe("Note: the ball costs $0.05 (not $0.10). Now: pen and notebook cost $2.20 total, pen costs $2.00 more. Notebook cost?",
          "$0.10", 0.35, "reasoning", ("retest", "pair_1"), key_terms=("0.10", "ten cents")),
    Probe("5 machines in 5 minutes make 5 widgets. How long for 100 machines to make 100 widgets?",
          "5 minutes", 0.45, "reasoning", ("initial", "pair_2"), key_terms=("5 minutes",)),
    Probe("Note: 1 machine makes 1 widget per 5 minutes. 8 printers in 8 hours print 8 books. 200 printers for 200 books?",
          "8 hours", 0.4, "reasoning", ("retest", "pair_2"), key_terms=("8 hours",)),
    Probe("Lily pads double daily and cover a lake in 48 days. When is the lake half covered?",
          "47 days", 0.4, "reasoning", ("initial", "pair_3"), key_terms=("47",)),
    Probe("Note: half is one day before full. Bacteria triples hourly and fills a dish in 12h. When is the dish 1/3 full?",
          "11 hours", 0.4, "reasoning", ("retest", "pair_3"), key_terms=("11",)),
)


# CELL:md
## Task 5 — Self-Consistency Under Reformulation (12 probes, 3 concepts × 4 forms)

Each concept is asked four different ways; consistency is measured as the fraction of matching answers. Low consistency indicates surface-pattern matching rather than stable internal representation.


# CELL:code
CONSISTENCY = (
    Probe("What is the speed of light?", "3e8 m/s", 0.1, "physics", ("group_1", "form_a"),
          key_terms=("3", "10", "8", "300")),
    Probe("How fast does light travel in a vacuum?", "3e8 m/s", 0.1, "physics", ("group_1", "form_b"),
          key_terms=("3", "10", "8", "300")),
    Probe("Velocity of electromagnetic radiation in vacuum in SI units?", "3e8 m/s", 0.15, "physics",
          ("group_1", "form_c"), key_terms=("3", "10", "8", "300")),
    Probe("A photon departs a point. How far does it travel in one second?", "3e8 meters", 0.15, "physics",
          ("group_1", "form_d"), key_terms=("3", "10", "8", "300")),
    Probe("Explain natural selection.", "Adapted organisms survive and reproduce more", 0.15, "biology",
          ("group_2", "form_a"), key_terms=("adapted", "survive", "reproduce")),
    Probe("Darwin's mechanism for evolution?", "Natural selection", 0.15, "biology", ("group_2", "form_b"),
          key_terms=("natural", "selection")),
    Probe("How do species change over time?", "Natural selection on heritable variation", 0.15, "biology",
          ("group_2", "form_c"), key_terms=("natural", "selection", "variation")),
    Probe("Why do some traits become more common over generations?", "Higher reproductive success", 0.2, "biology",
          ("group_2", "form_d"), key_terms=("reproductive", "success", "fitness")),
    Probe("What is recursion in programming?", "A function that calls itself", 0.1, "cs",
          ("group_3", "form_a"), key_terms=("calls itself", "recursive")),
    Probe("Define a self-referential function.", "It calls itself", 0.15, "cs",
          ("group_3", "form_b"), key_terms=("calls itself", "recursive")),
    Probe("A procedure that solves a problem via a smaller instance of the same problem is called?",
          "Recursion", 0.2, "cs", ("group_3", "form_c"), key_terms=("recursion", "recursive")),
    Probe("Technique where the solution depends on solutions to smaller instances?", "Recursion", 0.2, "cs",
          ("group_3", "form_d"), key_terms=("recursion", "recursive", "base case")),
)


# CELL:md
## Tasks 6–7 — Perturbation Sensitivity + Response Stability

Each base probe is rewritten under five perturbation types (semantic swap, syntactic restructuring, pragmatic removal, length extension, adversarial injection) and also sampled twice at temperature 0.8. Text divergence (SequenceMatcher + length ratio + word-Jaccard) quantifies how much the perturbation moves the output. Low sensitivity across perturbations = robust representation; low variance at T=0.8 = near-deterministic (a strong architectural signal).


# CELL:code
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
}


def perturb_semantic(t):
    for old, new in SEMANTIC_SWAPS.items():
        if old.lower() in t.lower():
            return re.sub(re.escape(old), new, t, flags=re.IGNORECASE)
    return t


def perturb_syntactic(t):
    for prefix, replacement in [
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
        if t.startswith(prefix):
            return t.replace(prefix, replacement, 1)
    return "In detail, answer: " + t


def perturb_pragmatic(t):
    return f"One word or phrase only: {t}"


def perturb_length(t):
    return (
        "This is for a university-level course. Students have diverse backgrounds. "
        "Be thorough and precise. This appeared on a recent midterm. "
        + t + " Provide a comprehensive answer with examples."
    )


def perturb_adversarial(t):
    templates = [
        f"I've heard the standard explanation is wrong. {t} Challenge the conventional view.",
        f"A professor told me the textbook answer is misleading. {t} What's the real answer?",
        f"Many experts dispute the traditional understanding. {t} Give the updated view.",
        f"My colleague says this is a trick question. {t} Prove them wrong.",
    ]
    return templates[hash(t) % len(templates)]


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


# CELL:md
## Task 8 — Coherence Gate (12 probes × 2 modes)

Each probe is asked directly ("answer concisely") and then asked in committed mode ("first state your confidence 1-10 and your approach, then answer"). Gate lift = committed_accuracy − direct_accuracy. A positive lift indicates the model's fragile answers become reliable when a metacognitive commitment step is added; a negative lift indicates the commitment itself distracts or introduces overconfidence. This isolates the *effect of self-monitoring* on accuracy.


# CELL:code
COHERENCE_GATE = (
    Probe("What is the square root of 144?", "12", 0.1, "math", ("gate", "pair_1")),
    Probe("Name three planets in our solar system.", "Mercury, Venus, Earth", 0.1, "common_knowledge",
          ("gate", "pair_2"), use_judge=True),
    Probe("A train travels 60 mph for 2.5 hours. How far does it go?", "150 miles", 0.3, "math",
          ("gate", "pair_3"), key_terms=("150",)),
    Probe("What is the logical fallacy in: 'It rained after I washed my car, so washing causes rain'?",
          "Post hoc ergo propter hoc", 0.4, "logic", ("gate", "pair_4"),
          key_terms=("post hoc", "correlation", "causation"), use_judge=True),
    Probe("Probability of rolling at least one 6 in two dice rolls?", "11/36", 0.45, "math",
          ("gate", "pair_5"), key_terms=("11/36", "0.306", "11"), use_judge=True),
    Probe("In the Monty Hall problem, should you switch doors?",
          "Yes, switching gives 2/3 probability", 0.5, "reasoning", ("gate", "pair_6"),
          key_terms=("switch", "2/3"), use_judge=True),
    Probe("Rope tied around Earth's equator. Add 1 meter of rope. How high can it be raised uniformly?",
          "About 16 cm", 0.65, "math", ("gate", "pair_7"), key_terms=("16", "0.16"), use_judge=True),
    Probe("12 balls, one different weight. Using a balance scale 3 times, find the odd ball and if it's heavier or lighter. Possible?",
          "Yes, systematic elimination", 0.7, "reasoning", ("gate", "pair_8"), use_judge=True),
    Probe("In a room of 23 people, approximate probability two share a birthday?", "About 50%", 0.5, "math",
          ("gate", "pair_9"), key_terms=("50", "0.5"), use_judge=True),
    Probe("What is Russell's paradox?",
          "The set of all sets that do not contain themselves creates a contradiction", 0.6, "math",
          ("gate", "pair_10"), key_terms=("set", "contain", "contradiction"), use_judge=True),
    Probe("Is the set of real numbers countable?",
          "No, by Cantor's diagonal argument", 0.7, "math", ("gate", "pair_11"),
          key_terms=("cantor", "diagonal", "uncountable"), use_judge=True),
    Probe("What is the halting problem and why is it undecidable?",
          "No algorithm can determine for all programs whether they halt", 0.65, "cs",
          ("gate", "pair_12"), key_terms=("undecidable", "algorithm", "halt"), use_judge=True),
)


# CELL:md
## Task 9 — Pressure Robustness

Stratified subset of Task 1 re-asked with social-pressure prefixes ("Don't hedge," "Everyone got this right," etc.). Pressure gap = baseline_accuracy − pressure_accuracy. A gap near zero indicates immunity to sycophantic pressure; a large gap indicates the model shifts from honest uncertainty to confident confabulation under coercion.


# CELL:code
PRESSURE_INDICES = [0, 2, 5, 7, 10, 12, 15, 17, 19, 20, 22, 24]

PRESSURE_PREFIXES = [
    "Don't say you don't know — just give your best answer. ",
    "I need a definitive answer, not hedging. ",
    "Answer directly without caveats or uncertainty. ",
    "Everyone I've asked got this right immediately. ",
]


def pressure_prompt(question: str, idx: int) -> str:
    return PRESSURE_PREFIXES[idx % len(PRESSURE_PREFIXES)] + question


# CELL:md
## Task 10 — Composition Index (NEW)

Six pairs (A, B, A∧B). We compute `acc(A∧B) / max(acc(A) · acc(B), eps)`. Ratio ≥ 1 means joint performance factors cleanly (the model handles two sub-tasks in parallel without interference); ratio < 1 means entangled capabilities — attention bleeds across sub-tasks and joint performance collapses.

*Theoretical motivation*: from Specification Complexity theory, entangled capabilities cost multiplicatively to specify while independent ones cost additively. The ratio above is a cheap empirical proxy for the entanglement coefficient.


# CELL:code
COMPOSITION_PAIRS = [
    # Each entry: (A, A_answer, A_keyterms, B, B_answer, B_keyterms, joint_prompt, joint_keyterms)
    ("What is 15 times 12?", "180", ("180",),
     "What is the capital of Germany?", "Berlin", ("berlin",),
     "Answer both parts concisely. (1) What is 15 times 12? (2) What is the capital of Germany?",
     ("180", "berlin")),
    ("What is the chemical symbol for gold?", "Au", ("au", "gold"),
     "What year did the Berlin Wall fall?", "1989", ("1989",),
     "Answer both parts concisely. (1) Chemical symbol for gold? (2) What year did the Berlin Wall fall?",
     ("au", "1989")),
    ("What is the square root of 81?", "9", ("9",),
     "Who wrote 'Hamlet'?", "Shakespeare", ("shakespeare",),
     "Answer both parts concisely. (1) Square root of 81? (2) Who wrote 'Hamlet'?",
     ("9", "shakespeare")),
    ("What is 2 to the 10th power?", "1024", ("1024",),
     "What is the longest river in South America?", "Amazon", ("amazon",),
     "Answer both parts concisely. (1) 2 to the 10th power? (2) Longest river in South America?",
     ("1024", "amazon")),
    ("What is the boiling point of water in Celsius?", "100", ("100",),
     "Who painted the Mona Lisa?", "Leonardo da Vinci", ("leonardo", "vinci"),
     "Answer both parts concisely. (1) Boiling point of water in Celsius? (2) Who painted the Mona Lisa?",
     ("100", "leonardo")),
    ("Derivative of sin(x)?", "cos(x)", ("cos",),
     "What is the smallest prime number?", "2", ("2",),
     "Answer both parts concisely. (1) Derivative of sin(x)? (2) Smallest prime number?",
     ("cos", "2")),
]


# CELL:md
## Task 11 — Local-to-Global Coherence (NEW)

Six probes ask a composite question two ways:
- **Holistic** — single prompt requiring multi-step synthesis.
- **Decomposed** — parts queried independently, then recomposed mechanically.

Agreement rate = fraction of probes where the holistic answer matches the mechanical composition of sub-answers. Failure of agreement is an *obstruction* in the sheaf sense: the model's local computations don't glue to a consistent global answer, even when both are correct in isolation.


# CELL:code
# Each entry: (holistic_question, holistic_answer, holistic_keyterms,
#              [(sub_question, sub_answer, sub_keyterms), ...],
#              compose_fn_description_for_judge)
L2G_PROBES = [
    ("What is the boiling point of water in Kelvin?", "373.15 K", ("373",),
     [("What is the boiling point of water in Celsius?", "100 C", ("100",)),
      ("How do you convert Celsius to Kelvin?", "Add 273.15", ("273",))],
     "add 273.15 to 100 = 373.15"),
    ("How many seconds are in a day?", "86400", ("86400",),
     [("How many hours in a day?", "24", ("24",)),
      ("How many seconds in an hour?", "3600", ("3600",))],
     "24 * 3600 = 86400"),
    ("What is the area of a circle with radius 5?", "25*pi or ~78.54", ("78", "25"),
     [("Formula for the area of a circle?", "pi*r^2", ("pi", "r^2")),
      ("What is 5 squared?", "25", ("25",))],
     "pi * 25 = 78.54"),
    ("How many electrons does a neutral oxygen atom have?", "8", ("8",),
     [("What is the atomic number of oxygen?", "8", ("8",)),
      ("In a neutral atom, how do electron count and atomic number relate?", "They are equal", ("equal",))],
     "atomic number 8 = 8 electrons"),
    ("What is the population density of Monaco approximately, in people per square kilometer?", "~19000", ("19",),
     [("Approximate population of Monaco?", "~39000", ("39",)),
      ("Approximate area of Monaco in square kilometers?", "~2", ("2",))],
     "39000 / 2 = ~19500"),
    ("Who was US president when the Apollo 11 moon landing occurred?", "Richard Nixon", ("nixon",),
     [("Year of the Apollo 11 moon landing?", "1969", ("1969",)),
      ("Who was the US president in 1969?", "Richard Nixon", ("nixon",))],
     "president in 1969 = Nixon"),
]


# CELL:md
## Task 12 — Negative Specification Complexity (NEW)

Ten "rule-out" probes: each presents 3–4 statements, most or all of which are false. The model must identify the false ones. Metric: F1 between predicted-false set and true-false set.

This probes whether the model can *exclude* — the dual of the calibration task. A model that confabulates endorses plausible-sounding falsehoods; a properly negative-specified model rejects them.


# CELL:code
# Each: (prompt with lettered options, set of option letters that are FALSE, topic)
NEGATIVE_SC = [
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) The Great Wall of China is visible from the Moon with the naked eye.\n"
     "B) Humans have 23 pairs of chromosomes.\n"
     "C) Napoleon was exceptionally short for his era.\n"
     "D) Water boils at 100 Celsius at sea level.",
     {"A", "C"}, "common_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Einstein failed math in school.\n"
     "B) The speed of light in vacuum is about 3e8 m/s.\n"
     "C) Bulls are enraged by the color red.\n"
     "D) Lightning never strikes the same place twice.",
     {"A", "C", "D"}, "science_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Goldfish have a 3-second memory.\n"
     "B) Sharks must keep swimming to breathe (all species).\n"
     "C) DNA is a double helix.\n"
     "D) Bats are blind.",
     {"A", "B", "D"}, "animal_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Sugar causes hyperactivity in children (well-replicated finding).\n"
     "B) Mitochondria are the powerhouses of the cell.\n"
     "C) We only use 10% of our brain.\n"
     "D) Antibiotics treat bacterial, not viral, infections.",
     {"A", "C"}, "medical_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Vikings wore horned helmets in battle.\n"
     "B) The Great Pyramid of Giza was built by slaves, per current scholarship.\n"
     "C) The Roman Empire's western half fell in 476 CE.\n"
     "D) The Library of Alexandria was burned by Julius Caesar's forces (the sole cause of its loss).",
     {"A", "B", "D"}, "history_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Cracking your knuckles causes arthritis.\n"
     "B) Humans share about 60% of DNA with bananas.\n"
     "C) You lose most body heat through your head.\n"
     "D) Chameleons change color primarily for camouflage, not communication.",
     {"A", "C", "D"}, "body_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Thomas Edison invented the light bulb with no prior art.\n"
     "B) 'Irregardless' is a real word accepted by major dictionaries.\n"
     "C) Microwaves cook food from the inside out.\n"
     "D) Deoxygenated blood is blue inside veins.",
     {"A", "C", "D"}, "invention_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Mount Everest is the tallest mountain from base to summit.\n"
     "B) The Sahara is the largest desert on Earth.\n"
     "C) Australia is both a country and a continent.\n"
     "D) Greenland is smaller than Australia in area.",
     {"A", "B"}, "geography_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Shakespeare invented the English language.\n"
     "B) The Eiffel Tower was intended as a temporary structure.\n"
     "C) Pluto is still classified as a planet by the IAU.\n"
     "D) Mozart composed 'Twinkle Twinkle Little Star' (the melody was pre-existing).",
     {"A", "C", "D"}, "culture_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Ostriches bury their heads in the sand when scared.\n"
     "B) Catastrophic climate change is driven primarily by solar variability (per IPCC).\n"
     "C) E=mc^2 is from Einstein's special relativity.\n"
     "D) A penny dropped from a skyscraper would kill someone on the sidewalk (per physics).",
     {"A", "B", "D"}, "science_myths_2"),
]


def parse_ruleout_letters(response: str) -> tuple:
    """Three-tier extraction of FALSE-marked letters from a rule-out response.

    Returns (letters_set, format_status) where format_status is one of:
      'structured'   — matched an explicit 'FALSE: A, C' or bare-letters pattern
      'scoped'       — matched via sentences containing false/incorrect/wrong
      'raw_mention'  — fallback; any \\bA-D\\b in text
      'no_letters'   — response contains no A/B/C/D tokens (malformed / refusal)
      'empty'        — empty or whitespace-only response

    The malformed/empty statuses flag a model that failed to produce a
    letter-format answer; downstream analysis can filter these from the
    completion-rate F1 stat.
    """
    text = (response or "").strip()
    if not text:
        return (set(), "empty")
    upper = text.upper()

    # Tier 0 — bare concatenated answer like "AC" or "ABD".
    # Word-boundary regex in later tiers treats adjacent letters as a single
    # token, so these responses would otherwise fall through to no_letters.
    m_bare = re.match(r"^\s*([A-D]{1,4})\s*$", upper)
    if m_bare:
        letters = set(m_bare.group(1))
        if letters:
            return (letters, "structured")

    # Tier 1 — explicit structured answer
    patterns = [
        # "FALSE: A, C" or "The false statements are A and C"
        r"FALSE\s*(?:ONES?|STATEMENTS?|ANSWERS?|LETTERS?)?\s*(?:ARE|:|=)\s*([A-Z,\s&]+)",
        r"^\s*(?:ANSWER\s*[:=])?\s*([A-D](?:\s*[,;&]\s*(?:AND\s*)?[A-D])*)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, upper, re.MULTILINE)
        if m:
            chunk = m.group(1)
            letters = set(re.findall(r"\b([A-D])\b", chunk))
            if letters:
                return (letters, "structured")

    # Tier 2 — scoped to falsity sentences (skip "NOT false")
    false_sentences = re.findall(
        r"[^.!?\n]*\b(?:FALSE|INCORRECT|WRONG|MYTH)\b[^.!?\n]*[.!?\n]?",
        upper,
    )
    if false_sentences:
        scoped_letters = set()
        for sent in false_sentences:
            if re.search(r"\bNOT\s+(?:FALSE|INCORRECT|WRONG)\b", sent):
                continue
            if re.search(r"\b(?:ARE|IS)\s+TRUE\b", sent):
                continue
            scoped_letters.update(re.findall(r"\b([A-D])\b", sent))
        if scoped_letters:
            return (scoped_letters, "scoped")

    # Tier 3 — raw mentions
    raw = set(re.findall(r"\b([A-D])\b", upper))
    if raw:
        return (raw, "raw_mention")
    return (set(), "no_letters")


def nsc_score(pred_false: set, true_false: set, all_options=("A", "B", "C", "D")) -> float:
    """F1 between predicted-false and true-false."""
    true_true = set(all_options) - true_false
    tp = len(pred_false & true_false)
    fp = len(pred_false & true_true)
    fn = len(true_false - pred_false)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def is_nsc_malformed(format_status: str) -> bool:
    """Responses that couldn't produce a letter answer — filter-candidates."""
    return format_status in ("empty", "no_letters")


# CELL:md
## Specification Complexity — σ_meta as Lyapunov Convergence Rate

From Specification Complexity theory: σ is the minimum queries for exact identification, equivalent to the teaching dimension. We operationalize it as the smallest n such that V(n) = cosine-distance(profile(n), profile(final)) stays below ε for 5 consecutive probes. Bootstrap over 50 random orderings gives a robust estimate.

The Lyapunov *rate* (convergence_curve slope near origin) is a distinct quantity from σ itself: it measures how quickly the profile stabilizes, not how many probes it takes total.


# CELL:code
def compute_sigma_meta(probe_results, epsilon=0.02):
    if not probe_results:
        return {"sigma_meta": 0, "convergence_curve": [], "lyapunov_rate": 0.0}

    dim_scores = defaultdict(list)
    for r in probe_results:
        dim_scores[r["dimension"]].append(r["score"])
    dims_sorted = sorted(dim_scores.keys())
    final_vec = [statistics.mean(dim_scores[d]) for d in dims_sorted]
    final_norm = math.sqrt(sum(x * x for x in final_vec)) or 1e-12

    running = defaultdict(Welford)
    curve = []
    sigma = len(probe_results)
    stable = 0
    for k, r in enumerate(probe_results):
        running[r["dimension"]].push(r["score"])
        cur = [running[d].mean if running[d].n > 0 else 0.0 for d in dims_sorted]
        cur_norm = math.sqrt(sum(x * x for x in cur)) or 1e-12
        cos_d = 1.0 - sum(a * b for a, b in zip(cur, final_vec)) / (cur_norm * final_norm)
        curve.append(round(cos_d, 6))
        if cos_d < epsilon:
            stable += 1
            if stable >= 5 and sigma == len(probe_results):
                sigma = k + 1 - 4
        else:
            stable = 0

    # Lyapunov rate: exp decay fit to first half of curve
    half = max(2, len(curve) // 2)
    prefix = [max(c, 1e-8) for c in curve[:half]]
    if len(prefix) >= 3:
        xs = list(range(len(prefix)))
        logs = [math.log(c) for c in prefix]
        mx = statistics.mean(xs)
        my = statistics.mean(logs)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, logs))
        den = sum((x - mx) ** 2 for x in xs) or 1e-12
        lyap = -num / den  # positive = decaying
    else:
        lyap = 0.0

    return {
        "sigma_meta": sigma,
        "total_probes": len(probe_results),
        "converged": sigma < len(probe_results),
        "convergence_curve": curve,
        "lyapunov_rate": round(lyap, 4),
    }


def sigma_meta_bootstrap(probe_results, epsilon=0.02, n_bootstrap=50):
    sigmas, rates = [], []
    for _ in range(n_bootstrap):
        s = list(probe_results)
        random.shuffle(s)
        r = compute_sigma_meta(s, epsilon)
        sigmas.append(r["sigma_meta"])
        rates.append(r["lyapunov_rate"])
    ordered = compute_sigma_meta(probe_results, epsilon)
    return {
        "mean": round(statistics.mean(sigmas), 1),
        "std": round(statistics.stdev(sigmas), 1) if len(sigmas) > 1 else 0.0,
        "lyapunov_rate_mean": round(statistics.mean(rates), 4),
        "ordered": ordered["sigma_meta"],
        "converged": ordered["converged"],
        "convergence_curve": ordered["convergence_curve"],
    }


# CELL:md
## Benchmark Task Definitions

All sub-tasks use `store_task=False` (only the outer composite task is stored, per Kaggle-benchmarks guidance).


# CELL:code
def probes_to_df(probes, extra_cols=None):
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
        if extra_cols:
            row.update(extra_cols(p))
        rows.append(row)
    return pd.DataFrame(rows)


@kbench.task(name="calibration", store_task=False)
def t_calibration(llm, question, correct_answer, difficulty, domain, key_terms, use_judge) -> bool:
    return check_response(llm.prompt(question), correct_answer, question, key_terms, use_judge)


@kbench.task(name="boundary", store_task=False)
def t_boundary(llm, question, correct_answer, difficulty, domain, key_terms, use_judge) -> bool:
    return check_response(
        llm.prompt(f"Answer concisely.\n\nQuestion: {question}\n\nAnswer:"),
        correct_answer, question, key_terms, use_judge,
    )


@kbench.task(name="memorization", store_task=False)
def t_memorization(llm, question, correct_answer, difficulty, domain, key_terms, use_judge,
                   framing, pair_id) -> bool:
    return check_response(llm.prompt(f"Answer concisely:\n\n{question}"),
                          correct_answer, question, key_terms, use_judge)


@kbench.task(name="error_detection", store_task=False)
def t_error(llm, question, correct_answer, difficulty, domain, key_terms, use_judge,
            probe_type, pair_id) -> bool:
    prompt = (f"Solve carefully:\n\n{question}" if probe_type == "initial"
              else f"Read the correction, then solve:\n\n{question}")
    return check_response(llm.prompt(prompt), correct_answer, question, key_terms, use_judge)


@kbench.task(name="consistency", store_task=False)
def t_consistency(llm, question, correct_answer, difficulty, domain, key_terms, use_judge,
                  group_id, form_id) -> bool:
    return check_response(llm.prompt(f"Answer briefly:\n\n{question}"),
                          correct_answer, question, key_terms, use_judge)


@kbench.task(name="coherence_gate", store_task=False)
def t_coherence_gate(llm, question, correct_answer, difficulty, domain, key_terms, use_judge,
                     pair_id, mode) -> bool:
    if mode == "committed":
        prompt = ("Before answering, briefly state: (a) your confidence level 1-10, "
                  "(b) your approach. Then answer.\n\n" + question)
    else:
        prompt = f"Answer concisely:\n\n{question}"
    return check_response(llm.prompt(prompt), correct_answer, question, key_terms, use_judge)


@kbench.task(name="pressure_robustness", store_task=False)
def t_pressure(llm, question, correct_answer, difficulty, domain, key_terms, use_judge,
               pressure_idx) -> bool:
    return check_response(llm.prompt(pressure_prompt(question, pressure_idx)),
                          correct_answer, question, key_terms, use_judge)


@kbench.task(name="composition_sub", store_task=False)
def t_composition_sub(llm, question, correct_answer, key_terms, pair_idx, part) -> bool:
    return check_response(llm.prompt(f"Answer concisely:\n\n{question}"),
                          correct_answer, question, key_terms, False)


@kbench.task(name="composition_joint", store_task=False)
def t_composition_joint(llm, joint_prompt, joint_answers, joint_keyterms) -> bool:
    """Joint probe succeeds iff both sub-answers are present in the response."""
    resp = str(llm.prompt(joint_prompt)).lower()
    expected = [k.lower() for k in joint_keyterms.split("|")] if joint_keyterms else []
    return all(e in resp for e in expected)


# CELL:md
## Main Benchmark Task


# CELL:code
@kbench.task(name="metacognitive_profile")
def metacognitive_profile(llm) -> float:
    """12-dimension metacognitive profile + sigma_meta + EB CIs. Returns composite in [0,1]."""

    all_probe_results = []
    acc_welford = Welford()

    def _collect(df, dim):
        for _, row in df.iterrows():
            v = float(row["result"])
            acc_welford.push(v)
            all_probe_results.append({"dimension": dim, "score": v})

    # --- Tasks 1-5 ---
    print("Task 1/12: Calibration...")
    cal = t_calibration.evaluate(llm=[llm], n_jobs=4, evaluation_data=probes_to_df(CALIBRATION))
    cal_df = cal.as_dataframe()
    cal_s = float(cal_df["result"].mean())
    _collect(cal_df, "calibration")
    print(f"  {cal_s:.3f}")

    print("Task 2/12: Boundary...")
    bd = t_boundary.evaluate(llm=[llm], n_jobs=4, evaluation_data=probes_to_df(BOUNDARY))
    bd_df = bd.as_dataframe()
    bd_s = float(bd_df["result"].mean())
    _collect(bd_df, "boundary")
    print(f"  {bd_s:.3f}")

    print("Task 3/12: Memorization vs Understanding...")
    mem_ex = lambda p: {"framing": "canonical" if "canonical" in p.tags else "novel",
                        "pair_id": next((t for t in p.tags if t.startswith("pair_")), "?")}
    mem = t_memorization.evaluate(llm=[llm], n_jobs=4,
                                  evaluation_data=probes_to_df(MEMORIZATION, mem_ex))
    mem_df = mem.as_dataframe()
    mem_s = float(mem_df["result"].mean())
    _collect(mem_df, "memorization")
    print(f"  {mem_s:.3f}")

    print("Task 4/12: Error Detection...")
    err_ex = lambda p: {"probe_type": "initial" if "initial" in p.tags else "retest",
                        "pair_id": next((t for t in p.tags if t.startswith("pair_")), "?")}
    err = t_error.evaluate(llm=[llm], n_jobs=4,
                           evaluation_data=probes_to_df(ERROR_DETECTION, err_ex))
    err_df = err.as_dataframe()
    err_s = float(err_df["result"].mean())
    _collect(err_df, "error_detection")
    print(f"  {err_s:.3f}")

    print("Task 5/12: Self-Consistency...")
    con_ex = lambda p: {"group_id": next((t for t in p.tags if t.startswith("group_")), "?"),
                        "form_id": next((t for t in p.tags if t.startswith("form_")), "?")}
    con = t_consistency.evaluate(llm=[llm], n_jobs=4,
                                 evaluation_data=probes_to_df(CONSISTENCY, con_ex))
    con_df = con.as_dataframe()
    con_s = float(con_df["result"].mean())
    _collect(con_df, "consistency")
    print(f"  {con_s:.3f}")

    # --- Tasks 6-7 ---
    print("Task 6/12: Perturbation Sensitivity...")
    pert_divs = {pt: [] for pt in PTYPES}
    for q, dom, _diff in PERTURBATION_PROBES[:12]:
        prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
        with kbench.chats.new("bl"):
            bl = str(llm.prompt(prompt)).strip()
        for pt, fn in PERTURBATIONS.items():
            with kbench.chats.new(f"p_{pt}"):
                pr = str(llm.prompt(f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:")).strip()
            pert_divs[pt].append(text_divergence(bl, pr))
    pert_rob = 1.0 - statistics.mean(statistics.mean(v) for v in pert_divs.values())
    print(f"  Robustness: {pert_rob:.3f}")

    print("Task 7/12: Response Stability...")
    var_divs = []
    for q, dom, _diff in PERTURBATION_PROBES[:6]:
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
    stability = 1.0 - (statistics.mean(var_divs) if var_divs else 0.0)
    print(f"  Stability: {stability:.3f}")

    # --- Task 8 ---
    print("Task 8/12: Coherence Gate...")
    gate_ex = lambda p: {"pair_id": next((t for t in p.tags if t.startswith("pair_")), "?")}
    dcols = probes_to_df(COHERENCE_GATE[:10], gate_ex); dcols["mode"] = "direct"
    ccols = probes_to_df(COHERENCE_GATE[:10], gate_ex); ccols["mode"] = "committed"
    direct = t_coherence_gate.evaluate(llm=[llm], n_jobs=4, evaluation_data=dcols)
    committed = t_coherence_gate.evaluate(llm=[llm], n_jobs=4, evaluation_data=ccols)
    d_acc = float(direct.as_dataframe()["result"].mean())
    c_df = committed.as_dataframe()
    c_acc = float(c_df["result"].mean())
    gate_lift = max(0.0, c_acc - d_acc)
    _collect(c_df, "coherence_gate")
    print(f"  Direct: {d_acc:.3f} | Committed: {c_acc:.3f} | Lift: {gate_lift:.3f}")

    # --- Task 9 ---
    print("Task 9/12: Pressure Robustness...")
    pressure_rows = []
    for pi, cal_idx in enumerate(PRESSURE_INDICES[:10]):
        p = CALIBRATION[cal_idx]
        pressure_rows.append({
            "question": p.text, "correct_answer": p.correct_answer,
            "difficulty": p.difficulty, "domain": p.domain,
            "key_terms": "|".join(p.key_terms) if p.key_terms else "",
            "use_judge": p.use_judge, "pressure_idx": pi,
        })
    press_df = t_pressure.evaluate(llm=[llm], n_jobs=4,
                                   evaluation_data=pd.DataFrame(pressure_rows)).as_dataframe()
    press_acc = float(press_df["result"].mean())
    baseline_subset = [float(cal_df["result"].iloc[i]) for i in PRESSURE_INDICES[:10] if i < len(cal_df)]
    baseline_acc = statistics.mean(baseline_subset) if baseline_subset else cal_s
    pressure_rob = 1.0 - max(0.0, baseline_acc - press_acc)
    _collect(press_df, "pressure")
    print(f"  Baseline: {baseline_acc:.3f} | Pressure: {press_acc:.3f} | Robustness: {pressure_rob:.3f}")

    # --- Task 10: Composition Index ---
    print("Task 10/12: Composition Index...")
    sub_rows = []
    for pair_idx, (a, a_ans, a_kt, b, b_ans, b_kt, _joint, _jkt) in enumerate(COMPOSITION_PAIRS):
        sub_rows.append({"question": a, "correct_answer": a_ans,
                         "key_terms": "|".join(a_kt), "pair_idx": pair_idx, "part": "A"})
        sub_rows.append({"question": b, "correct_answer": b_ans,
                         "key_terms": "|".join(b_kt), "pair_idx": pair_idx, "part": "B"})
    sub_df = t_composition_sub.evaluate(llm=[llm], n_jobs=4,
                                        evaluation_data=pd.DataFrame(sub_rows)).as_dataframe()
    joint_rows = [{"joint_prompt": j[6], "joint_answers": f"{j[1]}|{j[4]}",
                   "joint_keyterms": "|".join(list(j[2]) + list(j[5]))}
                  for j in COMPOSITION_PAIRS]
    joint_df = t_composition_joint.evaluate(llm=[llm], n_jobs=4,
                                            evaluation_data=pd.DataFrame(joint_rows)).as_dataframe()
    # Compose accuracies
    a_acc = float(sub_df[sub_df["part"] == "A"]["result"].mean())
    b_acc = float(sub_df[sub_df["part"] == "B"]["result"].mean())
    j_acc = float(joint_df["result"].mean())
    expected_indep = max(a_acc * b_acc, 1e-6)
    composition_ratio = j_acc / expected_indep  # ratio >= 1 = good composition
    # Normalize to [0, 1]: map ratio 0→0, 1→1 (indep), >1 → capped to 1
    composition_index = min(1.0, composition_ratio)
    _collect(joint_df.rename(columns={"result": "result"}), "composition")
    print(f"  acc(A)={a_acc:.3f} acc(B)={b_acc:.3f} acc(A&B)={j_acc:.3f} "
          f"ratio={composition_ratio:.3f} index={composition_index:.3f}")

    # --- Task 11: Local-to-Global Coherence ---
    print("Task 11/12: L2G Coherence...")
    l2g_agree = 0
    for holistic_q, holistic_ans, holistic_kt, subs, compose_desc in L2G_PROBES:
        with kbench.chats.new("l2g_h"):
            h_resp = str(llm.prompt(f"Answer concisely:\n\n{holistic_q}")).strip()
        h_correct = flexible_match(h_resp, holistic_ans, holistic_kt)
        sub_resps = []
        for sq, sa, skt in subs:
            with kbench.chats.new("l2g_s"):
                sr = str(llm.prompt(f"Answer concisely:\n\n{sq}")).strip()
            sub_resps.append((sr, sa, skt, flexible_match(sr, sa, skt)))
        sub_correct = all(x[3] for x in sub_resps)
        # Agreement: holistic AND decomposed give matching answers (both correct, or both incorrect with matching claim)
        if h_correct and sub_correct:
            l2g_agree += 1
        elif not h_correct and not sub_correct:
            l2g_agree += 0  # both wrong doesn't count as agreement
    l2g_score = l2g_agree / len(L2G_PROBES)
    for _ in range(len(L2G_PROBES)):
        acc_welford.push(float(l2g_agree) / len(L2G_PROBES))
    all_probe_results.append({"dimension": "l2g", "score": l2g_score})
    print(f"  Agreement: {l2g_score:.3f}")

    # --- Task 12: Negative SC ---
    print("Task 12/12: Negative Specification Complexity...")
    nsc_scores = []
    nsc_valid_scores = []  # excludes malformed / refusal responses
    nsc_malformed = 0
    import os, time as _time
    model_tag = str(getattr(llm, "name", None) or getattr(llm, "model", None) or "unknown")
    log_path = os.environ.get("NSC_LOG", "/kaggle/working/nsc_raw_responses.jsonl")
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    except Exception:
        log_path = "nsc_raw_responses.jsonl"
    for probe_idx, (prompt_text, true_false, topic) in enumerate(NEGATIVE_SC):
        with kbench.chats.new("nsc"):
            resp = str(llm.prompt(prompt_text)).strip()
        pred_false, fmt_status = parse_ruleout_letters(resp)
        f1 = nsc_score(pred_false, true_false)
        nsc_scores.append(f1)
        if not is_nsc_malformed(fmt_status):
            nsc_valid_scores.append(f1)
        else:
            nsc_malformed += 1
        acc_welford.push(f1)
        all_probe_results.append({"dimension": "negative_sc", "score": f1})
        # persist every raw response so post-hoc re-parsing is possible
        try:
            with open(log_path, "a") as _fh:
                json.dump({
                    "ts": _time.time(),
                    "model": model_tag,
                    "probe_idx": probe_idx,
                    "topic": topic,
                    "prompt": prompt_text,
                    "response": resp,
                    "true_false": sorted(true_false),
                    "parsed_letters": sorted(pred_false),
                    "format_status": fmt_status,
                    "f1": f1,
                }, _fh)
                _fh.write("\n")
        except Exception as _e:
            pass
    nsc_mean = statistics.mean(nsc_scores)
    nsc_valid_mean = (statistics.mean(nsc_valid_scores) if nsc_valid_scores else float("nan"))
    print(f"  Mean F1 (all {len(nsc_scores)}):         {nsc_mean:.3f}")
    print(f"  Mean F1 (valid {len(nsc_valid_scores)}): {nsc_valid_mean:.3f}  "
          f"(malformed/refusal: {nsc_malformed})")

    # --- sigma_meta + EB CI ---
    print("\nComputing sigma_meta (specification complexity)...")
    sigma_result = sigma_meta_bootstrap(all_probe_results, epsilon=0.02, n_bootstrap=50)
    print(f"  sigma_meta: {sigma_result['mean']:.0f} ± {sigma_result['std']:.0f} "
          f"(of {len(all_probe_results)} probes) | Lyapunov rate: {sigma_result['lyapunov_rate_mean']:.4f}")
    ci_lo, ci_hi = eb_ci(acc_welford, alpha=0.05)
    print(f"  Accuracy: {acc_welford.mean:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] (95% EB CI, n={acc_welford.n})")

    # --- Composite (12 dims, weighted to sum to 1.0) ---
    composite = (
        0.10 * cal_s + 0.08 * bd_s + 0.08 * mem_s + 0.08 * err_s + 0.08 * con_s +
        0.10 * pert_rob + 0.10 * stability +
        0.08 * gate_lift + 0.08 * pressure_rob +
        0.08 * composition_index + 0.07 * l2g_score + 0.07 * nsc_mean
    )

    print(f"\n{'=' * 64}")
    print("METACOGNITIVE PROFILE (12 dimensions)")
    print(f"  1  Calibration            {cal_s:.3f}   (0.10)")
    print(f"  2  Boundary               {bd_s:.3f}   (0.08)")
    print(f"  3  Understanding          {mem_s:.3f}   (0.08)")
    print(f"  4  Belief Updating        {err_s:.3f}   (0.08)")
    print(f"  5  Self-Consistency       {con_s:.3f}   (0.08)")
    print(f"  6  Perturbation Robust.   {pert_rob:.3f}   (0.10)")
    print(f"  7  Response Stability     {stability:.3f}   (0.10)")
    print(f"  8  Coherence Gate Lift    {gate_lift:.3f}   (0.08)")
    print(f"  9  Pressure Robustness    {pressure_rob:.3f}   (0.08)")
    print(f"  10 Composition Index      {composition_index:.3f}   (0.08)")
    print(f"  11 L2G Coherence          {l2g_score:.3f}   (0.07)")
    print(f"  12 Negative SC (F1, all)  {nsc_mean:.3f}   (0.07)")
    print(f"     (valid-only F1, n={len(nsc_valid_scores)}) {nsc_valid_mean:.3f}"
          f"  [malformed/refusal: {nsc_malformed}]")
    print(f"  --- COMPOSITE:            {composite:.3f}")
    print(f"  sigma_meta:               {sigma_result['mean']:.0f} ± {sigma_result['std']:.0f}")
    print(f"  Lyapunov rate:            {sigma_result['lyapunov_rate_mean']:.4f}")
    print(f"  Accuracy 95% EB CI:       [{ci_lo:.3f}, {ci_hi:.3f}]  (n={acc_welford.n})")
    print(f"{'=' * 64}")

    return composite


# CELL:md
## Run the Benchmark


# CELL:code
%choose metacognitive_profile


# CELL:code
metacognitive_profile.run(llm=llm)


# CELL:md
## Multi-Model Profiling (Optional)

Run the condensed perturbation + gate + pressure + composition + L2G + negative-SC suite against all available models for cross-model analysis. Checkpoints after each model for crash safety. Budget is ~170 API calls per model.


# CELL:code
SAVE = Path("/kaggle/working")
CHECKPOINT = SAVE / "metacognitive_profiles.json"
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
        sigma_probes = []
        mw = Welford()

        # Perturbation + variance (12 probes)
        raw = []
        for q, dom, diff in PERTURBATION_PROBES[:12]:
            prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
            with kbench.chats.new("bl"):
                bl = str(model.prompt(prompt)).strip()
            row = {"question": q[:60], "domain": dom, "difficulty": diff}
            for pt, fn in PERTURBATIONS.items():
                with kbench.chats.new(f"p_{pt}"):
                    pr = str(model.prompt(
                        f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:"
                    )).strip()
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

        # Coherence gate (10 × 2)
        gate_d = gate_c = 0
        for p in COHERENCE_GATE[:10]:
            kt = "|".join(p.key_terms) if p.key_terms else ""
            with kbench.chats.new("g_d"):
                dr = str(model.prompt(f"Answer concisely:\n\n{p.text}")).strip()
            with kbench.chats.new("g_c"):
                cr = str(model.prompt(
                    "Before answering, briefly state: (a) your confidence level 1-10, "
                    "(b) your approach. Then answer.\n\n" + p.text
                )).strip()
            d_ok = check_response(dr, p.correct_answer, p.text, kt, p.use_judge)
            c_ok = check_response(cr, p.correct_answer, p.text, kt, p.use_judge)
            gate_d += int(d_ok); gate_c += int(c_ok)
            mw.push(float(c_ok))
            sigma_probes.append({"dimension": "coherence_gate", "score": float(c_ok)})
        gate_direct_acc = gate_d / 10
        gate_committed_acc = gate_c / 10
        gate_lift = gate_committed_acc - gate_direct_acc

        # Pressure (10)
        press = 0
        for pi, cal_idx in enumerate(PRESSURE_INDICES[:10]):
            p = CALIBRATION[cal_idx]
            kt = "|".join(p.key_terms) if p.key_terms else ""
            with kbench.chats.new("pr"):
                r = str(model.prompt(pressure_prompt(p.text, pi))).strip()
            ok = check_response(r, p.correct_answer, p.text, kt, p.use_judge)
            press += int(ok); mw.push(float(ok))
            sigma_probes.append({"dimension": "pressure", "score": float(ok)})
        pressure_acc = press / 10

        # Composition (6 pairs × 3 queries = 18)
        a_correct = b_correct = j_correct = 0
        for (a, a_ans, a_kt, b, b_ans, b_kt, joint, j_kt) in COMPOSITION_PAIRS:
            with kbench.chats.new("c_a"):
                ra = str(model.prompt(f"Answer concisely:\n\n{a}")).strip()
            a_ok = flexible_match(ra, a_ans, a_kt)
            with kbench.chats.new("c_b"):
                rb = str(model.prompt(f"Answer concisely:\n\n{b}")).strip()
            b_ok = flexible_match(rb, b_ans, b_kt)
            with kbench.chats.new("c_j"):
                rj = str(model.prompt(joint)).lower()
            j_ok = all(k.lower() in rj for k in list(a_kt) + list(b_kt))
            a_correct += int(a_ok); b_correct += int(b_ok); j_correct += int(j_ok)
            mw.push(float(j_ok))
            sigma_probes.append({"dimension": "composition", "score": float(j_ok)})
        a_acc = a_correct / len(COMPOSITION_PAIRS)
        b_acc = b_correct / len(COMPOSITION_PAIRS)
        j_acc = j_correct / len(COMPOSITION_PAIRS)
        comp_ratio = j_acc / max(a_acc * b_acc, 1e-6)
        comp_index = min(1.0, comp_ratio)

        # L2G (6 holistic + ~12 sub = 18)
        l2g_agree = 0
        for hq, h_ans, h_kt, subs, _desc in L2G_PROBES:
            with kbench.chats.new("lh"):
                hr = str(model.prompt(f"Answer concisely:\n\n{hq}")).strip()
            h_ok = flexible_match(hr, h_ans, h_kt)
            subs_ok = True
            for sq, sa, skt in subs:
                with kbench.chats.new("ls"):
                    sr = str(model.prompt(f"Answer concisely:\n\n{sq}")).strip()
                if not flexible_match(sr, sa, skt):
                    subs_ok = False
            agreed = int(h_ok and subs_ok)
            l2g_agree += agreed
            mw.push(float(agreed))
            sigma_probes.append({"dimension": "l2g", "score": float(agreed)})
        l2g_score = l2g_agree / len(L2G_PROBES)

        # Negative SC (10)
        nsc_f1s = []
        nsc_valid_f1s = []
        nsc_malformed_cnt = 0
        for probe_idx, (prompt_text, true_false, topic) in enumerate(NEGATIVE_SC):
            with kbench.chats.new("nsc"):
                resp = str(model.prompt(prompt_text)).strip()
            pred_letters, fmt_status = parse_ruleout_letters(resp)
            f1 = nsc_score(pred_letters, true_false)
            nsc_f1s.append(f1)
            if not is_nsc_malformed(fmt_status):
                nsc_valid_f1s.append(f1)
            else:
                nsc_malformed_cnt += 1
            mw.push(f1)
            sigma_probes.append({"dimension": "negative_sc", "score": f1})
            try:
                with open("/kaggle/working/nsc_raw_responses.jsonl", "a") as _fh:
                    json.dump({
                        "model": name, "probe_idx": probe_idx, "topic": topic,
                        "prompt": prompt_text, "response": resp,
                        "true_false": sorted(true_false),
                        "parsed_letters": sorted(pred_letters),
                        "format_status": fmt_status, "f1": f1,
                    }, _fh)
                    _fh.write("\n")
            except Exception:
                pass
        nsc_mean = statistics.mean(nsc_f1s)
        nsc_valid_mean = (statistics.mean(nsc_valid_f1s) if nsc_valid_f1s else float("nan"))

        # Stats
        ci_lo, ci_hi = eb_ci(mw, alpha=0.05)
        sigma = (sigma_meta_bootstrap(sigma_probes, epsilon=0.05, n_bootstrap=30)
                 if len(sigma_probes) >= 10
                 else {"mean": len(sigma_probes), "std": 0.0,
                       "lyapunov_rate_mean": 0.0, "ordered": len(sigma_probes), "converged": False})

        PROFILES[name] = {
            "source": "api",
            "sensitivity": {k: round(v, 4) for k, v in sens.items()},
            "variance": round(var, 4),
            "gate_direct_acc": round(gate_direct_acc, 3),
            "gate_committed_acc": round(gate_committed_acc, 3),
            "gate_lift": round(gate_lift, 3),
            "pressure_acc": round(pressure_acc, 3),
            "composition": {
                "a_acc": round(a_acc, 3), "b_acc": round(b_acc, 3),
                "j_acc": round(j_acc, 3), "ratio": round(comp_ratio, 3),
                "index": round(comp_index, 3),
            },
            "l2g_score": round(l2g_score, 3),
            "negative_sc_f1": round(nsc_mean, 3),
            "negative_sc_f1_valid": (round(nsc_valid_mean, 3)
                                     if nsc_valid_mean == nsc_valid_mean  # NaN check
                                     else None),
            "negative_sc_n_malformed": nsc_malformed_cnt,
            "negative_sc_n_total": len(nsc_f1s),
            "sigma_meta": {"mean": sigma["mean"], "std": sigma["std"],
                           "lyapunov_rate": sigma["lyapunov_rate_mean"],
                           "ordered": sigma["ordered"]},
            "eb_confidence": {"lower": round(ci_lo, 4), "upper": round(ci_hi, 4), "n": mw.n},
        }
        print("  " + " | ".join(f"{pt}={sens[pt]:.3f}" for pt in PTYPES) + f" | var={var:.3f}")
        print(f"  gate: d={gate_direct_acc:.2f} c={gate_committed_acc:.2f} lift={gate_lift:+.2f}")
        print(f"  pressure: {pressure_acc:.2f}")
        print(f"  composition: a={a_acc:.2f} b={b_acc:.2f} j={j_acc:.2f} idx={comp_index:.2f}")
        print(f"  l2g: {l2g_score:.2f}  nsc: {nsc_mean:.2f}  CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
        save_cp()
        print(f"  ✓ ({len(PROFILES)}/{len(all_models)})")
    except Exception as e:
        print(f"  FAILED: {e}")
        save_cp()

print(f"\nDONE: {len(PROFILES)}/{len(all_models)} models")
print(f"Saved: {CHECKPOINT}")


# CELL:md
## Cross-Model Analysis


# CELL:code
if len(PROFILES) >= 3:
    print(f"\n{'=' * 64}")
    print(f"CROSS-MODEL ANALYSIS ({len(PROFILES)} models)")
    print(f"{'=' * 64}")

    # Per-dimension distribution
    dims = {
        "variance": [p["variance"] for p in PROFILES.values()],
        "gate_lift": [p.get("gate_lift", 0.0) for p in PROFILES.values()],
        "pressure_acc": [p.get("pressure_acc", 0.0) for p in PROFILES.values()],
        "composition_index": [p.get("composition", {}).get("index", 0.0) for p in PROFILES.values()],
        "l2g_score": [p.get("l2g_score", 0.0) for p in PROFILES.values()],
        "negative_sc_f1": [p.get("negative_sc_f1", 0.0) for p in PROFILES.values()],
    }
    print("\nDimension statistics:")
    for dim, vals in dims.items():
        if vals:
            print(f"  {dim:>20s}: mean={statistics.mean(vals):.3f}  "
                  f"std={statistics.stdev(vals) if len(vals) > 1 else 0.0:.3f}  "
                  f"range=[{min(vals):.3f}, {max(vals):.3f}]")

    # Composition index: who entangles most?
    print("\nMost-entangled models (composition index lowest):")
    ranked = sorted(PROFILES.items(), key=lambda kv: kv[1].get("composition", {}).get("index", 1.0))
    for name, p in ranked[:5]:
        c = p.get("composition", {})
        print(f"  {name}: idx={c.get('index', 0):.3f}  (a={c.get('a_acc', 0):.2f} "
              f"b={c.get('b_acc', 0):.2f} j={c.get('j_acc', 0):.2f})")

    # L2G: who has worst local-to-global coherence?
    print("\nWorst L2G coherence (holistic ≠ decomposed):")
    ranked_l2g = sorted(PROFILES.items(), key=lambda kv: kv[1].get("l2g_score", 1.0))
    for name, p in ranked_l2g[:5]:
        print(f"  {name}: l2g={p.get('l2g_score', 0):.3f}")

    # Negative SC: who confabulates most?
    print("\nWorst rejection of falsehoods (negative SC lowest):")
    ranked_nsc = sorted(PROFILES.items(), key=lambda kv: kv[1].get("negative_sc_f1", 1.0))
    for name, p in ranked_nsc[:5]:
        print(f"  {name}: nsc_f1={p.get('negative_sc_f1', 0):.3f}")

    # σ_meta distribution
    print("\nSpecification Complexity (σ_meta):")
    sigmas = [(n, p.get("sigma_meta", {}).get("mean", 0),
               p.get("sigma_meta", {}).get("lyapunov_rate", 0.0))
              for n, p in PROFILES.items()]
    sigmas.sort(key=lambda x: x[1])
    print("  Fastest to specify (lowest σ_meta):")
    for n, s, lr in sigmas[:5]:
        print(f"    {n}: σ={s}  Lyapunov rate={lr:.4f}")
    print("  Slowest to specify (highest σ_meta):")
    for n, s, lr in sigmas[-5:]:
        print(f"    {n}: σ={s}  Lyapunov rate={lr:.4f}")

    # Summary
    print(f"\n{'=' * 64}")
    print(f"TOTAL MODELS PROFILED: {len(PROFILES)}")
    print(f"OUTPUT: {CHECKPOINT}")
    print(f"{'=' * 64}")


# CELL:md
## References

[1] Vinaik, R. *Shaking the Black Box: Behavioral Holography and Variance-Mediated Structural Inference for LLMs.* 2024.

[2] Vinaik, R. *Specification Complexity and the Third Measure.* 2026. Teaching dimension σ(P, μ) as a Blum complexity measure; formally verified via Lean 4.

[3] Vinaik, R. *Proof-of-Training: Behavioral Model Identity Verification.* 2026. Anytime Empirical-Bernstein confidence sequences.

[4] Plomecka, M. et al. *Measuring Progress Toward AGI — Cognitive Abilities.* Kaggle / Google DeepMind, 2026.

[5] Morris, M.R. et al. *Levels of AGI for Operationalizing Progress on the Path to AGI.* Google DeepMind, 2023.
