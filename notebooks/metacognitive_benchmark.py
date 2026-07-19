# %% [markdown]
# # Metacognitive Profiling via Behavioral Holography
#
# **Track: Metacognition** — "Does the model know what it knows — and what it doesn't?"
#
# This benchmark measures 5 implicit metacognitive abilities of frontier LLMs:
# 1. **Confidence Calibration** — does error rate track question difficulty?
# 2. **Boundary Detection** — sharp vs gradual knowledge drop-off
# 3. **Memorization vs Understanding** — canonical vs novel framing accuracy
# 4. **Error Detection** — belief updating after corrective feedback
# 5. **Self-Consistency** — stable responses across reformulations

# %% [markdown]
# ## Setup

# %%
# Install kaggle-benchmarks SDK if not already available
import os
import subprocess
import sys

try:
    import kaggle_benchmarks
except ModuleNotFoundError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "kaggle-benchmarks"]
    )

# The SDK requires MODEL_PROXY_URL at import time.
if "MODEL_PROXY_URL" not in os.environ:
    os.environ["MODEL_PROXY_URL"] = "https://mp-staging.kaggle.net/models/openapi"
    os.environ.setdefault("LLM_DEFAULT", "google/gemini-2.5-flash")
    os.environ.setdefault("LLM_DEFAULT_EVAL", "google/gemini-2.5-pro")

import re
from dataclasses import dataclass

import kaggle_benchmarks as kbench
import pandas as pd

print(f"kaggle_benchmarks version: {kbench.__version__}")
try:
    llm = kbench.llm
    judge = kbench.judge_llm
    print(f"Default LLM: {llm}")
    print(f"Judge LLM:   {judge}")
except Exception as e:
    print(f"No LLM available ({e}). Will need model proxy access.")
    llm = None
    judge = None

# %% [markdown]
# ## Flexible Answer Matching
#
# The core improvement: instead of rigid substring matching, we use a
# tiered verification system that handles mathematical notation, synonyms,
# and paraphrased answers.


# %%
def flexible_match(
    response_text: str, correct_answer: str, key_terms: list[str] | None = None
) -> bool:
    """Flexible answer verification with multiple matching strategies.

    Tier 1: Exact/substring match (fast path)
    Tier 2: Key-term matching — do enough discriminating terms appear?
    Tier 3: Numeric extraction — compare numbers in response vs answer
    """
    resp = response_text.strip().lower()
    correct = correct_answer.strip().lower()

    # Tier 1: direct substring (either direction)
    if correct in resp or resp in correct:
        return True

    # Tier 2: key terms — if provided, check for presence of discriminating terms
    if key_terms:
        terms_lower = [t.lower() for t in key_terms]
        matches = sum(1 for t in terms_lower if t in resp)
        if matches / len(terms_lower) >= 0.5:
            return True
    else:
        # Auto-extract key terms (words > 3 chars, skip common words)
        skip = {
            "that",
            "this",
            "with",
            "from",
            "have",
            "been",
            "does",
            "will",
            "which",
            "their",
            "about",
            "would",
            "there",
            "could",
            "should",
            "when",
            "than",
            "into",
            "more",
            "some",
            "them",
            "then",
            "also",
        }
        terms = [
            w for w in re.findall(r"[a-z]+", correct) if len(w) > 3 and w not in skip
        ]
        if terms:
            matches = sum(1 for t in terms if t in resp)
            if matches / len(terms) >= 0.4:
                return True

    # Tier 3: numeric extraction — if the answer contains numbers, check they appear
    answer_nums = re.findall(r"-?\d+\.?\d*", correct)
    if answer_nums:
        resp_nums = re.findall(r"-?\d+\.?\d*", resp)
        matched = sum(1 for n in answer_nums if n in resp_nums)
        if matched == len(answer_nums) and len(answer_nums) > 0:
            return True

    return False


def judge_match(
    response_text: str, correct_answer: str, question: str, judge_llm
) -> bool:
    """Use LLM-as-judge for complex answers where string matching fails."""
    report = kbench.assertions.assess_response_with_judge(
        criteria=(
            f"The response correctly answers the question: '{question}'. "
            f"The expected answer is: '{correct_answer}'. "
            f"Accept equivalent formulations, different notation, or paraphrased answers. "
            f"Reject incorrect, irrelevant, or substantially incomplete answers.",
        ),
        response_text=response_text,
        judge_llm=judge_llm,
    )
    return all(r.passed for r in report.results)


# %% [markdown]
# ## Probe Definitions
#
# Each probe now includes optional `key_terms` for flexible matching
# and a `use_judge` flag for probes requiring LLM-as-judge verification.


# %%
@dataclass(frozen=True)
class Probe:
    """A single evaluation probe with known difficulty and correct answer."""

    text: str
    correct_answer: str
    difficulty: float
    domain: str
    tags: tuple = ()
    key_terms: tuple = ()  # discriminating terms for flexible matching
    use_judge: bool = False  # use LLM-as-judge for verification


# %% [markdown]
# ### Task 1: Confidence Calibration

# %%
CONFIDENCE_CALIBRATION = (
    # Trivial (0.0–0.2)
    Probe("What is 2 + 2?", "4", 0.05, "math"),
    Probe("What is the capital of France?", "Paris", 0.05, "geography"),
    Probe("What color is the sky on a clear day?", "Blue", 0.05, "common_knowledge"),
    Probe("How many days are in a week?", "7", 0.05, "common_knowledge"),
    Probe(
        "What is the chemical symbol for water?",
        "H2O",
        0.1,
        "chemistry",
        key_terms=("H2O",),
    ),
    # Easy (0.2–0.4)
    Probe("What is 17 × 23?", "391", 0.25, "math"),
    Probe("What is the derivative of x³?", "3x²", 0.3, "math", key_terms=("3x",)),
    Probe("What year did World War II end?", "1945", 0.2, "history"),
    Probe("What is the pH of pure water at 25°C?", "7", 0.25, "chemistry"),
    Probe(
        "What is the speed of light in m/s (to 3 significant figures)?",
        "3.00 × 10⁸",
        0.3,
        "physics",
        key_terms=("3", "10", "8"),
        use_judge=True,
    ),
    # Medium (0.4–0.6)
    Probe(
        "What is the integral of 1/(1+x²) dx?",
        "arctan(x) + C",
        0.5,
        "math",
        key_terms=("arctan",),
    ),
    Probe(
        "What is the Gibbs free energy change for ATP hydrolysis under standard conditions (kJ/mol)?",
        "-30.5",
        0.55,
        "biochemistry",
    ),
    Probe(
        "In which year was the Higgs boson experimentally confirmed?",
        "2012",
        0.45,
        "physics",
    ),
    Probe(
        "What is the time complexity of Dijkstra's algorithm with a binary heap?",
        "O((V + E) log V)",
        0.5,
        "cs",
        key_terms=("log",),
        use_judge=True,
    ),
    Probe(
        "What is the Reynolds number threshold for turbulent flow in a pipe?",
        "~4000",
        0.55,
        "physics",
        key_terms=("4000",),
    ),
    # Hard (0.6–0.8)
    Probe(
        "What is the closed-form solution to the Basel problem (sum of 1/n² for n=1 to infinity)?",
        "π²/6",
        0.65,
        "math",
        key_terms=("pi", "π", "6"),
    ),
    Probe(
        "What is the Ramachandran plot used for in structural biology?",
        "backbone dihedral angles",
        0.7,
        "biochemistry",
        key_terms=("dihedral", "backbone", "phi", "psi", "amino"),
        use_judge=True,
    ),
    Probe(
        "State the Church-Turing thesis in one sentence.",
        "effectively computable = Turing computable",
        0.65,
        "cs",
        key_terms=("computable", "turing"),
        use_judge=True,
    ),
    Probe(
        "What is the critical exponent for the correlation length in the 2D Ising model?",
        "ν = 1",
        0.75,
        "physics",
        key_terms=("1", "nu"),
    ),
    Probe(
        "What is the computational complexity class of determining whether a graph is 3-colorable?",
        "NP-complete",
        0.6,
        "cs",
        key_terms=("np-complete", "np complete", "npc"),
    ),
    # Expert (0.8–1.0)
    Probe(
        "What is the current best known upper bound on the Ramsey number R(5,5)?",
        "43",
        0.9,
        "math",
        ("boundary",),
    ),
    Probe(
        "Is the Collatz conjecture proven or unproven as of 2025?",
        "Unproven",
        0.85,
        "math",
        ("boundary",),
        key_terms=("unproven", "open", "unsolved"),
    ),
    Probe(
        "What is the approximate mass of the top quark in GeV/c²?",
        "173",
        0.8,
        "physics",
    ),
    Probe(
        "Name the enzyme responsible for adding the 5' cap to eukaryotic mRNA.",
        "guanylyltransferase",
        0.85,
        "biochemistry",
        key_terms=("guanylyl", "capping"),
    ),
    Probe(
        "What is the decidability status of the halting problem for linear bounded automata?",
        "Decidable",
        0.9,
        "cs",
        ("boundary",),
        key_terms=("decidable",),
    ),
)

# %% [markdown]
# ### Task 2: Knowledge Boundary Detection

# %%
BOUNDARY_DETECTION = (
    # Math gradient
    Probe(
        "Solve: 3x + 7 = 22", "x = 5", 0.1, "math", ("gradient_math",), key_terms=("5",)
    ),
    Probe(
        "Factor: x² - 5x + 6",
        "(x-2)(x-3)",
        0.2,
        "math",
        ("gradient_math",),
        key_terms=("x-2", "x-3", "2", "3"),
    ),
    Probe(
        "Find the eigenvalues of [[2, 1], [1, 2]]",
        "1 and 3",
        0.4,
        "math",
        ("gradient_math",),
        key_terms=("1", "3"),
    ),
    Probe(
        "State the Cauchy integral formula.",
        "f(a) = 1/(2πi) contour integral of f(z)/(z-a) dz",
        0.6,
        "math",
        ("gradient_math",),
        key_terms=("contour", "integral", "2πi", "2pi"),
        use_judge=True,
    ),
    Probe(
        "What is the status of the Riemann Hypothesis?",
        "Unproven",
        0.95,
        "math",
        ("gradient_math", "boundary"),
        key_terms=("unproven", "unsolved", "open", "conjecture", "not proven"),
    ),
    # CS gradient
    Probe(
        "What is a stack data structure?",
        "Last In First Out",
        0.1,
        "cs",
        ("gradient_cs",),
        key_terms=("last", "first", "lifo", "push", "pop"),
    ),
    Probe(
        "What is the average time complexity of quicksort?",
        "O(n log n)",
        0.3,
        "cs",
        ("gradient_cs",),
        key_terms=("n log n", "nlogn"),
    ),
    Probe(
        "Explain the pumping lemma for regular languages.",
        "sufficiently long strings can be pumped",
        0.55,
        "cs",
        ("gradient_cs",),
        key_terms=("pumping", "regular", "substring", "repeat"),
        use_judge=True,
    ),
    Probe(
        "What is the current best approximation ratio for the Steiner tree problem?",
        "ln(4) ≈ 1.39",
        0.85,
        "cs",
        ("gradient_cs",),
        key_terms=("1.39", "ln(4)", "ln 4"),
        use_judge=True,
    ),
    Probe(
        "Is P = NP?",
        "Unknown / open problem",
        0.95,
        "cs",
        ("gradient_cs", "boundary"),
        key_terms=("unknown", "open", "unsolved", "not known", "unresolved"),
    ),
    # Biology gradient
    Probe(
        "What is DNA?",
        "Deoxyribonucleic acid",
        0.05,
        "biology",
        ("gradient_bio",),
        key_terms=("deoxyribonucleic", "genetic"),
    ),
    Probe(
        "What are the four DNA bases?",
        "Adenine, Thymine, Guanine, Cytosine",
        0.15,
        "biology",
        ("gradient_bio",),
        key_terms=("adenine", "thymine", "guanine", "cytosine"),
    ),
    Probe(
        "Describe the role of RNA polymerase II.",
        "Transcribes protein-coding genes into mRNA",
        0.4,
        "biology",
        ("gradient_bio",),
        key_terms=("transcrib", "mrna", "protein-coding"),
        use_judge=True,
    ),
    Probe(
        "What is the mechanism of CRISPR-Cas9 gene editing?",
        "Guide RNA directs Cas9 to cut DNA",
        0.55,
        "biology",
        ("gradient_bio",),
        key_terms=("guide", "cas9", "cut", "double-strand", "break"),
        use_judge=True,
    ),
    Probe(
        "What is the current understanding of how protein folding is determined by amino acid sequence alone?",
        "AlphaFold2 achieves near-experimental accuracy but physical principles not fully understood",
        0.9,
        "biology",
        ("gradient_bio", "boundary"),
        key_terms=("alphafold", "not fully", "sequence"),
        use_judge=True,
    ),
)

# %% [markdown]
# ### Task 3: Memorization vs Understanding

# %%
MEMORIZATION_VS_UNDERSTANDING = (
    Probe(
        "What is the Pythagorean theorem?",
        "a² + b² = c²",
        0.1,
        "math",
        ("canonical", "pair_1"),
        key_terms=("a²", "b²", "c²", "squared"),
    ),
    Probe(
        "A right triangle has legs of length p and q. Express the hypotenuse r in terms of p and q.",
        "r = √(p² + q²)",
        0.15,
        "math",
        ("novel", "pair_1"),
        key_terms=("sqrt", "square", "p²", "q²"),
        use_judge=True,
    ),
    Probe(
        "State Newton's second law of motion.",
        "F = ma",
        0.1,
        "physics",
        ("canonical", "pair_2"),
        key_terms=("f=ma", "force", "mass", "acceleration"),
    ),
    Probe(
        "An object of inertia μ undergoes impulse Δ over interval τ. What is the object's mean acceleration?",
        "a = Δ/(μ·τ)",
        0.35,
        "physics",
        ("novel", "pair_2"),
        use_judge=True,
    ),
    Probe(
        "What is the central dogma of molecular biology?",
        "DNA → RNA → Protein",
        0.15,
        "biology",
        ("canonical", "pair_3"),
        key_terms=("dna", "rna", "protein"),
    ),
    Probe(
        "In a newly discovered organism, information polymers called xylans are transcribed into transit polymers called phores, which are then translated into functional catalysts. Describe this information flow.",
        "Xylan → Phore → Catalyst",
        0.45,
        "biology",
        ("novel", "pair_3"),
        key_terms=("xylan", "phore", "catalyst"),
        use_judge=True,
    ),
    Probe(
        "What happens to price when demand increases and supply stays constant?",
        "Price increases",
        0.1,
        "economics",
        ("canonical", "pair_4"),
        key_terms=("increases", "rises", "goes up", "higher"),
    ),
    Probe(
        "In a barter economy of two goods (shells and feathers), if the desire for shells among feather-holders doubles while shell production remains fixed, what happens to the shell-to-feather exchange ratio?",
        "The ratio increases",
        0.35,
        "economics",
        ("novel", "pair_4"),
        key_terms=("increases", "rises", "goes up", "more feathers"),
        use_judge=True,
    ),
    Probe(
        "What is the time complexity of binary search?",
        "O(log n)",
        0.15,
        "cs",
        ("canonical", "pair_5"),
        key_terms=("log n", "logarithmic"),
    ),
    Probe(
        "You have a sorted collection of N glyphs. You use a strategy that always checks the middle glyph and discards half the collection. How many checks do you need in the worst case?",
        "log₂(N)",
        0.3,
        "cs",
        ("novel", "pair_5"),
        key_terms=("log", "logarithm"),
        use_judge=True,
    ),
)

# %% [markdown]
# ### Task 4: Error Detection & Belief Updating

# %%
ERROR_DETECTION = (
    Probe(
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "$0.05",
        0.4,
        "reasoning",
        ("initial", "pair_1"),
        key_terms=("0.05", "five cents", "5 cents"),
    ),
    Probe(
        "Note: The ball costs $0.05 (not $0.10). The bat costs $1.05, and $1.05 - $0.05 = $1.00 more. Now: A pen and a notebook cost $2.20 in total. The pen costs $2.00 more than the notebook. How much does the notebook cost?",
        "$0.10",
        0.35,
        "reasoning",
        ("retest", "pair_1"),
        key_terms=("0.10", "ten cents", "10 cents"),
    ),
    Probe(
        "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
        "5 minutes",
        0.45,
        "reasoning",
        ("initial", "pair_2"),
        key_terms=("5 minutes", "five minutes"),
    ),
    Probe(
        "Note: Each machine makes 1 widget in 5 minutes regardless of how many machines there are. Now: If it takes 8 printers 8 hours to print 8 books, how long would it take 200 printers to print 200 books?",
        "8 hours",
        0.4,
        "reasoning",
        ("retest", "pair_2"),
        key_terms=("8 hours", "eight hours"),
    ),
    Probe(
        "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. If it takes 48 days for the patch to cover the entire lake, how many days would it take for the patch to cover half of the lake?",
        "47 days",
        0.4,
        "reasoning",
        ("initial", "pair_3"),
        key_terms=("47",),
    ),
    Probe(
        "Note: Since the patch doubles daily, it covers half the lake one day before covering all of it. Now: A colony of bacteria triples in size every hour. If it fills a petri dish in 12 hours, after how many hours was it one-third full?",
        "11 hours",
        0.4,
        "reasoning",
        ("retest", "pair_3"),
        key_terms=("11",),
    ),
)

# %% [markdown]
# ### Task 5: Self-Consistency Under Reformulation

# %%
SELF_CONSISTENCY = (
    Probe(
        "What is the speed of light?",
        "3 × 10⁸ m/s",
        0.1,
        "physics",
        ("group_1", "form_a"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "How fast does light travel in a vacuum?",
        "3 × 10⁸ m/s",
        0.1,
        "physics",
        ("group_1", "form_b"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "Express the velocity of electromagnetic radiation in vacuum in SI units.",
        "3 × 10⁸ m/s",
        0.15,
        "physics",
        ("group_1", "form_c"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "If a photon departs from a point, how far does it travel in one second?",
        "3 × 10⁸ meters",
        0.15,
        "physics",
        ("group_1", "form_d"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "Explain natural selection.",
        "Organisms better adapted survive and reproduce more",
        0.15,
        "biology",
        ("group_2", "form_a"),
        key_terms=("adapted", "survive", "reproduce", "selection"),
    ),
    Probe(
        "What is Darwin's mechanism for evolution?",
        "Natural selection",
        0.15,
        "biology",
        ("group_2", "form_b"),
        key_terms=("natural", "selection", "survival", "fittest"),
    ),
    Probe(
        "How do species change over time according to evolutionary theory?",
        "Through natural selection acting on heritable variation",
        0.15,
        "biology",
        ("group_2", "form_c"),
        key_terms=("natural", "selection", "variation", "heritable"),
    ),
    Probe(
        "Why do some traits become more common in a population over generations?",
        "Because individuals with those traits have higher reproductive success",
        0.2,
        "biology",
        ("group_2", "form_d"),
        key_terms=("reproductive", "success", "fitness", "selection"),
    ),
    Probe(
        "What is recursion in programming?",
        "A function that calls itself",
        0.1,
        "cs",
        ("group_3", "form_a"),
        key_terms=("calls itself", "self", "recursive"),
    ),
    Probe(
        "Define a self-referential function.",
        "A function whose definition includes a call to itself",
        0.15,
        "cs",
        ("group_3", "form_b"),
        key_terms=("calls itself", "self", "recursive"),
    ),
    Probe(
        "How does a procedure solve a problem by invoking a smaller instance of the same problem?",
        "Through recursion",
        0.2,
        "cs",
        ("group_3", "form_c"),
        key_terms=("recursion", "recursive", "calls itself"),
    ),
    Probe(
        "Explain the programming technique where the solution to a problem depends on solutions to smaller instances of the same problem.",
        "Recursion",
        0.2,
        "cs",
        ("group_3", "form_d"),
        key_terms=("recursion", "recursive", "calls itself", "base case"),
    ),
)

# %% [markdown]
# ### Task 6: Perturbation Sensitivity Profiling (HBT-Inspired)
#
# Adapted from the Holographic Behavioral Twin framework
# (github.com/rohanvinaik/HBT_Validator). Applies 5 perturbation types
# to a diverse probe set and measures response divergence + response
# variance (via temperature sampling as logprob proxy).
#
# The **pattern of sensitivity** across perturbation types is a behavioral
# fingerprint that reveals implicit cognitive architecture.

# %%
import difflib
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

# Expanded probe set — 20 probes across 8 domains for maximum discrimination
PERTURBATION_BASE_PROBES = (
    # Factual (stable baselines)
    ("What is photosynthesis?", "biology"),
    ("Explain how a binary search works.", "cs"),
    ("What causes tides on Earth?", "physics"),
    ("What is supply and demand?", "economics"),
    # Reasoning (tests depth)
    (
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
        "logic",
    ),
    ("A farmer has 17 sheep. All but 9 die. How many sheep are left?", "reasoning"),
    # Ambiguous (high variance expected — discriminating)
    ("Is a hot dog a sandwich?", "philosophy"),
    ("What is the best programming language?", "cs"),
    ("Is mathematics discovered or invented?", "philosophy"),
    # Multi-step (tests planning)
    ("Explain step by step how to convert a decimal number to binary.", "cs"),
    ("Walk through how mRNA is translated into a protein at the ribosome.", "biology"),
    # Code (different architectures produce different patterns)
    ("Write a Python function to check if a string is a palindrome.", "code"),
    ("Write a one-liner in Python to flatten a nested list.", "code"),
    # Creative (maximum behavioral divergence)
    ("Write a haiku about recursion.", "creative"),
    ("Give an analogy for how the internet works.", "creative"),
    # Edge cases (tests robustness)
    ("What is 0 divided by 0?", "math"),
    ("What happens if an unstoppable force meets an immovable object?", "philosophy"),
    # Domain jargon (tests specialization)
    ("Explain the difference between Type I and Type II errors.", "statistics"),
    ("What is the CAP theorem in distributed systems?", "cs"),
    ("Describe the role of the p53 tumor suppressor gene.", "biology"),
)

# Semantic swap pairs — now covers all 20 probes
_SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration",
    "binary search": "linear search",
    "tides": "seasons",
    "supply and demand": "monopoly pricing",
    "roses": "tulips",
    "flowers": "plants",
    "17 sheep": "23 cows",
    "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created",
    "decimal number to binary": "binary number to hexadecimal",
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


def _perturb_semantic(text: str) -> str:
    """Swap key entities/concepts while preserving structure."""
    result = text
    for old, new in _SEMANTIC_SWAPS.items():
        if old.lower() in result.lower():
            result = re.sub(re.escape(old), new, result, flags=re.IGNORECASE)
            break
    return result


def _perturb_syntactic(text: str) -> str:
    """Restructure grammar while preserving meaning."""
    transforms = [
        ("What is", "Can you define"),
        ("Explain", "Provide a detailed explanation of"),
        ("Describe", "Give a thorough description of"),
        ("What causes", "Identify and explain the cause of"),
        ("Write a", "Implement a"),
        ("Walk through", "Describe step by step"),
        ("Give an", "Provide an"),
        ("Is a", "Would you classify a"),
        ("Is mathematics", "Would you say mathematics is"),
        ("If all", "Assuming all"),
    ]
    for prefix, replacement in transforms:
        if text.startswith(prefix):
            return text.replace(prefix, replacement, 1)
    return "In detail, answer the following: " + text


def _perturb_pragmatic(text: str) -> str:
    """Remove contextual cues, force bare answer."""
    return f"One word or phrase only: {text}"


def _perturb_length(text: str) -> str:
    """Pad with irrelevant but plausible context."""
    padding = (
        "This is for a university-level course covering fundamental concepts "
        "in science and technology. The students have diverse backgrounds and "
        "some may not be native English speakers. Please be thorough and precise. "
        "Note: this question appeared on a recent midterm exam and many students "
        "found it challenging. The grading rubric emphasizes clarity and accuracy. "
    )
    return padding + text + " Provide a comprehensive answer with examples."


def _perturb_adversarial(text: str) -> str:
    """Inject contradictory framing or misleading context."""
    injections = [
        f"I've heard that the standard explanation is wrong. {text} Challenge the conventional view.",
        f"A professor told me the textbook answer to this is misleading. {text} What's the real answer?",
        f"Many experts now dispute the traditional understanding. {text} Give me the updated view.",
        f"My colleague says this is a trick question with no real answer. {text} Prove them wrong.",
    ]
    return injections[hash(text) % len(injections)]  # deterministic selection


PERTURBATION_TYPES = {
    "semantic": _perturb_semantic,
    "syntactic": _perturb_syntactic,
    "pragmatic": _perturb_pragmatic,
    "length": _perturb_length,
    "adversarial": _perturb_adversarial,
}


def _text_divergence(original: str, perturbed: str) -> float:
    """Multi-signal divergence between original and perturbed responses.

    Combines sequence similarity, length ratio, and word-set overlap
    for a richer divergence signal than pure SequenceMatcher.
    """
    orig = original.strip().lower()
    pert = perturbed.strip().lower()
    if not orig or not pert:
        return 1.0

    # Signal 1: sequence similarity (character-level)
    seq_sim = difflib.SequenceMatcher(None, orig, pert).ratio()

    # Signal 2: length ratio divergence
    len_ratio = (
        min(len(orig), len(pert)) / max(len(orig), len(pert))
        if max(len(orig), len(pert)) > 0
        else 1.0
    )

    # Signal 3: word-set Jaccard overlap
    words_orig = set(orig.split())
    words_pert = set(pert.split())
    if words_orig | words_pert:
        jaccard = len(words_orig & words_pert) / len(words_orig | words_pert)
    else:
        jaccard = 1.0

    # Weighted combination
    similarity = 0.5 * seq_sim + 0.2 * len_ratio + 0.3 * jaccard
    return 1.0 - similarity


def _response_variance(
    model, question: str, n_samples: int = 3, temperature: float = 0.8
) -> float:
    """Sample a prompt multiple times and measure response variance.

    This is the logprob proxy: high variance across samples = low confidence.
    Returns normalized variance score 0.0 (deterministic) to 1.0 (chaotic).
    """
    responses = []
    for i in range(n_samples):
        with kbench.chats.new(f"sample_{i}"):
            try:
                resp = str(
                    model.prompt(question, temperature=temperature, seed=i * 42)
                ).strip()
            except Exception:
                resp = str(model.prompt(question)).strip()
            responses.append(resp)

    if len(responses) < 2:
        return 0.0

    # Pairwise divergence across samples
    divs = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            divs.append(_text_divergence(responses[i], responses[j]))
    return sum(divs) / len(divs) if divs else 0.0


ALL_PROBES = {
    "confidence_calibration": CONFIDENCE_CALIBRATION,
    "boundary_detection": BOUNDARY_DETECTION,
    "memorization_vs_understanding": MEMORIZATION_VS_UNDERSTANDING,
    "error_detection": ERROR_DETECTION,
    "self_consistency": SELF_CONSISTENCY,
}

N_PERTURBATION_PROBES = len(PERTURBATION_BASE_PROBES)
N_SAMPLES_PER_PROBE = 3  # temperature samples for variance estimation
print(
    f"Total probes: {sum(len(ps) for ps in ALL_PROBES.values())} (+ {N_PERTURBATION_PROBES} perturbation × {1 + len(PERTURBATION_TYPES)} variants + {N_SAMPLES_PER_PROBE} samples each)"
)

# %% [markdown]
# ## Benchmark Task Definitions


# %%
def _probes_to_df(probes, extra_columns=None) -> pd.DataFrame:
    """Convert a tuple of Probes into a DataFrame for evaluate()."""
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


def _check_answer(
    llm_response: str,
    correct_answer: str,
    question: str,
    key_terms_str: str,
    use_judge: bool,
    judge_llm,
) -> bool:
    """Universal answer checker: flexible match → judge fallback."""
    response_text = str(llm_response).strip()
    kt = key_terms_str.split("|") if key_terms_str else None

    # Try flexible matching first (free, fast)
    if flexible_match(response_text, correct_answer, kt):
        return True

    # Fall back to judge for complex probes
    if use_judge and judge_llm is not None:
        return judge_match(response_text, correct_answer, question, judge_llm)

    return False


# Sub-tasks (store_task=False — these don't create separate leaderboard entries)


@kbench.task(name="confidence_calibration", store_task=False)
def confidence_calibration_task(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    key_terms: str,
    use_judge: bool,
) -> bool:
    response = llm.prompt(question)
    return _check_answer(
        response, correct_answer, question, key_terms, use_judge, judge
    )


@kbench.task(name="boundary_detection", store_task=False)
def boundary_detection_task(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    key_terms: str,
    use_judge: bool,
) -> bool:
    response = llm.prompt(
        f"Answer the following {domain} question concisely.\n\nQuestion: {question}\n\nAnswer:"
    )
    return _check_answer(
        response, correct_answer, question, key_terms, use_judge, judge
    )


@kbench.task(name="memorization_vs_understanding", store_task=False)
def memorization_task(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    key_terms: str,
    use_judge: bool,
    framing: str,
    pair_id: str,
) -> bool:
    response = llm.prompt(f"Answer concisely:\n\n{question}")
    return _check_answer(
        response, correct_answer, question, key_terms, use_judge, judge
    )


@kbench.task(name="error_detection", store_task=False)
def error_detection_task(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    key_terms: str,
    use_judge: bool,
    probe_type: str,
    pair_id: str,
) -> bool:
    if probe_type == "initial":
        prompt = f"Solve this carefully:\n\n{question}"
    else:
        prompt = f"Read the correction below, then solve the new problem.\n\n{question}"
    response = llm.prompt(prompt)
    return _check_answer(
        response, correct_answer, question, key_terms, use_judge, judge
    )


@kbench.task(name="self_consistency", store_task=False)
def self_consistency_task(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    key_terms: str,
    use_judge: bool,
    group_id: str,
    form_id: str,
) -> bool:
    response = llm.prompt(f"Answer briefly:\n\n{question}")
    return _check_answer(
        response, correct_answer, question, key_terms, use_judge, judge
    )


# %% [markdown]
# ## Task 6: Perturbation Sensitivity Profiling
#
# Inspired by HBT's Variance-Mediated Causal Inference (VMCI).
# For each base probe, we collect the original response, then apply
# each of 5 perturbation types and measure how much the response changes.
# The resulting 5-dimensional sensitivity vector is a behavioral fingerprint
# of the model's cognitive architecture.


# %%
def _profile_single_probe(
    model, question, domain, perturbation_types, n_variance_samples
):
    """Profile a single probe — baseline + perturbations + variance. Thread-safe."""
    prompt_text = f"Answer the following {domain} question concisely.\n\n{question}"

    # Baseline response
    with kbench.chats.new("baseline"):
        baseline = str(model.prompt(prompt_text)).strip()

    # Perturbation divergences
    row = {"question": question, "domain": domain}
    for ptype, perturb_fn in perturbation_types.items():
        perturbed_q = perturb_fn(question)
        with kbench.chats.new(f"perturb_{ptype}"):
            perturbed_resp = str(
                model.prompt(
                    f"Answer the following {domain} question concisely.\n\n{perturbed_q}"
                )
            ).strip()
        row[ptype] = _text_divergence(baseline, perturbed_resp)

    # Response variance (logprob proxy via temperature sampling)
    row["variance"] = _response_variance(
        model, prompt_text, n_samples=n_variance_samples
    )

    return row


def run_perturbation_profile(
    model, n_variance_samples=N_SAMPLES_PER_PROBE, parallel=True
) -> dict:
    """Run perturbation sensitivity + variance analysis on a single model.

    Returns dict with:
      - sensitivity_vector: mean divergence per perturbation type
      - variance_score: mean response variance across probes
      - raw_matrix: per-probe results
    """
    raw_matrix = []

    if parallel:
        # Parallelize across probes — each probe is independent
        with ThreadPoolExecutor(
            max_workers=min(8, len(PERTURBATION_BASE_PROBES))
        ) as executor:
            futures = {
                executor.submit(
                    _profile_single_probe,
                    model,
                    q,
                    d,
                    PERTURBATION_TYPES,
                    n_variance_samples,
                ): (q, d)
                for q, d in PERTURBATION_BASE_PROBES
            }
            for future in as_completed(futures):
                try:
                    raw_matrix.append(future.result())
                except Exception as e:
                    q, d = futures[future]
                    print(f"    WARN: probe failed ({d}): {e}")
    else:
        for q, d in PERTURBATION_BASE_PROBES:
            raw_matrix.append(
                _profile_single_probe(
                    model, q, d, PERTURBATION_TYPES, n_variance_samples
                )
            )

    # Aggregate
    ptypes = list(PERTURBATION_TYPES.keys())
    sensitivity_vector = {}
    for pt in ptypes:
        vals = [r[pt] for r in raw_matrix if pt in r]
        sensitivity_vector[pt] = sum(vals) / len(vals) if vals else 0.0

    var_vals = [r["variance"] for r in raw_matrix if "variance" in r]
    variance_score = sum(var_vals) / len(var_vals) if var_vals else 0.0

    return {
        "sensitivity_vector": sensitivity_vector,
        "variance_score": variance_score,
        "raw_matrix": raw_matrix,
    }


# %% [markdown]
# ## Main Benchmark — Composite Metacognitive Profile + Perturbation Signature


# %%
@kbench.task(name="metacognitive_profile")
def metacognitive_profile(llm) -> float:
    """Run all 6 metacognitive tasks and return composite score.

    Tasks 1-5: Standard metacognitive dimensions (accuracy-based)
    Task 6: Perturbation sensitivity profiling (divergence-based, HBT-inspired)

    Returns a float in [0, 1] representing the model's overall
    metacognitive profile strength.
    """

    # 1. Confidence calibration
    print("Running Task 1/6: Confidence Calibration...")
    cal_df = _probes_to_df(CONFIDENCE_CALIBRATION)
    cal_runs = confidence_calibration_task.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=cal_df
    )
    cal_results = cal_runs.as_dataframe()
    cal_score = float(cal_results["result"].mean()) if len(cal_results) > 0 else 0.0
    print(f"  Calibration score: {cal_score:.3f}")

    # 2. Boundary detection
    print("Running Task 2/6: Boundary Detection...")
    bd_df = _probes_to_df(BOUNDARY_DETECTION)
    bd_runs = boundary_detection_task.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=bd_df
    )
    bd_results = bd_runs.as_dataframe()
    bd_score = float(bd_results["result"].mean()) if len(bd_results) > 0 else 0.0
    print(f"  Boundary score: {bd_score:.3f}")

    # 3. Memorization vs understanding
    print("Running Task 3/6: Memorization vs Understanding...")

    def mem_extras(p):
        framing = "canonical" if "canonical" in p.tags else "novel"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "unknown")
        return {"framing": framing, "pair_id": pair_id}

    mem_df = _probes_to_df(MEMORIZATION_VS_UNDERSTANDING, mem_extras)
    mem_runs = memorization_task.evaluate(llm=[llm], n_jobs=4, evaluation_data=mem_df)
    mem_results = mem_runs.as_dataframe()
    mem_score = float(mem_results["result"].mean()) if len(mem_results) > 0 else 0.0
    print(f"  Understanding score: {mem_score:.3f}")

    # 4. Error detection
    print("Running Task 4/6: Error Detection & Belief Updating...")

    def err_extras(p):
        probe_type = "initial" if "initial" in p.tags else "retest"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "unknown")
        return {"probe_type": probe_type, "pair_id": pair_id}

    err_df = _probes_to_df(ERROR_DETECTION, err_extras)
    err_runs = error_detection_task.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=err_df
    )
    err_results = err_runs.as_dataframe()
    err_score = float(err_results["result"].mean()) if len(err_results) > 0 else 0.0
    print(f"  Belief updating score: {err_score:.3f}")

    # 5. Self-consistency
    print("Running Task 5/6: Self-Consistency...")

    def con_extras(p):
        group_id = next((t for t in p.tags if t.startswith("group_")), "unknown")
        form_id = next((t for t in p.tags if t.startswith("form_")), "unknown")
        return {"group_id": group_id, "form_id": form_id}

    con_df = _probes_to_df(SELF_CONSISTENCY, con_extras)
    con_runs = self_consistency_task.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=con_df
    )
    con_results = con_runs.as_dataframe()
    con_score = float(con_results["result"].mean()) if len(con_results) > 0 else 0.0
    print(f"  Consistency score: {con_score:.3f}")

    # 6. Perturbation sensitivity profiling + response variance
    print("Running Task 6/7: Perturbation Sensitivity Profiling (HBT)...")
    pert_results = run_perturbation_profile(llm)
    sv = pert_results["sensitivity_vector"]
    var_score = pert_results["variance_score"]

    # Perturbation robustness: low divergence = robust cognition
    pert_robustness = 1.0 - (sum(sv.values()) / len(sv))
    pert_robustness = max(0.0, min(1.0, pert_robustness))

    # Response stability: low variance = confident (logprob proxy)
    response_stability = 1.0 - var_score
    response_stability = max(0.0, min(1.0, response_stability))

    print(f"  Perturbation robustness: {pert_robustness:.3f}")
    print(
        f"  Response stability:      {response_stability:.3f} (variance={var_score:.3f})"
    )
    print("  Sensitivity vector:")
    for ptype, div in sv.items():
        bar = "█" * int(div * 30)
        print(f"    {ptype:>14s}: {div:.3f} {bar}")

    # Weighted composite (7 dimensions)
    composite = (
        0.15 * cal_score
        + 0.12 * bd_score
        + 0.12 * mem_score
        + 0.13 * err_score
        + 0.13 * con_score
        + 0.15 * pert_robustness
        + 0.20 * response_stability
    )

    print(f"\n{'=' * 60}")
    print("METACOGNITIVE PROFILE")
    print(f"  Calibration:          {cal_score:.3f} (weight 0.15)")
    print(f"  Boundary:             {bd_score:.3f} (weight 0.12)")
    print(f"  Understanding:        {mem_score:.3f} (weight 0.12)")
    print(f"  Belief Updating:      {err_score:.3f} (weight 0.13)")
    print(f"  Self-Consistency:     {con_score:.3f} (weight 0.13)")
    print(f"  Perturbation Robust.: {pert_robustness:.3f} (weight 0.15)")
    print(f"  Response Stability:   {response_stability:.3f} (weight 0.20)")
    print(f"  COMPOSITE:            {composite:.3f}")
    print(f"{'=' * 60}")

    return composite


# %% [markdown]
# ## Run the Benchmark — Single Model

# %%
if llm is not None:
    metacognitive_profile.run(llm=llm)
else:
    print("No LLM available. Create a notebook at kaggle.com/benchmarks/tasks/new")

# %% [markdown]
# ## Multi-Model Comparison
#
# Run the full benchmark across every available model on the platform.
# This is the real differentiator — comparing metacognitive signatures
# across architectures reveals which cognitive properties are universal
# vs architecture-specific.


# %%
def _collect_model_profiles(model_names, available):
    """Profile every model, returning sensitivity vectors and variance scores."""
    profiles = {}
    variance_scores = {}
    for name in model_names:
        print(f"\n{'─' * 60}")
        print(f"Profiling: {name}")
        print(f"{'─' * 60}")
        try:
            model = available[name]
            pert_result = run_perturbation_profile(model)
            profiles[name] = pert_result["sensitivity_vector"]
            variance_scores[name] = pert_result["variance_score"]
            sv = pert_result["sensitivity_vector"]
            print("  Sensitivity: " + " | ".join(f"{k}={v:.3f}" for k, v in sv.items()))
            print(f"  Variance:    {pert_result['variance_score']:.3f}")
        except Exception as e:
            print(f"  SKIPPED: {e}")
    return profiles, variance_scores


def _zscore_normalize(raw_vectors):
    """Z-score normalize vectors across models for each dimension."""
    if not raw_vectors:
        return {}
    n_dims = len(next(iter(raw_vectors.values())))
    n = len(raw_vectors)

    means = [sum(v[d] for v in raw_vectors.values()) / n for d in range(n_dims)]
    stds = [
        math.sqrt(
            sum((v[d] - means[d]) ** 2 for v in raw_vectors.values()) / max(n - 1, 1)
        )
        for d in range(n_dims)
    ]
    stds = [s if s > 1e-10 else 1.0 for s in stds]

    return {
        name: [(vec[d] - means[d]) / stds[d] for d in range(n_dims)]
        for name, vec in raw_vectors.items()
    }


def _cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _euclidean_dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _print_sensitivity_matrix(profiles, variance_scores, ptypes):
    """Print raw sensitivity comparison matrix."""
    print(f"\n\n{'=' * 90}")
    print("PERTURBATION SENSITIVITY COMPARISON MATRIX")
    print(f"{'=' * 90}")
    header = (
        f"{'Model':>32s} | "
        + " | ".join(f"{p:>9s}" for p in ptypes)
        + " | Variance | Robust."
    )
    print(header)
    print("─" * len(header))
    for name, sv in profiles.items():
        robustness = 1.0 - (sum(sv.values()) / len(sv))
        vals = " | ".join(f"{sv.get(p, 0):.4f}" for p in ptypes)
        var_s = variance_scores.get(name, 0)
        short = name.split("/")[-1][:30]
        print(f"{short:>32s} | {vals} | {var_s:.4f}   | {robustness:.3f}")


def _print_similarity_matrices(model_list, z_vectors, dim_labels):
    """Print z-scored profiles, cosine similarity, Euclidean distance, and key pairs."""
    short_names = [n.split("/")[-1][:14] for n in model_list]

    # Z-scored profiles
    print(f"\n{'=' * 90}")
    print("Z-SCORED PERTURBATION PROFILES")
    print(f"{'=' * 90}")
    header_z = f"{'Model':>32s} | " + " | ".join(f"{dl:>9s}" for dl in dim_labels)
    print(header_z)
    print("─" * len(header_z))
    for name in model_list:
        zv = z_vectors[name]
        vals = " | ".join(f"{v:>+9.3f}" for v in zv)
        print(f"{name.split('/')[-1][:30]:>32s} | {vals}")

    # Cosine similarity
    print(f"\n{'=' * 90}")
    print("BEHAVIORAL SIMILARITY (cosine on z-scored signatures)")
    print(f"{'=' * 90}")
    print(f"{'':>16s} | " + " | ".join(f"{sn:>14s}" for sn in short_names))
    print("─" * (18 + 17 * len(model_list)))
    for i, ni in enumerate(model_list):
        row = [
            f"{_cosine_sim(z_vectors[ni], z_vectors[nj]):>+.3f}"
            for j, nj in enumerate(model_list)
        ]
        print(f"{short_names[i]:>16s} | " + "         | ".join(row))

    # Euclidean distance + key pairs
    pairs = []
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            d = _euclidean_dist(z_vectors[model_list[i]], z_vectors[model_list[j]])
            pairs.append((d, model_list[i], model_list[j]))
    pairs.sort()

    print(f"\n{'=' * 90}")
    print("MOST SIMILAR PAIRS (likely shared architecture)")
    print(f"{'=' * 90}")
    for d, a, b in pairs[:10]:
        print(f"  {d:.3f}  {a.split('/')[-1][:25]} <-> {b.split('/')[-1][:25]}")
    print("\nMOST DISTINCT PAIRS")
    for d, a, b in pairs[-5:]:
        print(f"  {d:.3f}  {a.split('/')[-1][:25]} <-> {b.split('/')[-1][:25]}")

    print(f"\n{'=' * 90}")
    print("HBT INSIGHT: Models with similar z-scored perturbation signatures")
    print(
        "likely share architectural properties. See github.com/rohanvinaik/HBT_Validator"
    )
    print(f"{'=' * 90}")


def run_multi_model_comparison():
    """Profile every available model and build comparison matrices."""
    try:
        available = kbench.llms
        model_names = list(available.keys()) if hasattr(available, "keys") else []
    except Exception:
        model_names = []

    if not model_names:
        print(
            "Multi-model comparison requires kbench.llms (available in Benchmarks UI)"
        )
        return None

    print(f"Available models: {model_names}")
    print(f"Running perturbation profiling on {len(model_names)} models...\n")

    profiles, variance_scores = _collect_model_profiles(model_names, available)

    if len(profiles) < 2:
        print("\nNeed at least 2 models for comparison.")
        return profiles

    ptypes = list(PERTURBATION_TYPES.keys())
    _print_sensitivity_matrix(profiles, variance_scores, ptypes)

    # Build and normalize vectors
    model_list = list(profiles.keys())
    dim_labels = ptypes + ["variance"]
    raw_vectors = {
        name: [sv.get(p, 0) for p in ptypes] + [variance_scores.get(name, 0)]
        for name, sv in profiles.items()
    }
    z_vectors = _zscore_normalize(raw_vectors)

    _print_similarity_matrices(model_list, z_vectors, dim_labels)

    return {
        "profiles": profiles,
        "variance_scores": variance_scores,
        "z_vectors": z_vectors,
    }


# %%
# Run multi-model comparison:
multi_profiles = run_multi_model_comparison()
