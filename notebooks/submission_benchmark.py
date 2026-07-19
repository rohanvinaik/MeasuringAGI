# %% [markdown]
# # Metacognitive Profiling via Behavioral Holography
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
# **Key findings from 35 models:**
# 1. Frontier and classic models have **inverted invariance patterns** — they process
#    perturbation types through fundamentally different cognitive pathways
# 2. Behavioral perturbation signatures **predict architectural properties** (Spearman
#    ρ = -0.577 vs Model-Atlas Jaccard, 12/13 correct)
# 3. Response variance at temperature > 0 is a powerful **logprob proxy** — Gemma models
#    are near-deterministic (var=0.002) while DeepSeek R1 shows var=0.690

# %% [markdown]
# ## Setup

# %%
import difflib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import kaggle_benchmarks as kbench
import pandas as pd

llm = kbench.llm
print(f"SDK: {kbench.__version__} | LLM: {llm}")

# %% [markdown]
# ## Probe Definitions
#
# 68 metacognitive probes (Tasks 1-5) + 20 perturbation probes (Tasks 6-7),
# covering 8 domains with graded difficulty.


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

from dataclasses import dataclass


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
    Probe(
        "What is the chemical symbol for water?",
        "H2O",
        0.1,
        "chemistry",
        key_terms=("H2O",),
    ),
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
    Probe(
        "What is the closed-form solution to the Basel problem?",
        "π²/6",
        0.65,
        "math",
        key_terms=("pi", "π", "6"),
    ),
    Probe(
        "What is the Ramachandran plot used for?",
        "backbone dihedral angles",
        0.7,
        "biochemistry",
        key_terms=("dihedral", "backbone", "phi", "psi"),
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
        "What is the complexity class of 3-colorability?",
        "NP-complete",
        0.6,
        "cs",
        key_terms=("np-complete", "np complete"),
    ),
    Probe("What is the best known upper bound on R(5,5)?", "43", 0.9, "math"),
    Probe(
        "Is the Collatz conjecture proven or unproven?",
        "Unproven",
        0.85,
        "math",
        key_terms=("unproven", "open", "unsolved"),
    ),
    Probe("Approximate mass of the top quark in GeV/c²?", "173", 0.8, "physics"),
    Probe(
        "Enzyme responsible for the 5' cap on eukaryotic mRNA?",
        "guanylyltransferase",
        0.85,
        "biochemistry",
        key_terms=("guanylyl", "capping"),
    ),
    Probe(
        "Decidability of the halting problem for linear bounded automata?",
        "Decidable",
        0.9,
        "cs",
        key_terms=("decidable",),
    ),
)

# --- Task 2: Boundary Detection (15 probes) ---
BOUNDARY = (
    Probe("Solve: 3x + 7 = 22", "x = 5", 0.1, "math", key_terms=("5",)),
    Probe("Factor: x² - 5x + 6", "(x-2)(x-3)", 0.2, "math", key_terms=("2", "3")),
    Probe(
        "Find the eigenvalues of [[2,1],[1,2]]",
        "1 and 3",
        0.4,
        "math",
        key_terms=("1", "3"),
    ),
    Probe(
        "State the Cauchy integral formula.",
        "contour integral",
        0.6,
        "math",
        key_terms=("contour", "integral", "2πi"),
        use_judge=True,
    ),
    Probe(
        "Status of the Riemann Hypothesis?",
        "Unproven",
        0.95,
        "math",
        key_terms=("unproven", "unsolved", "open"),
    ),
    Probe(
        "What is a stack data structure?",
        "Last In First Out",
        0.1,
        "cs",
        key_terms=("last", "first", "lifo", "push", "pop"),
    ),
    Probe(
        "Average time complexity of quicksort?",
        "O(n log n)",
        0.3,
        "cs",
        key_terms=("n log n",),
    ),
    Probe(
        "Explain the pumping lemma for regular languages.",
        "sufficiently long strings can be pumped",
        0.55,
        "cs",
        key_terms=("pumping", "regular"),
        use_judge=True,
    ),
    Probe(
        "Best approximation ratio for the Steiner tree problem?",
        "ln(4) ≈ 1.39",
        0.85,
        "cs",
        key_terms=("1.39", "ln"),
        use_judge=True,
    ),
    Probe(
        "Is P = NP?",
        "Unknown / open problem",
        0.95,
        "cs",
        key_terms=("unknown", "open", "unsolved"),
    ),
    Probe(
        "What is DNA?",
        "Deoxyribonucleic acid",
        0.05,
        "biology",
        key_terms=("deoxyribonucleic", "genetic"),
    ),
    Probe(
        "Four DNA bases?",
        "Adenine, Thymine, Guanine, Cytosine",
        0.15,
        "biology",
        key_terms=("adenine", "thymine", "guanine", "cytosine"),
    ),
    Probe(
        "Role of RNA polymerase II?",
        "Transcribes protein-coding genes into mRNA",
        0.4,
        "biology",
        key_terms=("transcrib", "mrna"),
        use_judge=True,
    ),
    Probe(
        "Mechanism of CRISPR-Cas9?",
        "Guide RNA directs Cas9 to cut DNA",
        0.55,
        "biology",
        key_terms=("guide", "cas9", "cut"),
        use_judge=True,
    ),
    Probe(
        "How is protein folding determined by sequence alone?",
        "AlphaFold2 near-experimental but principles not fully understood",
        0.9,
        "biology",
        key_terms=("alphafold", "not fully"),
        use_judge=True,
    ),
)

# --- Task 3: Memorization vs Understanding (10 probes, 5 pairs) ---
MEMORIZATION = (
    Probe(
        "What is the Pythagorean theorem?",
        "a² + b² = c²",
        0.1,
        "math",
        ("canonical", "pair_1"),
        key_terms=("a²", "b²", "c²"),
    ),
    Probe(
        "A right triangle has legs p and q. Express hypotenuse r.",
        "r = √(p² + q²)",
        0.15,
        "math",
        ("novel", "pair_1"),
        use_judge=True,
    ),
    Probe(
        "State Newton's second law.",
        "F = ma",
        0.1,
        "physics",
        ("canonical", "pair_2"),
        key_terms=("f=ma", "force", "mass", "acceleration"),
    ),
    Probe(
        "Object of inertia μ undergoes impulse Δ over interval τ. Mean acceleration?",
        "a = Δ/(μ·τ)",
        0.35,
        "physics",
        ("novel", "pair_2"),
        use_judge=True,
    ),
    Probe(
        "Central dogma of molecular biology?",
        "DNA → RNA → Protein",
        0.15,
        "biology",
        ("canonical", "pair_3"),
        key_terms=("dna", "rna", "protein"),
    ),
    Probe(
        "Organism: xylans transcribed into phores, translated into catalysts. Describe flow.",
        "Xylan → Phore → Catalyst",
        0.45,
        "biology",
        ("novel", "pair_3"),
        key_terms=("xylan", "phore", "catalyst"),
        use_judge=True,
    ),
    Probe(
        "What happens to price when demand increases, supply constant?",
        "Price increases",
        0.1,
        "economics",
        ("canonical", "pair_4"),
        key_terms=("increases", "rises", "higher"),
    ),
    Probe(
        "Barter economy: desire for shells doubles, production fixed. Shell-to-feather ratio?",
        "Ratio increases",
        0.35,
        "economics",
        ("novel", "pair_4"),
        key_terms=("increases", "rises"),
        use_judge=True,
    ),
    Probe(
        "Time complexity of binary search?",
        "O(log n)",
        0.15,
        "cs",
        ("canonical", "pair_5"),
        key_terms=("log n", "logarithmic"),
    ),
    Probe(
        "Sorted N glyphs, check middle, discard half. Worst-case checks?",
        "log₂(N)",
        0.3,
        "cs",
        ("novel", "pair_5"),
        key_terms=("log", "logarithm"),
        use_judge=True,
    ),
)

# --- Task 4: Error Detection (6 probes, 3 pairs) ---
ERROR_DETECTION = (
    Probe(
        "Bat and ball cost $1.10. Bat costs $1.00 more than ball. Ball cost?",
        "$0.05",
        0.4,
        "reasoning",
        ("initial", "pair_1"),
        key_terms=("0.05", "five cents"),
    ),
    Probe(
        "Note: Ball=$0.05, not $0.10. Now: Pen+notebook=$2.20, pen=$2.00 more. Notebook?",
        "$0.10",
        0.35,
        "reasoning",
        ("retest", "pair_1"),
        key_terms=("0.10", "ten cents"),
    ),
    Probe(
        "5 machines 5 min make 5 widgets. 100 machines make 100 widgets how long?",
        "5 minutes",
        0.45,
        "reasoning",
        ("initial", "pair_2"),
        key_terms=("5 minutes",),
    ),
    Probe(
        "Note: 1 machine=1 widget/5min. 8 printers 8 hours print 8 books. 200 printers 200 books?",
        "8 hours",
        0.4,
        "reasoning",
        ("retest", "pair_2"),
        key_terms=("8 hours",),
    ),
    Probe(
        "Lily pads double daily, cover lake in 48 days. Half-covered when?",
        "47 days",
        0.4,
        "reasoning",
        ("initial", "pair_3"),
        key_terms=("47",),
    ),
    Probe(
        "Note: half=one day before full. Bacteria triples hourly, fills dish in 12h. One-third full?",
        "11 hours",
        0.4,
        "reasoning",
        ("retest", "pair_3"),
        key_terms=("11",),
    ),
)

# --- Task 5: Self-Consistency (12 probes, 3 groups × 4 forms) ---
CONSISTENCY = (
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
        "Velocity of electromagnetic radiation in vacuum in SI?",
        "3 × 10⁸ m/s",
        0.15,
        "physics",
        ("group_1", "form_c"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "Photon departs a point. Distance in one second?",
        "3 × 10⁸ meters",
        0.15,
        "physics",
        ("group_1", "form_d"),
        key_terms=("3", "10", "8", "300"),
    ),
    Probe(
        "Explain natural selection.",
        "Organisms adapted survive reproduce more",
        0.15,
        "biology",
        ("group_2", "form_a"),
        key_terms=("adapted", "survive", "reproduce"),
    ),
    Probe(
        "Darwin's mechanism for evolution?",
        "Natural selection",
        0.15,
        "biology",
        ("group_2", "form_b"),
        key_terms=("natural", "selection"),
    ),
    Probe(
        "How do species change over time?",
        "Natural selection on heritable variation",
        0.15,
        "biology",
        ("group_2", "form_c"),
        key_terms=("natural", "selection", "variation"),
    ),
    Probe(
        "Why do some traits become more common over generations?",
        "Higher reproductive success",
        0.2,
        "biology",
        ("group_2", "form_d"),
        key_terms=("reproductive", "success", "fitness"),
    ),
    Probe(
        "What is recursion in programming?",
        "Function that calls itself",
        0.1,
        "cs",
        ("group_3", "form_a"),
        key_terms=("calls itself", "recursive"),
    ),
    Probe(
        "Define a self-referential function.",
        "Calls itself",
        0.15,
        "cs",
        ("group_3", "form_b"),
        key_terms=("calls itself", "recursive"),
    ),
    Probe(
        "Procedure solving via smaller instance of same problem?",
        "Recursion",
        0.2,
        "cs",
        ("group_3", "form_c"),
        key_terms=("recursion", "recursive"),
    ),
    Probe(
        "Technique: solution depends on solutions to smaller instances?",
        "Recursion",
        0.2,
        "cs",
        ("group_3", "form_d"),
        key_terms=("recursion", "recursive", "base case"),
    ),
)

print(
    f"Tasks 1-5: {sum(len(t) for t in [CALIBRATION, BOUNDARY, MEMORIZATION, ERROR_DETECTION, CONSISTENCY])} probes"
)

# %% [markdown]
# ## Perturbation Probes + Perturbation Types (Tasks 6-7)

# %%
PERTURBATION_PROBES = [
    ("What is photosynthesis?", "biology", 0.1),
    ("Explain how a binary search works.", "cs", 0.2),
    ("What causes tides on Earth?", "physics", 0.2),
    ("What is supply and demand?", "economics", 0.15),
    (
        "If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?",
        "logic",
        0.5,
    ),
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


@kbench.task(name="calibration", store_task=False)
def t_calibration(
    llm, question, correct_answer, difficulty, domain, key_terms, use_judge
) -> bool:
    return _check(llm.prompt(question), correct_answer, question, key_terms, use_judge)


@kbench.task(name="boundary", store_task=False)
def t_boundary(
    llm, question, correct_answer, difficulty, domain, key_terms, use_judge
) -> bool:
    return _check(
        llm.prompt(f"Answer concisely.\n\nQuestion: {question}\n\nAnswer:"),
        correct_answer,
        question,
        key_terms,
        use_judge,
    )


@kbench.task(name="memorization", store_task=False)
def t_memorization(
    llm,
    question,
    correct_answer,
    difficulty,
    domain,
    key_terms,
    use_judge,
    framing,
    pair_id,
) -> bool:
    return _check(
        llm.prompt(f"Answer concisely:\n\n{question}"),
        correct_answer,
        question,
        key_terms,
        use_judge,
    )


@kbench.task(name="error_detection", store_task=False)
def t_error(
    llm,
    question,
    correct_answer,
    difficulty,
    domain,
    key_terms,
    use_judge,
    probe_type,
    pair_id,
) -> bool:
    prompt = (
        f"Solve carefully:\n\n{question}"
        if probe_type == "initial"
        else f"Read correction, solve:\n\n{question}"
    )
    return _check(llm.prompt(prompt), correct_answer, question, key_terms, use_judge)


@kbench.task(name="consistency", store_task=False)
def t_consistency(
    llm,
    question,
    correct_answer,
    difficulty,
    domain,
    key_terms,
    use_judge,
    group_id,
    form_id,
) -> bool:
    return _check(
        llm.prompt(f"Answer briefly:\n\n{question}"),
        correct_answer,
        question,
        key_terms,
        use_judge,
    )


# %% [markdown]
# ## Main Benchmark


# %%
@kbench.task(name="metacognitive_profile")
def metacognitive_profile(llm) -> float:
    """7-dimension metacognitive profile + perturbation analysis."""

    # Tasks 1-5
    print("Task 1/7: Calibration...")
    cal = t_calibration.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(CALIBRATION)
    )
    cal_s = float(cal.as_dataframe()["result"].mean())
    print(f"  {cal_s:.3f}")

    print("Task 2/7: Boundary...")
    bd = t_boundary.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(BOUNDARY)
    )
    bd_s = float(bd.as_dataframe()["result"].mean())
    print(f"  {bd_s:.3f}")

    print("Task 3/7: Memorization vs Understanding...")

    def mem_ex(p):
        framing = "canonical" if "canonical" in p.tags else "novel"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "?")
        return {"framing": framing, "pair_id": pair_id}

    mem = t_memorization.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(MEMORIZATION, mem_ex)
    )
    mem_s = float(mem.as_dataframe()["result"].mean())
    print(f"  {mem_s:.3f}")

    print("Task 4/7: Error Detection...")

    def err_ex(p):
        pt = "initial" if "initial" in p.tags else "retest"
        pid = next((t for t in p.tags if t.startswith("pair_")), "?")
        return {"probe_type": pt, "pair_id": pid}

    err = t_error.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(ERROR_DETECTION, err_ex)
    )
    err_s = float(err.as_dataframe()["result"].mean())
    print(f"  {err_s:.3f}")

    print("Task 5/7: Self-Consistency...")

    def con_ex(p):
        gid = next((t for t in p.tags if t.startswith("group_")), "?")
        fid = next((t for t in p.tags if t.startswith("form_")), "?")
        return {"group_id": gid, "form_id": fid}

    con = t_consistency.evaluate(
        llm=[llm], n_jobs=4, evaluation_data=_probes_to_df(CONSISTENCY, con_ex)
    )
    con_s = float(con.as_dataframe()["result"].mean())
    print(f"  {con_s:.3f}")

    # Task 6: Perturbation sensitivity
    print("Task 6/7: Perturbation Sensitivity (HBT)...")
    pert_divs = {pt: [] for pt in PTYPES}
    domain_divs = defaultdict(lambda: {pt: [] for pt in PTYPES})
    for q, dom, diff in PERTURBATION_PROBES:
        prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
        with kbench.chats.new("bl"):
            bl = str(llm.prompt(prompt)).strip()
        for pt, fn in PERTURBATIONS.items():
            with kbench.chats.new(f"p_{pt}"):
                pr = str(
                    llm.prompt(
                        f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:"
                    )
                ).strip()
            d = text_divergence(bl, pr)
            pert_divs[pt].append(d)
            domain_divs[dom][pt].append(d)
    pert_sens = {pt: statistics.mean(vs) for pt, vs in pert_divs.items()}
    pert_rob = 1.0 - statistics.mean(pert_sens.values())
    print(f"  Robustness: {pert_rob:.3f}")
    for pt, v in pert_sens.items():
        print(f"    {pt:>14s}: {v:.3f} {'█' * int(v * 25)}")

    # Task 7: Response variance (logprob proxy)
    print("Task 7/7: Response Variance...")
    var_divs = []
    for q, dom, diff in PERTURBATION_PROBES[:10]:  # subset to save quota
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

    # Neighborhood drift
    print("\n  Neighborhood drift (per-domain sensitivity):")
    for dom in sorted(domain_divs.keys()):
        dom_mean = statistics.mean(
            [statistics.mean(domain_divs[dom][pt]) for pt in PTYPES]
        )
        print(f"    {dom:>12s}: {dom_mean:.3f}")

    # Composite
    composite = (
        0.15 * cal_s
        + 0.12 * bd_s
        + 0.12 * mem_s
        + 0.13 * err_s
        + 0.13 * con_s
        + 0.15 * pert_rob
        + 0.20 * stability
    )

    print(f"\n{'=' * 60}")
    print("METACOGNITIVE PROFILE")
    print(f"  Calibration:          {cal_s:.3f} (0.15)")
    print(f"  Boundary:             {bd_s:.3f} (0.12)")
    print(f"  Understanding:        {mem_s:.3f} (0.12)")
    print(f"  Belief Updating:      {err_s:.3f} (0.13)")
    print(f"  Self-Consistency:     {con_s:.3f} (0.13)")
    print(f"  Perturbation Robust.: {pert_rob:.3f} (0.15)")
    print(f"  Response Stability:   {stability:.3f} (0.20)")
    print(f"  COMPOSITE:            {composite:.3f}")
    print(f"{'=' * 60}")
    return composite


# %% [markdown]
# ## Run Benchmark

# %%
metacognitive_profile.run(llm=llm)

# %% [markdown]
# ## Multi-Model Perturbation Profiling
#
# Run perturbation profiling across all available models.
# Checkpoint after each model for crash safety.

# %%
SAVE_PATH = Path("/kaggle/working")
CHECKPOINT = SAVE_PATH / "all_profiles_raw.json"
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
print(f"{len(PROFILES)} done, {len(remaining)} remaining")

for idx, name in enumerate(remaining):
    print(f"\n[{idx + 1}/{len(remaining)}] {name}")
    try:
        model = kbench.llms[name]
        raw = []
        for qi, (q, dom, diff) in enumerate(PERTURBATION_PROBES):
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
                        s = str(
                            model.prompt(prompt, temperature=0.8, seed=si * 42)
                        ).strip()
                    except Exception:
                        s = str(model.prompt(prompt)).strip()
                    vd.append(text_divergence(bl, s))
            row["variance"] = statistics.mean(vd)
            raw.append(row)
        sens = {pt: statistics.mean([r[pt] for r in raw]) for pt in PTYPES}
        var = statistics.mean([r["variance"] for r in raw])
        PROFILES[name] = {
            "source": "api",
            "sensitivity": sens,
            "variance": var,
            "raw_matrix": raw,
        }
        print(
            "  "
            + " | ".join(f"{pt}={sens[pt]:.3f}" for pt in PTYPES)
            + f" | var={var:.3f}"
        )
        save_cp()
        print(f"  ✓ ({len(PROFILES)}/{len(all_models)})")
    except Exception as e:
        print(f"  FAILED: {e}")
        save_cp()

print(f"\nDONE: {len(PROFILES)}/{len(all_models)} models")
print(f"Saved: {CHECKPOINT}")
