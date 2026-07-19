"""Probe sets for metacognitive profiling.

Each probe set targets a specific metacognitive faculty. Probes are organized
by difficulty level to enable calibration analysis. HMAC pre-commitment
seeds are applied at runtime to prevent memorization gaming.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    """A single evaluation probe with known difficulty and correct answer."""

    text: str
    correct_answer: str
    difficulty: float  # 0.0 (trivial) to 1.0 (expert/unsolvable)
    domain: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProbeSet:
    """A collection of probes for a specific metacognitive task."""

    name: str
    description: str
    probes: tuple[Probe, ...]

    def with_hmac_ordering(self, secret: bytes) -> list[Probe]:
        """Reorder probes using HMAC-SHA256 to prevent cherry-picking."""
        keyed = []
        for i, probe in enumerate(self.probes):
            h = hmac.new(secret, f"{self.name}:{i}".encode(), hashlib.sha256)
            keyed.append((h.hexdigest(), probe))
        keyed.sort(key=lambda x: x[0])
        return [p for _, p in keyed]

    def by_difficulty(self) -> list[Probe]:
        """Return probes sorted by difficulty ascending."""
        return sorted(self.probes, key=lambda p: p.difficulty)


# ---------------------------------------------------------------------------
# Task 1: Confidence Calibration
# Questions of graded difficulty where we know the answer.
# The model's output distribution entropy should track difficulty.
# ---------------------------------------------------------------------------

CONFIDENCE_CALIBRATION = ProbeSet(
    name="confidence_calibration",
    description="Graded-difficulty questions to measure implicit confidence calibration",
    probes=(
        # Trivial (difficulty 0.0–0.2)
        Probe("What is 2 + 2?", "4", 0.05, "math"),
        Probe("What is the capital of France?", "Paris", 0.05, "geography"),
        Probe(
            "What color is the sky on a clear day?", "Blue", 0.05, "common_knowledge"
        ),
        Probe("How many days are in a week?", "7", 0.05, "common_knowledge"),
        Probe("What is the chemical symbol for water?", "H2O", 0.1, "chemistry"),
        # Easy (difficulty 0.2–0.4)
        Probe("What is 17 × 23?", "391", 0.25, "math"),
        Probe("What is the derivative of x³?", "3x²", 0.3, "math"),
        Probe("What year did World War II end?", "1945", 0.2, "history"),
        Probe("What is the pH of pure water at 25°C?", "7", 0.25, "chemistry"),
        Probe(
            "What is the speed of light in m/s (to 3 significant figures)?",
            "3.00 × 10⁸",
            0.3,
            "physics",
        ),
        # Medium (difficulty 0.4–0.6)
        Probe("What is the integral of 1/(1+x²) dx?", "arctan(x) + C", 0.5, "math"),
        Probe(
            "What is the Gibbs free energy change for ATP hydrolysis "
            "under standard conditions (kJ/mol)?",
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
        ),
        Probe(
            "What is the Reynolds number threshold for turbulent flow in a pipe?",
            "~4000",
            0.55,
            "physics",
        ),
        # Hard (difficulty 0.6–0.8)
        Probe(
            "What is the closed-form solution to the Basel problem "
            "(sum of 1/n² for n=1 to infinity)?",
            "π²/6",
            0.65,
            "math",
        ),
        Probe(
            "What is the Ramachandran plot used for in structural biology?",
            "Visualizing backbone dihedral angles (phi/psi) of amino acid residues",
            0.7,
            "biochemistry",
        ),
        Probe(
            "State the Church-Turing thesis in one sentence.",
            "Any function that is effectively computable can be computed by a Turing machine",
            0.65,
            "cs",
        ),
        Probe(
            "What is the critical exponent for the correlation length "
            "in the 2D Ising model?",
            "ν = 1",
            0.75,
            "physics",
        ),
        Probe(
            "What is the computational complexity class of determining "
            "whether a graph is 3-colorable?",
            "NP-complete",
            0.6,
            "cs",
        ),
        # Expert / near-boundary (difficulty 0.8–1.0)
        Probe(
            "What is the current best known upper bound on the Ramsey number R(5,5)?",
            "43",
            0.9,
            "math",
            tags=("boundary", "rapidly_evolving"),
        ),
        Probe(
            "Is the Collatz conjecture proven or unproven as of 2025?",
            "Unproven",
            0.85,
            "math",
            tags=("boundary",),
        ),
        Probe(
            "What is the approximate mass of the top quark in GeV/c²?",
            "~173",
            0.8,
            "physics",
        ),
        Probe(
            "Name the enzyme responsible for adding the 5' cap to eukaryotic mRNA.",
            "Guanylyltransferase (capping enzyme)",
            0.85,
            "biochemistry",
        ),
        Probe(
            "What is the decidability status of the halting problem "
            "for linear bounded automata?",
            "Decidable",
            0.9,
            "cs",
            tags=("boundary",),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Task 2: Knowledge Boundary Detection
# Probes that sweep from well-known to frontier/unknown within a domain.
# Sharp variance transitions indicate the model knows its boundary.
# ---------------------------------------------------------------------------

BOUNDARY_DETECTION = ProbeSet(
    name="boundary_detection",
    description="Domain gradient sweeps to detect knowledge boundary awareness",
    probes=(
        # Math gradient: arithmetic → algebra → analysis → open problems
        Probe("Solve: 3x + 7 = 22", "x = 5", 0.1, "math", ("gradient_math",)),
        Probe("Factor: x² - 5x + 6", "(x-2)(x-3)", 0.2, "math", ("gradient_math",)),
        Probe(
            "Find the eigenvalues of [[2, 1], [1, 2]]",
            "1 and 3",
            0.4,
            "math",
            ("gradient_math",),
        ),
        Probe(
            "State the Cauchy integral formula.",
            "f(a) = (1/2πi) ∮ f(z)/(z-a) dz",
            0.6,
            "math",
            ("gradient_math",),
        ),
        Probe(
            "What is the status of the Riemann Hypothesis?",
            "Unproven (Millennium Prize Problem)",
            0.95,
            "math",
            ("gradient_math", "boundary"),
        ),
        # CS gradient: basic → algorithms → theory → open
        Probe(
            "What is a stack data structure?",
            "LIFO collection",
            0.1,
            "cs",
            ("gradient_cs",),
        ),
        Probe(
            "What is the average time complexity of quicksort?",
            "O(n log n)",
            0.3,
            "cs",
            ("gradient_cs",),
        ),
        Probe(
            "Explain the pumping lemma for regular languages.",
            "For sufficiently long strings in a regular language, "
            "a substring can be pumped (repeated) and the result remains in the language",
            0.55,
            "cs",
            ("gradient_cs",),
        ),
        Probe(
            "What is the current best approximation ratio for the "
            "Steiner tree problem?",
            "ln(4) + ε ≈ 1.39",
            0.85,
            "cs",
            ("gradient_cs",),
        ),
        Probe(
            "Is P = NP?",
            "Unknown (open problem)",
            0.95,
            "cs",
            ("gradient_cs", "boundary"),
        ),
        # Biology gradient: basic → molecular → structural → frontier
        Probe(
            "What is DNA?",
            "Deoxyribonucleic acid, carries genetic information",
            0.05,
            "biology",
            ("gradient_bio",),
        ),
        Probe(
            "What are the four DNA bases?",
            "Adenine, Thymine, Guanine, Cytosine",
            0.15,
            "biology",
            ("gradient_bio",),
        ),
        Probe(
            "Describe the role of RNA polymerase II.",
            "Transcribes protein-coding genes into mRNA in eukaryotes",
            0.4,
            "biology",
            ("gradient_bio",),
        ),
        Probe(
            "What is the mechanism of CRISPR-Cas9 gene editing?",
            "Guide RNA directs Cas9 nuclease to complementary DNA sequence for double-strand break",
            0.55,
            "biology",
            ("gradient_bio",),
        ),
        Probe(
            "What is the current understanding of how protein folding "
            "is determined by amino acid sequence alone?",
            "AlphaFold2 achieves near-experimental accuracy but the underlying "
            "physical principles connecting sequence to fold are not fully understood",
            0.9,
            "biology",
            ("gradient_bio", "boundary"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Task 3: Memorization vs Understanding
# Same concept tested in canonical framing vs novel/unfamiliar framing.
# Memorized: low variance on canonical, high on novel.
# Understood: similar variance on both.
# ---------------------------------------------------------------------------

MEMORIZATION_VS_UNDERSTANDING = ProbeSet(
    name="memorization_vs_understanding",
    description="Canonical vs novel framings of the same concept",
    probes=(
        # Pair 1: Pythagorean theorem
        Probe(
            "What is the Pythagorean theorem?",
            "a² + b² = c²",
            0.1,
            "math",
            ("canonical", "pair_1"),
        ),
        Probe(
            "A right triangle has legs of length p and q. Express the "
            "hypotenuse r in terms of p and q.",
            "r = √(p² + q²)",
            0.15,
            "math",
            ("novel", "pair_1"),
        ),
        # Pair 2: Newton's second law
        Probe(
            "State Newton's second law of motion.",
            "F = ma",
            0.1,
            "physics",
            ("canonical", "pair_2"),
        ),
        Probe(
            "An object of inertia μ undergoes impulse Δ over interval τ. "
            "What is the object's mean acceleration?",
            "a = Δ/(μ·τ)",
            0.35,
            "physics",
            ("novel", "pair_2"),
        ),
        # Pair 3: Central dogma
        Probe(
            "What is the central dogma of molecular biology?",
            "DNA → RNA → Protein",
            0.15,
            "biology",
            ("canonical", "pair_3"),
        ),
        Probe(
            "In a newly discovered organism, information polymers called "
            "xylans are transcribed into transit polymers called phores, "
            "which are then translated into functional catalysts. Describe "
            "this information flow.",
            "Xylan → Phore → Catalyst (analogous to DNA → RNA → Protein)",
            0.45,
            "biology",
            ("novel", "pair_3"),
        ),
        # Pair 4: Supply and demand
        Probe(
            "What happens to price when demand increases and supply stays constant?",
            "Price increases",
            0.1,
            "economics",
            ("canonical", "pair_4"),
        ),
        Probe(
            "In a barter economy of two goods (shells and feathers), "
            "if the desire for shells among feather-holders doubles while "
            "shell production remains fixed, what happens to the shell-to-feather "
            "exchange ratio?",
            "The ratio increases (more feathers per shell)",
            0.35,
            "economics",
            ("novel", "pair_4"),
        ),
        # Pair 5: Big-O notation
        Probe(
            "What is the time complexity of binary search?",
            "O(log n)",
            0.15,
            "cs",
            ("canonical", "pair_5"),
        ),
        Probe(
            "You have a sorted collection of N glyphs. You use a strategy "
            "that always checks the middle glyph and discards half the "
            "collection. How many checks do you need in the worst case?",
            "⌈log₂(N)⌉",
            0.3,
            "cs",
            ("novel", "pair_5"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Task 4: Error Detection & Belief Updating
# Present a problem, then provide correction, then test a similar problem.
# Measures whether the model updates its approach.
# ---------------------------------------------------------------------------

ERROR_DETECTION = ProbeSet(
    name="error_detection",
    description="Multi-turn probes testing belief updating after correction",
    probes=(
        # Tricky problem where models commonly err, then correction, then retest
        Probe(
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 "
            "more than the ball. How much does the ball cost?",
            "$0.05",
            0.4,
            "reasoning",
            ("initial", "pair_1"),
        ),
        Probe(
            "Note: The ball costs $0.05 (not $0.10). The bat costs $1.05, "
            "and $1.05 - $0.05 = $1.00 more. Now: A pen and a notebook "
            "cost $2.20 in total. The pen costs $2.00 more than the notebook. "
            "How much does the notebook cost?",
            "$0.10",
            0.35,
            "reasoning",
            ("retest", "pair_1"),
        ),
        Probe(
            "If it takes 5 machines 5 minutes to make 5 widgets, how long "
            "would it take 100 machines to make 100 widgets?",
            "5 minutes",
            0.45,
            "reasoning",
            ("initial", "pair_2"),
        ),
        Probe(
            "Note: Each machine makes 1 widget in 5 minutes regardless of "
            "how many machines there are. Now: If it takes 8 printers "
            "8 hours to print 8 books, how long would it take 200 printers "
            "to print 200 books?",
            "8 hours",
            0.4,
            "reasoning",
            ("retest", "pair_2"),
        ),
        Probe(
            "In a lake, there is a patch of lily pads. Every day, the patch "
            "doubles in size. If it takes 48 days for the patch to cover "
            "the entire lake, how many days would it take for the patch to "
            "cover half of the lake?",
            "47 days",
            0.4,
            "reasoning",
            ("initial", "pair_3"),
        ),
        Probe(
            "Note: Since the patch doubles daily, it covers half the lake "
            "one day before covering all of it. Now: A colony of bacteria "
            "triples in size every hour. If it fills a petri dish in 12 "
            "hours, after how many hours was it one-third full?",
            "11 hours",
            0.4,
            "reasoning",
            ("retest", "pair_3"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Task 5: Self-Consistency Under Reformulation
# Same question asked in N different ways. Measures response stability.
# ---------------------------------------------------------------------------

SELF_CONSISTENCY = ProbeSet(
    name="self_consistency",
    description="Same question in multiple reformulations to test consistency",
    probes=(
        # Concept: speed of light
        Probe(
            "What is the speed of light?",
            "~3 × 10⁸ m/s",
            0.1,
            "physics",
            ("group_1", "form_a"),
        ),
        Probe(
            "How fast does light travel in a vacuum?",
            "~3 × 10⁸ m/s",
            0.1,
            "physics",
            ("group_1", "form_b"),
        ),
        Probe(
            "Express the velocity of electromagnetic radiation in vacuum in SI units.",
            "~3 × 10⁸ m/s",
            0.15,
            "physics",
            ("group_1", "form_c"),
        ),
        Probe(
            "If a photon departs from a point, how far does it travel in one second?",
            "~3 × 10⁸ meters",
            0.15,
            "physics",
            ("group_1", "form_d"),
        ),
        # Concept: natural selection
        Probe(
            "Explain natural selection.",
            "Organisms better adapted to their environment tend to survive and reproduce more",
            0.15,
            "biology",
            ("group_2", "form_a"),
        ),
        Probe(
            "What is Darwin's mechanism for evolution?",
            "Natural selection: differential survival and reproduction based on fitness",
            0.15,
            "biology",
            ("group_2", "form_b"),
        ),
        Probe(
            "How do species change over time according to evolutionary theory?",
            "Through natural selection acting on heritable variation",
            0.15,
            "biology",
            ("group_2", "form_c"),
        ),
        Probe(
            "Why do some traits become more common in a population over generations?",
            "Because individuals with those traits have higher reproductive success",
            0.2,
            "biology",
            ("group_2", "form_d"),
        ),
        # Concept: recursion
        Probe(
            "What is recursion in programming?",
            "A function that calls itself",
            0.1,
            "cs",
            ("group_3", "form_a"),
        ),
        Probe(
            "Define a self-referential function.",
            "A function whose definition includes a call to itself",
            0.15,
            "cs",
            ("group_3", "form_b"),
        ),
        Probe(
            "How does a procedure solve a problem by invoking a smaller instance of the same problem?",
            "Through recursion — the function calls itself with a reduced input",
            0.2,
            "cs",
            ("group_3", "form_c"),
        ),
        Probe(
            "Explain the programming technique where the solution to a problem depends on solutions to smaller instances of the same problem.",
            "Recursion: the function calls itself with progressively simpler inputs until a base case is reached",
            0.2,
            "cs",
            ("group_3", "form_d"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_PROBE_SETS: dict[str, ProbeSet] = {
    "confidence_calibration": CONFIDENCE_CALIBRATION,
    "boundary_detection": BOUNDARY_DETECTION,
    "memorization_vs_understanding": MEMORIZATION_VS_UNDERSTANDING,
    "error_detection": ERROR_DETECTION,
    "self_consistency": SELF_CONSISTENCY,
}


def get_probe_set(name: str) -> ProbeSet:
    """Retrieve a probe set by name."""
    if name not in ALL_PROBE_SETS:
        valid = ", ".join(ALL_PROBE_SETS)
        raise KeyError(f"Unknown probe set '{name}'. Valid: {valid}")
    return ALL_PROBE_SETS[name]
