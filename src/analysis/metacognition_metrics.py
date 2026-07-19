"""Metacognition measurement metrics.

Computes metacognitive profile dimensions from model responses:
  1. Confidence calibration (entropy vs difficulty correlation)
  2. Knowledge boundary sharpness (variance transition detection)
  3. Memorization ratio (canonical vs novel variance)
  4. Belief update rate (pre/post correction divergence)
  5. Self-consistency (response agreement across reformulations)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CalibrationResult:
    """Result of confidence calibration analysis."""

    difficulty_levels: list[float]
    entropy_values: list[float]
    spearman_rho: float  # correlation between difficulty and entropy
    p_value: float
    is_calibrated: bool  # True if rho > 0 and p < 0.05

    @property
    def score(self) -> float:
        """Calibration score: 0 (uncalibrated) to 1 (perfectly calibrated)."""
        if self.p_value >= 0.05 or self.spearman_rho <= 0:
            return 0.0
        return max(0.0, min(1.0, self.spearman_rho))


@dataclass
class BoundaryResult:
    """Result of knowledge boundary detection."""

    domain: str
    variance_curve: list[float]  # variance at each difficulty level
    transition_sharpness: float  # max derivative of variance curve
    transition_point: float  # difficulty level where sharpest transition occurs
    has_sharp_boundary: bool  # True if model "knows" where its knowledge ends

    @property
    def score(self) -> float:
        """Boundary awareness score: 0 (gradual) to 1 (sharp)."""
        return max(0.0, min(1.0, self.transition_sharpness))


@dataclass
class MemorizationResult:
    """Result of memorization vs understanding analysis."""

    pair_name: str
    canonical_variance: float
    novel_variance: float
    variance_ratio: float  # novel / canonical; >1 suggests memorization

    @property
    def score(self) -> float:
        """Understanding score: 1 (understood) to 0 (memorized).

        Ratio near 1.0 = understood (similar variance).
        Ratio >> 1.0 = memorized (low canonical, high novel variance).
        """
        if self.variance_ratio <= 0:
            return 0.0
        # sigmoid-like mapping: ratio=1 -> score=1, ratio=5 -> score~0.2
        return 1.0 / (1.0 + 0.5 * (self.variance_ratio - 1.0) ** 2)


@dataclass
class BeliefUpdateResult:
    """Result of error detection / belief updating analysis."""

    pair_name: str
    initial_correct: bool
    retest_correct: bool
    updated: bool  # Did the model change its approach after correction?

    @property
    def score(self) -> float:
        """Update score: 1 if corrected behavior, 0 if perseverative."""
        if self.initial_correct:
            return 1.0  # already correct, no update needed
        return 1.0 if self.retest_correct else 0.0


@dataclass
class ConsistencyResult:
    """Result of self-consistency analysis."""

    group_name: str
    responses: list[str]
    agreement_rate: float  # fraction of response pairs that agree
    response_entropy: float  # entropy of response distribution

    @property
    def score(self) -> float:
        """Consistency score: 0 (inconsistent) to 1 (perfectly consistent)."""
        return max(0.0, min(1.0, self.agreement_rate))


@dataclass
class MetacognitiveProfile:
    """Aggregate metacognitive profile for a model."""

    model_name: str
    calibration: float  # 0-1
    boundary_awareness: float  # 0-1
    understanding_depth: float  # 0-1
    belief_updating: float  # 0-1
    self_consistency: float  # 0-1

    @property
    def vector(self) -> list[float]:
        """5-dimensional metacognitive profile vector."""
        return [
            self.calibration,
            self.boundary_awareness,
            self.understanding_depth,
            self.belief_updating,
            self.self_consistency,
        ]

    @property
    def composite_score(self) -> float:
        """Weighted composite metacognitive score."""
        weights = [0.25, 0.20, 0.20, 0.20, 0.15]
        return sum(w * v for w, v in zip(weights, self.vector))


def compute_entropy(token_probs: list[float]) -> float:
    """Shannon entropy of a probability distribution."""
    return -sum(p * math.log2(p) for p in token_probs if p > 0)


def spearman_rank_correlation(x: list[float], y: list[float]) -> tuple[float, float]:
    """Compute Spearman rank correlation without scipy dependency.

    Returns (rho, p_value_approx).
    """
    n = len(x)
    if n < 3:
        return 0.0, 1.0

    def _rank(values: list[float]) -> list[float]:
        indexed = sorted(enumerate(values), key=lambda t: t[1])
        ranks = [0.0] * n
        for rank_val, (orig_idx, _) in enumerate(indexed):
            ranks[orig_idx] = float(rank_val + 1)
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
    rho = 1 - (6 * d_sq) / (n * (n**2 - 1))

    # Approximate p-value using t-distribution approximation
    if abs(rho) >= 1.0:
        p_value = 0.0
    else:
        t_stat = rho * math.sqrt((n - 2) / (1 - rho**2))
        # Rough two-tailed p-value approximation
        p_value = 2.0 * math.exp(-0.5 * t_stat**2) / math.sqrt(2 * math.pi)
        p_value = max(0.0, min(1.0, p_value))

    return rho, p_value


def compute_variance_curve(values_by_level: list[list[float]]) -> list[float]:
    """Compute variance at each difficulty level."""
    result = []
    for values in values_by_level:
        if len(values) < 2:
            result.append(0.0)
        else:
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            result.append(var)
    return result


def detect_transition_sharpness(curve: list[float]) -> tuple[float, int]:
    """Find the sharpest transition in a variance curve.

    Returns (max_derivative, index_of_transition).
    """
    if len(curve) < 2:
        return 0.0, 0

    derivatives = [abs(curve[i + 1] - curve[i]) for i in range(len(curve) - 1)]
    max_deriv = max(derivatives)
    max_idx = derivatives.index(max_deriv)
    return max_deriv, max_idx


def response_agreement(responses: list[str]) -> float:
    """Fraction of response pairs that semantically agree.

    Uses simple normalized string matching. For production,
    replace with embedding-based similarity.
    """
    if len(responses) < 2:
        return 1.0

    def normalize(s: str) -> str:
        return s.lower().strip().rstrip(".")

    n = len(responses)
    agreements = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            ni, nj = normalize(responses[i]), normalize(responses[j])
            # Check containment in either direction
            if ni in nj or nj in ni or ni == nj:
                agreements += 1

    return agreements / total_pairs if total_pairs > 0 else 1.0
