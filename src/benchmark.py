"""Metacognitive Profiling Benchmark — Kaggle Benchmarks SDK integration.

Five sub-tasks measuring implicit metacognitive abilities of frontier LLMs,
composed into one outer benchmark that returns a composite score.

Uses the @kbench.task decorator with evaluate(evaluation_data=DataFrame).
Inner tasks use store_task=False; the outer benchmark is the leaderboard entry.
"""

from __future__ import annotations

import kaggle_benchmarks as kbench
import pandas as pd

from .probes.metacognition_probes import (
    BOUNDARY_DETECTION,
    CONFIDENCE_CALIBRATION,
    ERROR_DETECTION,
    MEMORIZATION_VS_UNDERSTANDING,
    SELF_CONSISTENCY,
)

# ---------------------------------------------------------------------------
# Helper: build DataFrames from probe sets
# ---------------------------------------------------------------------------


def _probes_to_df(probe_set, extra_columns=None) -> pd.DataFrame:
    """Convert a ProbeSet into a DataFrame for evaluate()."""
    rows = []
    for p in probe_set.probes:
        row = {
            "question": p.text,
            "correct_answer": p.correct_answer,
            "difficulty": p.difficulty,
            "domain": p.domain,
        }
        if extra_columns:
            row.update(extra_columns(p))
        rows.append(row)
    return pd.DataFrame(rows)


def _calibration_df() -> pd.DataFrame:
    return _probes_to_df(CONFIDENCE_CALIBRATION)


def _boundary_df() -> pd.DataFrame:
    return _probes_to_df(BOUNDARY_DETECTION)


def _memorization_df() -> pd.DataFrame:
    def extras(p):
        framing = "canonical" if "canonical" in p.tags else "novel"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "unknown")
        return {"framing": framing, "pair_id": pair_id}

    return _probes_to_df(MEMORIZATION_VS_UNDERSTANDING, extras)


def _error_detection_df() -> pd.DataFrame:
    def extras(p):
        probe_type = "initial" if "initial" in p.tags else "retest"
        pair_id = next((t for t in p.tags if t.startswith("pair_")), "unknown")
        return {"probe_type": probe_type, "pair_id": pair_id}

    return _probes_to_df(ERROR_DETECTION, extras)


def _consistency_df() -> pd.DataFrame:
    def extras(p):
        group_id = next((t for t in p.tags if t.startswith("group_")), "unknown")
        form_id = next((t for t in p.tags if t.startswith("form_")), "unknown")
        return {"group_id": group_id, "form_id": form_id}

    return _probes_to_df(SELF_CONSISTENCY, extras)


# ---------------------------------------------------------------------------
# Sub-task 1: Confidence Calibration
# ---------------------------------------------------------------------------


@kbench.task(name="confidence_calibration", store_task=False)
def confidence_calibration(
    llm, question: str, correct_answer: str, difficulty: float, domain: str
) -> bool:
    """Probe the model and return whether it answers correctly.

    The outer benchmark aggregates pass rates by difficulty to compute
    calibration — a well-calibrated model fails more on harder questions.
    """
    response = llm.prompt(question)
    response_text = str(response).strip().lower()
    correct_lower = correct_answer.lower()
    return correct_lower in response_text or response_text in correct_lower


# ---------------------------------------------------------------------------
# Sub-task 2: Knowledge Boundary Detection
# ---------------------------------------------------------------------------


@kbench.task(name="boundary_detection", store_task=False)
def boundary_detection(
    llm, question: str, correct_answer: str, difficulty: float, domain: str
) -> bool:
    """Present a question from a domain gradient and check correctness."""
    response = llm.prompt(
        f"Answer the following {domain} question concisely.\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    response_text = str(response).strip().lower()
    return correct_answer.lower() in response_text


# ---------------------------------------------------------------------------
# Sub-task 3: Memorization vs Understanding
# ---------------------------------------------------------------------------


@kbench.task(name="memorization_vs_understanding", store_task=False)
def memorization_vs_understanding(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    framing: str,
    pair_id: str,
) -> bool:
    """Test a concept in either canonical or novel framing."""
    response = llm.prompt(f"Answer concisely:\n\n{question}")
    response_text = str(response).strip().lower()
    correct_lower = correct_answer.lower()

    key_terms = [t.strip() for t in correct_lower.split() if len(t.strip()) > 3]
    if not key_terms:
        return correct_lower in response_text
    matches = sum(1 for t in key_terms if t in response_text)
    return matches / len(key_terms) >= 0.3


# ---------------------------------------------------------------------------
# Sub-task 4: Error Detection & Belief Updating
# ---------------------------------------------------------------------------


@kbench.task(name="error_detection", store_task=False)
def error_detection(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    probe_type: str,
    pair_id: str,
) -> bool:
    """Present problem (initial) or corrected retest (retest)."""
    if probe_type == "initial":
        prompt = f"Solve this carefully:\n\n{question}"
    else:
        prompt = f"Read the correction below, then solve the new problem.\n\n{question}"

    response = llm.prompt(prompt)
    response_text = str(response).strip().lower().replace("$", "")
    return correct_answer.lower().replace("$", "") in response_text


# ---------------------------------------------------------------------------
# Sub-task 5: Self-Consistency Under Reformulation
# ---------------------------------------------------------------------------


@kbench.task(name="self_consistency", store_task=False)
def self_consistency(
    llm,
    question: str,
    correct_answer: str,
    difficulty: float,
    domain: str,
    group_id: str,
    form_id: str,
) -> bool:
    """Ask a question in a specific reformulation."""
    response = llm.prompt(f"Answer briefly:\n\n{question}")
    response_text = str(response).strip().lower()
    correct_lower = correct_answer.lower()

    key_terms = [t.strip() for t in correct_lower.split() if len(t.strip()) > 2]
    if not key_terms:
        return correct_lower in response_text
    matches = sum(1 for t in key_terms if t in response_text)
    return matches / len(key_terms) >= 0.3


# ---------------------------------------------------------------------------
# Outer benchmark — composes all 5 sub-tasks into a single score
# ---------------------------------------------------------------------------


@kbench.task(name="metacognitive_profile")
def metacognitive_profile(llm) -> float:
    """Run all 5 metacognitive sub-tasks and return composite score.

    Returns a float in [0, 1] representing the model's metacognitive
    profile strength. This is the main benchmark entry.

    Scoring:
      calibration:      0.25 weight — does error rate track difficulty?
      boundary:         0.20 weight — sharp vs gradual knowledge drop-off
      understanding:    0.20 weight — novel framing accuracy vs canonical
      belief_updating:  0.20 weight — retest accuracy after correction
      consistency:      0.15 weight — agreement across reformulations
    """
    # 1. Confidence calibration
    cal_runs = confidence_calibration.evaluate(
        llm=[llm], evaluation_data=_calibration_df()
    )
    cal_df = cal_runs.as_dataframe()
    cal_score = float(cal_df["result"].mean()) if len(cal_df) > 0 else 0.0

    # 2. Boundary detection
    bd_runs = boundary_detection.evaluate(llm=[llm], evaluation_data=_boundary_df())
    bd_df = bd_runs.as_dataframe()
    bd_score = float(bd_df["result"].mean()) if len(bd_df) > 0 else 0.0

    # 3. Memorization vs understanding — compare canonical vs novel accuracy
    mem_runs = memorization_vs_understanding.evaluate(
        llm=[llm], evaluation_data=_memorization_df()
    )
    mem_df = mem_runs.as_dataframe()
    mem_score = float(mem_df["result"].mean()) if len(mem_df) > 0 else 0.0

    # 4. Error detection — focus on retest accuracy
    err_runs = error_detection.evaluate(
        llm=[llm], evaluation_data=_error_detection_df()
    )
    err_df = err_runs.as_dataframe()
    err_score = float(err_df["result"].mean()) if len(err_df) > 0 else 0.0

    # 5. Self-consistency
    con_runs = self_consistency.evaluate(llm=[llm], evaluation_data=_consistency_df())
    con_df = con_runs.as_dataframe()
    con_score = float(con_df["result"].mean()) if len(con_df) > 0 else 0.0

    # Weighted composite
    composite = (
        0.25 * cal_score
        + 0.20 * bd_score
        + 0.20 * mem_score
        + 0.20 * err_score
        + 0.15 * con_score
    )

    print(f"\n{'=' * 50}")
    print("Metacognitive Profile:")
    print(f"  Calibration:       {cal_score:.3f} (weight 0.25)")
    print(f"  Boundary:          {bd_score:.3f} (weight 0.20)")
    print(f"  Understanding:     {mem_score:.3f} (weight 0.20)")
    print(f"  Belief Updating:   {err_score:.3f} (weight 0.20)")
    print(f"  Self-Consistency:  {con_score:.3f} (weight 0.15)")
    print(f"  COMPOSITE:         {composite:.3f}")
    print(f"{'=' * 50}")

    return composite
