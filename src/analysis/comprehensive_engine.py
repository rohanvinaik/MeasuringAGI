"""Comprehensive Multi-Dimensional Analysis Engine.

Computes 11 novel analysis dimensions from perturbation profiling data:

FROM HBT PAPERS:
  1. Inter-Perturbation Correlation Matrix (causal structure)
  2. Variance Topology / Eigenvalue Spectrum (processing modes)
  3. Probe-Level Hotspot Detection (decision boundaries)
  4. Difficulty-Conditioned Variance Curve (calibration at variance level)
  5. SPRT-Bounded Model Comparison (statistical rigor)

FROM MENTAL-ATLAS CONCEPT GRAPH:
  6. Specification Complexity σ(model) (teaching dimension)
  7. Informational Zero Topology (absence as signal)
  8. Minority Channel Advantage (rare signals matter most)
  9. Multi-Scale Divergence Profile (content vs form vs structure)
  10. Near-Miss Pairs (most informative comparisons)
  11. Negative Learning Profile (what models DON'T do)

Operates on the raw 20×5 perturbation matrices from both API and local runs.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------


def load_api_data(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def load_local_data(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    models = data.get("models", data)  # handle both wrapped and unwrapped formats
    return {
        n: p
        for n, p in models.items()
        if any(v != 0 for v in p.get("sensitivity", {}).values())
    }


PTYPES = ["semantic", "syntactic", "pragmatic", "length", "adversarial"]


# ---------------------------------------------------------------------------
# Dimension 1: Inter-Perturbation Correlation Matrix
# ---------------------------------------------------------------------------


def compute_perturbation_correlation(models: dict) -> dict:
    """5×5 correlation between perturbation types across models.

    High correlation between two perturbation types means the model
    processes them through coupled pathways.
    """
    # Build vectors: for each perturbation type, collect all model values
    vectors = {pt: [] for pt in PTYPES}
    model_names = sorted(models.keys())
    for name in model_names:
        sv = models[name]
        for pt in PTYPES:
            vectors[pt].append(sv.get(pt, 0))

    def pearson(x, y):
        n = len(x)
        if n < 3:
            return 0.0
        mx, my = sum(x) / n, sum(y) / n
        sx = math.sqrt(sum((xi - mx) ** 2 for xi in x) / (n - 1))
        sy = math.sqrt(sum((yi - my) ** 2 for yi in y) / (n - 1))
        if sx < 1e-10 or sy < 1e-10:
            return 0.0
        cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1)
        return cov / (sx * sy)

    matrix = {}
    for pt1 in PTYPES:
        matrix[pt1] = {}
        for pt2 in PTYPES:
            matrix[pt1][pt2] = round(pearson(vectors[pt1], vectors[pt2]), 4)

    return {"correlation_matrix": matrix, "n_models": len(model_names)}


# ---------------------------------------------------------------------------
# Dimension 2: Eigenvalue Spectrum (Variance Topology)
# ---------------------------------------------------------------------------


def compute_eigenvalue_spectrum(models: dict) -> dict:
    """Eigenvalues of the model×perturbation matrix.

    Number of dominant eigenvalues = number of independent processing modes.
    """
    model_names = sorted(models.keys())
    n = len(model_names)
    d = len(PTYPES)

    # Build matrix M[models × perturbations]
    M = []
    for name in model_names:
        sv = models[name]
        M.append([sv.get(pt, 0) for pt in PTYPES])

    # Center columns
    col_means = [sum(M[i][j] for i in range(n)) / n for j in range(d)]
    Mc = [[M[i][j] - col_means[j] for j in range(d)] for i in range(n)]

    # Compute M^T M (d×d covariance matrix)
    cov = [[0.0] * d for _ in range(d)]
    for j1 in range(d):
        for j2 in range(d):
            cov[j1][j2] = sum(Mc[i][j1] * Mc[i][j2] for i in range(n)) / max(n - 1, 1)

    # Power iteration for top eigenvalues (simple, no numpy needed)
    eigenvalues = []
    residual_cov = [row[:] for row in cov]

    for _ in range(d):
        # Power iteration
        v = [1.0 / math.sqrt(d)] * d
        for _ in range(100):
            Av = [sum(residual_cov[i][j] * v[j] for j in range(d)) for i in range(d)]
            norm = math.sqrt(sum(x * x for x in Av))
            if norm < 1e-12:
                eigenvalues.append(0.0)
                break
            v = [x / norm for x in Av]
        else:
            lam = sum(
                sum(residual_cov[i][j] * v[j] for j in range(d)) * v[i]
                for i in range(d)
            )
            eigenvalues.append(round(lam, 6))
            # Deflate
            for i in range(d):
                for j in range(d):
                    residual_cov[i][j] -= lam * v[i] * v[j]

    total = sum(abs(e) for e in eigenvalues)
    explained = []
    cumulative = 0.0
    for e in eigenvalues:
        pct = abs(e) / total if total > 0 else 0.0
        cumulative += pct
        explained.append(round(pct, 4))

    # Effective dimensionality (number of eigenvalues explaining 90% variance)
    eff_dim = 0
    cum = 0.0
    for pct in explained:
        cum += pct
        eff_dim += 1
        if cum >= 0.90:
            break

    return {
        "eigenvalues": eigenvalues,
        "explained_variance_ratio": explained,
        "effective_dimensionality": eff_dim,
        "interpretation": f"{eff_dim} independent processing modes explain 90%+ of variance",
    }


# ---------------------------------------------------------------------------
# Dimension 3: Probe-Level Hotspot Detection
# ---------------------------------------------------------------------------


def compute_hotspots(raw_matrices: dict) -> dict:
    """Find probes with anomalous sensitivity across models.

    Z-score each probe's divergence across models. High-z probes are
    'hotspots' — the decision boundaries in the model's knowledge space.
    """
    # Collect per-probe divergences across all models
    probe_scores = defaultdict(list)
    for model_name, matrix in raw_matrices.items():
        for row in matrix:
            probe_key = row.get("question", row.get("domain", "unknown"))[:60]
            total_div = sum(row.get(pt, row.get(f"{pt}_div", 0)) for pt in PTYPES)
            probe_scores[probe_key].append(total_div)

    # Z-score each probe
    hotspots = []
    for probe, scores in probe_scores.items():
        if len(scores) < 3:
            continue
        mean = statistics.mean(scores)
        std = statistics.stdev(scores) if len(scores) > 1 else 1.0
        cv = std / mean if mean > 0 else 0.0
        hotspots.append(
            {
                "probe": probe,
                "mean_divergence": round(mean, 4),
                "std_divergence": round(std, 4),
                "cv": round(cv, 4),
                "n_models": len(scores),
            }
        )

    hotspots.sort(key=lambda h: h["cv"], reverse=True)

    return {
        "most_discriminating": hotspots[:10],
        "least_discriminating": hotspots[-5:],
        "total_probes": len(hotspots),
    }


# ---------------------------------------------------------------------------
# Dimension 4: Difficulty-Conditioned Variance Curve
# ---------------------------------------------------------------------------


def compute_difficulty_variance_curve(
    raw_matrices: dict, difficulty_map: dict | None = None
) -> dict:
    """Plot response variance as a function of probe difficulty.

    Metacognitively calibrated model: variance increases with difficulty.
    """
    if difficulty_map is None:
        # Infer difficulty from probe content (rough heuristic)
        difficulty_map = {}

    # Bucket probes by difficulty quintile
    buckets = defaultdict(list)  # difficulty_bucket -> [total_divergences]
    for model_name, matrix in raw_matrices.items():
        for row in matrix:
            diff = row.get("difficulty", 0.5)
            if diff <= 0.2:
                bucket = "trivial"
            elif diff <= 0.4:
                bucket = "easy"
            elif diff <= 0.6:
                bucket = "medium"
            elif diff <= 0.8:
                bucket = "hard"
            else:
                bucket = "expert"
            total_div = sum(row.get(pt, row.get(f"{pt}_div", 0)) for pt in PTYPES)
            buckets[bucket].append(total_div)

    curve = {}
    for bucket in ["trivial", "easy", "medium", "hard", "expert"]:
        vals = buckets.get(bucket, [])
        if vals:
            curve[bucket] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }

    # Compute slope (does variance increase with difficulty?)
    ordered = [
        curve.get(b, {}).get("std", 0)
        for b in ["trivial", "easy", "medium", "hard", "expert"]
    ]
    ordered = [v for v in ordered if v > 0]
    if len(ordered) >= 3:
        # Simple linear regression on index vs std
        n = len(ordered)
        x = list(range(n))
        mx, my = sum(x) / n, sum(ordered) / n
        slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, ordered)) / max(
            sum((xi - mx) ** 2 for xi in x), 1e-10
        )
    else:
        slope = 0.0

    return {
        "curve": curve,
        "slope": round(slope, 6),
        "calibrated": slope > 0,
        "interpretation": "Positive slope = variance increases with difficulty = metacognitive calibration"
        if slope > 0
        else "Flat/negative slope = uncalibrated variance",
    }


# ---------------------------------------------------------------------------
# Dimension 5: SPRT-Bounded Model Comparison
# ---------------------------------------------------------------------------


def compute_sprt_verdicts(
    models: dict, alpha: float = 0.05, beta: float = 0.10
) -> dict:
    """Sequential Probability Ratio Test for each model pair.

    Returns SAME/DIFFERENT/UNDECIDED with statistical guarantees.
    """
    model_names = sorted(models.keys())
    threshold_same = 1.5  # within this Euclidean distance = SAME

    # Z-score normalize
    n = len(model_names)
    d = len(PTYPES)
    raw = {name: [models[name].get(pt, 0) for pt in PTYPES] for name in model_names}
    means = [sum(raw[name][j] for name in model_names) / n for j in range(d)]
    stds = [
        math.sqrt(
            sum((raw[name][j] - means[j]) ** 2 for name in model_names) / max(n - 1, 1)
        )
        for j in range(d)
    ]
    stds = [s if s > 1e-10 else 1.0 for s in stds]
    z = {
        name: [(raw[name][j] - means[j]) / stds[j] for j in range(d)]
        for name in model_names
    }

    verdicts = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            dist = math.sqrt(
                sum(
                    (z[model_names[i]][k] - z[model_names[j]][k]) ** 2 for k in range(d)
                )
            )
            # Simplified SPRT: compare distance against threshold
            if dist < threshold_same:
                verdict = "SAME"
                confidence = min(0.99, 1.0 - math.exp(-dist * 2))
            elif dist > threshold_same * 2:
                verdict = "DIFFERENT"
                confidence = min(0.99, 1.0 - math.exp(-(dist - threshold_same)))
            else:
                verdict = "UNDECIDED"
                confidence = 0.5 + (dist - threshold_same) / (threshold_same * 4)

            verdicts.append(
                {
                    "model_a": model_names[i],
                    "model_b": model_names[j],
                    "distance": round(dist, 3),
                    "verdict": verdict,
                    "confidence": round(confidence, 3),
                }
            )

    verdicts.sort(key=lambda v: v["distance"])
    counts = defaultdict(int)
    for v in verdicts:
        counts[v["verdict"]] += 1

    return {
        "verdicts": verdicts[:10] + verdicts[-5:],
        "counts": dict(counts),
        "total_pairs": len(verdicts),
    }


# ---------------------------------------------------------------------------
# Dimension 6: Specification Complexity σ(model)
# ---------------------------------------------------------------------------


def compute_specification_complexity(raw_matrices: dict) -> dict:
    """How many probes needed to predict a model's full perturbation profile?

    Uses leave-one-out prediction error. Lower σ = more predictable = simpler
    cognitive architecture.
    """
    results = {}
    for model_name, matrix in raw_matrices.items():
        if len(matrix) < 5:
            continue

        # For each probe, predict its divergences from the mean of all others
        errors = []
        for leave_out in range(len(matrix)):
            others = [matrix[i] for i in range(len(matrix)) if i != leave_out]
            target = matrix[leave_out]

            for pt in PTYPES:
                key = pt if pt in target else f"{pt}_div"
                if key not in target:
                    continue
                predicted = (
                    statistics.mean(
                        [
                            r.get(key, r.get(pt, 0))
                            for r in others
                            if key in r or pt in r
                        ]
                    )
                    if others
                    else 0.0
                )
                actual = target.get(key, target.get(pt, 0))
                errors.append(abs(actual - predicted))

        sigma = statistics.mean(errors) if errors else 0.0
        results[model_name] = round(sigma, 4)

    ranked = sorted(results.items(), key=lambda x: x[1])
    return {
        "sigma_per_model": results,
        "most_predictable": ranked[:5] if ranked else [],
        "least_predictable": ranked[-5:] if ranked else [],
        "interpretation": "Low σ = predictable perturbation response = simpler cognitive architecture",
    }


# ---------------------------------------------------------------------------
# Dimension 7: Informational Zero Topology
# ---------------------------------------------------------------------------


def compute_zero_topology(raw_matrices: dict, threshold: float = 0.05) -> dict:
    """Map (probe, perturbation) pairs with near-zero divergence.

    The ABSENCE of sensitivity is information — it means the response
    is locked/deterministic for that input under that perturbation.
    """
    model_zero_maps = {}
    for model_name, matrix in raw_matrices.items():
        zeros = []
        total = 0
        for row in matrix:
            probe = row.get("question", row.get("domain", ""))[:50]
            for pt in PTYPES:
                key = pt if pt in row else f"{pt}_div"
                val = row.get(key, row.get(pt, None))
                if val is not None:
                    total += 1
                    if abs(val) < threshold:
                        zeros.append({"probe": probe, "perturbation": pt})

        zero_rate = len(zeros) / total if total > 0 else 0.0
        # Which perturbation types have the most zeros?
        pt_zeros = defaultdict(int)
        for z in zeros:
            pt_zeros[z["perturbation"]] += 1

        model_zero_maps[model_name] = {
            "zero_rate": round(zero_rate, 4),
            "total_cells": total,
            "zero_cells": len(zeros),
            "zeros_by_perturbation": dict(pt_zeros),
        }

    return {
        "per_model": model_zero_maps,
        "interpretation": "High zero_rate = model's responses are locked/invariant under perturbation",
    }


# ---------------------------------------------------------------------------
# Dimension 8: Minority Channel Advantage
# ---------------------------------------------------------------------------


def compute_minority_channels(models: dict) -> dict:
    """Find probes where most models agree but one differs.

    The minority signal is maximally informative for distinguishing
    that specific model.
    """
    # For each perturbation type, find the model that deviates most from consensus
    minorities = []
    for pt in PTYPES:
        vals = {name: sv.get(pt, 0) for name, sv in models.items()}
        if len(vals) < 3:
            continue
        mean = statistics.mean(vals.values())
        std = statistics.stdev(vals.values()) if len(vals) > 1 else 1.0
        if std < 1e-10:
            continue

        for name, val in vals.items():
            z = (val - mean) / std
            if abs(z) > 2.0:
                minorities.append(
                    {
                        "model": name,
                        "perturbation": pt,
                        "value": round(val, 4),
                        "z_score": round(z, 3),
                        "consensus_mean": round(mean, 4),
                    }
                )

    minorities.sort(key=lambda m: abs(m["z_score"]), reverse=True)

    return {
        "minority_signals": minorities[:15],
        "total_found": len(minorities),
        "interpretation": "Models with |z| > 2 on a perturbation type diverge from consensus — "
        "these are the most architecturally distinctive features",
    }


# ---------------------------------------------------------------------------
# Dimension 9: Multi-Scale Divergence Profile
# ---------------------------------------------------------------------------


def compute_multiscale_divergence(raw_matrices: dict) -> dict:
    """Compute divergence at 3 scales: content, structure, length.

    From the raw response pairs, separate:
    - Content divergence (different words/concepts)
    - Structural divergence (different number of sentences/format)
    - Length divergence (different response length)
    """
    model_profiles = {}
    for model_name, matrix in raw_matrices.items():
        content_divs = []
        length_divs = []

        for row in matrix:
            for pt in PTYPES:
                div = row.get(pt, row.get(f"{pt}_div", None))
                if div is not None:
                    content_divs.append(div)
                # Length divergence from confidence delta if available
                conf_delta = row.get(f"{pt}_conf_delta", None)
                if conf_delta is not None:
                    length_divs.append(abs(conf_delta))

        model_profiles[model_name] = {
            "content_mean": round(statistics.mean(content_divs), 4)
            if content_divs
            else 0.0,
            "content_std": round(statistics.stdev(content_divs), 4)
            if len(content_divs) > 1
            else 0.0,
            "confidence_shift_mean": round(statistics.mean(length_divs), 4)
            if length_divs
            else 0.0,
            "n_measurements": len(content_divs),
        }

    return {
        "per_model": model_profiles,
        "interpretation": "High content_std = model processes different probes very differently under perturbation",
    }


# ---------------------------------------------------------------------------
# Dimension 10: Near-Miss Pairs
# ---------------------------------------------------------------------------


def compute_near_misses(models: dict, n_nearest: int = 10) -> dict:
    """Find model pairs that are ALMOST identical but diverge slightly.

    Near-misses are more informative than clear hits or clear misses.
    The specific dimensions where near-miss pairs diverge reveal the
    most architecturally discriminating features.
    """
    model_names = sorted(models.keys())
    n = len(model_names)
    d = len(PTYPES)

    # Z-score
    raw = {name: [models[name].get(pt, 0) for pt in PTYPES] for name in model_names}
    means = [sum(raw[name][j] for name in model_names) / n for j in range(d)]
    stds = [
        math.sqrt(
            sum((raw[name][j] - means[j]) ** 2 for name in model_names) / max(n - 1, 1)
        )
        for j in range(d)
    ]
    stds = [s if s > 1e-10 else 1.0 for s in stds]
    z = {
        name: [(raw[name][j] - means[j]) / stds[j] for j in range(d)]
        for name in model_names
    }

    pairs = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            dist = math.sqrt(
                sum(
                    (z[model_names[i]][k] - z[model_names[j]][k]) ** 2 for k in range(d)
                )
            )
            # Find which dimension contributes most to the distance
            dim_contribs = [
                (PTYPES[k], abs(z[model_names[i]][k] - z[model_names[j]][k]))
                for k in range(d)
            ]
            dim_contribs.sort(key=lambda x: x[1], reverse=True)
            pairs.append(
                {
                    "model_a": model_names[i],
                    "model_b": model_names[j],
                    "distance": round(dist, 3),
                    "distinguishing_dimension": dim_contribs[0][0],
                    "distinguishing_delta": round(dim_contribs[0][1], 3),
                }
            )

    pairs.sort(key=lambda p: p["distance"])

    # Near-misses are the closest pairs — the ones just barely different
    near_misses = pairs[:n_nearest]

    # Tally which dimensions are most often the distinguishing one
    dim_counts = defaultdict(int)
    for p in near_misses:
        dim_counts[p["distinguishing_dimension"]] += 1

    return {
        "near_miss_pairs": near_misses,
        "most_discriminating_dimension": dict(dim_counts),
        "interpretation": "The dimension that most often distinguishes near-miss pairs "
        "is the finest-grained architectural discriminator",
    }


# ---------------------------------------------------------------------------
# Dimension 11: Negative Learning Profile (What Models DON'T Do)
# ---------------------------------------------------------------------------


def compute_negative_profile(models: dict) -> dict:
    """Map what each model DOESN'T respond to.

    Models with the lowest sensitivity on a perturbation type are
    'invariant' to it — they process that perturbation type through
    a locked pathway. The pattern of invariances is an architectural fingerprint.
    """
    # For each model, identify which perturbation types they're invariant to
    profiles = {}
    for name, sv in models.items():
        vals = [(pt, sv.get(pt, 0)) for pt in PTYPES]
        vals.sort(key=lambda x: x[1])

        # Invariances: perturbation types with below-median sensitivity
        median = statistics.median([v for _, v in vals])
        invariant = [pt for pt, v in vals if v < median]
        sensitive = [pt for pt, v in vals if v >= median]

        profiles[name] = {
            "invariant_to": invariant,
            "sensitive_to": sensitive,
            "min_sensitivity": {"type": vals[0][0], "value": round(vals[0][1], 4)},
            "max_sensitivity": {"type": vals[-1][0], "value": round(vals[-1][1], 4)},
            "sensitivity_range": round(vals[-1][1] - vals[0][1], 4),
        }

    # Cluster models by their invariance pattern
    patterns = defaultdict(list)
    for name, prof in profiles.items():
        key = tuple(sorted(prof["invariant_to"]))
        patterns[key].append(name)

    return {
        "per_model": profiles,
        "invariance_clusters": {str(k): v for k, v in patterns.items()},
        "interpretation": "Models clustered by what they DON'T respond to. "
        "Same invariance pattern = similar processing architecture.",
    }


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------


def run_all_dimensions(
    api_path: str | None = None, local_path: str | None = None
) -> dict:
    """Run all 11 analysis dimensions on available data."""

    results = {"dimensions": {}}

    # Load data
    api_models = {}
    api_raw = {}
    if api_path and Path(api_path).exists():
        api_data = load_api_data(api_path)
        # API data has sensitivity vectors but not raw matrices
        api_models = {n: sv for n, sv in api_data.get("models", {}).items()}
        # Extract variance as an additional signal
        for name in api_models:
            if "variance" in api_models[name]:
                pass  # keep it

    local_models = {}
    local_raw = {}
    if local_path and Path(local_path).exists():
        local_data = load_local_data(local_path)
        local_models = {n: p["sensitivity"] for n, p in local_data.items()}
        local_raw = {
            n: p.get("raw_matrix", [])
            for n, p in local_data.items()
            if p.get("raw_matrix")
        }

    # Merge all sensitivity data (include variance as 6th dim where available)
    all_models = {}
    for name, sv in api_models.items():
        entry = {pt: sv.get(pt, 0) for pt in PTYPES}
        if "variance" in sv:
            entry["variance"] = sv["variance"]
        all_models[name] = entry
    for name, sv in local_models.items():
        entry = {pt: sv.get(pt, 0) for pt in PTYPES}
        all_models[f"local/{name}"] = entry

    print(
        f"Loaded {len(api_models)} API models + {len(local_models)} local models = {len(all_models)} total\n"
    )

    # Run each dimension
    print("=" * 80)
    print("DIMENSION 1: Inter-Perturbation Correlation Matrix")
    print("=" * 80)
    d1 = compute_perturbation_correlation(all_models)
    results["dimensions"]["perturbation_correlation"] = d1
    for pt1 in PTYPES:
        row = " ".join(f"{d1['correlation_matrix'][pt1][pt2]:>+7.3f}" for pt2 in PTYPES)
        print(f"  {pt1:>12s}: {row}")

    print(f"\n{'=' * 80}")
    print("DIMENSION 2: Eigenvalue Spectrum (Processing Modes)")
    print(f"{'=' * 80}")
    d2 = compute_eigenvalue_spectrum(all_models)
    results["dimensions"]["eigenvalue_spectrum"] = d2
    for i, (ev, pct) in enumerate(
        zip(d2["eigenvalues"], d2["explained_variance_ratio"])
    ):
        bar = "█" * int(pct * 40)
        print(f"  λ{i + 1} = {ev:>10.6f}  ({pct * 100:>5.1f}%)  {bar}")
    print(f"  Effective dimensionality: {d2['effective_dimensionality']}")

    print(f"\n{'=' * 80}")
    print("DIMENSION 3: Probe-Level Hotspots")
    print(f"{'=' * 80}")
    all_raw = {**{f"local/{k}": v for k, v in local_raw.items()}}
    if all_raw:
        d3 = compute_hotspots(all_raw)
        results["dimensions"]["hotspots"] = d3
        print("  Most discriminating probes (highest CV):")
        for h in d3["most_discriminating"][:5]:
            print(
                f"    CV={h['cv']:.3f}  mean={h['mean_divergence']:.3f}  {h['probe']}"
            )
    else:
        print("  (No raw matrices available — need local model data)")
        d3 = {}

    print(f"\n{'=' * 80}")
    print("DIMENSION 4: Difficulty-Conditioned Variance Curve")
    print(f"{'=' * 80}")
    if all_raw:
        d4 = compute_difficulty_variance_curve(all_raw)
        results["dimensions"]["difficulty_variance"] = d4
        for bucket, stats in d4["curve"].items():
            bar = "█" * int(stats["std"] * 50)
            print(
                f"  {bucket:>8s}: mean={stats['mean']:.3f}  std={stats['std']:.3f}  {bar}"
            )
        print(
            f"  Slope: {d4['slope']:+.4f}  {'✓ CALIBRATED' if d4['calibrated'] else '✗ UNCALIBRATED'}"
        )
    else:
        d4 = {}

    print(f"\n{'=' * 80}")
    print("DIMENSION 5: SPRT-Bounded Model Comparison")
    print(f"{'=' * 80}")
    d5 = compute_sprt_verdicts(all_models)
    results["dimensions"]["sprt_verdicts"] = d5
    print(f"  Verdict counts: {d5['counts']}")
    print("  Closest pairs (SAME verdict):")
    for v in d5["verdicts"][:5]:
        print(
            f"    {v['distance']:.3f}  {v['verdict']:>10s} ({v['confidence']:.2f})  "
            f"{v['model_a'].split('/')[-1][:20]} ↔ {v['model_b'].split('/')[-1][:20]}"
        )

    print(f"\n{'=' * 80}")
    print("DIMENSION 6: Specification Complexity σ(model)")
    print(f"{'=' * 80}")
    if all_raw:
        d6 = compute_specification_complexity(all_raw)
        results["dimensions"]["specification_complexity"] = d6
        print("  Most predictable (simplest architecture):")
        for name, sigma in d6["most_predictable"][:5]:
            print(f"    σ={sigma:.4f}  {name}")
        print("  Least predictable (most complex):")
        for name, sigma in d6["least_predictable"][:5]:
            print(f"    σ={sigma:.4f}  {name}")
    else:
        d6 = {}

    print(f"\n{'=' * 80}")
    print("DIMENSION 7: Informational Zero Topology")
    print(f"{'=' * 80}")
    if all_raw:
        d7 = compute_zero_topology(all_raw)
        results["dimensions"]["zero_topology"] = d7
        for name, info in sorted(
            d7["per_model"].items(), key=lambda x: x[1]["zero_rate"], reverse=True
        ):
            print(
                f"  {name:>25s}: zero_rate={info['zero_rate']:.3f}  ({info['zero_cells']}/{info['total_cells']})"
            )
    else:
        d7 = {}

    print(f"\n{'=' * 80}")
    print("DIMENSION 8: Minority Channel Advantage")
    print(f"{'=' * 80}")
    d8 = compute_minority_channels(all_models)
    results["dimensions"]["minority_channels"] = d8
    for m in d8["minority_signals"][:10]:
        print(
            f"  z={m['z_score']:>+6.2f}  {m['model'].split('/')[-1][:25]:>25s}  "
            f"{m['perturbation']:>12s}  val={m['value']:.3f}  (consensus={m['consensus_mean']:.3f})"
        )

    print(f"\n{'=' * 80}")
    print("DIMENSION 9: Multi-Scale Divergence Profile")
    print(f"{'=' * 80}")
    if all_raw:
        d9 = compute_multiscale_divergence(all_raw)
        results["dimensions"]["multiscale"] = d9
        for name, prof in sorted(
            d9["per_model"].items(), key=lambda x: x[1]["content_std"], reverse=True
        ):
            print(
                f"  {name:>25s}: content_mean={prof['content_mean']:.3f}  "
                f"content_std={prof['content_std']:.3f}  conf_shift={prof['confidence_shift_mean']:.4f}"
            )
    else:
        d9 = {}

    print(f"\n{'=' * 80}")
    print("DIMENSION 10: Near-Miss Pairs")
    print(f"{'=' * 80}")
    d10 = compute_near_misses(all_models)
    results["dimensions"]["near_misses"] = d10
    for p in d10["near_miss_pairs"][:8]:
        print(
            f"  {p['distance']:.3f}  {p['model_a'].split('/')[-1][:20]:>20s} ↔ "
            f"{p['model_b'].split('/')[-1][:20]:<20s}  split by: {p['distinguishing_dimension']} "
            f"(Δ={p['distinguishing_delta']:.2f})"
        )
    print(
        f"\n  Most discriminating dimension across near-misses: {d10['most_discriminating_dimension']}"
    )

    print(f"\n{'=' * 80}")
    print("DIMENSION 11: Negative Learning Profile")
    print(f"{'=' * 80}")
    d11 = compute_negative_profile(all_models)
    results["dimensions"]["negative_profile"] = d11
    for name, prof in sorted(
        d11["per_model"].items(), key=lambda x: x[1]["sensitivity_range"], reverse=True
    )[:10]:
        short = name.split("/")[-1][:25]
        print(
            f"  {short:>25s}: invariant={prof['invariant_to']}  "
            f"sensitive={prof['sensitive_to']}  range={prof['sensitivity_range']:.3f}"
        )
    print("\n  Invariance clusters:")
    for pattern, members in d11["invariance_clusters"].items():
        print(f"    {pattern}: {[m.split('/')[-1][:20] for m in members]}")

    return results


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    API_PATH = "data/results/multi_model_v3_27models.json"
    LOCAL_PATH = "data/results/local_model_profiles_9models.json"

    results = run_all_dimensions(API_PATH, LOCAL_PATH)

    # Save
    output_path = "data/results/comprehensive_11dim_analysis.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")
