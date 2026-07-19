"""Fig 1 (hero): GPT-OSS 20B vs 120B per-dim decomposition, with a
Gemma 3-12b vs 3-27b foil underneath.

The foil is the argument. Same within-family scale-variant relationship;
utterly different fingerprint shape. The GPT-OSS split is a design choice,
not a scale artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"

HERO_PAIR = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
FOIL_PAIR = ("google/gemma-3-12b", "google/gemma-3-27b")


def _decomp(Z: np.ndarray, names: list, dims: list,
            a: str, b: str) -> tuple[list, np.ndarray, float]:
    i, j = names.index(a), names.index(b)
    diffs = (Z[i] - Z[j]) ** 2
    d_val = float(np.sqrt(diffs.sum()) / np.sqrt(2))  # matches cosine-distance magnitude loosely
    order = np.argsort(-diffs)
    return [dims[k] for k in order], 100 * diffs[order] / max(diffs.sum(), 1e-12), d_val


def render(out: Path) -> None:
    p = S.PALETTE
    S.apply(p)

    d = json.loads(DATA.read_text())
    names = d["models"]; dims = d["dims"]
    Z = np.array(d["z_fingerprints"])
    D = np.array(d["cosine_distance"])

    hero_i, hero_j = names.index(HERO_PAIR[0]), names.index(HERO_PAIR[1])
    foil_i, foil_j = names.index(FOIL_PAIR[0]), names.index(FOIL_PAIR[1])
    hero_d = D[hero_i, hero_j]
    foil_d = D[foil_i, foil_j]

    hero_labels, hero_pct, _ = _decomp(Z, names, dims, *HERO_PAIR)
    foil_labels, foil_pct, _ = _decomp(Z, names, dims, *FOIL_PAIR)

    fig = plt.figure(figsize=(11.0, 9.0))

    # ---- hero panel: GPT-OSS ----
    ax1 = fig.add_axes((0.17, 0.45, 0.79, 0.32))
    # Bring y-axis line back at the same weight as the x-axis so the
    # chart reads as a bounded rectangle rather than a floating bar field.
    for side in ("left", "bottom"):
        ax1.spines[side].set_visible(True)
        ax1.spines[side].set_color(p.rule)
        ax1.spines[side].set_linewidth(0.8)
    colors1 = [p.accent if v > 10 else p.baseline for v in hero_pct]
    y1 = np.arange(len(hero_labels))
    ax1.barh(y1, hero_pct, color=colors1, edgecolor="none", height=0.62)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(hero_labels,
                        fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
                        fontsize=9.5, color=p.ink)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(hero_pct) * 1.22)
    ax1.set_xlabel("share of pairwise z² distance (%)",
                   color=p.mute, fontsize=9.5, labelpad=8)
    for k, v in enumerate(hero_pct):
        if v >= 2:
            ax1.text(v + max(hero_pct) * 0.012, k, f"{v:.0f}%",
                     va="center", ha="left", fontsize=9,
                     color=p.ink if v > 10 else p.mute,
                     fontweight="bold" if v > 10 else "regular")

    fig.text(0.02, 0.81,
             f"GPT-OSS 20B vs 120B  ·  d = {hero_d:.2f}",
             fontsize=12.5, fontweight="bold", color=p.accent, ha="left")
    fig.text(0.02, 0.79,
             "Composition carries 42% of the split; pressure-robustness, local-to-global "
             "coherence, and pragmatic sensitivity another 40%.",
             fontsize=9.8, color=p.mute, ha="left")

    # ---- foil panel: Gemma 3-12B vs 3-27B ----
    ax2 = fig.add_axes((0.17, 0.10, 0.79, 0.20))
    for side in ("left", "bottom"):
        ax2.spines[side].set_visible(True)
        ax2.spines[side].set_color(p.rule)
        ax2.spines[side].set_linewidth(0.8)
    colors2 = [S.LAB_COLORS["Gemma"] if v > 10 else p.baseline for v in foil_pct]
    y2 = np.arange(len(foil_labels))
    ax2.barh(y2, foil_pct, color=colors2, edgecolor="none", height=0.60)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(foil_labels,
                        fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
                        fontsize=8.5, color=p.ink)
    ax2.invert_yaxis()
    # pin foil x-axis to the hero's so the tiny foil bars visibly compare
    ax2.set_xlim(0, max(hero_pct) * 1.22)
    ax2.set_xlabel("share of pairwise z² distance (%)",
                   color=p.mute, fontsize=9.5, labelpad=8)
    for k, v in enumerate(foil_pct):
        if v >= 2:
            ax2.text(v + max(hero_pct) * 0.012, k, f"{v:.0f}%",
                     va="center", ha="left", fontsize=8.5,
                     color=p.ink if v > 10 else p.mute,
                     fontweight="bold" if v > 10 else "regular")

    fig.text(0.02, 0.38,
             f"Gemma 3-12B vs 3-27B  ·  d = {foil_d:.2f}",
             fontsize=11, fontweight="bold", color=S.LAB_COLORS["Gemma"], ha="left")
    fig.text(0.02, 0.355,
             "Same within-family scale-variant relationship.  "
             "Fingerprint tight, no dominant driver.",
             fontsize=9, color=p.mute, ha="left")

    # ---- editorial header (no rule line — cohesive title+subtitle block) ----
    fig.text(0.02, 0.965,
             "GPT-OSS 20B and 120B are not the same model, differently scaled",
             fontsize=15.5, fontweight="bold", color=p.ink, ha="left", va="top")
    fig.text(0.02, 0.935,
             "Per-dimension decomposition of the divergence, with a within-family scale pair as foil",
             fontsize=10.5, color=p.mute, ha="left", va="top")

    # legend chips just under the header rule
    def chip(xf: float, yf: float, colour: str, text: str, bold: bool) -> None:
        fig.add_artist(Rectangle((xf, yf), 0.015, 0.012,
                                 color=colour, transform=fig.transFigure,
                                 clip_on=False))
        fig.text(xf + 0.022, yf + 0.006, text, color=p.ink,
                 fontsize=9, fontweight="bold" if bold else "regular",
                 ha="left", va="center")
    chip(0.02, 0.858, p.accent,    "GPT-OSS · dominant contributor (>10%)", True)
    chip(0.38, 0.858, S.LAB_COLORS["Gemma"], "Gemma · dominant (>10%)", True)
    chip(0.62, 0.858, p.baseline,  "minor / near-ceiling", False)

    S.editorial_footer(
        fig,
        "SOURCE   12-dim metacognitive fingerprint · 33 frontier LLMs · k-bench probes · 2026-04",
    )

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}  ·  hero d={hero_d:.3f}  foil d={foil_d:.3f}")


def main() -> None:
    here = Path(__file__).parent
    render(here / "fig1_hero.png")


if __name__ == "__main__":
    main()
