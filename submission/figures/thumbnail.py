"""Thumbnail / title-card version of fig3's morphospace.

Structural grammar only: lab-coloured bubbles, dashed amber ellipses
enclosing cross-lab convergence groups, dashed lab-coloured arcs for
within-lab divergence pairs. No labels, no legend, no scale bar, no
text of any kind. Square canvas, transparent background — designed to
be paired with an external title overlay (Kaggle card / social post).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch
from sklearn.manifold import MDS

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"

CONVERGENCE_COLOUR = S.CALLOUT_COLORS["cluster"]

# Same group memberships and padding as fig3 so the thumbnail reads as
# a stripped-down version of the full morphospace.
CONVERGENCE_GROUPS = [
    {
        "members": [
            "anthropic/claude-sonnet-4-6@default",
            "anthropic/claude-sonnet-4@20250514",
            "anthropic/claude-haiku-4-5@20251001",
            "deepseek-ai/deepseek-v3.1",
            "deepseek-ai/deepseek-v3.2",
        ],
        "padding_x": 0.15,
        "padding_y": 0.13,
        "cy_shift":  -0.02,
    },
    {
        "members": [
            "google/gemini-3-flash-preview",
            "zai/glm-5",
            "google/gemma-4-26b-a4b",
            "google/gemma-4-31b",
            "google/gemini-3.1-pro-preview",
        ],
        "padding_x": 0.12,
        "padding_y": 0.10,
    },
]

# Same divergence geometry as fig3.
DIVERGENCE_PAIRS = [
    ("openai/gpt-oss-20b",
     "openai/gpt-oss-120b",                        "OpenAI", -0.95),
    ("qwen/qwen3-next-80b-a3b-instruct",
     "qwen/qwen3-next-80b-a3b-thinking",           "Qwen",    0.30),
    ("google/gemini-2.0-flash-lite",
     "google/gemini-2.5-pro",                      "Gemini", -0.65),
]


def lab_of(m: str) -> str:
    lo = m.lower()
    if "gemma" in lo: return "Gemma"
    if "anthropic" in lo: return "Anthropic"
    if "openai" in lo: return "OpenAI"
    if "google" in lo: return "Gemini"
    if "deepseek" in lo: return "DeepSeek"
    if "qwen" in lo: return "Qwen"
    if "zai" in lo or "glm" in lo: return "GLM"
    return "Other"


def _enclosing_ellipse(points: np.ndarray, padding_x: float, padding_y: float,
                       cy_shift: float = 0.0
                       ) -> tuple[float, float, float, float]:
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    cx = (min_xy[0] + max_xy[0]) / 2
    cy = (min_xy[1] + max_xy[1]) / 2 + cy_shift
    rx = (max_xy[0] - min_xy[0]) / 2 + padding_x
    ry = (max_xy[1] - min_xy[1]) / 2 + padding_y
    return float(cx), float(cy), float(rx * 2), float(ry * 2)


def render(out: Path) -> None:
    p = S.PALETTE
    S.apply(p)

    d = json.loads(DATA.read_text())
    names = d["models"]
    D = np.array(d["cosine_distance"])

    mds = MDS(n_components=2, dissimilarity="precomputed",
               n_init=8, max_iter=800, random_state=42,
               normalized_stress="auto")
    XY = mds.fit_transform(D)
    assert XY is not None

    labs = [lab_of(n) for n in names]
    name_to_idx = {n: i for i, n in enumerate(names)}

    fig = plt.figure(figsize=(6.67, 6.67))
    ax = fig.add_axes((0.04, 0.04, 0.92, 0.92))
    ax.set_aspect("equal")
    ax.set_axis_off()

    r = 0.065

    # dashed amber ellipses around each convergence group (drawn behind bubbles)
    for grp in CONVERGENCE_GROUPS:
        pts = np.array([XY[name_to_idx[m]] for m in grp["members"] if m in name_to_idx])
        cx, cy, w, h = _enclosing_ellipse(
            pts, grp["padding_x"], grp["padding_y"],
            cy_shift=grp.get("cy_shift", 0.0),
        )
        ax.add_patch(Ellipse((cx, cy), w, h,
                              fill=False, linestyle=(0, (4, 3)),
                              edgecolor=CONVERGENCE_COLOUR, linewidth=2.2,
                              alpha=0.95, zorder=2))

    # all bubbles
    for i, n in enumerate(names):
        ax.add_patch(Circle((XY[i, 0], XY[i, 1]), r,
                             facecolor=S.LAB_COLORS.get(labs[i], p.mute),
                             edgecolor="white", linewidth=1.3, zorder=3))

    # dashed lab-coloured arcs for divergence pairs
    for (a, b, lab_key, rad) in DIVERGENCE_PAIRS:
        i, j = name_to_idx[a], name_to_idx[b]
        colour = S.LAB_COLORS[lab_key]
        arr = FancyArrowPatch(
            posA=XY[i], posB=XY[j],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-", color=colour, linewidth=1.9,
            linestyle=(0, (5, 3)), alpha=0.88, zorder=4,
            shrinkA=r * 72, shrinkB=r * 72,
        )
        ax.add_patch(arr)

    pad = 0.22
    xmin, xmax = XY[:, 0].min() - pad, XY[:, 0].max() + pad
    ymin, ymax = XY[:, 1].min() - pad, XY[:, 1].max() + pad
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(xmax - cx, ymax - cy)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}  ·  {int(6.67 * 180)}×{int(6.67 * 180)} px")


def main() -> None:
    render(Path(__file__).parent / "thumbnail.png")


if __name__ == "__main__":
    main()
