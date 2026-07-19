"""Fig 3: the metacognitive phenotype space.

2D MDS embedding of the 33-model × 12-dim fingerprint, coloured by lab.
Two dashed amber rings enclose the two cross-lab convergence groups; three
dashed lab-coloured arcs mark within-lab divergence pairs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Ellipse
from sklearn.manifold import MDS

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"

LAB_OF = {
    "anthropic": "Anthropic", "openai": "OpenAI",
    "gemma": "Gemma", "google": "Gemini",
    "deepseek": "DeepSeek", "qwen": "Qwen",
    "zai": "GLM", "glm": "GLM",
}


def lab_of(m: str) -> str:
    lo = m.lower()
    if "gemma" in lo: return "Gemma"
    for k, v in LAB_OF.items():
        if k in lo:
            return v
    return "Other"


MARKER_SIZES = {"*": 150, "^": 95, "D": 60}
MARKER_Y_NUDGE = {"*": 0.0, "^": 0.006, "D": 0.0}

CONVERGENCE_COLOUR = S.CALLOUT_COLORS["cluster"]  # amber

# Cross-lab convergence groups — each drawn as a dashed ring enclosing
# all listed members. "Obvious group" around each tight pair.
CONVERGENCE_GROUPS = [
    {
        "members": [
            "anthropic/claude-sonnet-4-6@default",
            "anthropic/claude-sonnet-4@20250514",
            "anthropic/claude-haiku-4-5@20251001",
            "deepseek-ai/deepseek-v3.1",
            "deepseek-ai/deepseek-v3.2",
        ],
        "caption": "Cross-lab convergence  ·  Anthropic ↔ DeepSeek cluster  ·  tightest pair d = 0.19",
        "padding_x": 0.15,
        "padding_y": 0.13,
        "cy_shift":  -0.02,   # slight down-shift
    },
    {
        "members": [
            "google/gemini-3-flash-preview",
            "zai/glm-5",
            "google/gemma-4-26b-a4b",
            "google/gemma-4-31b",
            "google/gemini-3.1-pro-preview",
        ],
        "caption": "Cross-lab convergence  ·  Gemini ↔ Gemma ↔ GLM cluster  ·  Gem 3 Flash ↔ GLM-5 d = 0.18",
        "padding_x": 0.12,   # a bit wider so dots aren't clipped
        "padding_y": 0.10,   # less tall — more circular overall
    },
]

# Within-lab divergence pairs — dashed lab-coloured arcs + shape marker.
DIVERGENCE_PAIRS = [
    ("openai/gpt-oss-20b",
     "openai/gpt-oss-120b",
     "*", "OpenAI",
     "Scale-variant split  ·  d=0.54",
     -0.95),   # strong curve — bulges well clear of GPT-5.4 nano on the direct line
    ("qwen/qwen3-next-80b-a3b-instruct",
     "qwen/qwen3-next-80b-a3b-thinking",
     "^", "Qwen",
     "Post-training rewrite  ·  d=0.70",
     0.30),
    ("google/gemini-2.0-flash-lite",
     "google/gemini-2.5-pro",
     "D", "Gemini",
     "Generational rewrite  ·  d=1.65",
     -0.65),   # downward sweep into the empty bottom region (slightly eased)
]

# Labels attached to bubbles
LABELED_MODELS = {
    # convergence cluster labels — 2 per group
    "anthropic/claude-sonnet-4-6@default",
    "deepseek-ai/deepseek-v3.2",
    "google/gemini-3-flash-preview",
    "zai/glm-5",
    # divergence pair members
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3-next-80b-a3b-instruct",
    "qwen/qwen3-next-80b-a3b-thinking",
    "google/gemini-2.0-flash-lite",
    "google/gemini-2.5-pro",
}

# Two-line label overrides (for models whose one-line name crowds nearby content)
LABEL_OVERRIDES: dict[str, str] = {
    "qwen/qwen3-next-80b-a3b-thinking":      "Qwen3-Next 80B\nThinking",
    "qwen/qwen3-next-80b-a3b-instruct":      "Qwen3-Next 80B\nInstruct",
}

# Per-label horizontal alignment override.  Default "center" puts the
# label anchor at its geometric center; "left" puts the anchor at the
# text's left edge, which makes the leader line terminate right at the
# first letter ("Q") of the label.
LABEL_HA: dict[str, str] = {
    "qwen/qwen3-next-80b-a3b-instruct":      "left",
}

# Manual label offsets (data-coord deltas from the dot).
LABEL_OFFSETS: dict[str, tuple[float, float]] = {
    # convergence labels
    "anthropic/claude-sonnet-4-6@default":   ( 0.00,  0.32),   # directly above, lifted clear of the ellipse
    "deepseek-ai/deepseek-v3.2":             ( 0.00, -0.30),   # below, clear of the ellipse edge
    "google/gemini-3-flash-preview":         ( 0.30, -0.18),   # pushed right, clear of dots
    "zai/glm-5":                             (-0.16, -0.06),   # left, inside the ring, above Gemma dots
    # divergence labels
    "openai/gpt-oss-120b":                   ( 0.22,  0.16),
    "openai/gpt-oss-20b":                    ( 0.20,  0.14),
    "google/gemini-2.5-pro":                 ( 0.20,  0.10),
    "qwen/qwen3-next-80b-a3b-thinking":      (-0.26, -0.14),
    "qwen/qwen3-next-80b-a3b-instruct":      ( 0.18, -0.04),   # shorter, slight down-left; leader points to Q
    "google/gemini-2.0-flash-lite":          (-0.18, -0.18),   # below-left of dot
}


def _enclosing_ellipse(points: np.ndarray,
                       padding_x: float, padding_y: float,
                       cy_shift: float = 0.0,
                       ) -> tuple[float, float, float, float, float]:
    """Axis-aligned ellipse centered on the bounding-box midpoint of the
    cluster (optionally shifted in y), with half-axes = half-bbox-extent +
    per-axis padding."""
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    cx = (min_xy[0] + max_xy[0]) / 2
    cy = (min_xy[1] + max_xy[1]) / 2 + cy_shift
    rx = (max_xy[0] - min_xy[0]) / 2 + padding_x
    ry = (max_xy[1] - min_xy[1]) / 2 + padding_y
    return float(cx), float(cy), float(rx * 2), float(ry * 2), 0.0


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

    idx = np.arange(len(names))
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    offmask = ii != jj
    mds_d = np.sqrt(((XY[:, None] - XY[None, :]) ** 2).sum(axis=2))
    typical_d_mds = float(np.median(mds_d[offmask]))

    labs = [lab_of(n) for n in names]
    name_to_idx = {n: i for i, n in enumerate(names)}

    fig = plt.figure(figsize=(12.4, 9.2))
    ax_w = 0.84
    ax = fig.add_axes(((1 - ax_w) / 2, 0.18, ax_w, 0.64))
    ax.set_aspect("equal")
    ax.set_axis_off()

    # ---- dashed amber ellipses around each convergence group ----
    for grp in CONVERGENCE_GROUPS:
        pts = np.array([XY[name_to_idx[m]] for m in grp["members"] if m in name_to_idx])
        cx, cy, w, h, angle = _enclosing_ellipse(
            pts, grp["padding_x"], grp["padding_y"],
            cy_shift=grp.get("cy_shift", 0.0),
        )
        ax.add_patch(Ellipse((cx, cy), w, h, angle=angle,
                              fill=False, linestyle=(0, (4, 3)),
                              edgecolor=CONVERGENCE_COLOUR, linewidth=1.8,
                              alpha=0.90, zorder=2))

    # ---- all bubbles ----
    pair_markers: dict[str, str] = {}
    for a, b, marker, *_ in DIVERGENCE_PAIRS:
        pair_markers[a] = marker
        pair_markers[b] = marker
    callout_members = set(pair_markers.keys()) | LABELED_MODELS
    base_r = 0.055
    hero_r = 0.075
    for i, n in enumerate(names):
        r = hero_r if n in callout_members else base_r
        ax.add_patch(Circle((XY[i, 0], XY[i, 1]), r,
                             facecolor=S.LAB_COLORS.get(labs[i], p.mute),
                             edgecolor="white", linewidth=1.2, zorder=3))

    # ---- star / triangle / diamond markers inside divergence bubbles ----
    for n, marker in pair_markers.items():
        i = name_to_idx[n]
        y_nudge = MARKER_Y_NUDGE[marker]
        ax.scatter([XY[i, 0]], [XY[i, 1] + y_nudge], marker=marker,
                   s=MARKER_SIZES[marker], color="white",
                   linewidths=0, zorder=6)

    # ---- dashed lab-coloured arcs for divergence pairs ----
    for (a, b, _m, lab_key, _cap, rad) in DIVERGENCE_PAIRS:
        i, j = name_to_idx[a], name_to_idx[b]
        colour = S.LAB_COLORS[lab_key]
        arr = FancyArrowPatch(
            posA=XY[i], posB=XY[j],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-", color=colour, linewidth=1.6,
            linestyle=(0, (5, 3)), alpha=0.85, zorder=4,
            shrinkA=hero_r * 72, shrinkB=hero_r * 72,
        )
        ax.add_patch(arr)

    # ---- labels ----
    cxm, cym = XY.mean(axis=0)
    for n in LABELED_MODELS:
        i = name_to_idx[n]
        label = LABEL_OVERRIDES.get(n, S.prettify(n))
        if n in LABEL_OFFSETS:
            offx, offy = LABEL_OFFSETS[n]
        else:
            dx, dy = XY[i, 0] - cxm, XY[i, 1] - cym
            norm = (dx ** 2 + dy ** 2) ** 0.5 or 1
            offx, offy = 0.22 * dx / norm, 0.22 * dy / norm
        onorm = (offx ** 2 + offy ** 2) ** 0.5 or 1
        ux, uy = offx / onorm, offy / onorm
        line_end_gap = 0.055
        lx = XY[i, 0] + offx
        ly_ = XY[i, 1] + offy
        ax.plot([XY[i, 0] + hero_r * ux * 1.08,
                  lx - line_end_gap * ux],
                 [XY[i, 1] + hero_r * uy * 1.08,
                  ly_ - line_end_gap * uy],
                 color=p.mute, linewidth=0.7, zorder=2, alpha=0.55)
        ax.text(lx, ly_, label,
                fontsize=8.4, color=p.ink,
                fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
                ha=LABEL_HA.get(n, "center"), va="center", zorder=5)

    pad = 0.25
    xmin, xmax = XY[:, 0].min() - pad, XY[:, 0].max() + pad
    ymin, ymax = XY[:, 1].min() - pad, XY[:, 1].max() + pad
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # scale bar
    data_xmin, data_xmax = float(XY[:, 0].min()), float(XY[:, 0].max())
    data_cx = (data_xmin + data_xmax) / 2
    sb_x0 = data_cx - typical_d_mds / 2
    sb_y = ymin + 0.04 * (ymax - ymin)
    ax.plot([sb_x0, sb_x0 + typical_d_mds], [sb_y, sb_y],
             color=p.mute, linewidth=1.6, solid_capstyle="butt", zorder=2)
    ax.plot([sb_x0, sb_x0], [sb_y - 0.04, sb_y + 0.04],
             color=p.mute, linewidth=1.6, zorder=2)
    ax.plot([sb_x0 + typical_d_mds, sb_x0 + typical_d_mds],
             [sb_y - 0.04, sb_y + 0.04],
             color=p.mute, linewidth=1.6, zorder=2)
    ax.text(sb_x0 + typical_d_mds / 2, sb_y - 0.14,
             "typical cross-lab distance",
             color=p.mute, fontsize=8.5, ha="center", va="top")

    # lab legend strip at top
    ly = 0.885
    x0 = 0.06
    for i, (nm, colour) in enumerate(S.LAB_COLORS.items()):
        xf = x0 + i * 0.115
        fig.add_artist(Rectangle((xf, ly), 0.012, 0.014,
                                 color=colour, transform=fig.transFigure,
                                 clip_on=False))
        fig.text(xf + 0.018, ly + 0.007, nm,
                 color=p.ink, fontsize=9, ha="left", va="center",
                 transform=fig.transFigure)

    # 2×2 callout legend at bottom
    legend_items = [
        ("ring", CONVERGENCE_COLOUR,
         "Cross-lab convergence cluster (dashed ring)"),
        ("*",   S.LAB_COLORS["OpenAI"],
         "Scale-variant split  ·  GPT-OSS 20B vs 120B  ·  d=0.54"),
        ("^",   S.LAB_COLORS["Qwen"],
         "Post-training rewrite  ·  Qwen3-Next Instruct vs Thinking  ·  d=0.70"),
        ("D",   S.LAB_COLORS["Gemini"],
         "Generational rewrite  ·  Gemini 2.0 Flash Lite vs 2.5 Pro  ·  d=1.65"),
    ]
    positions = [
        (0.06, 0.116),
        (0.52, 0.116),
        (0.06, 0.066),
        (0.52, 0.066),
    ]
    legend_ax = fig.add_axes((0, 0, 1, 1))
    legend_ax.set_axis_off()
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)

    # fig is 12.4 × 9.2 inches — Circle patch in fig-relative coords is
    # elliptical; use Ellipse with aspect-correcting radii so it reads
    # as a round circle.
    fig_w_in, fig_h_in = fig.get_size_inches()
    rx = 0.012              # radius in figure x-units
    ry = rx * fig_w_in / fig_h_in   # match physical size

    for (sym, colour, caption), (cx, cy) in zip(legend_items, positions):
        if sym == "ring":
            # empty dashed circle for cross-lab convergence
            legend_ax.add_patch(Ellipse((cx + rx, cy), rx * 2, ry * 2,
                                        fill=False, linestyle=(0, (3, 2)),
                                        edgecolor=colour, linewidth=1.6,
                                        zorder=2))
        else:
            # filled lab-colour circle with the shape marker inside
            legend_ax.add_patch(Ellipse((cx + rx, cy), rx * 2, ry * 2,
                                        facecolor=colour, edgecolor="none",
                                        zorder=2))
            y_nudge_leg = MARKER_Y_NUDGE[sym] * 0.22
            legend_ax.scatter([cx + rx], [cy + y_nudge_leg],
                               marker=sym,
                               s=MARKER_SIZES[sym] * 0.28,
                               color="white", linewidths=0, zorder=3)
        fig.text(cx + rx * 2.4, cy, caption,
                 color=p.ink, fontsize=8.8,
                 ha="left", va="center", transform=fig.transFigure)

    fig.text(0.04, 0.962,
             "The metacognitive phenotype space of 33 frontier LLMs",
             fontsize=15, fontweight="bold", color=p.ink, ha="left")
    fig.text(0.04, 0.934,
             "Each point is a model. Proximity = behavioral similarity (2D MDS of the 12-D fingerprint).",
             fontsize=10, color=p.mute, ha="left")
    fig.text(0.04, 0.914,
             "Dashed amber rings enclose cross-lab convergence clusters.  Dashed arcs mark within-lab divergence pairs.",
             fontsize=10, color=p.mute, ha="left")
    fig.text(0.04, 0.006,
             "SOURCE   12-dim metacognitive fingerprint · 33 frontier LLMs · k-bench probes · 2026-04",
             fontsize=8, color=p.mute,
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"])

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}  ·  typical_d_mds={typical_d_mds:.2f}")


def main() -> None:
    here = Path(__file__).parent
    render(here / "fig3_morphospace.png")


if __name__ == "__main__":
    main()
