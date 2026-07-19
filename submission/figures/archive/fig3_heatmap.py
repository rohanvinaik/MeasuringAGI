"""Fig 3: 33×33 cosine-distance matrix as a Marsilea heatmap.

Lab-colored strips on both axes, single-hue blue ramp, transparent
canvas. Model IDs in proper case.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import marsilea as ma
import marsilea.plotter as mp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import (LinearSegmentedColormap, ListedColormap,
                                TwoSlopeNorm, to_rgb)

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"


def lab_of(m: str) -> str:
    lo = m.lower()
    if "anthropic" in lo: return "Anthropic"
    if "openai" in lo: return "OpenAI"
    if "google" in lo and "gemma" in lo: return "Gemma"
    if "google" in lo: return "Gemini"
    if "deepseek" in lo: return "DeepSeek"
    if "qwen" in lo: return "Qwen"
    if "zai" in lo or "glm" in lo: return "GLM"
    return "Other"


def family_of(m: str) -> str:
    lo = m.lower()
    for key in ("claude-opus", "claude-sonnet", "claude-haiku",
                "gemini-3", "gemini-2",
                "gemma-3", "gemma-4",
                "gpt-5.4", "gpt-oss",
                "deepseek-v3", "deepseek-r1",
                "qwen3-next", "qwen3-coder", "qwen3-235b",
                "glm"):
        if key in lo:
            return key
    return lab_of(m)


def category(a: str, b: str) -> str:
    """Pair relationship tier, ordered by expected distance."""
    if a == b: return "self"
    if family_of(a) == family_of(b): return "within_family"
    if lab_of(a) == lab_of(b):       return "within_lab"
    return "cross_lab"


def render(out: Path) -> None:
    p = S.PALETTE
    S.apply(p)

    d = json.loads(DATA.read_text())
    names = d["models"]
    D = np.array(d["cosine_distance"])

    labs = [lab_of(n) for n in names]
    labels = [S.prettify(n) for n in names]

    # signal colormap: alpha rises with |distance from pivot|. Cells near
    # the pivot are transparent (page bg shows through), cells strongly
    # convergent or divergent saturate. Power controls the rise — higher
    # = more of the map stays faint, only extremes pop.
    # residual map: colour each cell by (actual - expected),
    # where `expected` is the mean distance within the pair's
    # lab-relationship category. Cells that behave "as expected"
    # fade to gray; cells that surprise carry the ink.
    cats = np.empty((len(names), len(names)), dtype=object)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            cats[i, j] = category(a, b)

    cat_means: dict[str, float] = {}
    for cat in ("within_family", "within_lab", "cross_lab"):
        mask = cats == cat
        if mask.any():
            cat_means[cat] = float(D[mask].mean())
        else:
            cat_means[cat] = float(np.median(D[~np.eye(len(D), dtype=bool)]))

    R = np.zeros_like(D)
    for i in range(len(names)):
        for j in range(len(names)):
            cat = cats[i, j]
            if cat == "self":
                R[i, j] = 0.0
            else:
                R[i, j] = D[i, j] - cat_means[cat]

    # cmap: continuous diverging (no alpha fade — the residual IS the signal)
    cmap = LinearSegmentedColormap.from_list(
        "residual_div",
        [p.heatmap_low, p.heatmap_mid, p.heatmap_high], N=256)

    # symmetric norm around 0 so the "expected" cells (residual ≈ 0)
    # are the neutral-gray mid
    r_off = R[~np.eye(len(R), dtype=bool)]
    rmax = max(abs(float(r_off.min())), abs(float(r_off.max())))
    norm = TwoSlopeNorm(vmin=-rmax, vcenter=0.0, vmax=+rmax)

    # mask diagonal — Marsilea's mask handling is unreliable, so we also
    # draw gray patches over diagonal after render as a belt-and-suspenders
    R_masked = np.ma.array(R, mask=np.eye(len(R), dtype=bool))

    h = ma.Heatmap(R_masked, cmap=cmap, norm=norm, width=6.2, height=6.2,
                    linewidth=0.25, linecolor=(0.6, 0.6, 0.65, 0.18),
                    label="distance − expected (by relationship tier)")
    _ = (ListedColormap, to_rgb, TwoSlopeNorm)
    # both strips share the palette; suppress their auto-legends and
    # draw a single custom legend below (see after render)
    h.add_left(mp.Colors(labs, palette=S.LAB_COLORS,
                          legend_kws={"visible": False}),
                size=0.14, pad=0.02)
    h.add_top(mp.Colors(labs, palette=S.LAB_COLORS,
                         legend_kws={"visible": False}),
               size=0.14, pad=0.02)
    h.add_right(mp.Labels(labels, fontsize=6.8,
                           color=p.ink, fontfamily="Menlo"),
                 pad=0.05)

    fig = plt.figure(figsize=(13.2, 9.6))
    S.panel_background(fig, p)
    h.render(figure=fig)

    for ax in fig.axes:
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=p.mute)

    # locate the main heatmap axes and overlay callouts / diagonal mask
    hmap_ax = None
    for ax in fig.axes:
        img = getattr(ax, "collections", None)
        if img and any(hasattr(c, "get_array") and c.get_array() is not None
                         and c.get_array().size == len(names) ** 2
                         for c in img):
            hmap_ax = ax
            break

    # belt-and-suspenders diagonal mask: draw gray squares directly on
    # each diagonal cell so self-identity is unmistakably "not signal"
    if hmap_ax is not None:
        from matplotlib.patches import Rectangle
        for i in range(len(names)):
            hmap_ax.add_patch(Rectangle(
                (i - 0.5, i - 0.5), 1, 1,
                facecolor=p.heatmap_diagonal, edgecolor="none",
                alpha=0.85, zorder=5))
    callouts: list[tuple[str, str, str, str]] = []
    if hmap_ax is not None:
        from matplotlib.patches import Circle, FancyBboxPatch

        def mark(a: str, b: str, colour: str, tag: str, caption: str) -> None:
            i, j = names.index(a), names.index(b)
            for ri, ci in [(i, j), (j, i)]:
                hmap_ax.add_patch(FancyBboxPatch(
                    (ci - 0.5, ri - 0.5), 1, 1,
                    boxstyle="round,pad=0.02",
                    fill=False, edgecolor=colour, linewidth=1.6,
                    zorder=10))
            # numbered tag on the below-diagonal instance (always present)
            ri, ci = (max(i, j), min(i, j))
            hmap_ax.add_patch(Circle((ci + 0.5, ri + 0.5), 0.65,
                                     facecolor=colour, edgecolor="white",
                                     linewidth=1.2, zorder=11))
            hmap_ax.text(ci + 0.5, ri + 0.5, tag,
                          fontsize=8.5, fontweight="bold",
                          color="white", ha="center", va="center", zorder=12)
            callouts.append((tag, colour, caption, ""))

        # callout colours stand off the blue-red diverging map
        mark("anthropic/claude-sonnet-4@20250514",
             "deepseek-ai/deepseek-v3.2", "#D97706", "1",
             "Cross-lab convergence  ·  d=0.11")
        mark("openai/gpt-oss-20b",
             "openai/gpt-oss-120b", "#7C3AED", "2",
             "Scale-variant split  ·  d=0.63")
        mark("qwen/qwen3-next-80b-a3b-thinking",
             "qwen/qwen3-next-80b-a3b-instruct", "#0D9488", "3",
             "Post-training rewrite  ·  d=1.24")
        mark("google/gemini-2.0-flash-lite",
             "google/gemini-2.5-pro", "#BE185D", "4",
             "Generational rewrite  ·  d=1.65")

    header_space, footer_space = 0.10, 0.09
    for ax in fig.axes:
        box = ax.get_position()
        new_h = box.height * (1 - header_space - footer_space)
        new_y = footer_space + box.y0 * (1 - header_space - footer_space)
        ax.set_position((box.x0, new_y, box.width, new_h))

    fig.text(0.04, 0.962,
             "Cross-lab convergence and within-family rewrites, at a glance",
             fontsize=15, fontweight="bold", color=p.ink, ha="left")
    fig.text(0.04, 0.930,
             "Cell colour = actual distance − expected (by relationship tier).  "
             "Red = farther than expected.  Blue = closer than expected.",
             fontsize=10, color=p.mute, ha="left")
    fig.text(0.04, 0.018,
             "SOURCE   12-dim metacognitive fingerprint · 33 frontier LLMs · k-bench probes · 2026-04",
             fontsize=8, color=p.mute,
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"])

    # manual lab legend — horizontal strip below the subtitle
    from matplotlib.patches import Circle, Rectangle
    ly = 0.908
    x0 = 0.04
    for i, (nm, colour) in enumerate(S.LAB_COLORS.items()):
        xf = x0 + i * 0.108
        fig.add_artist(Rectangle((xf, ly), 0.012, 0.014,
                                 color=colour, transform=fig.transFigure,
                                 clip_on=False))
        fig.text(xf + 0.018, ly + 0.007, nm,
                 color=p.ink, fontsize=9, ha="left", va="center",
                 transform=fig.transFigure)

    # callout legend — 2×2 grid so each caption gets half the figure width
    stride_x = 0.46
    stride_y = 0.022
    base_x = 0.04
    base_y = 0.062   # top row; second row will be base_y - stride_y
    for idx, (tag, colour, caption, _) in enumerate(callouts):
        col, row = idx % 2, idx // 2
        cx = base_x + col * stride_x
        cy = base_y - row * stride_y
        fig.add_artist(Circle((cx + 0.008, cy), 0.0095,
                              facecolor=colour, edgecolor="none",
                              transform=fig.transFigure, clip_on=False))
        fig.text(cx + 0.008, cy, tag,
                 color="white", fontsize=7.5, fontweight="bold",
                 ha="center", va="center", transform=fig.transFigure)
        fig.text(cx + 0.022, cy, caption,
                 color=p.ink, fontsize=9,
                 ha="left", va="center", transform=fig.transFigure)

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}")


def main() -> None:
    here = Path(__file__).parent
    render(here / "fig3_heatmap.png")


if __name__ == "__main__":
    main()
