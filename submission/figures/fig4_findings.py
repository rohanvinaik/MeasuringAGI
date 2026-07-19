"""Fig 4: 2×2 per-finding decomposition.

For each of the four pair-level findings, a horizontal bar of per-dim
contribution to the pair's cosine distance. Cross-references fig3's
morphospace: here the viewer sees *where* in the 12-D fingerprint each
finding lives.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"

# (tag_colour, marker_unicode, pair_a, pair_b, finding_title, subline)
# Fig4-local tonal tweaks (user directive: "technically cheating (not the
# same as figure 3)"). Cross-lab reads lighter and more white-balanced
# than fig3's deep amber ring; generational gets a touch more saturation.
PANELS = [
    ("#CA7B3E", "◯",   # lightened amber — was CALLOUT_COLORS["cluster"] #B56209
     "anthropic/claude-sonnet-4-6@default",
     "deepseek-ai/deepseek-v3.2",
     "Cross-lab convergence",
     "Claude Sonnet 4.6 vs DeepSeek V3.2 · d = 0.19"),
    (S.LAB_COLORS["OpenAI"], "★",
     "openai/gpt-oss-20b",
     "openai/gpt-oss-120b",
     "Scale-variant split",
     "GPT-OSS 20B vs 120B · d = 0.54"),
    (S.LAB_COLORS["Qwen"], "▲",
     "qwen/qwen3-next-80b-a3b-instruct",
     "qwen/qwen3-next-80b-a3b-thinking",
     "Post-training rewrite",
     "Qwen3-Next Instruct vs Thinking · d = 0.70"),
    ("#9573BF", "◆",   # lightly brighter purple — was LAB_COLORS["Gemini"] #7F5BA6
     "google/gemini-2.0-flash-lite",
     "google/gemini-2.5-pro",
     "Generational rewrite",
     "Gemini 2.0 Flash Lite vs 2.5 Pro · d = 1.65"),
]


def render(out: Path) -> None:
    p = S.PALETTE
    S.apply(p)

    d = json.loads(DATA.read_text())
    names = d["models"]; dims = d["dims"]
    Z = np.array(d["z_fingerprints"])

    fig = plt.figure(figsize=(12.4, 9.6))
    # 2×2 grid with generous gutters
    left = 0.07
    right = 0.98
    top = 0.80        # lowered from 0.86 — more breathing room below header
    bottom = 0.12
    hgap = 0.12
    vgap = 0.18       # widened — panel-title block no longer crowded by the bars
    panel_w = (right - left - hgap) / 2
    panel_h = (top - bottom - vgap) / 2

    for i, (tag_colour, _sym, a, b, title, subline) in enumerate(PANELS):
        col, row = i % 2, i // 2
        x = left + col * (panel_w + hgap)
        y = top - (row + 1) * panel_h - row * vgap
        ax = fig.add_axes((x, y, panel_w, panel_h))

        ia, ib = names.index(a), names.index(b)
        diffs = (Z[ia] - Z[ib]) ** 2
        order = np.argsort(-diffs)
        pct = 100 * diffs[order] / max(diffs.sum(), 1e-12)
        labels = [dims[k] for k in order]

        colors = [tag_colour if v > 10 else p.baseline for v in pct]
        yy = np.arange(len(labels))
        ax.barh(yy, pct, color=colors, edgecolor="none", height=0.62)
        ax.set_yticks(yy)
        ax.set_yticklabels(labels, fontsize=8,
                           fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
                           color=p.ink)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(pct) * 1.18, 10))
        ax.set_xlabel("Percent pair-wise Z² distance",
                      color=p.mute, fontsize=8.5, labelpad=6)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(True, axis="x", color=p.grid, linewidth=0.4, alpha=0.5)

        for k, v in enumerate(pct):
            if v >= 2:
                ax.text(v + max(pct) * 0.015, k, f"{v:.0f}%",
                        va="center", ha="left", fontsize=7.5,
                        color=p.ink if v > 10 else p.mute,
                        fontweight="bold" if v > 10 else "regular")

        # per-panel header — title + subline stacked tighter, sitting closer
        # to the bar chart below
        fig.text(x, y + panel_h + 0.032, title,
                 fontsize=11.5, fontweight="bold", color=tag_colour, ha="left")
        fig.text(x, y + panel_h + 0.014, subline,
                 fontsize=9.5, color=p.mute, ha="left")

    # global header
    fig.text(0.02, 0.962,
             "Where each finding lives in the 12-D fingerprint",
             fontsize=15, fontweight="bold", color=p.ink, ha="left")
    fig.text(0.02, 0.930,
             "Per-dimension contribution to the pairwise cosine distance, for each of the four findings.  "
             "Coloured bars carry >10% of the distance.",
             fontsize=10, color=p.mute, ha="left")

    fig.text(0.02, 0.012,
             "SOURCE   12-dim metacognitive fingerprint · 33 frontier LLMs · k-bench probes · 2026-04",
             fontsize=8, color=p.mute,
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"])

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}")


def main() -> None:
    render(Path(__file__).parent / "fig4_findings.png")


if __name__ == "__main__":
    main()
