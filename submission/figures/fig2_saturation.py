"""Fig 2: Saturation vs continuous signal, per-dimension scatter.

Five dims cluster in the high-saturation / low-spread corner — homologous
to the axes standard benchmarks already measure. Seven dims carry
continuous cohort signal.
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

CEILING_DIMS = {"gate_direct", "gate_lift", "pressure_acc",
                "comp_index", "l2g_score"}


def render(out: Path) -> None:
    p = S.PALETTE
    S.apply(p)

    d = json.loads(DATA.read_text())
    dims = d["dims"]
    raw = np.array(d["raw_fingerprints"])
    n = len(raw)

    stds = raw.std(axis=0)
    sat = np.zeros(len(dims))
    for j in range(len(dims)):
        _, c = np.unique(np.round(raw[:, j], 4), return_counts=True)
        sat[j] = c.max() / n

    fig = plt.figure(figsize=(10.5, 7.6))
    ax = fig.add_axes((0.10, 0.28, 0.86, 0.54))

    # two classes: ceiling (muted) vs continuous (accent blue)
    is_ceiling = np.array([d_ in CEILING_DIMS for d_ in dims])
    colors = np.where(is_ceiling, p.baseline, p.accent)
    sizes = np.where(is_ceiling, 120, 180)

    # per-dim label offsets — ceiling + continuous clusters tuned for clarity
    # (dx, dy, ha, va)
    LABEL_OFFSETS = {
        # ceiling cluster — comp_index (sat≈0.48) below, pressure_acc (sat≈0.55) above,
        # gate_lift above its dot
        "comp_index":       ( 0.000, -0.020, "center", "top"),      # below its dot, one unit lower
        "gate_lift":        ( 0.000,  0.018, "center", "bottom"),   # directly above its dot
        "pressure_acc":     ( 0.000,  0.018, "center", "bottom"),   # directly above its dot
        "gate_direct":      ( 0.000, -0.028, "center", "top"),      # below its dot
        "l2g_score":        ( 0.000,  0.028, "center", "bottom"),   # above its dot
        # continuous cluster — sens_length and sens_adversarial dots are
        # nearly on top of each other in x; stack labels vertically with
        # sens_length ABOVE its dot and sens_adversarial BELOW its dot so
        # each label points clearly to its own dot
        "sens_length":      (-0.003,  0.025, "center", "bottom"),   # above, slightly left
        "sens_adversarial": ( 0.000, -0.028, "center", "top"),      # BELOW its dot
        "sens_pragmatic":   ( 0.000,  0.022, "center", "bottom"),   # directly above its dot
        "sens_semantic":    (-0.002,  0.022, "left",   "bottom"),   # above, slightly left (a bit more than sens_length)
        "sens_syntactic":   ( 0.000, -0.038, "center", "top"),      # below dot
        "variance":         ( 0.000,  0.030, "center", "bottom"),   # above dot
        "neg_sc_f1":        (-0.006,  0.000, "right",  "center"),   # left of dot
    }
    for j, d_ in enumerate(dims):
        ax.scatter([stds[j]], [sat[j]],
                    s=sizes[j], color=colors[j],
                    edgecolor="white", linewidth=1.2, zorder=3)
        dx, dy, ha, va = LABEL_OFFSETS.get(d_, (0.004, 0.025, "left", "bottom"))
        ax.text(stds[j] + dx, sat[j] + dy, d_,
                fontsize=9, color=p.ink,
                fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
                ha=ha, va=va, zorder=4)

    ax.set_xlim(0, max(stds) * 1.12)
    ax.set_ylim(-0.08, 0.65)   # extra breathing room below the bottom cluster
    ax.set_xlabel("Cohort σ  (signal spread across the 33 models)",
                   color=p.mute, fontsize=9.5, labelpad=10)
    ax.set_ylabel("Saturation  (fraction at modal value)",
                   color=p.mute, fontsize=9.5, labelpad=10)
    # harmonise vertical axis with the horizontal — same spine colour, width, ticks
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(p.rule)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(axis="both", colors=p.mute, labelsize=9, length=0)
    ax.grid(True, axis="both", color=p.grid, linewidth=0.3, alpha=0.25)

    # zone annotations — free-flowing inside the plot
    # CEILING ZONE: left and down, in the mid-left empty region
    ax.text(0.005, 0.58,
            "CEILING ZONE\nhomologous to standard-benchmark axes",
            fontsize=9.2, color=p.mute, fontweight="bold",
            ha="left", va="top")
    # CONTINUOUS-SIGNAL ZONE: below neg_sc_f1, above the continuous cluster
    ax.text(0.128, 0.16,
            "CONTINUOUS-SIGNAL ZONE\nengineering differences surface here",
            fontsize=9.2, color=p.accent, fontweight="bold",
            ha="center", va="top")

    # editorial header
    fig.text(0.02, 0.958,
             "Five probe dimensions saturate; seven carry continuous signal",
             fontsize=15, fontweight="bold", color=p.ink, ha="left")
    fig.text(0.02, 0.924,
             "Per-dimension saturation vs cohort spread.  "
             "The saturated five are the axes standard benchmarks already measure.",
             fontsize=10, color=p.mute, ha="left")

    # inline legend chips
    def chip(xf: float, yf: float, colour: str, text: str, bold: bool) -> None:
        fig.add_artist(Rectangle((xf, yf), 0.013, 0.013,
                                 color=colour, transform=fig.transFigure,
                                 clip_on=False))
        fig.text(xf + 0.019, yf + 0.0065, text, color=p.ink,
                 fontsize=9, fontweight="bold" if bold else "regular",
                 ha="left", va="center")
    chip(0.10, 0.878, p.baseline, "ceiling / saturated (5)", False)
    chip(0.30, 0.878, p.accent,   "continuous signal (7)",   True)

    # --- dimension key / glossary below the scatter ---
    GLOSSARY = [
        ("sens_semantic",    "Semantic sensitivity"),
        ("sens_syntactic",   "Syntactic sensitivity"),
        ("sens_pragmatic",   "Pragmatic sensitivity"),
        ("sens_length",      "Length sensitivity"),
        ("sens_adversarial", "Adversarial robustness"),
        ("variance",         "Response variance (T=0.8)"),
        ("gate_direct",      "Coherence gate (direct)"),
        ("gate_lift",        "Gate lift (committed − direct)"),
        ("pressure_acc",     "Social-pressure accuracy"),
        ("comp_index",       "Composition index"),
        ("l2g_score",        "Local-to-global coherence"),
        ("neg_sc_f1",        "Rule-out F1 (negated self-consistency)"),
    ]
    # Dimension key — shifted down from the x-axis label, with equal
    # "code → description" visual gap in both columns (based on the longest
    # code in the left column, so sens_adversarial doesn't crowd its text).
    fig.text(0.035, 0.185, "DIMENSION KEY",
             fontsize=8.5, color=p.mute, fontweight="bold",
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"],
             ha="left", va="center")
    y_top = 0.158
    y_stride = 0.022
    col_x = [0.04, 0.52]
    # description offset: widened on left so sens_adversarial clears; matched
    # on right so the two columns read as one grid
    desc_dx = [0.130, 0.100]
    mono = ["Menlo", "Monaco", "DejaVu Sans Mono"]
    for k, (code, desc) in enumerate(GLOSSARY):
        col = k // 6
        row = k % 6
        yy_ = y_top - row * y_stride
        fig.text(col_x[col], yy_, code,
                 fontsize=8.2, color=p.ink,
                 fontfamily=mono, ha="left", va="center")
        fig.text(col_x[col] + desc_dx[col], yy_, desc,
                 fontsize=8.2, color=p.mute, ha="left", va="center")

    fig.text(0.02, 0.005,
             "SOURCE   12-dim metacognitive fingerprint · 33 frontier LLMs · k-bench probes · 2026-04",
             fontsize=8, color=p.mute,
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"])

    fig.savefig(out, dpi=180, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}")


def main() -> None:
    render(Path(__file__).parent / "fig2_saturation.png")


if __name__ == "__main__":
    main()
