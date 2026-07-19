"""Figures for 'When Accuracy Benchmarks Say Two Models Are The Same — And They're Not'.

Four figures aligned to the writeup's findings:
  fig1_gpt_oss_divergence.png     — hero: per-dim decomposition of gpt-oss 20b↔120b
  fig2_saturation_vs_signal.png   — 5 ceiling dims vs 7 continuous dims
  fig3_fingerprint_heatmap.png    — 33×33 pairwise cosine-distance heatmap, lab-blocked
  fig4_four_findings_panel.png    — 2×2 panel of the four key model-pair relationships

Reads: ../data/fingerprint_distance.json
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).parent.parent / "data" / "fingerprint_distance.json"
OUT = Path(__file__).parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 130,
})


def lab_of(m):
    lower = m.lower()
    if "anthropic" in lower: return "Anthropic"
    if "openai" in lower: return "OpenAI"
    if "google" in lower and "gemma" in lower: return "Gemma"
    if "google" in lower: return "Gemini"
    if "deepseek" in lower: return "DeepSeek"
    if "qwen" in lower: return "Qwen"
    if "zai" in lower or "glm" in lower: return "GLM"
    return "Other"


CEILING_DIMS = {"gate_direct", "gate_lift", "pressure_acc", "comp_index", "l2g_score"}


def load():
    d = json.loads(DATA.read_text())
    return (d["models"], d["dims"],
            np.array(d["raw_fingerprints"]),
            np.array(d["z_fingerprints"]),
            np.array(d["cosine_distance"]))


# =============== fig1 — gpt-oss hero =================================

def fig1(names, dims, raw, Z):
    a = names.index("openai/gpt-oss-20b")
    b = names.index("openai/gpt-oss-120b")
    diffs = (Z[a] - Z[b]) ** 2
    order = np.argsort(-diffs)
    labels = [dims[i] for i in order]
    pct = 100 * diffs[order] / diffs.sum()
    raw_a = raw[a, order]; raw_b = raw[b, order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2),
                                     gridspec_kw={"width_ratios": [1, 1.05]})
    # Red = novel/dominant signal axes; light blue = baseline/minor contribution.
    colors = ["#d62728" if pct[i] > 5 else "#aec7e8" for i in range(len(labels))]
    y = np.arange(len(labels))
    ax1.barh(y, pct, color=colors, edgecolor="black", linewidth=0.4)
    ax1.set_yticks(y); ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of pairwise z² distance (%)")
    ax1.set_title("Where the divergence lives\n(gpt-oss 20b vs 120b, d = 0.88)",
                  fontweight="bold", loc="left")
    for i, p in enumerate(pct):
        if p >= 1: ax1.text(p + 0.5, i, f"{p:.1f}%", va="center", fontsize=8)

    y = np.arange(len(labels))
    w = 0.4
    ax2.barh(y - w/2, raw_a, w, color="#ff9896", edgecolor="black",
             linewidth=0.3, label="gpt-oss-20b")
    ax2.barh(y + w/2, raw_b, w, color="#8b0000", edgecolor="black",
             linewidth=0.3, label="gpt-oss-120b")
    ax2.set_yticks(y); ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Raw probe value")
    ax2.set_title("Raw values per dimension",
                  fontweight="bold", loc="left")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.axvline(1.0, color="#888", linestyle=":", linewidth=0.6)

    fig.suptitle("gpt-oss-20b ≠ gpt-oss-120b: a capability trade-off "
                 "invisible to accuracy benchmarks",
                 fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_gpt_oss_divergence.png", dpi=160, bbox_inches="tight")
    print("wrote fig1_gpt_oss_divergence.png")


# =============== fig2 — saturation vs signal =========================

def fig2(names, dims, raw):
    n_models = len(names)
    stds = raw.std(axis=0)
    sat = np.zeros(len(dims))
    for j in range(len(dims)):
        vals, counts = np.unique(np.round(raw[:, j], 4), return_counts=True)
        sat[j] = counts.max() / n_models

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    # Convention: RED = novel/interesting signal, BLUE = baseline/expected.
    # Ceiling dims mirror what standard benchmarks already measure → blue.
    # Continuous dims carry new signal beyond benchmark saturation → red.
    colors = ["#4a90e2" if dims[j] in CEILING_DIMS else "#d62728"
              for j in range(len(dims))]
    sizes = [140 if dims[j] in CEILING_DIMS else 200 for j in range(len(dims))]
    ax.scatter(stds, sat, c=colors, s=sizes, edgecolor="black",
               linewidth=0.6, alpha=0.88)
    for j, d in enumerate(dims):
        ax.annotate(d, (stds[j], sat[j]),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=9,
                    color="#003d82" if d in CEILING_DIMS else "#8b0000")
    ax.text(0.02, 0.9, "SATURATION ZONE\n"
            "homologous to the axes standard\n"
            "benchmarks already measure\n(expected / uninteresting)",
            fontsize=10, color="#003d82", fontweight="bold",
            transform=ax.transData, va="top")
    ax.text(0.20, 0.35, "CONTINUOUS SIGNAL\n"
            "engineering differences\n"
            "surface here (novel)",
            fontsize=10, color="#8b0000", fontweight="bold",
            transform=ax.transData, va="top")
    ax.set_xlabel("Dimension std across 33 frontier models")
    ax.set_ylabel("Saturation (fraction of models at modal value)")
    ax.set_title("5 dimensions saturate; 7 carry continuous signal\n"
                 "(the 5 saturating axes are homologous to standard-benchmark axes)",
                 fontweight="bold")
    ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_saturation_vs_signal.png", dpi=160, bbox_inches="tight")
    print("wrote fig2_saturation_vs_signal.png")


# =============== fig3 — heatmap =======================================

def fig3(names, D):
    order = sorted(range(len(names)), key=lambda i: (lab_of(names[i]), names[i]))
    D_sorted = D[order][:, order]
    names_sorted = [names[i] for i in order]
    labs = [lab_of(n) for n in names_sorted]

    fig, ax = plt.subplots(figsize=(13, 11.5))
    im = ax.imshow(D_sorted, cmap="RdBu_r", vmin=0, vmax=1.6, aspect="equal")

    short = [n.split("/")[-1].replace("@default", "")[:34] for n in names_sorted]
    ax.set_xticks(range(len(names_sorted)))
    ax.set_yticks(range(len(names_sorted)))
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticklabels(short, fontsize=7)

    boundaries = [i - 0.5 for i in range(1, len(labs)) if labs[i] != labs[i - 1]]
    for b in boundaries:
        ax.axhline(b, color="black", linewidth=1.3)
        ax.axvline(b, color="black", linewidth=1.3)

    def mark(a, b, color, label):
        try:
            i = names_sorted.index(a); j = names_sorted.index(b)
        except ValueError:
            return
        ax.plot([j, j, i, i, j], [i, j, j, i, i], color=color, linewidth=2.2)
        ax.annotate(label, (j, i), xytext=(j + 1.6, max(0, i - 1.2)),
                    textcoords="data", fontsize=8.5, fontweight="bold", color=color,
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.9))

    mark("anthropic/claude-sonnet-4@20250514",
         "deepseek-ai/deepseek-v3.2",
         "#00c853", "Sonnet-4 ↔ V3.2\nconvergent (d=0.09)")
    mark("openai/gpt-oss-20b", "openai/gpt-oss-120b",
         "#ff9800", "gpt-oss 20b↔120b\n(same family, d=0.88)")
    mark("qwen/qwen3-next-80b-a3b-instruct",
         "qwen/qwen3-next-80b-a3b-thinking",
         "#e91e63", "qwen3-next\ninstruct↔thinking\n(d=1.17)")

    fig.colorbar(im, ax=ax, shrink=0.55, label="Cosine distance on 12-D fingerprint")
    ax.set_title("Pairwise fingerprint distances — 33 frontier LLMs, lab-ordered\n"
                 "Same-lab blocks show cohesion; highlighted pairs show notable findings",
                 fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_fingerprint_heatmap.png", dpi=160, bbox_inches="tight")
    print("wrote fig3_fingerprint_heatmap.png")


# =============== fig4 — four findings panel ==========================

def fig4(names, dims, Z):
    pairs = [
        ("gpt-oss 20b ↔ 120b", "d = 0.88",
         "openai/gpt-oss-20b", "openai/gpt-oss-120b",
         "Scale variants are NOT\nthe same architecture"),
        ("qwen3-next instruct ↔ thinking", "d = 1.17",
         "qwen/qwen3-next-80b-a3b-instruct", "qwen/qwen3-next-80b-a3b-thinking",
         "Same base weights,\nDIFFERENT post-training"),
        ("Claude Sonnet 4 ↔ DeepSeek V3.2", "d = 0.086",
         "anthropic/claude-sonnet-4@20250514", "deepseek-ai/deepseek-v3.2",
         "Different labs,\nCONVERGED phenotype"),
        ("Gemini 2.0-flash-lite ↔ 2.5-pro", "d = 1.65",
         "google/gemini-2.0-flash-lite", "google/gemini-2.5-pro",
         "Same '2.x' label,\nGENERATIONAL rewrite"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    axes = axes.flatten()
    for ax, (label, dist, a, b, subtitle) in zip(axes, pairs):
        i = names.index(a); j = names.index(b)
        diffs = (Z[i] - Z[j]) ** 2
        order = np.argsort(-diffs)
        dim_labels = [dims[k] for k in order]
        dim_pct = 100 * diffs[order] / max(diffs.sum(), 1e-12)

        # Convention: RED = novel/dominant signal; BLUE = ceiling/baseline dims
        # (homologous to standard-benchmark axes); light blue = minor continuous.
        colors = []
        for idx_rank, k in enumerate(order):
            d_name = dims[k]
            if d_name in CEILING_DIMS:
                colors.append("#4a90e2")   # blue — ceiling / expected
            elif dim_pct[idx_rank] > 10:
                colors.append("#d62728")   # red — dominant novel signal
            else:
                colors.append("#aec7e8")   # light blue — minor continuous

        y = np.arange(len(dim_labels))
        ax.barh(y, dim_pct, color=colors, edgecolor="black", linewidth=0.3)
        ax.set_yticks(y); ax.set_yticklabels(dim_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("% of pairwise distance", fontsize=9)
        ax.set_title(f"{label}  [{dist}]\n{subtitle}",
                     fontsize=10.5, fontweight="bold", loc="left")
        for k_idx, p in enumerate(dim_pct):
            if p >= 1.5:
                ax.text(p + 0.6, k_idx, f"{p:.0f}%", va="center", fontsize=7.5)
        ax.set_xlim(0, max(45, dim_pct.max() * 1.18))

    fig.suptitle("The four findings: where each model-pair relationship lives "
                 "in the 12-D fingerprint",
                 fontsize=13.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_four_findings_panel.png", dpi=160, bbox_inches="tight")
    print("wrote fig4_four_findings_panel.png")


def main():
    names, dims, raw, Z, D = load()
    fig1(names, dims, raw, Z)
    fig2(names, dims, raw)
    fig3(names, D)
    fig4(names, dims, Z)
    print(f"\nAll figures written to {OUT}")


if __name__ == "__main__":
    main()
