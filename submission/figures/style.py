"""Single-palette chassis, transparent background.

Designed to sit soothingly on a light canvas and remain legible on a
dark one — text is charcoal (not pure black), accents are saturated
enough to read on dark-mode surfaces without frying light-mode ones.

Colour language leans toward Google/DeepMind (deep blue primary,
muted red/green for secondary callouts) — the host competition's
family, not Anthropic's.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import matplotlib as mpl
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Palette:
    """Transparent-canvas palette, tuned for the actual Kaggle pages:
        light ≈ #F7F7F8 (off-white, warm)
        dark  ≈ #20232A (cool slate, ~L 0.02)
    Text colours biased slightly toward dark-mode visibility (the dev
    audience). Data elements are opaque so the page underneath is
    irrelevant to them."""
    name: str = "unified-transparent"
    # legacy fields kept for API compatibility
    panel: str = "#00000000"
    panel_alpha: float = 0.0
    # text / structure — pushed up in luminance from prior draft
    ink: str = "#7A8290"       # primary text, L≈0.20 · ~3.6:1 on both
    mute: str = "#8F97A4"      # axis labels, L≈0.27 · ~4.6:1 on dark
    rule: str = "#B0B6C0"      # divider rules — mid-gray
    grid: str = "#A4AAB4"      # gridlines (alpha further in rcParams)
    # data — saturated, opaque
    neutral: str = "#8896A8"
    baseline: str = "#B2B8C0"
    accent: str = "#3367D6"    # Google DeepMind deep blue
    accent_soft: str = "#7BA5D9"
    accent2: str = "#C5221F"
    # diverging heatmap — convention-aligned: BLUE for same/close, RED for different/far
    # endpoints mid-luminance so neither vanishes on off-white or dark pages
    heatmap_low: str = "#1F4D9B"    # blue — same / close
    heatmap_mid: str = "#BEC2C8"    # neutral slate — typical cross-lab distance
    heatmap_high: str = "#B73A3F"   # red — different / far
    heatmap_diagonal: str = "#8A8F98"  # self-identity — deliberately muted gray


PALETTE = Palette()

# Lab colours — muted on purpose so no one lab screams; visible on both modes
LAB_COLORS = {
    "Anthropic": "#C67048",   # terra — bumped saturation for light-mode visibility
    "OpenAI":    "#5A7DB0",   # slate blue
    "Gemini":    "#7F5BA6",   # soft purple
    "Gemma":     "#C89030",   # gold — bumped saturation for light-mode visibility
    "DeepSeek":  "#4F9480",   # teal
    "Qwen":      "#B0627A",   # muted rose
    "GLM":       "#88904F",   # olive
}

# Tag colours used by fig3's callouts and fig4's per-panel titles.
# Kept in sync across figs so the narrative reads as one palette.
# Tones nudged down from the vivid web-UI defaults so they don't strain
# against a dark Kaggle page.
CALLOUT_COLORS = {
    "cluster":  "#B56209",   # amber — cross-lab convergence ring
    "star":     "#5D2FA5",   # purple — scale-variant split (GPT-OSS)
    "triangle": "#0D7B70",   # teal — post-training rewrite (Qwen3-Next)
    "diamond":  "#9E1853",   # magenta — generational rewrite (Gemini 2.x)
}


def apply(p: Palette = PALETTE) -> None:
    """Install rcParams. Figure uses a translucent panel drawn as a
    rectangle patch (so the PNG preserves the alpha channel). On a light
    page the panel disappears; on a dark page it softens to a card."""
    mpl.rcParams.update({
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,

        "font.family": "sans-serif",
        "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 10,

        "axes.edgecolor": p.rule,
        "axes.linewidth": 0.8,
        "axes.labelcolor": p.mute,
        "axes.titlecolor": p.ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.titlelocation": "left",
        "axes.titlepad": 14,

        "xtick.color": p.mute,
        "ytick.color": p.ink,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,

        "grid.color": p.grid,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.55,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "axes.axisbelow": True,

        "text.color": p.ink,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def panel_background(fig, p: Palette = PALETTE) -> None:
    """No-op. Kept so existing call sites don't break; canvas is
    intentionally transparent so the Kaggle page bg shows through."""
    del fig, p


def editorial_header(fig, title: str, subtitle: str,
                     *, x: float = 0.02, top_y: float = 0.965,
                     p: Palette = PALETTE) -> None:
    fig.text(x, top_y, title,
             fontsize=15.5, fontweight="bold", color=p.ink, ha="left", va="top")
    fig.text(x, top_y - 0.05, subtitle,
             fontsize=10.5, color=p.mute, ha="left", va="top")
    fig.add_artist(Line2D([x, 0.98], [top_y - 0.08, top_y - 0.08],
                          color=p.rule, linewidth=0.6,
                          transform=fig.transFigure))


def editorial_footer(fig, source: str,
                     *, x: float = 0.02, y: float = 0.018,
                     p: Palette = PALETTE) -> None:
    fig.text(x, y, source, fontsize=8, color=p.mute,
             ha="left", va="bottom",
             fontfamily=["Menlo", "Monaco", "DejaVu Sans Mono"])


# ---------- display-name normalisation ------------------------------------

_MODEL_MAP: list[tuple[str, str]] = [
    # order matters — longest prefix first
    ("gpt-oss-120b",                     "GPT-OSS 120B"),
    ("gpt-oss-20b",                      "GPT-OSS 20B"),
    ("gpt-5.4-mini",                     "GPT-5.4 Mini"),
    ("gpt-5.4-nano",                     "GPT-5.4 Nano"),
    ("gpt-5.4",                          "GPT-5.4"),
    ("claude-sonnet-4-6",                "Claude Sonnet 4.6"),
    ("claude-sonnet-4",                  "Claude Sonnet 4"),
    ("claude-opus-4-6",                  "Claude Opus 4.6"),
    ("claude-opus-4-5",                  "Claude Opus 4.5"),
    ("claude-opus-4-1",                  "Claude Opus 4.1"),
    ("claude-haiku-4-5",                 "Claude Haiku 4.5"),
    ("gemini-3.1-pro-preview",           "Gemini 3.1 Pro"),
    ("gemini-3.1-flash-lite-preview",    "Gemini 3.1 Flash Lite"),
    ("gemini-3-flash-preview",           "Gemini 3 Flash"),
    ("gemini-2.5-pro",                   "Gemini 2.5 Pro"),
    ("gemini-2.5-flash",                 "Gemini 2.5 Flash"),
    ("gemini-2.0-flash-lite",            "Gemini 2.0 Flash Lite"),
    ("gemini-2.0-flash",                 "Gemini 2.0 Flash"),
    ("gemma-4-26b-a4b",                  "Gemma 4 26B"),
    ("gemma-4-31b",                      "Gemma 4 31B"),
    ("gemma-3-27b",                      "Gemma 3 27B"),
    ("gemma-3-12b",                      "Gemma 3 12B"),
    ("gemma-3-4b",                       "Gemma 3 4B"),
    ("gemma-3-1b",                       "Gemma 3 1B"),
    ("deepseek-v3.2",                    "DeepSeek V3.2"),
    ("deepseek-v3.1",                    "DeepSeek V3.1"),
    ("deepseek-r1-0528",                 "DeepSeek R1"),
    ("qwen3-next-80b-a3b-instruct",      "Qwen3-Next 80B Instruct"),
    ("qwen3-next-80b-a3b-thinking",      "Qwen3-Next 80B Thinking"),
    ("qwen3-235b-a22b-instruct-2507",    "Qwen3 235B Instruct"),
    ("qwen3-coder-480b-a35b-instruct",   "Qwen3-Coder 480B"),
    ("glm-5",                            "GLM-5"),
]


def prettify(model_id: str) -> str:
    """Raw model id → properly-cased display name."""
    stem = model_id.split("/")[-1].split("@")[0]
    stem = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", stem)
    for raw, pretty in _MODEL_MAP:
        if raw in stem:
            return pretty
    return stem
