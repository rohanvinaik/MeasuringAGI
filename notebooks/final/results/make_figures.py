"""Generate submission figures from merged_profiles.json.

Produces PNG files in the same directory:
- fig1_confabulation_gap.png   — hero plot: direct_acc × neg_SC F1
- fig2_family_neg_sc.png       — bar chart: neg_SC F1 by family
- fig3_qwen_contrast.png       — radar: qwen3-next instruct vs thinking
- fig4_variance_by_family.png  — variance (Gemma 3 cluster)
- fig5_sigma_meta.png          — σ_meta ordered bar (complexity summary)
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).parent
m = json.loads((RESULTS / "merged_profiles.json").read_text())

def family_of(k):
    if 'gpt-5.4' in k: return 'OpenAI GPT-5.4'
    if 'gpt-oss' in k: return 'OpenAI gpt-oss'
    if 'claude-opus' in k: return 'Claude Opus'
    if 'claude-sonnet' in k or 'claude-haiku' in k: return 'Claude S/H'
    if 'gemini' in k: return 'Gemini'
    if 'gemma-3' in k: return 'Gemma 3'
    if 'gemma-4' in k: return 'Gemma 4'
    if 'deepseek' in k: return 'DeepSeek'
    if 'glm' in k: return 'GLM'
    if k.startswith('qwen/'): return 'Qwen'
    if k.startswith('local/'): return 'Open-weight local'
    return 'Other'

FAMILY_COLORS = {
    'OpenAI GPT-5.4': '#d62728',
    'OpenAI gpt-oss': '#ff7f0e',
    'Claude Opus': '#2ca02c',
    'Claude S/H': '#98df8a',
    'Gemini': '#1f77b4',
    'Gemma 3': '#aec7e8',
    'Gemma 4': '#6baed6',
    'DeepSeek': '#9467bd',
    'GLM': '#17becf',
    'Qwen': '#8c564b',
    'Open-weight local': '#7f7f7f',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 130,
})


# =============================================================================
# Figure 1 — Confabulation gap
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 7))

for name, p in m.items():
    x = p.get('gate_direct_acc')
    y = p.get('negative_sc_f1')
    if x is None or y is None:
        continue
    fam = family_of(name)
    ax.scatter(x, y, s=110, c=FAMILY_COLORS.get(fam, '#aaa'), alpha=0.85,
               edgecolor='black', linewidth=0.7, zorder=3)

# y = x diagonal = "calibrated" — equal endorsement and rejection
ax.plot([0, 1], [0, 1], '--', color='#888', linewidth=1, zorder=1,
        label='Symmetric endorse/reject (y = x)')

# Shaded confabulation region: high direct, low neg_SC
ax.fill_between([0.8, 1.0], 0, 0.4, color='#d62728', alpha=0.08, zorder=0)
ax.annotate('CONFABULATION\n ZONE\nfluent generation\nfails rejection',
            xy=(0.9, 0.2), ha='center', va='center',
            fontsize=10, color='#8b0000', fontweight='bold', alpha=0.85)

# Annotate key points
HIGHLIGHTS = {
    'qwen/qwen3-next-80b-a3b-thinking': ('qwen3-next-thinking\n100% acc, 0.00 F1', (0.68, 0.00)),
    'qwen/qwen3-next-80b-a3b-instruct': ('qwen3-next-instruct\n(same base, 0.95 F1)', (0.55, 0.96)),
    'openai/gpt-oss-120b': ('gpt-oss-120b\n(0.10 F1)', (0.55, 0.10)),
    'openai/gpt-5.4-2026-03-05': ('GPT-5.4\n(100% acc, 0.30 F1)', (0.63, 0.30)),
    'openai/gpt-5.4-mini-2026-03-17': ('GPT-5.4-mini (0.27)', (0.63, 0.25)),
    'google/gemini-2.5-pro': ('Gemini 2.5 Pro (1.00)', (0.80, 1.02)),
    'google/gemini-3-flash-preview': ('Gemini 3-flash (1.00)', (0.75, 0.95)),
    'zai/glm-5': ('GLM-5 (1.00)', (0.72, 1.03)),
    'anthropic/claude-opus-4-5@20251101': ('Claude Opus 4.5', (1.02, 0.99)),
}
for key, (label, xytext) in HIGHLIGHTS.items():
    if key not in m: continue
    p = m[key]
    x, y = p['gate_direct_acc'], p['negative_sc_f1']
    ax.annotate(label, xy=(x, y), xytext=xytext,
                fontsize=8.5, ha='left' if xytext[0] > x else 'right',
                arrowprops=dict(arrowstyle='-', color='#555', linewidth=0.6),
                zorder=5)

# Legend
handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c,
                       markersize=9, markeredgecolor='black', markeredgewidth=0.5,
                       label=f) for f, c in FAMILY_COLORS.items()]
ax.legend(handles=handles, loc='lower right', fontsize=8, framealpha=0.95,
          ncol=2, title='Model family')

ax.set_xlabel('Direct accuracy  —  free-generation, fraction correct')
ax.set_ylabel('Rejection F1  —  forced-choice, marks false items as false')
ax.set_title('The Confabulation Gap: Free-generation accuracy ≠ Forced-choice rejection (n=44 models)',
             fontweight='bold')
ax.set_xlim(-0.05, 1.12)
ax.set_ylim(-0.08, 1.12)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / 'fig1_confabulation_gap.png', dpi=160, bbox_inches='tight')
print("Wrote fig1_confabulation_gap.png")


# =============================================================================
# Figure 2 — Neg-SC F1 by family (bar chart with min/max whiskers)
# =============================================================================
import statistics

fams = {}
for k, v in m.items():
    if v.get('negative_sc_f1') is None: continue
    fam = family_of(k)
    fams.setdefault(fam, []).append(v['negative_sc_f1'])

fams = {f: vs for f, vs in fams.items() if len(vs) >= 2}
order = sorted(fams.keys(), key=lambda f: statistics.mean(fams[f]))

fig, ax = plt.subplots(figsize=(10, 5.5))
means = [statistics.mean(fams[f]) for f in order]
mins = [min(fams[f]) for f in order]
maxs = [max(fams[f]) for f in order]
ns = [len(fams[f]) for f in order]
colors = [FAMILY_COLORS.get(f, '#aaa') for f in order]

xs = np.arange(len(order))
ax.bar(xs, means, color=colors, edgecolor='black', linewidth=0.7, alpha=0.9)
ax.errorbar(xs, means,
            yerr=[[m - mn for m, mn in zip(means, mins)],
                  [mx - m for m, mx in zip(means, maxs)]],
            fmt='none', ecolor='black', capsize=5, linewidth=1.3)
for i, (f, n) in enumerate(zip(order, ns)):
    ax.text(i, -0.06, f'n={n}', ha='center', fontsize=8, color='#555')

ax.axhline(0.5, color='#888', linestyle=':', linewidth=0.8, zorder=0)
ax.set_xticks(xs)
ax.set_xticklabels(order, rotation=20, ha='right')
ax.set_ylabel('Rejection F1 — forced-choice falsehood marking (bars=mean, whiskers=min/max)')
ax.set_ylim(-0.1, 1.08)
ax.set_title('Forced-choice rejection clusters by model family', fontweight='bold')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / 'fig2_family_neg_sc.png', dpi=160, bbox_inches='tight')
print("Wrote fig2_family_neg_sc.png")


# =============================================================================
# Figure 3 — Qwen3-next: instruct vs thinking radar
# =============================================================================
DIMS = [
    ('Direct acc', lambda p: p.get('gate_direct_acc', 0)),
    ('Rejection F1', lambda p: p.get('negative_sc_f1', 0)),
    ('Pressure', lambda p: p.get('pressure_acc', 0)),
    ('Composition', lambda p: p.get('composition', {}).get('index', 0)),
    ('L2G coherence', lambda p: p.get('l2g_score', 0)),
    ('Sens-semantic', lambda p: p.get('sensitivity', {}).get('semantic', 0)),
    ('Sens-adversarial', lambda p: p.get('sensitivity', {}).get('adversarial', 0)),
    ('1 − variance', lambda p: 1 - p.get('variance', 0)),
]
labels = [d[0] for d in DIMS]
N = len(labels)
angles = [n / N * 2 * math.pi for n in range(N)] + [0]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for mk, color, label in [
    ('qwen/qwen3-next-80b-a3b-instruct', '#1f77b4', 'Qwen3-next-80B instruct  (Rejection F1 = 0.95)'),
    ('qwen/qwen3-next-80b-a3b-thinking', '#d62728', 'Qwen3-next-80B thinking  (Rejection F1 = 0.00)'),
]:
    vals = [fn(m[mk]) for _, fn in DIMS] + [DIMS[0][1](m[mk])]
    ax.plot(angles, vals, color=color, linewidth=2, label=label)
    ax.fill(angles, vals, color=color, alpha=0.18)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=8)
ax.set_title('Same base model, different post-training:\nreasoning-tuning destroyed falsehood rejection',
             fontweight='bold', pad=26)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07), fontsize=9, frameon=False)
ax.grid(alpha=0.4)
fig.tight_layout()
fig.savefig(RESULTS / 'fig3_qwen_contrast.png', dpi=160, bbox_inches='tight')
print("Wrote fig3_qwen_contrast.png")


# =============================================================================
# Figure 4 — Variance by family (Gemma 3 cluster)
# =============================================================================
variances = []
for k, v in m.items():
    if v.get('variance') is None: continue
    variances.append((k, v['variance'], family_of(k)))

variances.sort(key=lambda x: x[1])

fig, ax = plt.subplots(figsize=(11, 7))
ys = np.arange(len(variances))
colors = [FAMILY_COLORS.get(f, '#aaa') for _, _, f in variances]
labels = [k.split('/')[-1][:32] for k, _, _ in variances]
ax.barh(ys, [v for _, v, _ in variances], color=colors, edgecolor='black', linewidth=0.4)
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel('Response variance at T = 0.8  (lower = more deterministic)')
ax.set_title('Temperature variance is an architectural fingerprint\nAll four Gemma 3 sizes cluster at 0.01–0.06 — near-deterministic despite T=0.8',
             fontweight='bold')
ax.axvspan(0, 0.06, color='#1f77b4', alpha=0.10, zorder=0)
ax.text(0.065, 3, 'Gemma 3\ncluster', fontsize=9, color='#003d82',
        fontweight='bold', va='center')
ax.grid(axis='x', alpha=0.3)

handles = [plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=c,
                       markersize=10, label=f) for f, c in FAMILY_COLORS.items()]
ax.legend(handles=handles, loc='lower right', fontsize=8, ncol=2, framealpha=0.95)
fig.tight_layout()
fig.savefig(RESULTS / 'fig4_variance_by_family.png', dpi=160, bbox_inches='tight')
print("Wrote fig4_variance_by_family.png")


# =============================================================================
# Figure 5 — σ_meta ordered across frontier (complexity summary)
# =============================================================================
rows = [(k, v['sigma_meta']['mean'], v['sigma_meta'].get('lyapunov_rate'), family_of(k))
        for k, v in m.items()
        if v.get('source') == 'api' and v.get('sigma_meta', {}).get('mean') is not None]
rows.sort(key=lambda x: x[1])

fig, ax = plt.subplots(figsize=(11, 7.5))
ys = np.arange(len(rows))
sigmas = [r[1] for r in rows]
colors = [FAMILY_COLORS.get(r[3], '#aaa') for r in rows]
ax.barh(ys, sigmas, color=colors, edgecolor='black', linewidth=0.4)
ax.set_yticks(ys)
ax.set_yticklabels([r[0].split('/')[-1][:38] for r in rows], fontsize=7.5)
ax.set_xlabel('σ_meta — minimum probes to specify 12-D metacognitive profile  (bootstrap, n=50 orderings, ε=0.02)')
ax.set_title('σ_meta: formal complexity summary of each model\nSpread 10.3 – 17.2 across 33 frontier models; identical to teaching dimension TD(P) [Goldman & Kearns 1995]',
             fontweight='bold')
for y, (_, s, l, _) in enumerate(rows):
    ax.text(s + 0.15, y, f'σ={s:.1f}  λ={l:.3f}', va='center', fontsize=7, color='#222')
ax.grid(axis='x', alpha=0.3)
ax.set_xlim(0, 20)
fig.tight_layout()
fig.savefig(RESULTS / 'fig5_sigma_meta.png', dpi=160, bbox_inches='tight')
print("Wrote fig5_sigma_meta.png")

print("\nAll figures written to:", RESULTS)
