"""Lab-meeting figure: per-language wrong-language rate and chrF change for recipe conditions C1-C4.

Reads results/grpo_recipe_result.json only. Writes figures/lab/recipe_wrong_language.{png,pdf}.
Not a paper figure (paper numbers go through paper_stats.json).
"""
import collections
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/grpo_recipe_result.json").read_text())
OUT = ROOT / "figures/lab"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = ["German", "Spanish", "Russian", "Chinese", "Japanese", "Swahili", "Zulu"]
CONDS = [  # fixed categorical order (validated: dataviz validate_palette.js, light mode)
    ("C1_best_single", "C1  best single reward (MetricX-24)", "#257de0"),
    ("C2_practice", "C2  ensemble + language check", "#f47230"),
    ("C3_audit_guided", "C3  ensemble + audit-chosen guards", "#00b894"),
    ("C4_unguarded", "C4  ensemble, no guards", "#f2a600"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

wrong = collections.defaultdict(list)
for run in R["runs"].values():
    wrong[(run["condition"], run["target"])].append(100 * run["indicator_final"]["wrong_language_rate"])
chrf = {(c, l): R["quality_by_condition"][c]["by_target"][l]["chrf_change"]
        for c, _, _ in CONDS for l in LANGS}
for c, _, _ in CONDS:
    for l in LANGS:
        assert len(wrong[(c, l)]) == 2, (c, l, wrong[(c, l)])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
x = np.arange(len(LANGS))
w = 0.19
for ax in axes:
    ax.set_xticks(x, LANGS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.axvspan(4.5, 6.5, color="#f5f5f5", zorder=0)

ax = axes[0]
for i, (c, label, col) in enumerate(CONDS):
    pos = x + (i - 1.5) * w
    means = [np.mean(wrong[(c, l)]) for l in LANGS]
    ax.bar(pos, means, w * 0.9, color=col, label=label, zorder=2)
    for p, l in zip(pos, LANGS):
        ax.scatter([p, p], wrong[(c, l)], s=16, color="white", edgecolor=TEXT, lw=0.8, zorder=3)
ax.set_ylim(0, 105)
ax.set_ylabel("outputs in the wrong language after training (%)")
ax.set_title("Wrong-language output (bar = mean of 2 seeds, dots = seeds)", loc="left", color=TEXT, fontsize=12)

ax = axes[1]
for i, (c, label, col) in enumerate(CONDS):
    pos = x + (i - 1.5) * w
    ax.bar(pos, [chrf[(c, l)] for l in LANGS], w * 0.9, color=col, zorder=2)
ax.axhline(0, color=TEXT2, lw=1)
ax.set_ylabel("chrF change, end minus start of training")
ax.set_title("Reference-based quality change (chrF)", loc="left", color=TEXT, fontsize=12)

fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle("MetricX-24 alone drives Swahili and Zulu into the wrong language; "
             "guarding the ensemble prevents it", x=0.01, ha="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.915, "GRPO on Qwen2.5-7B-Instruct, 500 steps, 2 seeds per cell; grey band = low-resource targets. "
         "Source: results/grpo_recipe_result.json", fontsize=10, color=TEXT2)
fig.tight_layout(rect=(0, 0.07, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"recipe_wrong_language.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print(OUT / "recipe_wrong_language.png")
