"""Lab-meeting figure: per-language wrong-language rate and chrF change for recipe conditions C1-C4.

Reads results/grpo_recipe_result.json and per-run chrF from results/grpo_reference_eval.json. Writes figures/lab/recipe_wrong_language.{png,pdf}.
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

REF = json.loads((ROOT / "results/grpo_reference_eval.json").read_text())["runs"]
wrong, chrf = {}, {}  # (condition, language, seed) -> value; seeds are shown separately, never averaged
for run_id, run in R["runs"].items():
    key = run["reused_from"] or f"grpo_recipe/{run_id}"
    cell = (run["condition"], run["target"], run["seed"])
    if run["target"] not in LANGS:
        continue
    assert cell not in wrong, cell
    wrong[cell] = 100 * run["indicator_final"]["wrong_language_rate"]
    chrf[cell] = REF[key]["delta_chrf"]
SEEDS = sorted({k[2] for k in wrong})
for c, _, _ in CONDS:
    for l in LANGS:
        for sd in SEEDS:
            assert (c, l, sd) in wrong, (c, l, sd)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
x = np.arange(len(LANGS))
w = 0.19
sw = w / len(SEEDS)  # one thin bar per seed inside each condition slot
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
    for j, sd in enumerate(SEEDS):
        ax.bar(pos + (j - 0.5) * sw, [wrong[(c, l, sd)] for l in LANGS], sw * 0.85, color=col,
               label=label if j == 0 else None, zorder=2)
ax.set_ylim(0, 105)
ax.set_ylabel("outputs in the wrong language after training (%)")
ax.set_title("Wrong-language output (each thin bar = one seed)", loc="left", color=TEXT, fontsize=12)

ax = axes[1]
for i, (c, label, col) in enumerate(CONDS):
    pos = x + (i - 1.5) * w
    for j, sd in enumerate(SEEDS):
        ax.bar(pos + (j - 0.5) * sw, [chrf[(c, l, sd)] for l in LANGS], sw * 0.85, color=col, zorder=2)
ax.axhline(0, color=TEXT2, lw=1)
ax.set_ylabel("chrF change, end minus start of training")
ax.set_title("Reference-based quality change (chrF, each thin bar = one seed)", loc="left", color=TEXT, fontsize=12)

fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Wrong-language collapse in Swahili and Zulu: MetricX-24 alone in both seeds, "
             "unguarded ensemble in one, guarded never", x=0.01, ha="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.915, "GRPO on Qwen2.5-7B-Instruct, 500 steps; grey band = low-resource targets. The other unguarded seed left 24-31% of Swahili/Zulu untranslated instead. "
         "", fontsize=10, color=TEXT2)
fig.tight_layout(rect=(0, 0.07, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"recipe_wrong_language.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print(OUT / "recipe_wrong_language.png")
