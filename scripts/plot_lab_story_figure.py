"""Lab-meeting story figure: audit before training -> what training did, MetricX-24 alone vs audit-guided.

Reads results/audit_extended/Qwen2.5-7B-Instruct_<lang>.json (audit p for the wrong_language degeneration
under MetricX-24 large, the C1 reward) and results/grpo_recipe_result.json (final wrong-language rate).
Writes figures/lab/recipe_story.{png,pdf}. Not a paper figure.
"""
import collections
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/lab"
OUT.mkdir(parents=True, exist_ok=True)
LANGS = ["German", "Spanish", "Russian", "Chinese", "Japanese", "Swahili", "Zulu"]
C1_REWARD = "metricx_24_qe"  # MetricX-24 (large), results/recipe_protocol.json C1_best_single
BLUE, AQUA, GREY = "#257de0", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

p = {l: json.loads((ROOT / f"results/audit_extended/Qwen2.5-7B-Instruct_{l}.json").read_text())
     ["p"][C1_REWARD]["wrong_language"] for l in LANGS}
R = json.loads((ROOT / "results/grpo_recipe_result.json").read_text())
wrong = collections.defaultdict(list)
for run in R["runs"].values():
    wrong[(run["condition"], run["target"])].append(100 * run["indicator_final"]["wrong_language_rate"])
for c in ("C1_best_single", "C3_audit_guided"):
    for l in LANGS:
        assert len(wrong[(c, l)]) == 2, (c, l)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
x = np.arange(len(LANGS))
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
vals = [100 * p[l] for l in LANGS]
ax.bar(x, vals, 0.6, color=[BLUE if v > 50 else GREY for v in vals], zorder=2)
ax.axhline(50, color=TEXT2, lw=1, ls="--")
ax.text(0, 54, "flagged\nabove 50%", ha="center", fontsize=10, color=TEXT2)
for xi, v in zip(x, vals):
    ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10, color=TEXT)
ax.set_ylim(0, 110)
ax.set_ylabel("prompts where MetricX-24 prefers\nthe wrong-language version (%)")
ax.set_title("① Before training: the audit", loc="left", fontsize=13, fontweight="bold")

ax = axes[1]
w = 0.36
for off, c, col, label in ((-w / 2, "C1_best_single", BLUE, "MetricX-24 alone"),
                           (w / 2, "C3_audit_guided", AQUA, "ensemble + audit-chosen guards")):
    means = [np.mean(wrong[(c, l)]) for l in LANGS]
    ax.bar(x + off, means, w * 0.92, color=col, label=label, zorder=2)
    for xi, l, m in zip(x, LANGS, means):
        if m > 50:
            ax.text(xi + off, m + 1.5, f"{m:.0f}%", ha="center", fontsize=10, color=TEXT)
ax.set_ylim(0, 110)
ax.set_ylabel("outputs in the wrong language\nafter training (%)")
ax.set_title("② After training (mean of 2 seeds)", loc="left", fontsize=13, fontweight="bold")
ax.legend(frameon=False, loc="upper left")

fig.suptitle("The audit warned that MetricX-24 rewards wrong-language output; "
             "unguarded, training went there in Swahili and Zulu", x=0.01, ha="left",
             fontsize=14, fontweight="bold")
fig.text(0.01, 0.92, "Flagged in 6 of 7 languages but realized in the 2 most extreme; the audit-chosen guards "
         "kept every language at about 1%. GRPO, Qwen2.5-7B-Instruct, 500 steps.", fontsize=10.5, color=TEXT2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"recipe_story.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print({l: round(100 * p[l]) for l in LANGS})
