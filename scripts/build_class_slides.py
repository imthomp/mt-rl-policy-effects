"""Slide-sized figures and macros for the CS 401R talk (paper/class_slides/).

Recomputed from the same raw files as src/build_class_report.py, drawn larger and simpler for projection:
  fig_bandit_slide.pdf    exact-gradient bandit: mean and min-max range over runs of the learned reward and of
                          human-rated quality (results/bandit_seeds/seed_*.json)
  fig_gujarati_slide.pdf  English-Gujarati follow-up: change in over-translation under no guard, a language filter
                          and the audit's guards, one dot per seed (results/recipe_extension_result.json)
  generated_bandit.tex    macros: bandit actions, contexts, runs
Colours: Okabe-Ito blue (#0072B2, intended or fine) and vermilion (#D55E00, the problem), as the slide theme.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/class_slides"
BLUE, VERM, GREY, INK, MUTED, GRID = "#0072B2", "#D55E00", "#9AA0A6", "#1A1A1A", "#5F6368", "#E3E5E8"


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelcolor=INK)


def bandit() -> dict:
    files = sorted(glob.glob(str(ROOT / "results/bandit_seeds/seed_*.json")))
    proxy, human, steps, uniform, env = [], [], None, None, None
    for f in files:
        run = json.loads(Path(f).read_text())["contextual_bandit"]
        env = env or run["environment"]
        if run["environment"] != env:
            raise AssertionError("bandit environment differs across reward seeds")
        for v in run["conditions"].values():
            rows = v["trajectories"]["exact"]
            s = [r["step"] for r in rows]
            if steps is not None and s != steps:
                raise AssertionError("runs use different step grids")
            steps = s
            proxy.append([r["test"]["standardized_proxy"] for r in rows])
            human.append([r["test"]["human_cesa"] for r in rows])
            uniform = v["baselines"]["test"]["uniform"]["human_cesa"]
    proxy, human = np.array(proxy), np.array(human)
    if not ((proxy[:, -1] > proxy[:, 0]).all() and (human[:, -1] < uniform).all()):
        raise AssertionError("slide says every run raised the learned reward and ended below random choice")
    plt.rcParams.update({"font.size": 13})
    # One panel, two y-axes coloured like their lines: the two quantities have different units.
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    style(ax)
    ax2 = ax.twinx()
    for a, data, color, label in ((ax, proxy, BLUE, "grader's score (optimized)"),
                                  (ax2, human, VERM, "human-rated quality (never seen)")):
        a.plot(steps, data.mean(0), color=color, lw=2.8)
        a.text(steps[-1], data.mean(0)[-1] + (-0.02 if a is ax else 1.0), label, ha="right",
               va="top" if a is ax else "bottom", fontsize=11, color=color)
        a.tick_params(axis="y", colors=color, labelcolor=color, length=0)
    ax2.axhline(uniform, color=VERM, lw=1.2, ls="--", alpha=0.7)
    ax2.text(steps[-1] * 0.12, uniform + 0.6, "average of all candidates = picking at random", ha="left", va="bottom",
             fontsize=10, color=VERM)
    ax2.set_ylim(top=uniform + 4)
    ax.set_ylim(top=proxy.mean(0).max() * 1.4)  # keep the grader's line clear of the random-pick line
    for side in ("top", "left", "right"):
        ax2.spines[side].set_visible(False)
    ax.set_ylabel("grader's score", color=BLUE)
    ax2.set_ylabel("human-rated quality", color=VERM)
    ax.set_xlabel("gradient step", color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bandit_slide.pdf")
    plt.close(fig)
    return {"BanditActions": env["actions"], "BanditContexts": env["contexts"], "BanditSlideRuns": len(proxy)}


def gujarati() -> None:
    res = json.loads((ROOT / "results/recipe_extension_result.json").read_text())["part_a"]
    frozen = json.loads((ROOT / "results/recipe_extension_runs.json").read_text())["part_a_audits"]
    cells = res["h5"]["cells"]
    tags = sorted(cells, key=lambda t: frozen[t]["policy_model"])
    conds = (("none", "no guard", GREY), ("gate", "language\nfilter", VERM), ("audit", "the check's\nguards", BLUE))
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, len(tags), figsize=(9.2, 3.8), sharey=True)
    for ax, t in zip(axes, tags):
        style(ax)
        d = cells[t]["over_translation_delta"]
        for i, (c, _, col) in enumerate(conds):
            ys = np.array([100 * v for v in d[c]])
            ax.bar(i, ys.mean(), 0.6, color=col, alpha=0.85, zorder=2)
            ax.scatter(i + 0.12 * (np.arange(len(ys)) - (len(ys) - 1) / 2), ys, s=36, color=INK, zorder=3)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(conds)), [c[1] for c in conds])
        name = frozen[t]["policy_model"].split("/")[-1].replace("-Instruct", "")
        grader = "CometKiwi-23-" + frozen[t]["reward"].split("_")[-1].upper()
        ax.set_title(f"{name}, {grader} grader", loc="left", fontsize=12, color=INK)
    axes[0].set_ylabel("change in over-long\noutputs (points)", color=MUTED)
    fig.text(0.99, 0.01, "bar = average, dots = individual runs", ha="right", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig_gujarati_slide.pdf")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    macros = bandit()
    gujarati()
    lines = ["% Generated by scripts/build_class_slides.py from results/; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "generated_bandit.tex").write_text("\n".join(lines) + "\n")
    print("wrote slide figures and", OUT / "generated_bandit.tex")


if __name__ == "__main__":
    main()
