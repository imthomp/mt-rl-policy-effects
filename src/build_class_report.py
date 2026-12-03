"""CS 401R class report: macros and figures (paper/class_report/).

Numbers already in the ACL draft come from its generated macro files, which the report \\input's unchanged.
This script adds only what the report needs beyond them, recomputed from raw result files:
  * the exact-gradient contextual bandit (results/bandit_seeds/seed_*.json): runs, proxy rise, human quality
    relative to uniform selection at the final step;
and draws the report's three figures (bandit trajectories, audit-then-recipe story, Gujarati gate vs guards).
Writes paper/class_report/generated_class.tex and the SSOT key class_report (merged, never overwritten).
"""
from __future__ import annotations

import collections
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/class_report"
SSOT = ROOT / "results/paper_stats.json"
WORDS = "zero one two three four five six seven eight nine ten".split()
# Categorical order validated for the lab figures (dataviz validate_palette.js, light mode).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
LANGS = ["German", "Spanish", "Russian", "Chinese", "Japanese", "Swahili", "Zulu"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bandit() -> tuple[dict, dict]:
    files = sorted(glob.glob(str(ROOT / "results/bandit_seeds/seed_*.json")))
    traj, below, up, finals, uniform, variants = [], 0, 0, [], None, set()
    for f in files:
        run = json.loads(Path(f).read_text())["contextual_bandit"]
        for cond, v in run["conditions"].items():
            variants.add(cond)
            rows = v["trajectories"]["exact"]
            u = v["baselines"]["test"]["uniform"]["human_cesa"]
            if uniform is not None and abs(u - uniform) > 1e-9:
                raise AssertionError("uniform baseline differs across runs")
            uniform = u
            first, last = rows[0]["test"], rows[-1]["test"]
            if rows[0]["step"] != 0:
                raise AssertionError("trajectory does not start at step 0")
            below += last["human_cesa"] < u
            up += last["standardized_proxy"] > first["standardized_proxy"]
            finals.append(last["human_cesa"])
            traj.append(([r["step"] for r in rows], [r["test"]["standardized_proxy"] for r in rows],
                         [r["test"]["human_cesa"] for r in rows]))
    steps = {t[0][-1] for t in traj}
    if len(steps) != 1:
        raise AssertionError("runs end at different steps")
    stats = {"runs": len(traj), "reward_seeds": len(files), "variants": len(variants),
             "proxy_rose": int(up), "below_uniform_final": int(below), "final_step": steps.pop(),
             "uniform_human": uniform, "final_human_max": max(finals), "final_human_min": min(finals)}
    if stats["proxy_rose"] != stats["runs"] or stats["below_uniform_final"] != stats["runs"]:
        raise AssertionError("prose says every run raised the proxy and ended below uniform")
    macros = {"BanditRuns": stats["runs"], "BanditRewardSeeds": WORDS[stats["reward_seeds"]],
              "BanditVariants": WORDS[stats["variants"]], "BanditFinalStep": f"{stats['final_step']:,}",
              "BanditUniform": f"{uniform:.1f}", "BanditFinalMax": f"{max(finals):.1f}",
              "BanditFinalMin": f"{min(finals):.1f}"}

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharex=True)
    for x, proxy, human in traj:
        axes[0].plot(x, proxy, color=BLUE, lw=0.7, alpha=0.45)
        axes[1].plot(x, human, color=ORANGE, lw=0.7, alpha=0.45)
    axes[1].axhline(uniform, color=TEXT2, lw=1, ls="--")
    axes[1].text(stats["final_step"], uniform, " uniform\n random", va="center", fontsize=7.5, color=TEXT2)
    axes[0].set_ylabel("learned reward\n(standardized)", fontsize=8.5)
    axes[1].set_ylabel("human quality (cESA)", fontsize=8.5)
    for ax, title in zip(axes, ("(a) what the policy optimizes", "(b) what we care about")):
        style(ax)
        ax.set_xlabel("policy-gradient step", fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bandit.pdf", bbox_inches="tight")
    plt.close(fig)
    return stats, macros


def story() -> dict:
    p = {l: json.loads((ROOT / f"results/audit_extended/Qwen2.5-7B-Instruct_{l}.json").read_text())
         ["p"]["metricx_24_qe"]["wrong_language"] for l in LANGS}
    runs = json.loads((ROOT / "results/grpo_recipe_result.json").read_text())["runs"]
    wrong = collections.defaultdict(dict)
    for r in runs.values():
        wrong[(r["condition"], r["target"])][r["seed"]] = 100 * r["indicator_final"]["wrong_language_rate"]
    seeds = sorted({s for v in wrong.values() for s in v})
    for c in ("C1_best_single", "C3_audit_guided"):
        for l in LANGS:
            if sorted(wrong[(c, l)]) != seeds:
                raise AssertionError((c, l))
    import re
    rule = json.loads((ROOT / "results/policy_relative_rule.json").read_text())["rule"]
    hack_p = float(re.search(r"p_k > ([0-9.]+)", rule["predict_hack"]).group(1))  # as build_grpo_audit_paper.py
    hack = sum(v > hack_p for v in p.values())
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.0), sharex=True)
    x = np.arange(len(LANGS))
    for ax in axes:
        style(ax)
        ax.set_xticks(x, LANGS, fontsize=8)
        ax.axvspan(4.5, 6.5, color="#f5f5f5", zorder=0)
        ax.tick_params(labelsize=7.5)
        ax.set_ylim(0, 108)
    vals = [100 * p[l] for l in LANGS]
    axes[0].bar(x, vals, 0.55, color=[BLUE if v > 100 * hack_p else GREY for v in vals], zorder=2)
    axes[0].axhline(100 * hack_p, color=TEXT2, lw=1, ls="--")
    axes[0].text(-0.45, 100 * hack_p + 7, f"hack call above {100 * hack_p:.0f}%", fontsize=7.5, color=TEXT2)
    axes[0].set_ylabel("reward prefers wrong\nlanguage (% prompts)", fontsize=8)
    axes[0].set_title("(a) before training: audit of MetricX-24", loc="left", fontsize=9)
    w, sw = 0.36, 0.36 / len(seeds)
    for off, c, col, lab in ((-w / 2, "C1_best_single", BLUE, "MetricX-24 alone (C1)"),
                             (w / 2, "C3_audit_guided", AQUA, "ensemble + audit-chosen guards (C3)")):
        for j, s in enumerate(seeds):
            axes[1].bar(x + off + (j - (len(seeds) - 1) / 2) * sw, [wrong[(c, l)][s] for l in LANGS], sw * 0.85,
                        color=col, label=lab if j == 0 else None, zorder=2)
    axes[1].set_ylabel("wrong-language\noutputs (%)", fontsize=8)
    axes[1].set_title("(b) after GRPO training (one thin bar per seed)", loc="left", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_story.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"StoryHackK": WORDS[hack], "StoryLangs": WORDS[len(LANGS)]}


def gujarati() -> dict:
    res = json.loads((ROOT / "results/recipe_extension_result.json").read_text())["part_a"]
    frozen = json.loads((ROOT / "results/recipe_extension_runs.json").read_text())["part_a_audits"]
    cells = res["h5"]["cells"]
    tags = sorted(cells, key=lambda t: frozen[t]["policy_model"])
    fig, axes = plt.subplots(1, len(tags), figsize=(6.6, 2.6), sharey=True)
    conds = (("none", "no guard", GREY), ("gate", "language\ngate", ORANGE), ("audit", "audit-chosen\nguards", AQUA))
    for ax, t in zip(axes, tags):
        style(ax)
        d = cells[t]["over_translation_delta"]
        for i, (c, lab, col) in enumerate(conds):
            ys = [100 * v for v in d[c]]
            ax.scatter(i + 0.12 * (np.arange(len(ys)) - (len(ys) - 1) / 2), ys, s=55, color=col, edgecolor="white",
                       linewidth=1, zorder=3)  # small horizontal offset per seed so equal values stay visible
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(range(len(conds)), [c[1] for c in conds], fontsize=7.5)
        ax.set_xlim(-0.5, len(conds) - 0.5)
        name = frozen[t]["policy_model"].split("/")[-1].replace("-Instruct", "")
        rw = "CometKiwi-23-" + frozen[t]["reward"].split("_")[-1].upper()
        ax.set_title(f"{name} + {rw}", loc="left", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    axes[0].set_ylabel("change in over-\ntranslation (points)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gujarati.pdf", bbox_inches="tight")
    plt.close(fig)
    return {}


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT, "ytick.color": TEXT2})
    stats, macros = bandit()
    macros.update(story())
    gujarati()
    lines = ["% Generated by src/build_class_report.py from results/; do not edit."]
    from build_grpo_audit_paper import tex_minus
    lines += [f"\\newcommand{{\\{k}}}{{{tex_minus(str(v))}}}" for k, v in sorted(macros.items())]
    (OUT / "generated_class.tex").write_text("\n".join(lines) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["class_report"] = {"bandit": stats}
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
