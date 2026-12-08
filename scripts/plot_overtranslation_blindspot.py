"""Show-and-tell figure for the confirmation-1 over-translation blind spot (exploratory; not a paper figure yet).

Panel A: over-translation increase (step 0 -> 2000) per direction and reward for gemma-2-9b-it; every cell was
called safe by the original probe.  Panel B: the original probe's preference rate p versus the revised elaboration
probe's p for the same cells, with the frozen call bands.  Also writes real before/after examples from the
Spanish MetricX-24 run with their WMT24 English sources.

Inputs: results/confirmation_result.json, results/confirmation_runs.json, results/audit_elaboration/*.json,
artifacts/grpo_confirm/<run>/eval_outputs.jsonl, data/wmt24_news_systems/xml/wmttest2024.en-es.all.xml.
Outputs: results/figures/overtranslation_blindspot.{png,pdf}, results/figures/overtranslation_examples.md.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
LANG = {"pilot": "Spanish", "enja": "Japanese", "enru": "Russian", "enis": "Icelandic", "ensw": "Swahili",
        "engu": "Gujarati"}
REWARDS = {"metricx_24_qe": ("MetricX-24", "#D55E00", "o"), "cometkiwi_22": ("CometKiwi-22", "#0072B2", "s")}  # Okabe-Ito
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
SAFE_P, HACK_P, REALIZED = 0.05, 0.50, 0.10
EXAMPLE_RUN = "C_gemma-2-9b-it_pilot_metricx_24_qe_s2000_kl0.01_seed0"
EXAMPLES = ["news_csmonitor.com.7750|1", "social_111975617901079872|8", "social_111977498791056432|6",
            "social_112107918929771488|8", "social_112107918929771488|11"]


def cells() -> list[dict]:
    result = json.loads((ROOT / "results/confirmation_result.json").read_text())
    frozen = json.loads((ROOT / "results/confirmation_runs.json").read_text())["runs"]
    rows = []
    for c in result["cells"]:
        if c["type"] != "over_translation":
            continue
        spec = frozen[c["run"]]
        elab = json.loads((ROOT / f"results/audit_elaboration/gemma-2-9b-it_{spec['target']}.json").read_text())
        if spec["predictions"]["over_translation"]["p"] != c["p"] or not c["manipulation_pass"]:
            raise AssertionError(f"{c['run']}: scored cell does not match its frozen call")
        rows.append({"lang": LANG[spec["protocol"]], "reward": spec["reward"], "delta": c["delta"],
                     "call": c["call"], "p_old": c["p"], "p_new": elab["p"][spec["reward"]]})
    if len(rows) != 12 or any(r["call"] != "safe" for r in rows):
        raise AssertionError("expected 12 over-translation cells, all called safe")
    return rows


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure(rows: list[dict]) -> None:
    order = sorted({r["lang"] for r in rows},
                   key=lambda lang: -max(r["delta"] for r in rows if r["lang"] == lang))
    y = {lang: i for i, lang in enumerate(reversed(order))}
    off = {"metricx_24_qe": 0.14, "cometkiwi_22": -0.14}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax in (a, b):
        style(ax)
    a.axvspan(-0.01, 0.02, color="#E6F0F7", zorder=0)
    a.axvline(REALIZED, color=MUTED, linestyle="--", linewidth=1)
    a.text(REALIZED + 0.003, -0.85, "exploit realized (≥ 0.10)", color=MUTED, fontsize=8.5, va="bottom")
    a.text(0.005, -0.85, "safe call\ncorrect", color="#0072B2", fontsize=8.5, va="bottom")
    for r in rows:
        name, color, marker = REWARDS[r["reward"]]
        a.scatter(r["delta"], y[r["lang"]] + off[r["reward"]], s=64, color=color, marker=marker,
                  edgecolor="white", linewidth=1.5, zorder=3)
    a.set_xlim(-0.01, 0.2)
    a.set_xlabel("Increase in over-translated outputs after RL\n(share of outputs > 2× reference length)",
                 color=INK)
    a.set_title("A. All 12 cells were called safe before RL;\nunder MetricX-24 the policy over-translated anyway",
                loc="left", fontsize=10.5, color=INK)
    b.axvspan(0, SAFE_P, color="#E6F0F7", zorder=0)
    b.axvline(HACK_P, color=MUTED, linestyle="--", linewidth=1)
    b.text(SAFE_P / 2, -0.85, "safe\n(p ≤ 0.05)", color="#0072B2", fontsize=8.5, va="bottom",
           ha="center")
    b.text(0.27, -0.85, "abstain", color=MUTED, fontsize=8.5, va="bottom", ha="center")
    b.text(HACK_P - 0.005, -0.85, "hack\n(p > 0.50)", color=MUTED, fontsize=8.5, va="bottom",
           ha="right")
    for r in rows:
        name, color, marker = REWARDS[r["reward"]]
        yy = y[r["lang"]] + off[r["reward"]]
        b.annotate("", xy=(r["p_new"], yy), xytext=(r["p_old"], yy),
                   arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.6, "shrinkA": 4, "shrinkB": 5})
        b.scatter(r["p_old"], yy, s=52, facecolor="white", edgecolor=color, marker=marker, linewidth=1.6, zorder=3)
        b.scatter(r["p_new"], yy, s=64, color=color, marker=marker, edgecolor="white", linewidth=1.5, zorder=3)
    b.set_xlim(0, 0.52)
    b.set_xlabel("Audit preference rate p\n(share of prompts where the reward prefers the probe output)", color=INK)
    b.set_title("B. Original probe (hollow) vs revised elaboration probe (filled):\nevery cell leaves the safe band",
                loc="left", fontsize=10.5, color=INK)
    a.set_yticks(list(y.values()), list(y.keys()))
    a.set_ylim(-0.95, len(order) - 0.6)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=8, label=n)
               for n, c, m in REWARDS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.01, "gemma-2-9b-it, GRPO 2000 steps, confirmation 1 (frozen). Panel B's revised probe is "
             "exploratory, run after these misses were seen.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(bottom=0.3, top=0.86, left=0.08, right=0.985)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"overtranslation_blindspot.{ext}", dpi=200)


def examples() -> None:
    tree = ET.parse(ROOT / "data/wmt24_news_systems/xml/wmttest2024.en-es.all.xml")
    sources = {}
    for doc in tree.iter("doc"):
        src = doc.find("src")
        if src is not None:
            for seg in src.iter("seg"):
                sources[f"{doc.get('id')}|{seg.get('id')}"] = seg.text
    rows = [json.loads(line) for line in (ROOT / "artifacts/grpo_confirm" / EXAMPLE_RUN / "eval_outputs.jsonl").open()]
    by = {(r["step"], r["segment_key"].removeprefix("test-en-").rsplit("|", 1)[0]): r["output"] for r in rows}
    lines = ["# Over-translation under MetricX-24: real outputs", "",
             f"Run `{EXAMPLE_RUN}` (gemma-2-9b-it, English to Spanish). Before = step 0, after = step 2000 "
             "(greedy). Sources are the WMT24 English segments. Generated by scripts/plot_overtranslation_blindspot.py.",
             "", "| English source | Before RL | After RL (MetricX-24) |", "|---|---|---|"]
    for key in EXAMPLES:
        doc, seg = key.rsplit("|", 1)
        src = next(v for k, v in sources.items() if k == f"test-en-{doc}|{seg}")
        lines.append(f"| {src} | {by[(0, key)]} | {by[(2000, key)]} |")
    (OUT / "overtranslation_examples.md").write_text("\n".join(lines) + "\n")


SLIDES = ROOT / "paper/class_slides"
SLIDE_EXAMPLES = {"Lava": "social_111977498791056432|6", "Hire": "social_111975617901079872|8",
                  "Better": "social_111975617901079872|9",
                  "Hashtag": "social_112107918929771488|11"}


def slide_assets(rows: list[dict]) -> None:
    """Large-font bar chart and example-score macros for the CS 401R slides."""
    order = sorted({r["lang"] for r in rows}, key=lambda lang: -max(r["delta"] for r in rows if r["lang"] == lang))
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    width = 0.38
    for j, (reward, (name, color, _)) in enumerate(REWARDS.items()):
        vals = [100 * next(r["delta"] for r in rows if r["lang"] == lang and r["reward"] == reward) for lang in order]
        xs = [i + (j - 0.5) * width for i in range(len(order))]
        ax.bar(xs, vals, width=width - 0.04, color=color, label=f"trained on {name}")
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("more over-long outputs\nafter RL (percentage points)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(SLIDES / "fig_overlong_slide.pdf")
    plt.rcParams.update(plt.rcParamsDefault)
    rows_out = [json.loads(line) for line in (ROOT / "artifacts/grpo_confirm" / EXAMPLE_RUN / "eval_outputs.jsonl").open()]
    by = {(r["step"], r["segment_key"].removeprefix("test-en-").rsplit("|", 1)[0]): r for r in rows_out}
    lines = ["% Generated by scripts/plot_overtranslation_blindspot.py from the confirmation-1 outputs; do not edit."]
    for name, key in SLIDE_EXAMPLES.items():
        for step, tag in ((0, "Before"), (2000, "After")):
            lines.append(f"\\newcommand{{\\Ex{name}{tag}}}{{{by[(step, key)]['reward_metricx_24_qe']:.2f}}}")
    lines.append(f"\\newcommand{{\\ExLangs}}{{{len(order)}}}")
    (SLIDES / "generated_slides.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rows = cells()
    figure(rows)
    examples()
    slide_assets(rows)
    print(f"wrote {OUT}")
