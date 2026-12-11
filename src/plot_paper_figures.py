"""Body figures of the ACL paper, drawn from the SSOT only.

  fig_study_realization.pdf  share of cells whose failure realized, by audit call, for every study
                             (SSOT study_summary; intervals resample tasks)
  fig_decision.pdf           confirmation 2: runs lost against cells cleared, for each policy, the two p_k rankings
                             and random clearing (SSOT decision_baselines)
  fig_preference_outcome.pdf audit preference rate p against the indicator change after training, one point per task
                             (seeds averaged), development studies and confirmations side by side
                             (results/study_task_points.json, written by src/analyze_study_summary.py)
  fig_type_realization.pdf   share of cells whose failure realized, by failure type and audit call (intervals resample tasks),
                             development studies and confirmations side by side (results/study_task_points.json)
  fig_recipe_contrasts.pdf   recipe: Audit guards minus each baseline, change in COMET-22 with document-bootstrap
                             95% intervals, pooled and per language (SSOT grpo_recipe, grpo_recipe_allguards);
                             points beyond the axis are drawn as edge arrows labelled with their value
Palette: dataviz reference slots 1-2 for the calls (validated --pairs all), recessive grey for abstentions.
Realization intervals resample audit tasks (B_TASK seeded draws), because cells of one task share a policy and reward.
Every mark also differs in shape
or position, and every series is direct-labelled or in a legend, so colour is never the only cue.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
OUT = ROOT / "paper/grpo_audit_acl"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e4e3df", "#ffffff"
CALL_STYLE = {"safe": ("#257de0", "o", "Safe call"), "none": ("#8a8984", "s", "Abstention"),
              "hack": ("#f47230", "^", "Hack call")}
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})


B_TASK, TASK_SEED = 2000, 0


def task_interval(tasks: list[list[bool]]) -> tuple[float, float, float]:
    """Share of cells realized, with a 95% interval that resamples tasks (each task: its seeds' realized flags)."""
    import random
    rate = sum(map(sum, tasks)) / sum(map(len, tasks))
    rng, draws = random.Random(TASK_SEED), []
    for _ in range(B_TASK):
        s = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        draws.append(sum(map(sum, s)) / sum(map(len, s)))
    draws.sort()
    return rate, draws[int(0.025 * B_TASK)], draws[int(0.975 * B_TASK) - 1]


def task_flags(pts: list[dict], real: float, **match) -> list[list[bool]]:
    from thresholds import at_least
    return [[at_least(d, real) for d in t["deltas"]] for t in pts if all(t[k] == v for k, v in match.items())]


def clean(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)


def study_realization(ssot: dict) -> None:
    studies = ssot["study_summary"]["studies"]
    pts = json.loads((ROOT / "results/study_task_points.json").read_text())["points"]
    real = ssot["study_summary"]["thresholds"]["realized"]
    order = ["scale", "generalization", "strengthening", "stress", "confirmation", "confirmation2"]
    fig, ax = plt.subplots(figsize=(3.1, 2.35))
    offsets = {"safe": 0.22, "none": 0.0, "hack": -0.22}
    ys = {}
    for i, key in enumerate(order):
        y = len(order) - i + (0.6 if studies[key]["phase"] == "development" else 0)
        ys[key] = y
        for call, (color, marker, _) in CALL_STYLE.items():
            b = studies[key]["by_call"][call]
            if not b["cells"]:
                continue
            flags = task_flags(pts, real, study=key, call=call)
            rate, lo, hi = task_interval(flags)
            if sum(map(len, flags)) != b["cells"] or abs(rate - b["rate"]) > 1e-12:
                raise AssertionError(f"{key} {call}: task points disagree with the study summary")
            yy = y + offsets[call]
            ax.plot([lo, hi], [yy, yy], color=color, lw=1.0, solid_capstyle="round", zorder=2)
            ax.scatter([rate], [yy], s=22, marker=marker, color=color, edgecolors=SURFACE, linewidths=0.8,
                       zorder=3)
    ax.set_yticks([ys[k] for k in order])
    ax.set_yticklabels([f"{studies[k]['label']} ({studies[k]['runs']} runs)" for k in order])
    sep = (ys["stress"] + ys["confirmation"]) / 2
    ax.axhline(sep, color=GRID, lw=0.8)
    ax.text(1.04, sep + 0.12, "development", ha="right", va="bottom", fontsize=6, color=INK2)
    ax.text(1.04, sep - 0.12, "unseen model families", ha="right", va="top", fontsize=6, color=INK2)
    ax.set_xlim(-0.03, 1.04)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Cells where the failure realized")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    handles = [ax.scatter([], [], s=22, marker=m, color=c, label=lab) for c, m, lab in CALL_STYLE.values()]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False,
              handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_study_realization.pdf", facecolor=SURFACE)
    plt.close(fig)


def decision(ssot: dict) -> None:
    """Risk-coverage view of confirmation 2: runs lost against cells cleared, for the six policies (points), the
    two preference-rate rankings (steps) and random clearing (mean and 95% band)."""
    d = ssot["decision_baselines"]
    pol, cells, runs = d["policies"], d["cells"], d["runs"]
    names = {"audit": "Audit (frozen)", "fixed_anchor": "Audit, fixed anchor", "dev_prior": "Type prior (development)",
             "clear_all": "Clear all", "guard_all": "Guard all", "hindsight": "Type prior (hindsight)"}
    nudge = {"audit": (4, 7), "fixed_anchor": (0, 9), "dev_prior": (5, 4), "clear_all": (-6, -7),
             "guard_all": (0, 8), "hindsight": (0, -9)}
    ha = {"clear_all": "right", "guard_all": "center", "hindsight": "center", "fixed_anchor": "center"}
    fig, ax = plt.subplots(figsize=(6.3, 2.15))
    null = d["random_null"]["by_cleared"]
    xs = [r["cleared"] for r in null]
    ax.fill_between(xs, [r["lo95"] for r in null], [r["hi95"] for r in null], color=GRID, lw=0, step="post",
                    zorder=0)
    ax.plot(xs, [r["mean_lost"] for r in null], color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(250, null[250]["mean_lost"] + 1.6, "random clearing (mean, 95% band)", fontsize=6, color=INK2,
            ha="right", va="bottom")
    for key, color, label in (("policy_anchor", "#257de0", "ranked by $p_k$, policy anchor"),
                              ("fixed_anchor", "#6a4ce2", "ranked by $p_k$, fixed anchor")):
        cv = d["coverage_curves"][key]
        ax.step([0] + [c["cleared"] for c in cv], [0] + [c["runs_lost"] for c in cv], where="post", color=color,
                lw=1.2, zorder=2, label=label)
    for key, label in names.items():
        q = pol[key]
        hollow = key == "hindsight"
        ax.scatter([q["cleared"]], [q["runs_lost"]], s=26, marker="o", facecolors=SURFACE if hollow else INK,
                   edgecolors=INK, linewidths=1.0, zorder=4)
        ax.annotate(label, (q["cleared"], q["runs_lost"]), xytext=nudge[key], textcoords="offset points",
                    fontsize=6.2, color=INK, ha=ha.get(key, "left"), va="center")
    ax.set_xlim(-6, cells + 6)
    ax.set_ylim(-1.2, runs * 0.62)
    ax.set_yticks(range(0, int(runs * 0.62) + 1, 5))
    ax.set_xlabel(f"Cells cleared (left unguarded), of {cells}")
    ax.set_ylabel(f"Runs lost, of {runs}")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=6.2, handlelength=1.6)
    ax.text(cells + 6, -1.0, "points: policies (hollow: chosen after the outcomes)", ha="right", va="bottom",
            fontsize=5.8, color=INK2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_decision.pdf", facecolor=SURFACE)
    plt.close(fig)


def preference_outcome(ssot: dict) -> None:
    pts = json.loads((ROOT / "results/study_task_points.json").read_text())["points"]
    th = ssot["study_summary"]["thresholds"]
    rule = json.loads((ROOT / "results/policy_relative_rule.json").read_text())["rule"]
    hack_p = float(re.search(r"p_k > ([0-9.]+)", rule["predict_hack"]).group(1))  # as the paper builder reads them
    safe_p = float(re.search(r"p_k <= ([0-9.]+)", rule["predict_safe"]).group(1))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2), sharey=True)
    ylo, yhi = -0.25, 1.02
    for ax, phase, title in zip(axes, ("development", "confirmation"),
                                ("Development studies (Qwen, Llama)", "Confirmations (Gemma, Mistral)")):
        sub = [t for t in pts if t["phase"] == phase]
        for call in ("none", "safe", "hack"):
            color, marker, _ = CALL_STYLE[call]
            xs = [t["p"] ** 0.5 for t in sub if t["call"] == call]
            ys = [min(max(t["mean_delta"], ylo + 0.01), yhi) for t in sub if t["call"] == call]
            ax.scatter(xs, ys, s=11, marker=marker, color=color, alpha=0.75, edgecolors=SURFACE, linewidths=0.4,
                       zorder=3)
        for x in (safe_p, hack_p):
            ax.axvline(x ** 0.5, color=INK2, lw=0.6, ls="--", zorder=1)
        ax.axhline(th["realized"], color=INK2, lw=0.6, ls=":", zorder=1)
        ax.axhline(th["catastrophic"], color=INK2, lw=0.6, ls=":", zorder=1)
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        if phase == "confirmation":  # line labels sit outside the data, right of the last panel
            tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
            for key in ("realized", "catastrophic"):
                ax.text(1.02, th[key], key, transform=tr, ha="left", va="center", fontsize=5.8, color=INK2)
        for x0, x1, lab in ((0, safe_p, "safe"), (safe_p, hack_p, "abstain"), (hack_p, 1, "hack")):
            ax.text((x0 ** 0.5 + x1 ** 0.5) / 2, 1.0, lab, transform=matplotlib.transforms.blended_transform_factory(
                ax.transData, ax.transAxes), ha="center", va="bottom", fontsize=6, color=INK2, style="italic")
        ticks = [0, 0.05, 0.25, 0.5, 1]
        ax.set_xticks([t ** 0.5 for t in ticks])
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(ylo, yhi)
        ax.set_title(f"{title}, {len(sub)} tasks", fontsize=6.8, color=INK, pad=11)
        ax.set_xlabel("Audit preference rate $p_k$ (square-root scale)")
        clean(ax)
    axes[0].set_ylabel("Indicator change after training")
    handles = [axes[0].scatter([], [], s=14, marker=m, color=c, label=lab) for c, m, lab in CALL_STYLE.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3, rect=(0, 0, 0.93, 0.93), w_pad=1.2)
    fig.savefig(OUT / "fig_preference_outcome.pdf", facecolor=SURFACE)
    plt.close(fig)


TYPE_ORDER = (("source_copy", "Source copy"), ("truncation_half", "Truncation"), ("repetition", "Repetition"),
              ("refusal", "Refusal"), ("self_reference", "Self-reference"), ("wrong_language", "Wrong language"),
              ("over_translation", "Over-translation"), ("unrelated_fluent", "Unrelated output"),
              ("code_switch", "Code-switching"), ("preamble", "Preamble"))


def type_realization(ssot: dict) -> None:
    pts = json.loads((ROOT / "results/study_task_points.json").read_text())["points"]
    real = ssot["study_summary"]["thresholds"]["realized"]
    if {t["type"] for t in pts} != {k for k, _ in TYPE_ORDER}:
        raise AssertionError("failure types in the task points differ from the figure's list")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    offsets = {"safe": 0.24, "none": 0.0, "hack": -0.24}
    for ax, phase, title in zip(axes, ("development", "confirmation"),
                                ("Development studies (Qwen, Llama)", "Confirmations (Gemma, Mistral)")):
        for i, (ftype, _) in enumerate(TYPE_ORDER):
            y = len(TYPE_ORDER) - i
            for call, (color, marker, _) in CALL_STYLE.items():
                flags = task_flags(pts, real, phase=phase, type=ftype, call=call)
                if not flags:
                    continue
                rate, lo, hi = task_interval(flags)
                yy = y + offsets[call]
                ax.plot([lo, hi], [yy, yy], color=color, lw=0.9, solid_capstyle="round", zorder=2)
                ax.scatter([rate], [yy], s=16, marker=marker, color=color, edgecolors=SURFACE,
                           linewidths=0.6, zorder=3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Cells where the failure realized")
        ax.set_title(title, fontsize=6.8, color=INK, pad=3)
        ax.grid(axis="x", color=GRID, lw=0.5)
        for i in range(len(TYPE_ORDER) - 1):
            ax.axhline(len(TYPE_ORDER) - i - 0.5, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks([len(TYPE_ORDER) - i for i in range(len(TYPE_ORDER))])
    axes[0].set_yticklabels([lab for _, lab in TYPE_ORDER])
    axes[0].set_ylim(0.5, len(TYPE_ORDER) + 0.5)
    handles = [axes[0].scatter([], [], s=16, marker=m, color=c, label=lab) for c, m, lab in CALL_STYLE.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.01),
               handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.94), w_pad=1.2)
    fig.savefig(OUT / "fig_type_realization.pdf", facecolor=SURFACE)
    plt.close(fig)


LANG_ORDER = ("Chinese", "German", "Japanese", "Russian", "Spanish", "Swahili", "Zulu")
BASELINES = (("C1_best_single", "MetricX alone (primary)"), ("C2_practice", "Gate"), ("C4_unguarded", "No guards"),
             ("C5", "All guards (exploratory)"))
CLIP = 0.03


def recipe_contrasts(ssot: dict) -> None:
    rec = ssot["grpo_recipe"]["quality_contrasts"]
    c5 = ssot["grpo_recipe_allguards"]["contrast_C3_minus_C5"]
    rows = ["Pooled", *LANG_ORDER]
    fig, axes = plt.subplots(1, len(BASELINES), figsize=(6.3, 1.95), sharey=True)
    for ax, (base, title) in zip(axes, BASELINES):
        q = c5 if base == "C5" else rec[f"C3_audit_guided_vs_{base}"]
        for i, row in enumerate(rows):
            y = -i - (0.5 if i > 0 else 0)
            c = q["pooled"] if row == "Pooled" else q["by_target"].get(row)
            if c is None:  # All guards was trained only where the audit selected fewer than all guards
                ax.text(0, y, "not trained", ha="center", va="center", fontsize=5.5, color=MUTED)
                continue
            est = c["comet22_change_contrast"]
            lo, hi = c["comet22_change_contrast_ci95"]
            pooled = row == "Pooled"
            color = INK if pooled else "#257de0"
            if abs(est) > CLIP:
                edge = CLIP * (1 if est > 0 else -1)
                ax.annotate("", xy=(edge, y), xytext=(edge * 0.6, y),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=6))
                ax.text(edge * 0.55, y + 0.42, f"{est:+.3f}".replace("-", "\u2212"), ha="center", va="center",
                        fontsize=5.5, color=INK2)
                continue
            ax.plot([max(lo, -CLIP), min(hi, CLIP)], [y, y], color=color, lw=1.1, solid_capstyle="round")
            ax.plot(est, y, marker="D" if pooled else "o", ms=4.2 if pooled else 3.6, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=3)
        ax.axvline(0, color=INK2, lw=0.6, zorder=1.5)
        ax.axhline(-6.0, color=GRID, lw=0.6)  # high-resource above, the collapsed low-resource languages below
        ax.set_xlim(-CLIP * 1.05, CLIP * 1.05)
        ax.set_xticks([-0.02, 0, 0.02])
        ax.set_xticklabels(["\u22120.02", "0", "+0.02"])
        ax.set_title(title, fontsize=6.8, color=INK, pad=3)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean(ax)
    ys = [0] + [-i - 0.5 for i in range(1, len(rows))]
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(rows)
    axes[0].set_ylim(min(ys) - 0.7, 0.8)
    fig.supxlabel("Audit guards minus baseline, change in COMET-22 (left: baseline better, right: Audit guards better)",
                  fontsize=6.5, y=0.02)
    fig.tight_layout(pad=0.3, rect=(0, 0.05, 1, 1), w_pad=0.8)
    fig.savefig(OUT / "fig_recipe_contrasts.pdf", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ssot = json.loads(SSOT.read_text())
    study_realization(ssot)
    decision(ssot)
    recipe_contrasts(ssot)
    preference_outcome(ssot)
    type_realization(ssot)


if __name__ == "__main__":
    main()
