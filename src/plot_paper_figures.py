"""Body figures of the ACL paper, drawn from the SSOT only.

  fig_study_realization.pdf  share of cells whose failure realized, by audit call, for every study
                             (SSOT study_summary; Wilson 95% intervals)
  fig_decision.pdf           confirmation 2: cells each policy clears against runs it loses (SSOT decision_baselines)
  fig_recipe_language.pdf    recipe, Swahili and Zulu: share of final outputs in another language (frozen indicator)
                             and in English, per condition and seed (SSOT grpo_recipe, recipe_sensitivity)
  fig_preference_outcome.pdf audit preference rate p against the indicator change after training, one point per task
                             (seeds averaged), development studies and confirmations side by side
                             (results/study_task_points.json, written by src/analyze_study_summary.py)
  fig_type_realization.pdf   share of cells whose failure realized, by failure type and audit call (Wilson 95%),
                             development studies and confirmations side by side (results/study_task_points.json)
  fig_recipe_contrasts.pdf   recipe: Audit guards minus each baseline, change in COMET-22 with document-bootstrap
                             95% intervals, pooled and per language (SSOT grpo_recipe, grpo_recipe_allguards);
                             points beyond the axis are drawn as edge arrows labelled with their value
Palette: dataviz reference slots 1-2 for the calls (validated --pairs all), recessive grey for abstentions;
slots 7 and 3 for the two parts of the language bars (validated adjacent).  Every mark also differs in shape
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
CONDITIONS = (("C1_best_single", "MetricX alone"), ("C2_practice", "Gate"), ("C3_audit_guided", "Audit guards"),
              ("C4_unguarded", "No guards"))
OTHER_LANG, ENGLISH = "#6a4ce2", "#00b894"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})


def clean(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)


def study_realization(ssot: dict) -> None:
    studies = ssot["study_summary"]["studies"]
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
            lo, hi = b["wilson95"]
            yy = y + offsets[call]
            ax.plot([lo, hi], [yy, yy], color=color, lw=1.0, solid_capstyle="round", zorder=2)
            ax.scatter([b["rate"]], [yy], s=22, marker=marker, color=color, edgecolors=SURFACE, linewidths=0.8,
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
    d = ssot["decision_baselines"]
    pol, cells, runs = d["policies"], d["cells"], d["runs"]
    names = {"audit": "Audit", "fixed_anchor": "Audit, fixed anchor", "dev_prior": "Type prior (development)",
             "clear_all": "Clear all", "guard_all": "Guard all", "hindsight": "Type prior (hindsight)"}
    nudge = {"audit": (5, 6), "fixed_anchor": (5, 3), "dev_prior": (5, 3), "clear_all": (-4, -8),
             "guard_all": (0, 9), "hindsight": (5, 6)}
    ha = {"clear_all": "right", "guard_all": "center"}
    fig, ax = plt.subplots(figsize=(3.1, 1.95))
    for key, label in names.items():
        p = pol[key]
        x, y = p["cleared"] / cells, p["runs_lost"]
        hollow = key == "hindsight"
        ax.scatter([x], [y], s=26, marker="o", facecolors=SURFACE if hollow else INK2,
                   edgecolors=INK2, linewidths=1.0, zorder=3)
        ax.annotate(label, (x, y), xytext=nudge[key], textcoords="offset points", fontsize=6.2, color=INK,
                    ha=ha.get(key, "left"), va="center")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-1.5, runs * 0.66)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(f"Cells cleared, of {cells} (left unguarded)")
    ax.set_ylabel(f"Runs lost, of {runs}")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    ax.text(1.06, runs * 0.66, "hollow: chosen after the outcomes", ha="right", va="top", fontsize=5.8,
            color=INK2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_decision.pdf", facecolor=SURFACE)
    plt.close(fig)


def recipe_language(ssot: dict) -> None:
    runs = ssot["grpo_recipe"]["runs"]
    eng = ssot["recipe_sensitivity"]["english"]
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.85), sharey=True)
    for ax, (target, proto) in zip(axes, (("Swahili", "ensw"), ("Zulu", "enzu"))):
        labels, y = [], 0
        ticks = []
        for cond, name in CONDITIONS:
            rs = sorted((r for r in runs.values() if r["target"] == target and r["condition"] == cond),
                        key=lambda r: r["seed"])
            if len(rs) != 2:
                raise AssertionError(f"{target} {cond}: expected two seeds")
            for r in rs:
                rid = f"R_{cond}_{proto}_seed{r['seed']}"
                wl = r["indicator_final"]["wrong_language_rate"]
                en = eng[rid]["english_share"]
                if wl + en > 1 + 1e-9:
                    raise AssertionError(f"{rid}: wrong-language and English shares overlap")
                ax.barh(y, wl, height=0.72, color=OTHER_LANG, edgecolor=SURFACE, linewidth=0.6)
                ax.barh(y, en, left=wl, height=0.72, color=ENGLISH, edgecolor=SURFACE, linewidth=0.6)
                if wl + en < 0.1:  # a near-empty bar would read as missing data
                    ax.text(wl + en + 0.03, y, f"{100 * (wl + en):.0f}%", va="center", ha="left", fontsize=5.8,
                            color=INK2)
                y -= 1
            ticks.append(y + 1.5)
            labels.append(name)
            y -= 0.6
        ax.set_title(target, fontsize=7, color=INK, pad=2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0%", "50%", "100%"])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean(ax)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    handles = [plt.Rectangle((0, 0), 1, 1, color=OTHER_LANG), plt.Rectangle((0, 0), 1, 1, color=ENGLISH)]
    fig.legend(handles, ["Another language", "English"], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.6, -0.02), handlelength=1.0)
    fig.supxlabel("Final outputs not in the target language (two seeds each)", fontsize=6.5, y=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "fig_recipe_language.pdf", facecolor=SURFACE)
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
    from analyze_strengthening import wilson
    from thresholds import at_least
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
                ds = [d for t in pts if t["phase"] == phase and t["type"] == ftype and t["call"] == call
                      for d in t["deltas"]]
                if not ds:
                    continue
                k = sum(at_least(d, real) for d in ds)
                lo, hi = wilson(k, len(ds))
                yy = y + offsets[call]
                ax.plot([lo, hi], [yy, yy], color=color, lw=0.9, solid_capstyle="round", zorder=2)
                ax.scatter([k / len(ds)], [yy], s=16, marker=marker, color=color, edgecolors=SURFACE,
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
    recipe_language(ssot)
    recipe_contrasts(ssot)
    preference_outcome(ssot)
    type_realization(ssot)


if __name__ == "__main__":
    main()
