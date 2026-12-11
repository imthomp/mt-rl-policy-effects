"""Body figures of the ACL paper, drawn from the SSOT only.

  fig_study_realization.pdf  share of cells whose failure realized, by audit call, for every study
                             (SSOT study_summary; Wilson 95% intervals)
  fig_decision.pdf           confirmation 2: cells each policy clears against runs it loses (SSOT decision_baselines)
  fig_recipe_language.pdf    recipe, Swahili and Zulu: share of final outputs in another language (frozen indicator)
                             and in English, per condition and seed (SSOT grpo_recipe, recipe_sensitivity)
  fig_recipe_contrasts.pdf   recipe: Audit guards minus each baseline, change in COMET-22 with document-bootstrap
                             95% intervals, pooled and per language (SSOT grpo_recipe, grpo_recipe_allguards);
                             points beyond the axis are drawn as edge arrows labelled with their value
Palette: dataviz reference slots 1-2 for the calls (validated --pairs all), recessive grey for abstentions;
slots 7 and 3 for the two parts of the language bars (validated adjacent).  Every mark also differs in shape
or position, and every series is direct-labelled or in a legend, so colour is never the only cue.
"""
from __future__ import annotations

import json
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


if __name__ == "__main__":
    main()
