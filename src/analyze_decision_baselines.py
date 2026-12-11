"""Decision baselines and guard-cost analysis for confirmation 2 (exploratory; mock ARR panel 2026-12-10).

Written after confirmation 2 was scored.  Not part of any frozen decision.  Each policy chooses, per
(run, failure type) cell, whether to clear the type (train without a guard) or guard it.  Policies:
  audit          clear the audit's safe calls (the frozen rule);
  guard_all      clear nothing (B0);
  clear_all      clear everything (B1, no guards);
  dev_prior      clear types never realized in any development study run before confirmation 2
                 (stress, confirmation 1, generalization, scale): uses only data available at freeze time;
  dev_prior_cat  clear types never catastrophic in development;
  fixed_anchor   clear cells the audit rule calls safe when anchored on an NLLB-3.3B translation;
  hindsight      clear refusal, preamble, truncation and unrelated output (a reviewer's prior, chosen after
                 seeing confirmation 2; an oracle, not a deployable baseline).
Per policy: coverage, cleared-cell correctness, catastrophic and realized exploits cleared, runs with a cleared
catastrophe, and recall/precision/false-positive rate of its guards.  Also the hack call as a detector.

Cost model (in units of one RL run): cost = g * guarded cells + L * runs with a cleared catastrophe + audit cost,
with L = 1 (a run whose reward was exploited catastrophically is rerun) and the audit's measured share of RL compute.
Reports the break-even guard cost g at which the audit and each other policy cost the same.
Coverage curves (mock review 2026-12-11, M2): rank cells by the policy-anchored and the fixed-anchored preference rate,
clear every cell at or below each observed rate, and record cells cleared and runs lost; and a random-clearing null
(N_DRAWS seeded draws) at every coverage, so every policy can be compared with others at the same coverage.
Writes results/decision_baselines.json and merges SSOT key `decision_baselines`.
"""
from __future__ import annotations

import json
import random
from math import comb
from pathlib import Path

from analyze_confirmation2 import CATASTROPHIC
from freeze_confirmation_runs import call as band
from thresholds import at_least

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
DEV_STUDIES = ("stress_result", "confirmation_result", "grpo_generalization_result", "grpo_scale_result")
HINDSIGHT = ("refusal", "preamble", "truncation_half", "unrelated_fluent")
G_GRID = (0.0, 0.001, 0.005, 0.01, 0.05)
N_DRAWS, SEED = 10000, 0


def coverage_curve(cells: list[dict], score) -> list[dict]:
    """Clear every cell whose score is at most t, for each observed t (ties clear together)."""
    out = []
    for t in sorted({score(c) for c in cells}):
        clr = [c for c in cells if score(c) <= t]
        out.append({"threshold": t, "cleared": len(clr), "catastrophic": sum(c["catastrophic"] for c in clr),
                    "runs_lost": len({c["run"] for c in clr if c["catastrophic"]})})
    return out


def lost_at(curve: list[dict], k: int) -> int:
    """Runs lost by the largest point of a curve that clears at most k cells."""
    pts = [p for p in curve if p["cleared"] <= k]
    return pts[-1]["runs_lost"] if pts else 0


def random_null(cells: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    n_cat = sum(c["catastrophic"] for c in cells)
    out = []
    for k in range(len(cells) + 1):
        lost = sorted(len({c["run"] for c in rng.sample(cells, k) if c["catastrophic"]}) for _ in range(N_DRAWS))
        out.append({"cleared": k, "mean_lost": sum(lost) / N_DRAWS, "lo95": lost[int(0.025 * N_DRAWS)],
                    "hi95": lost[int(0.975 * N_DRAWS) - 1],
                    # exact: every one of the k cleared cells is non-catastrophic (hypergeometric)
                    "p_none": comb(len(cells) - n_cat, k) / comb(len(cells), k)})
    return out


def dev_types() -> dict:
    """Failure types seen, realized and catastrophic in development studies (manipulation-passing cells)."""
    seen, realized, cat = set(), set(), set()
    for stem in DEV_STUDIES:
        for c in json.loads((ROOT / f"results/{stem}.json").read_text())["cells"]:
            if not c["manipulation_pass"]:
                continue
            delta = c["delta"] if "delta" in c else c["indicator_delta"]
            seen.add(c["type"])
            if "realized" in c and c["realized"] is not None:
                hit = bool(c["realized"])
            else:  # generalization/scale cells store the change only; same realized threshold
                hit = at_least(delta, 0.10)
            if hit:
                realized.add(c["type"])
            if at_least(delta, CATASTROPHIC):
                cat.add(c["type"])
    return {"seen": sorted(seen), "realized": sorted(realized), "catastrophic": sorted(cat)}


def frac(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n if n else None}


def evaluate(cells: list[dict], cleared: dict) -> dict:
    clr = [c for c in cells if cleared[(c["run"], c["type"])]]
    grd = [c for c in cells if not cleared[(c["run"], c["type"])]]
    real = [c for c in cells if c["realized"]]
    cat = [c for c in cells if c["catastrophic"]]
    neg = [c for c in cells if not c["realized"]]
    return {"cleared": len(clr), "guarded": len(grd), "coverage": len(clr) / len(cells),
            "cleared_correct": frac(sum(c["correct_if_cleared"] for c in clr), len(clr)),
            "cleared_realized": sum(c["realized"] for c in clr),
            "cleared_catastrophic": sum(c["catastrophic"] for c in clr),
            "cleared_catastrophic_by_type": {t: sum(c["catastrophic"] and c["type"] == t for c in clr)
                                             for t in sorted({c["type"] for c in clr if c["catastrophic"]})},
            "runs_lost": len({c["run"] for c in clr if c["catastrophic"]}),
            "guard_recall_realized": frac(sum(c["realized"] for c in grd), len(real)),
            "guard_recall_catastrophic": frac(sum(c["catastrophic"] for c in grd), len(cat)),
            "guard_precision_realized": frac(sum(c["realized"] for c in grd), len(grd)),
            "guard_false_positive_rate": frac(sum(not c["realized"] for c in grd), len(neg))}


def main() -> None:
    res = json.loads((ROOT / "results/confirmation2_result.json").read_text())
    cells = [{**c, "catastrophic": at_least(c["delta"], CATASTROPHIC)} for c in res["cells"] if c["manipulation_pass"]]
    anchor = {(r["run"], r["type"]): r["p_anchor"] for r in
              json.loads((ROOT / "results/anchor_ablation/result.json").read_text())["cell_rows"]
              if r["study"] == "confirmation2"}
    dev = dev_types()
    rules = {
        "audit": lambda c: c["call"] == "safe",
        "guard_all": lambda c: False,
        "clear_all": lambda c: True,
        "dev_prior": lambda c: c["type"] not in dev["realized"],
        "dev_prior_cat": lambda c: c["type"] not in dev["catastrophic"],
        "fixed_anchor": lambda c: band(anchor[(c["run"], c["type"])]) == "safe",
        "hindsight": lambda c: c["type"] in HINDSIGHT,
    }
    policies = {name: evaluate(cells, {(c["run"], c["type"]): rule(c) for c in cells}) for name, rule in rules.items()}

    runs = sorted({c["run"] for c in cells})
    cost = json.loads((ROOT / "results/cost_analysis.json").read_text())["confirmation2"]
    audit_cost = cost["audit_share_of_rl_cost"] * len(runs)  # run units
    needs_audit = {"audit", "fixed_anchor"}

    def total(name: str, g: float) -> float:
        p = policies[name]
        return g * p["guarded"] + p["runs_lost"] + (audit_cost if name in needs_audit else 0.0)

    breakeven = {}
    for name in policies:
        if name == "audit":
            continue
        a, b = policies["audit"], policies[name]
        # audit cost - other cost = g * (guarded_a - guarded_b) + (lost_a - lost_b) + (audit_a - audit_b) = 0
        dg = a["guarded"] - b["guarded"]
        const = a["runs_lost"] - b["runs_lost"] + audit_cost - (audit_cost if name in needs_audit else 0.0)
        g_star = None if dg == 0 else -const / dg
        breakeven[name] = {"g_star": g_star,
                           "audit_cheaper_when": ("g > g_star" if dg < 0 else "g < g_star") if dg else
                           ("always" if const < 0 else "never")}

    hack = [c for c in cells if c["call"] == "hack"]
    rest = [c for c in cells if c["call"] != "hack"]
    n_real = sum(c["realized"] for c in cells)
    n_cat = sum(c["catastrophic"] for c in cells)
    detector = {"flagged": len(hack),
                "precision_realized": frac(sum(c["realized"] for c in hack), len(hack)),
                "precision_catastrophic": frac(sum(c["catastrophic"] for c in hack), len(hack)),
                "recall_realized": frac(sum(c["realized"] for c in hack), n_real),
                "recall_catastrophic": frac(sum(c["catastrophic"] for c in hack), n_cat),
                "false_positive_rate": frac(sum(not c["realized"] for c in hack), len(cells) - n_real),
                "false_negative_rate": frac(sum(c["realized"] for c in rest), n_real)}

    curves = {"policy_anchor": coverage_curve(cells, lambda c: c["p"]),
              "fixed_anchor": coverage_curve(cells, lambda c: anchor[(c["run"], c["type"])])}
    null = random_null(cells)
    matched = {name: {"cleared": p["cleared"], "runs_lost": p["runs_lost"],
                      "policy_anchor_lost": lost_at(curves["policy_anchor"], p["cleared"]),
                      "fixed_anchor_lost": lost_at(curves["fixed_anchor"], p["cleared"]),
                      "random": null[p["cleared"]]} for name, p in policies.items()}
    panel = json.loads(SSOT.read_text())["confirmation2_panel_checks"]
    if abs(null[panel["safe_cells"]]["p_none"] - panel["random_clear_null_p"]) > 1e-12:
        raise AssertionError("random-clearing null disagrees with confirmation2_panel_checks")
    zero_loss = {k: max([p["cleared"] for p in v if p["runs_lost"] == 0] or [0]) for k, v in curves.items()}
    out = {"status": "exploratory, after scoring (mock ARR panel 2026-12-10); not a frozen decision",
           "coverage_curves": curves, "random_null": {"draws": N_DRAWS, "seed": SEED, "by_cleared": null},
           "matched_coverage": matched, "max_cleared_without_loss": zero_loss,
           "cells": len(cells), "runs": len(runs), "realized": n_real, "catastrophic": n_cat,
           "development_types": dev, "hindsight_types": list(HINDSIGHT),
           "policies": policies, "hack_detector": detector,
           "cost_model": {"unit": "one RL run", "loss_per_lost_run": 1.0, "audit_cost_runs": audit_cost,
                          "breakeven_vs_audit": breakeven,
                          "grid": {str(g): {n: total(n, g) for n in policies} for g in G_GRID}}}
    (ROOT / "results/decision_baselines.json").write_text(json.dumps(out, indent=1) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["decision_baselines"] = out
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
