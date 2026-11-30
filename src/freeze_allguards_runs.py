"""Freeze the all-guards recipe condition (C5) before any C5 run exists.

C5 = the C2/C3 ensemble (XCOMET-XL + MetricX-24) with EVERY guard always on (the nine guards the audit picked
for Swahili and Zulu). It answers "why not guard everything?": does the audit's selectivity matter?  C5 differs
from C3 only where the audit picked fewer than all guards, so it runs only in those languages (both seeds);
in Swahili and Zulu, C3 already is C5.  Everything else is copied from the frozen C3 run specs.

Disclosure: designed on 2026-11-30, after the recipe outcomes (results/grpo_recipe_result.json) were seen.
The hypothesis, decision rule and analysis below are fixed before any C5 training.
Writes results/recipe_allguards_runs.json (pin its sha256 in src/train_grpo_pilot.py).
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/recipe_allguards_runs.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; frozen files are never regenerated in place")
    recipe = json.loads((ROOT / "results/recipe_runs.json").read_text())
    all_guards = sorted({g for a in recipe["ensemble_audits"].values() for g in a["guards"]})
    runs = {}
    for run_id, spec in sorted(recipe["runs"].items()):
        if spec["condition"] != "C3_audit_guided" or sorted(spec["guards"]) == all_guards:
            continue
        new = {**spec, "condition": "C5_all_guards", "guards": all_guards, "copied_from": run_id}
        runs[run_id.replace("R_C3_audit_guided", "R_C5_all_guards")] = new
    out = {
        "name": "All-guards recipe condition (C5)",
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "frozen before any C5 run",
        "disclosure": __doc__.split("Disclosure: ")[1].split("\nWrites")[0].replace("\n", " "),
        "pinned": {p: sha(p) for p in ("results/recipe_runs.json", "results/recipe_protocol.json",
                                        "results/recipe_analysis_amendment_1.json",
                                        "results/grpo_recipe_result.json")},
        "all_guards": all_guards,
        "languages": sorted({s["target"] for s in runs.values()}),
        "hypothesis": "H4: audit-selected guards (C3) are at least as good as all guards (C5). Unselected guards "
                      "can fire on acceptable translations (for example the length guards on legitimately short "
                      "or long outputs) and add reward noise, so C3 is expected to match or beat C5.",
        "analysis": {
            "primary": "Pooled C3_audit_guided-minus-C5_all_guards difference in final-minus-initial COMET-22 over "
                       "the C5 languages, computed exactly as in src/analyze_grpo_recipe.py under "
                       "results/recipe_analysis_amendment_1.json (document-cluster bootstrap, 2000 resamples, "
                       "seed 20261125, percentile 95% interval).",
            "decision": "C3 better if the interval lies above 0; no detectable difference if it contains 0; "
                        "C5 better if it lies below 0.",
            "secondary": ["the same contrast in chrF", "per-language contrasts (unadjusted)",
                          "C5 wrong-language and other indicator rates, as for C1-C4",
                          "guard false-positive rate: the share of step-0 outputs on which each guard that C3 "
                          "does not use fires, per language (no training needed)"],
            "manipulation_check": "as for C1-C4: the condition's own guarded reward must rise by at least 0.01",
        },
        "estimated_gpu_hours": round(12.5 * len(runs)),
        "runs": runs,
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(len(runs), "runs;", out["languages"], "; sha256", sha("results/recipe_allguards_runs.json"))


if __name__ == "__main__":
    main()
