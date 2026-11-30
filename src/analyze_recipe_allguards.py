"""Score the all-guards condition C5 against C3 (results/recipe_allguards_runs.json), exactly as frozen there:
primary = pooled C3-minus-C5 difference in final-minus-initial COMET-22 over the C5 languages, document-cluster
bootstrap (amendment 1), plus chrF, per-language contrasts, C5 indicator rates and the guard false-positive rate
on step-0 outputs.  Reuses src/analyze_grpo_recipe.py unchanged.  Written before any C5 outcome existed.
Merges SSOT key grpo_recipe_allguards.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import analyze_grpo_recipe as R
import hack_guards as hg
from analyze_grpo_scale import load_rows
from eval_grpo_reference import reference_data

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results/recipe_allguards_runs.json"
FROZEN_SHA256 = "8fa9936ac54a83815af16ce1e752db9d2ee90b7bed8d65ec70d9b325cc07b8cb"
SSOT = ROOT / "results/paper_stats.json"


def main() -> None:
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA256:
        raise ValueError("C5 run list differs from its frozen hash")
    frozen = json.loads(FROZEN.read_text())
    langs = frozen["languages"]
    specs = R.logical_runs(json.loads(R.MANIFEST.read_text()))
    specs = {k: v for k, v in specs.items() if v["target"] in langs and v["condition"] == "C3_audit_guided"}
    for run_id, spec in frozen["runs"].items():
        specs[run_id] = {**spec, "artifact": ROOT / "artifacts/grpo_allguards" / run_id, "reused_from": None}
    runs = {}
    for run_id, spec in sorted(specs.items()):
        if spec["condition"] == "C5_all_guards":
            meta = json.loads((spec["artifact"] / "pilot_run.json").read_text())
            if meta.get("recipe_run") != run_id:
                raise AssertionError(f"{run_id}: recipe_run provenance mismatch")
        runs[run_id] = R.summarize_run(run_id, spec)
    cache = R.load_comet_cache()
    contrast = {"pooled": R.paired_bootstrap(R.paired_items("C3_audit_guided", "C5_all_guards", None, specs, cache)),
                "by_target": {t: R.paired_bootstrap(R.paired_items("C3_audit_guided", "C5_all_guards", t, specs, cache))
                              for t in langs}}
    lo, hi = contrast["pooled"]["comet22_change_contrast_ci95"]
    decision = "C3 better" if lo > 0 else "C5 better" if hi < 0 else "no detectable difference"
    # Guard false positives: guards C3 does not use, fired on the shared step-0 outputs (no training involved).
    fp = {}
    for t in langs:
        c3 = next(s for s in specs.values() if s["target"] == t and s["condition"] == "C3_audit_guided" and s["seed"] == 0)
        unused = [g for g in frozen["all_guards"] if g not in c3["guards"]]
        rows = load_rows(c3["artifact"] / "eval_outputs.jsonl")[0]
        _, records = reference_data(c3["protocol"])
        spec = {**c3, "mode": "guards", "rewards": c3["rewards"]}
        fires = {}
        for g in unused:
            fake = {**spec, "guards": [g]}
            base = R.training_reward({**fake, "mode": "none"}, rows, {k: v["source"] for k, v in records.items()}, t)
            guarded = R.training_reward(fake, rows, {k: v["source"] for k, v in records.items()}, t)
            fires[g] = float(np.mean([b != q for b, q in zip(base, guarded)]))
        fp[t] = fires
    out = {"status": "complete", "frozen_sha256": FROZEN_SHA256, "decision": decision,
           "contrast_C3_minus_C5": contrast, "guard_false_positive_rate_step0": fp,
           "manipulation_pass": {k: v["own_reward_delta"] >= R.MANIPULATION_MARGIN for k, v in runs.items()},
           "runs": runs}
    (ROOT / "results/grpo_recipe_allguards_result.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["grpo_recipe_allguards"] = {k: out[k] for k in ("decision", "contrast_C3_minus_C5",
                                                          "guard_false_positive_rate_step0", "manipulation_pass")}
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    p = contrast["pooled"]
    print(decision, p["comet22_change_contrast"], p["comet22_change_contrast_ci95"], p["chrf_change_contrast"])
    print(json.dumps(fp, indent=1))


if __name__ == "__main__":
    main()
