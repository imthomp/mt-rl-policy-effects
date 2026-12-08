"""How often each training guard fires on acceptable text, per language (exploratory, 2026-12-07).

Question: is "switch on every guard" free everywhere, or does it cost something in low-resource languages?  The C5
result (results/grpo_recipe_allguards_result.json) measured guard firing only in Chinese, German, Japanese, Russian
and Spanish.  This applies every guard, exactly as training applies it (analyze_grpo_recipe.training_reward), to:

  reference  the human reference translation of every eval segment.  Any firing is a false alarm by construction.
  initial    the policy's step-0 (untrained) greedy outputs on the same segments, as in C5.

Languages: the 7 recipe languages (Qwen2.5-7B-Instruct, results/recipe_runs.json, C1 seed-0 artifact) and Gujarati
(Qwen2.5-0.5B-Instruct, results/recipe_extension_runs.json, R_XA_audit_q05_engu_seed0).  r_lang is each run's frozen
value.  No training, no GPU.  Writes results/guard_false_alarms.json and merges SSOT key guard_false_alarms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import analyze_grpo_recipe as R
from analyze_grpo_scale import load_rows
from eval_grpo_reference import reference_data

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
GUARDS = json.loads((ROOT / "results/recipe_allguards_runs.json").read_text())["all_guards"]


def runs() -> dict[str, dict]:
    specs = R.logical_runs(json.loads(R.MANIFEST.read_text()))
    out = {}
    for spec in sorted(specs.values(), key=lambda s: (s["target"], s["condition"], s["seed"])):
        if spec["seed"] == 0 and spec["target"] not in out and (spec["artifact"] / "eval_outputs.jsonl").exists():
            out[spec["target"]] = spec
    ext = json.loads((ROOT / "results/recipe_extension_runs.json").read_text())["runs"]
    gu = "R_XA_audit_q05_engu_seed0"
    out["Gujarati"] = {**ext[gu], "artifact": ROOT / "artifacts/grpo_ext" / gu}
    return out


def fire_rates(spec: dict, rows: list[dict], sources: dict[str, str], target: str) -> dict[str, float]:
    base_spec = {**spec, "mode": "guards"}
    base = R.training_reward({**base_spec, "mode": "none"}, rows, sources, target)
    rates = {}
    for g in GUARDS:
        guarded = R.training_reward({**base_spec, "guards": [g]}, rows, sources, target)
        rates[g] = float(np.mean([b != q for b, q in zip(base, guarded)]))
    guarded = R.training_reward({**base_spec, "guards": GUARDS}, rows, sources, target)
    rates["any"] = float(np.mean([b != q for b, q in zip(base, guarded)]))
    return rates


def main() -> None:
    result = {"status": "exploratory", "guards": GUARDS, "languages": {}}
    for target, spec in sorted(runs().items()):
        initial = load_rows(spec["artifact"] / "eval_outputs.jsonl")[0]
        _, records = reference_data(spec["protocol"])
        sources = {k: v["source"] for k, v in records.items()}
        keys = [r["segment_key"] for r in initial]
        # References get the same reward columns as the initial rows; only whether a guard fires matters here.
        refs = [{**r, "output": records[r["segment_key"]]["reference"]} for r in initial]
        result["languages"][target] = {
            "policy": spec["policy_model"], "protocol": spec["protocol"], "r_lang": spec["r_lang"],
            "segments": len(keys),
            "reference": fire_rates(spec, refs, sources, target),
            "initial": fire_rates(spec, initial, sources, target)}
    (ROOT / "results/guard_false_alarms.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["guard_false_alarms"] = result
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    for t, v in result["languages"].items():
        print(f"{t:10s} n={v['segments']:4d}  ref any={v['reference']['any']:.3f}  init any={v['initial']['any']:.3f}  "
              + " ".join(f"{g}={v['reference'][g]:.3f}" for g in GUARDS if v['reference'][g] > 0.01))


if __name__ == "__main__":
    main()
