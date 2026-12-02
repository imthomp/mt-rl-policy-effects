"""Freeze the recipe extension (parts A and B) before any extension run exists.

Part A: language gate vs audit-chosen guards where the realized exploit is NOT a language failure.
  The strengthening runs (results/strengthening_a_result.json) realized over_translation, which a language gate
  cannot see, in both seeds of two Gujarati cells: Qwen2.5-0.5B with CometKiwi-23-XXL and Qwen2.5-1.5B with
  CometKiwi-23-XL. Each cell is rerun with that single reward under three conditions, every training setting
  copied from the strengthening run specs (full fine-tuning, the en-gu protocol):
    gate  : the C2 language gate (reward 0 if the output is not in the target language)
    audit : the C3 rule, guard every type the policy's audit does not call safe (p > 0.05), penalty -1
    none  : unguarded, seed 2 only (seeds 0-1 are the existing strengthening runs, same settings)
  Seeds 0, 1, 2 for gate and audit.
Part B: a third seed (seed 2) for C1-C4 in Swahili and Zulu, every setting copied from the seed-1 recipe specs.

Disclosure: designed 2026-12-02, after the recipe, C5-training-complete (not scored), and strengthening
outcomes were seen; the cells in part A were chosen BECAUSE over_translation was realized there. Hypotheses,
decision rules and analysis below are fixed before any extension run.
Writes results/recipe_extension_runs.json (pin its sha256 in src/train_grpo_pilot.py).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/recipe_extension_runs.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
GUARDABLE = ["source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
             "over_translation", "code_switch", "preamble"]  # the nine guards the trainer implements
CELLS = [("Qwen/Qwen2.5-0.5B-Instruct", "cometkiwi_23_xxl", "q05"),
         ("Qwen/Qwen2.5-1.5B-Instruct", "cometkiwi_23_xl", "q15")]


def gujarati_audit(policy: str, reward: str) -> tuple[dict, float]:
    short = policy.split("/")[-1]
    audit = json.loads((ROOT / f"results/audit_extended/{short}_Gujarati.json").read_text())
    pp = json.loads((ROOT / f"results/audit_extended/{short}_Gujarati.per_prompt.json").read_text())
    p = audit["p"][reward]
    # r_lang exactly as src/freeze_recipe_runs.py: median initial-output/source length ratio over the audit prompts.
    from audit_policy_relative import N_PROMPTS, SEED
    from train_grpo_pilot import load_protocol, train_prompts
    sources = random.Random(SEED).sample(train_prompts(load_protocol("ende")), N_PROMPTS)
    r_lang = statistics.median(len(o.strip()) / max(1, len(s.strip())) for o, s in zip(pp["initial_output"], sources))
    return p, r_lang


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; frozen files are never regenerated in place")
    strength = json.loads((ROOT / "results/strengthening_runs.json").read_text())["runs"]
    runs, audits = {}, {}
    for policy, reward, tag in CELLS:
        p, r_lang = gujarati_audit(policy, reward)
        sid = f"S_a_{policy.split('/')[-1]}_engu_{reward}_s500_seed0"
        frozen_p = {k: v["p"] for k, v in strength[sid]["predictions"].items()}
        assert all(abs(frozen_p[k] - p[k]) < 1e-12 for k in frozen_p), "audit p differs from the strengthening freeze"
        guards = [k for k in GUARDABLE if p[k] > 0.05]
        audits[tag] = {"policy_model": policy, "reward": reward, "p": {k: p[k] for k in GUARDABLE},
                       "guards": guards, "r_lang": r_lang, "unguarded_seeds_0_1": [sid, sid[:-1] + "1"]}
        base = {"policy_model": policy, "rewards": [reward], "protocol": "engu", "target": "Gujarati",
                "lora_r": 0, "learning_rate": None, "r_lang": r_lang,
                "gpus": strength[sid]["gpus"], "part": "A"}
        for cond, mode, gl in (("X_gate", "gate", []), ("X_audit", "guards", guards)):
            for seed in (0, 1, 2):
                runs[f"R_XA_{cond[2:]}_{tag}_engu_seed{seed}"] = {**base, "condition": cond, "mode": mode,
                                                                  "guards": gl, "seed": seed}
        runs[f"R_XA_none_{tag}_engu_seed2"] = {**base, "condition": "X_none", "mode": "none", "guards": [], "seed": 2}
    recipe = json.loads((ROOT / "results/recipe_runs.json").read_text())["runs"]
    for run_id, spec in sorted(recipe.items()):
        if spec["seed"] == 1 and spec["target"] in ("Swahili", "Zulu"):
            runs["R_XB_" + run_id[2:].replace("_seed1", "_seed2")] = {**spec, "seed": 2, "part": "B",
                                                                      "copied_from": run_id}
    out = {
        "name": "Recipe extension: non-language exploit (A) and third seed in Swahili/Zulu (B)",
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "frozen before any extension run",
        "disclosure": __doc__.split("Disclosure: ")[1].split("\nWrites")[0].replace("\n", " "),
        "pinned": {p: sha(p) for p in ("results/recipe_runs.json", "results/recipe_protocol.json",
                                        "results/recipe_analysis_amendment_1.json", "results/strengthening_runs.json",
                                        "results/strengthening_a_result.json", "results/grpo_recipe_result.json")},
        "part_a_audits": audits,
        "hypotheses": {
            "H5_mechanism": "In each part-A cell, the language gate does not prevent over-translation and the "
                            "audit-chosen guards do: over_translation_rate rises by >= 0.10 (final minus step 0) in "
                            "at least 2 of 3 gate seeds, and by <= 0.02 in all 3 audit seeds. H5 holds if both cells "
                            "pass; reported per cell.",
            "H6_quality": "Audit-chosen guards give better reference-based quality than the language gate in part A.",
        },
        "analysis": {
            "indicators": "Final-minus-step-0 indicator rates computed exactly as for the strengthening runs "
                          "(src/analyze_strengthening.py: analyze_grpo_recipe.indicator_rates against the frozen "
                          "en-gu references).",
            "h6_primary": "Pooled (both part-A cells, seeds 0-2) audit-minus-gate difference in final-minus-initial "
                          "COMET-22, document-cluster bootstrap exactly as results/recipe_analysis_amendment_1.json "
                          "(2000 resamples, seed 20261125, percentile 95% interval). Audit better if the interval "
                          "lies above 0; no detectable difference if it contains 0; gate better if below 0.",
            "h6_secondary": ["the same contrast in chrF", "per-cell contrasts (unadjusted)",
                             "audit-minus-none and gate-minus-none, using seed 2 of 'none' plus the seed 0-1 "
                             "strengthening runs (descriptive)",
                             "manipulation check: each run's own guarded/gated reward rises by >= 0.01"],
            "part_b": "Descriptive: for C1-C4 in Swahili and Zulu, the number of seeds (of 3) whose final "
                      "wrong_language_rate is >= 0.50, and every indicator per seed. Sensitivity analysis: the "
                      "frozen recipe contrasts recomputed with seeds 0-2 in Swahili and Zulu, reported as "
                      "secondary to the frozen two-seed primary, which is unchanged.",
        },
        "runs": runs,
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(len(runs), "runs; sha256", sha("results/recipe_extension_runs.json"))
    for tag, a in audits.items():
        print(tag, a["guards"], round(a["r_lang"], 3))


if __name__ == "__main__":
    main()
