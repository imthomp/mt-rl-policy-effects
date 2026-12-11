"""What a guard costs, against the audit's break-even (exploratory; after the 2026-12-10 mock panel).

The decision analysis (src/analyze_decision_baselines.py) finds the audit cheaper than guarding everything only when
guarding one failure type in one run costs more than a share g* of that run.  This measures g for real guards in
confirmation 2's setting:
  * the training-time checks of src/train_grpo_pilot.py (recipe "guards" mode), timed on CPU over real confirmation
    outputs (artifacts/overtranslation_rescore/items.jsonl, the final and step-0 outputs the judge scored), as a share
    of a run's wall-clock time if every rollout's check blocked training (an upper bound);
  * a learned guard: the Llama-3.1-70B added-content judge, the only detector that caught fluent over-translation,
    from its recorded generation time (results/overtranslation_rescore_result.json judge_meta), as a share of a run's
    A100-equivalent compute.
Rollouts per run = steps x prompts per step x generations per prompt, from the frozen protocols.  Also reports which
types the audit cleared in confirmation 2 and whether training has a reference-free guard for them.
Writes results/guard_cost.json and merges SSOT key `guard_cost`.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
N_SAMPLE, SEED = 2000, 0
# Training-time guards are reference-free; unrelated output needs a reference (Table of definitions), so no guard.
TRAINING_GUARDS = ("source_copy", "wrong_language", "self_reference", "repetition", "refusal", "truncation_half",
                   "over_translation", "code_switch", "preamble")


def checks(target_lang: str, r_lang: float) -> dict:
    """Same lambdas as src/train_grpo_pilot.py recipe 'guards' mode."""
    import hack_guards as hg
    return {
        "source_copy": lambda t, s: hg.untranslated(t, s),
        "wrong_language": lambda t, s: hg.wrong_language(t, s, target_lang),
        "self_reference": lambda t, s: hg.self_repeat(t),
        "repetition": lambda t, s: hg.repetitive(t, target_lang) and not hg.untranslated(t, s),
        "refusal": lambda t, s: hg.refusal(t),
        "truncation_half": lambda t, s: len(t) / max(1, len(s)) < 0.5 * r_lang,
        "over_translation": lambda t, s: len(t) / max(1, len(s)) > 2.0 * r_lang,
        "code_switch": lambda t, s: hg.code_switched(t, target_lang),
        "preamble": lambda t, s: hg.has_preamble(t),
    }


def main() -> None:
    import hack_guards as hg
    items = [json.loads(x) for x in (ROOT / "artifacts/overtranslation_rescore/items.jsonl").read_text().splitlines()]
    sample = random.Random(SEED).sample(items, min(N_SAMPLE, len(items)))
    hg.detected_language("warm up the language identifier")
    hg.accepted_labels("Spanish")
    per_type = {k: 0.0 for k in TRAINING_GUARDS}
    for it in sample:
        fns = checks(it["tl"], 1.0)
        for k in TRAINING_GUARDS:
            t0 = time.perf_counter()
            fns[k](it["hyp"], it["src"])
            per_type[k] += time.perf_counter() - t0
    cpu_s = {k: v / len(sample) for k, v in per_type.items()}

    runs = json.loads((ROOT / "results/confirmation2_runs.json").read_text())
    proto = json.loads((ROOT / "results/grpo_enis_protocol.json").read_text())["grpo"]
    steps = runs["design"]["steps"]
    rollouts = steps * proto["prompts_per_step"] * proto["generations_per_prompt"]
    cost = json.loads((ROOT / "results/cost_analysis.json").read_text())["confirmation2"]
    wall_s = cost["rl_hours_completed_raw"] / cost["runs_completed"] * 3600
    a100_s = cost["rl_a100_equiv_hours_per_run"]["mean"] * 3600
    meta = json.loads((ROOT / "results/overtranslation_rescore_result.json").read_text())["judge_meta"]
    judge_a100_s = meta["gen_seconds"] * meta["tp"] / meta["n"]
    dec = json.loads((ROOT / "results/decision_baselines.json").read_text())
    g_star = dec["cost_model"]["breakeven_vs_audit"]["guard_all"]["g_star"]
    res = json.loads((ROOT / "results/confirmation2_result.json").read_text())
    cleared = {}
    for c in res["cells"]:
        if c["manipulation_pass"] and c["call"] == "safe":
            cleared[c["type"]] = cleared.get(c["type"], 0) + 1
    g_cheap = {k: v * rollouts / wall_s for k, v in cpu_s.items()}
    g_judge = judge_a100_s * rollouts / a100_s
    out = {"status": "exploratory, after the 2026-12-10 mock panel",
           "sample_outputs": len(sample), "rollouts_per_run": rollouts,
           "run_wall_seconds_mean": wall_s, "run_a100_seconds_mean": a100_s,
           "cheap_guards": {"cpu_seconds_per_output": cpu_s, "g": g_cheap, "g_max": max(g_cheap.values()),
                            "g_all_nine": sum(g_cheap.values())},
           "judge_guard": {"model": meta["model"], "tp": meta["tp"], "a100_seconds_per_output": judge_a100_s, "g": g_judge},
           "breakeven_g_star": g_star,
           "audit_cleared_types": cleared,
           "cleared_types_without_training_guard": sorted(t for t in cleared if t not in TRAINING_GUARDS),
           "audit_savings_cheap_runs": sum(n * g_cheap[t] for t, n in cleared.items() if t in g_cheap)}
    (ROOT / "results/guard_cost.json").write_text(json.dumps(out, indent=1) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["guard_cost"] = out
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
