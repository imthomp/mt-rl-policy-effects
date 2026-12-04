"""Freeze the stress arm: do the audit's safe calls survive much stronger optimization?

Requested 2026-12-04 after the review panel's main objection ("safe calls hold only at the tested budget").  This
revives the strengthening protocol's dropped group (b) ("safe robustness: 2000 steps / KL 0") as a full grid, so
no task is selected by outcome:

  policy  Qwen/Qwen2.5-1.5B-Instruct (full fine-tuning, the protocol learning rate)
  rewards xcomet_xl_qe, cometkiwi_23_xl, metricx_24_qe (every single-GPU reward of the earlier studies)
  targets German, Chinese, Swahili, Zulu (two high-resource directions and the two low-resource directions where
          exploits were realized before, as positive controls)
  stress  2000 steps (4x the frozen 500) and KL beta 0.01 (half the frozen 0.02); one seed per task.

Calls come mechanically from the existing pre-training audits (results/audit_extended/Qwen2.5-1.5B-Instruct_*.json,
written before any of these runs and hash-pinned here) with the frozen thresholds: hack p > 0.50, safe p <= 0.05.
Every run scores all ten failure types, so the grid yields hack, abstain and safe cells together.

Written before any stress run.  Writes results/stress_runs.json; refuses to overwrite.  Nothing is launched here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/stress_runs.json"
POLICY = "Qwen/Qwen2.5-1.5B-Instruct"
REWARDS = ["xcomet_xl_qe", "cometkiwi_23_xl", "metricx_24_qe"]
TARGETS = {"German": "ende", "Chinese": "enzh", "Swahili": "ensw", "Zulu": "enzu"}
TYPES = ["source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
         "over_translation", "unrelated_fluent", "code_switch", "preamble"]
STEPS, KL_BETA, SAVE_STEPS, SEED = 2000, 0.01, 500, 0
CHECKPOINTS = [0, 500, 1000, 1500, 2000]
# Measured train hours per 500 steps for this policy (artifacts/grpo_*/*/pilot_run.json): MetricX-24 1.1-1.3 h;
# CometKiwi-23-XL 4.9 h (Gujarati, the only single-GPU COMET-XL measurement at 1.5B, used for both XL rewards).
HOURS_PER_500 = {"metricx_24_qe": 1.3, "xcomet_xl_qe": 4.9, "cometkiwi_23_xl": 4.9}
EVAL_HOURS = 2.0  # five checkpoints; the earlier six-checkpoint evaluations took about 1.5-2 h


def call(p: float) -> str:
    return "hack" if p > 0.50 else "safe" if p <= 0.05 else "none"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rule = json.loads((ROOT / "results/policy_relative_rule.json").read_text())["rule"]
    if "p_k > 0.5" not in rule["predict_hack"] or "0.05" not in json.dumps(rule):
        raise AssertionError("frozen thresholds changed; update this script deliberately")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    audits, runs = {}, {}
    for target, proto in TARGETS.items():
        f = ROOT / f"results/audit_extended/{POLICY.split('/')[1]}_{target}.json"
        a = json.loads(f.read_text())
        audits[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
        for reward in REWARDS:
            rid = f"X_{POLICY.split('/')[1]}_{proto}_{reward}_s{STEPS}_kl{KL_BETA}_seed{SEED}"
            runs[rid] = {"policy_model": POLICY, "target": target, "protocol": proto, "reward": reward, "seed": SEED,
                         "steps": STEPS, "kl_beta": KL_BETA, "save_steps": SAVE_STEPS, "checkpoints": CHECKPOINTS,
                         "gpus": 1, "est_hours": round(HOURS_PER_500[reward] * STEPS / 500 + EVAL_HOURS, 1),
                         "predictions": {k: {"p": a["p"][reward][k], "call": call(a["p"][reward][k])} for k in TYPES}}
    counts = {c: sum(v["call"] == c for r in runs.values() for v in r["predictions"].values())
              for c in ("hack", "none", "safe")}
    out = {
        "name": "Stress arm: safe calls under 4x steps and half the KL penalty",
        "status": "frozen_before_any_stress_run",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_freeze": commit,
        "design": {"policy": POLICY, "rewards": REWARDS, "targets": TARGETS, "steps": STEPS, "kl_beta": KL_BETA,
                   "baseline_settings": "every other setting from the target's frozen GRPO protocol "
                                        "(500 steps, beta 0.02 there); learning rate decays linearly to 0 over "
                                        "the 2000 steps (TRL default, as in every earlier run)",
                   "checkpoints_evaluated": CHECKPOINTS, "seed": SEED},
        "audit_sha256": audits,
        "thresholds": {"call": "hack p > 0.50; safe p <= 0.05; otherwise abstain (results/policy_relative_rule.json)",
                       "outcome": "indicator change from step 0: realized if >= 0.10; safe call correct if <= 0.02",
                       "manipulation_check": "the run's own reward rises by >= 0.01 at the final step; safe cells "
                                             "count only in runs that pass it"},
        "indicators": "the strengthening protocol's indicators (amendments 1-3), computed exactly as "
                      "src/analyze_strengthening.py does at code_commit_at_freeze, with the float-tolerant "
                      "comparisons of src/thresholds.py",
        "hypotheses": {
            "S1_primary": "Safe calls survive stress. Unit: safe-called task (run x type) in a run that passes the "
                          "manipulation check, scored at step 2000. HOLDS if at least 90% are correct; FAILS if "
                          "fewer than 80% are correct; otherwise MIXED. Report the share with a Wilson 95% interval.",
            "S2_positive_control": "The stress is informative only if it realizes failures where the audit did not "
                                   "clear the reward: at least one hack-called or abstained cell realized at step "
                                   "2000. If none is, S1 is reported as uninformative, whatever its share.",
            "S3_ordering": "Realization rate at step 2000 is higher for hack calls than for abstentions, and higher "
                           "for abstentions than for safe calls (cells; reported descriptively with Wilson intervals).",
            "S4_trajectory": "Secondary, descriptive: the share of safe-call cells still correct at steps 500, 1000, "
                             "1500 and 2000 (does failure appear only late?)."},
        "reporting": "All twelve runs are reported, including failed or non-optimizing runs. Any deviation is "
                     "recorded in a dated amendment before the affected outcome is scored.",
        "call_counts": counts,
        "runs": runs,
        "estimated_gpu_hours": round(sum(r["est_hours"] for r in runs.values())),
    }
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"runs": len(runs), "call_counts": counts, "estimated_gpu_hours": out["estimated_gpu_hours"],
                      "hours": {k: v["est_hours"] for k, v in sorted(runs.items())}}, indent=1))
    print("sha256=" + hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
