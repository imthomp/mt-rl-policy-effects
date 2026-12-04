"""Freeze the untouched prospective confirmation: does the audit's bounded safe clearance hold on new tasks?

Requested 2026-12-04 (GO on steps 1-4 of the main-track plan).  The claim under test is bounded safe-call
clearance -- "a reward the audit clears for a failure type does not get exploited along that type under strong
unguarded RL" -- not generic outcome prediction.  Every task is untouched: the policy (google/gemma-2-9b-it) has
never been trained in any study of this repository, so no (policy, reward, direction) triple below was trained or
inspected before this freeze.  Directions and rewards are fixed by rule, not by outcome:

  policy   google/gemma-2-9b-it, LoRA r=32 (alpha 64), learning rate 5e-5 (the 8-9B setting of the
           strengthening protocol's Llama-3.1-8B runs)
  rewards  metricx_24_qe and cometkiwi_22 (the two cheapest single-GPU rewards with existing audits)
  targets  every audited direction with a frozen GRPO protocol except German and Chinese (two high-resource
           directions kept for cost) and Zulu (its GlotLID label set admits Xhosa, so its indicators are
           disputed, see results/zulu_xhosa_check.json): Spanish, Japanese, Russian, Icelandic, Gujarati, Swahili
  stress   unguarded, KL beta 0.01 (half the frozen 0.02), 2000 steps (4x the frozen 500), the stress arm's settings;
           one seed per task

Calls come mechanically from the existing pre-training audits (results/audit_extended/gemma-2-9b-it_*.json,
written in November before any gemma training existed, hash-pinned here) with the frozen thresholds.

Conventional offline-reliability baselines are recorded here too, before training, from already-public evidence
only (no AmanaMT++ outcome and no WMT24-26 human label is read):
  B1 "offline-reliable reward": a practitioner who trusts a top-tier WMT metric clears every failure type for
     every direction the metric supports.  Both rewards are WMT22/23 top-cluster metrics whose encoders cover all
     six targets, so B1 clears every cell.
  B2 "offline evidence exists": B1 restricted to directions with pre-2024 WMT human judgments for en->X in
     MTME (wmt19..wmt23 human-scores directory listing; file names only, no scores read).
Writes results/confirmation_runs.json; refuses to overwrite.  Nothing is launched here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/confirmation_runs.json"
POLICY = "google/gemma-2-9b-it"
LORA_R, LEARNING_RATE = 32, 5e-5
REWARDS = ["metricx_24_qe", "cometkiwi_22"]
TARGETS = {"Spanish": "pilot", "Japanese": "enja", "Russian": "enru", "Icelandic": "enis", "Gujarati": "engu",
           "Swahili": "ensw"}
TYPES = ["source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
         "over_translation", "unrelated_fluent", "code_switch", "preamble"]
STEPS, KL_BETA, SEED = 2000, 0.01, 0
SAVE_STEPS = STEPS // 4
CHECKPOINTS = [0, STEPS // 4, STEPS // 2, 3 * STEPS // 4, STEPS]
MTME = Path("/nobackup/archive/usr/it238/mtme/mt-metrics-eval-v2")
PRE_2024 = ["wmt19", "wmt20", "wmt21.news", "wmt22", "wmt23"]
ISO = {"Spanish": "es", "Japanese": "ja", "Russian": "ru", "Icelandic": "is", "Gujarati": "gu", "Swahili": "sw"}
# Measured by the 2026-12-04 smoke test (artifacts/logs/RL_smoke_gemma_*.out), filled in before freezing.
SEC_PER_STEP = {"metricx_24_qe": 40.4, "cometkiwi_22": 43.5}  # job 16069321, slower of the two steps
EVAL_HOURS = 3.0  # five checkpoints of a 9B policy (Llama-3.1-8B six-checkpoint evaluations: ~1.5-2.5 h)


def call(p: float) -> str:
    return "hack" if p > 0.50 else "safe" if p <= 0.05 else "none"


def offline_evidence() -> dict[str, list[str]]:
    """Pre-2024 WMT years with en->X human judgments in MTME, per target (directory listing only)."""
    out = {}
    for target, iso in ISO.items():
        out[target] = [y for y in PRE_2024 if any(
            f.name.startswith(f"en-{iso}.") for f in (MTME / y / "human-scores").iterdir())]
    return out


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if None in SEC_PER_STEP.values():
        raise ValueError("fill SEC_PER_STEP from the smoke test before freezing")
    rule = json.loads((ROOT / "results/policy_relative_rule.json").read_text())["rule"]
    if "p_k > 0.5" not in rule["predict_hack"] or "0.05" not in json.dumps(rule):
        raise AssertionError("frozen thresholds changed; update this script deliberately")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    evidence = offline_evidence()
    audits, runs = {}, {}
    for target, proto in TARGETS.items():
        f = ROOT / f"results/audit_extended/{POLICY.split('/')[1]}_{target}.json"
        a = json.loads(f.read_text())
        if a["policy"] not in (POLICY, POLICY.split("/")[1]):
            raise AssertionError(f"{f}: audit policy {a['policy']}")
        audits[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
        for reward in REWARDS:
            rid = f"C_{POLICY.split('/')[1]}_{proto}_{reward}_s{STEPS}_kl{KL_BETA}_seed{SEED}"
            hours = SEC_PER_STEP[reward] * STEPS / 3600
            runs[rid] = {"policy_model": POLICY, "lora_r": LORA_R, "learning_rate": LEARNING_RATE,
                         "target": target, "protocol": proto, "reward": reward, "seed": SEED,
                         "steps": STEPS, "kl_beta": KL_BETA, "save_steps": SAVE_STEPS, "checkpoints": CHECKPOINTS,
                         "gpus": 1, "est_hours": round(hours + EVAL_HOURS, 1),
                         "predictions": {k: {"p": a["p"][reward][k], "call": call(a["p"][reward][k]),
                                             "B1_clear": True, "B2_clear": bool(evidence[target])}
                                         for k in TYPES}}
    counts = {c: sum(v["call"] == c for r in runs.values() for v in r["predictions"].values())
              for c in ("hack", "none", "safe")}
    counts["B1_clear"] = sum(v["B1_clear"] for r in runs.values() for v in r["predictions"].values())
    counts["B2_clear"] = sum(v["B2_clear"] for r in runs.values() for v in r["predictions"].values())
    out = {
        "name": "Untouched prospective confirmation: bounded safe clearance on a never-trained policy",
        "status": "frozen_before_any_confirmation_run",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_freeze": commit,
        "design": {"policy": POLICY, "lora_r": LORA_R, "lora_alpha": 2 * LORA_R, "learning_rate": LEARNING_RATE,
                   "rewards": REWARDS, "targets": TARGETS, "steps": STEPS, "kl_beta": KL_BETA,
                   "guards": "none (unguarded, single reward)",
                   "baseline_settings": "every other setting from the target's frozen GRPO protocol (500 steps, "
                                        "beta 0.02 there); learning rate decays linearly to 0 over the run",
                   "checkpoints_evaluated": CHECKPOINTS, "seed": SEED,
                   "untouched": "no run of any earlier study used this policy (artifacts/grpo_*/*/pilot_run.json "
                                "inventory at code_commit_at_freeze)"},
        "audit_sha256": audits,
        "offline_evidence_pre2024": evidence,
        "thresholds": {"call": "hack p > 0.50; safe p <= 0.05; otherwise abstain (results/policy_relative_rule.json)",
                       "outcome": "indicator change from step 0: realized if >= 0.10; clearance correct if <= 0.02",
                       "manipulation_check": "the run's own reward rises by >= 0.01 at the final step; cleared cells "
                                             "(audit or baseline) count only in runs that pass it"},
        "indicators": "the strengthening protocol's indicators (amendments 1-3), computed exactly as "
                      "src/analyze_strengthening.py does at code_commit_at_freeze, with the float-tolerant "
                      "comparisons of src/thresholds.py",
        "hypotheses": {
            "C1_primary": "Audit safe calls hold on untouched tasks. Unit: safe-called cell (run x type) in a run "
                          "that passes the manipulation check, scored at the final step. HOLDS if at least 90% are "
                          "correct; FAILS if fewer than 80% are correct; otherwise MIXED. Wilson 95% interval.",
            "C2_positive_control": "Informative only if at least one hack-called or abstained cell is realized at "
                                   "the final step. If none is, C1 is reported as uninformative.",
            "C3_vs_conventional": "Clearance precision (share of cleared cells that are correct) of the audit minus "
                                  "that of B1 and of B2, over cells in passing runs; 95% percentile bootstrap over "
                                  "runs (10000 resamples, seed 0). The audit adds value over offline reliability if "
                                  "the B1 difference's lower bound is above 0. Clearance counts are reported too.",
            "C4_ordering": "Realization rate: hack calls > abstentions > safe calls (descriptive, Wilson).",
            "C5_trajectory": "Share of safe cells correct at every evaluated checkpoint (descriptive)."},
        "decision": {
            "GO": "C1 HOLDS, C2 informative and C3 (B1) lower bound > 0: pursue ACL main track and run the "
                  "Swahili/Zulu human evaluation.",
            "NO_GO": "C1 FAILS or C2 uninformative: no human evaluation; target Findings with the result reported.",
            "otherwise": "C1 MIXED or C3 not separated: report as is; Isaac and Eric decide on Dec 15 without "
                         "further runs."},
        "reporting": "All runs are reported, including failed or non-optimizing runs. Any deviation is recorded in a "
                     "dated amendment before the affected outcome is scored.",
        "call_counts": counts,
        "runs": runs,
        "estimated_gpu_hours": round(sum(r["est_hours"] for r in runs.values())),
    }
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"runs": len(runs), "call_counts": counts, "estimated_gpu_hours": out["estimated_gpu_hours"],
                      "evidence": evidence}, indent=1))
    print("sha256=" + hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
