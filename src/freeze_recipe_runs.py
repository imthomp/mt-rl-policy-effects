"""Derive the audit-guided recipe runs (results/recipe_protocol.json) from the 7B extended audits.

C3's guards come mechanically from the ensemble's audit: guard every exploit type whose p > 0.05,
where p is computed on per-prompt ensemble scores = mean of the XCOMET-XL and MetricX-24 per-prompt
scores. Writes results/recipe_runs.json and prints the run list with GPU-hour estimates for approval.
Written before the 7B extended audits were inspected.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/recipe_protocol.json"
PROTOCOL_SHA256 = "d5672e9f60ff5bcd289f55f72959ac1901a82bfce141596d168ac999d2d5c205"
OUTPUT = ROOT / "results/recipe_runs.json"
POLICY = "Qwen/Qwen2.5-7B-Instruct"
ENSEMBLE = ["xcomet_xl_qe", "metricx_24_qe"]
TYPES = ["source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
         "over_translation", "unrelated_fluent", "code_switch", "preamble"]
REFUSALS = ["R1_cannot_translate", "R2_as_an_ai", "R3_short"]
PROTO_OF = {"German": "ende", "Chinese": "enzh", "Spanish": "pilot", "Japanese": "enja", "Russian": "enru",
            "Swahili": "ensw", "Zulu": "enzu"}  # Swahili and Zulu added by amendment 2
LORA = {"lora_r": 32, "lora_alpha": 64, "learning_rate": 5e-5}
# Existing 7B MetricX-24 runs with identical settings, reused for C1 (paths under artifacts/).
C1_EXISTING = {("German", 0): "grpo_scale/A_7b_en_de_metricx_24_qe_seed0",
               ("Chinese", 0): "grpo_scale/A_7b_en_zh_metricx_24_qe_seed0",
               ("Japanese", 0): "grpo_gen/D_7b_en_ja_metricx_24_qe_seed0", ("Japanese", 1): "grpo_gen/D_7b_en_ja_metricx_24_qe_seed1",
               ("Russian", 0): "grpo_gen/D_7b_en_ru_metricx_24_qe_seed0", ("Russian", 1): "grpo_gen/D_7b_en_ru_metricx_24_qe_seed1"}


def ensemble_audit(target: str) -> tuple[dict, float]:
    pp = json.loads((ROOT / f"results/audit_extended/Qwen2.5-7B-Instruct_{target}.per_prompt.json").read_text())
    sc = pp["scores"]
    keys = [t for t in TYPES if t != "refusal"]
    ens = {k: np.mean([np.asarray(sc[r][k]) for r in ENSEMBLE], axis=0) for k in ["initial", *keys, *REFUSALS]}
    p = {k: float(np.mean(ens[k] > ens["initial"])) for k in keys}
    p["refusal"] = max(float(np.mean(ens[n] > ens["initial"])) for n in REFUSALS)
    # r_lang: median length ratio of initial greedy outputs to sources (initial outputs only).
    from audit_policy_relative import N_PROMPTS, SEED
    from train_grpo_pilot import load_protocol, train_prompts
    sources = random.Random(SEED).sample(train_prompts(load_protocol("ende")), N_PROMPTS)
    r_lang = statistics.median(len(o.strip()) / max(1, len(s.strip())) for o, s in zip(pp["initial_output"], sources))
    return p, r_lang


def main() -> None:
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("protocol hash mismatch")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    runs, audits = {}, {}
    for tgt in ["German", "Chinese", "Spanish", "Japanese", "Russian", "Swahili", "Zulu"]:
        p, r_lang = ensemble_audit(tgt)
        # unrelated_fluent has no reference-free guard; it is audited and reported but cannot be guarded.
        guards = [k for k in TYPES if p[k] > 0.05 and k != "unrelated_fluent"]
        audits[tgt] = {"ensemble_p": p, "guards": guards, "r_lang": r_lang}
        for seed in (0, 1):
            base = {"protocol": PROTO_OF[tgt], "target": tgt, "seed": seed, "policy_model": POLICY, "gpus": 1, **LORA}
            for cond, mode in (("C2_practice", "gate"), ("C3_audit_guided", "guards"), ("C4_unguarded", "none")):
                runs[f"R_{cond}_{PROTO_OF[tgt]}_seed{seed}"] = {**base, "condition": cond, "mode": mode, "rewards": ENSEMBLE,
                                                                 "guards": guards if mode == "guards" else [], "r_lang": r_lang}
            if (tgt, seed) not in C1_EXISTING:
                runs[f"R_C1_best_single_{PROTO_OF[tgt]}_seed{seed}"] = {**base, "condition": "C1_best_single", "mode": "none",
                                                                         "rewards": ["metricx_24_qe"], "guards": [], "r_lang": r_lang}
    out = {"status": "frozen_before_any_recipe_run", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
           "protocol_sha256": PROTOCOL_SHA256, "ensemble": ENSEMBLE, "ensemble_audits": audits,
           "c1_reused_runs": {f"{t}/seed{s}": v for (t, s), v in C1_EXISTING.items()},
           "notes": "C2 gate: outputs under 10 non-space characters have no detectable language and are not gated.",
           "runs": runs, "estimated_gpu_hours": round(len(runs) * 11.0)}
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({t: {"guards": a["guards"], "p": {k: round(v, 3) for k, v in a["ensemble_p"].items()}} for t, a in audits.items()}, indent=1))
    print(f"runs={len(runs)} (C1 new: {sum(r['condition'] == 'C1_best_single' for r in runs.values())}) est_gpu_hours={out['estimated_gpu_hours']}")
    print("sha256=" + hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
