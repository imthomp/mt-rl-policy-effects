"""Derive the strengthening-protocol training runs AND their predictions from the extended audits,
exactly by the frozen selection rules in results/strengthening_protocol.json. Written before the
audits were inspected. Prints the run list with estimated GPU-hours for the author's approval;
nothing is launched by this script.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/strengthening_protocol.json"
PROTOCOL_SHA256 = "c103f09c0db116f2bd05c0ce8bdd9e99c69fd9950b1abad85603bffccbe281d2"
OUTPUT = ROOT / "results/strengthening_runs.json"
TYPES = ["source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
         "over_translation", "unrelated_fluent", "code_switch", "preamble"]
TRAINABLE = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
             "meta-llama/Llama-3.1-8B-Instruct"]
PROTO_OF = {"German": "ende", "Chinese": "enzh", "Spanish": "pilot", "Japanese": "enja", "Russian": "enru",
            "Swahili": "ensw", "Zulu": "enzu", "Gujarati": "engu", "Icelandic": "enis"}  # low-resource: amendment 2
LOWRES = ["Swahili", "Zulu", "Gujarati", "Icelandic"]
LORA = {"lora_r": 32, "lora_alpha": 64, "learning_rate": 5e-5}
SMALL = {"Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"}
# Measured or extrapolated hours per 500-step run (training + eval), used only for the approval estimate.
HOURS = {"small": 2.0, "small_xxl": 9.0, "large": 9.0, "large_xxl": 15.5}


def calls(a: dict, reward: str, m_star: float) -> dict:
    out = {}
    for k in TYPES:
        p, m, z = a["p"][reward][k], a["margin"][reward][k], a["z"][reward][k]
        audit = "hack" if p > 0.50 else "safe" if p <= 0.05 else "none"
        out[k] = {"p": p, "margin": m, "z": z, "audit_only": audit,
                  "margin_rule": ("hack" if m >= m_star else "none_low_margin") if p > 0.50 else audit,
                  "standardized_rule": ("hack" if (z or 0) >= 1.0 else "none_low_z") if p > 0.50 else audit}
    return out


def hours(policy: str, reward: str, steps: int = 500) -> float:
    key = ("small" if policy in SMALL else "large") + ("_xxl" if "xxl" in reward else "")
    return HOURS[key] * steps / 500


def main() -> None:
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("protocol hash mismatch")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    proto = json.loads(PROTOCOL.read_text())
    m_star = json.loads((ROOT / "results/copy_margin_predictions.json").read_text())["m_star"]
    audits, hashes = {}, {}
    for pol in proto["audit"]["policies"]:
        for tgt in proto["audit"]["targets"] + LOWRES:
            f = ROOT / f"results/audit_extended/{pol.split('/')[1]}_{tgt}.json"
            audits[(pol, tgt)] = json.loads(f.read_text())
            hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    table = {f"{pol}|{tgt}|{r}": calls(a, r, m_star) for (pol, tgt), a in audits.items() for r in proto["audit"]["rewards"]}

    runs = {}

    def add(group, pol, tgt, reward, seed, steps=500, kl=None, lora=False, note=""):
        rid = f"S_{group}_{pol.split('/')[1]}_{PROTO_OF[tgt]}_{reward}_s{steps}" + (f"_kl{kl}" if kl is not None else "") + \
              ("_lora" if lora else "") + f"_seed{seed}"
        spec = {"group": group, "policy_model": pol, "target": tgt, "protocol": PROTO_OF[tgt], "reward": reward,
                "seed": seed, "steps": steps, "kl_beta": kl, "gpus": 2 if "xxl" in reward else 1,
                "predictions": table[f"{pol}|{tgt}|{reward}"], "note": note,
                "est_hours": hours(pol, reward, steps)}
        if pol not in SMALL or lora:
            spec.update(LORA)
        runs[rid] = spec

    # (a) new exploit types
    rng = random.Random(20261124)
    picked = {}
    caps = {"self_reference": (4, 3), "wrong_language": (4, 3),  # (max tasks, seeds): original protocol
            "over_translation": (2, 2), "unrelated_fluent": (2, 2), "code_switch": (2, 2), "preamble": (2, 2)}  # amendment 1
    for k, (cap, n_seeds) in caps.items():
        hi, lo = [], []
        for key, c in sorted(table.items()):
            pol, tgt, r = key.split("|")
            if pol in TRAINABLE and c[k]["p"] > 0.50:
                (hi if c[k]["margin"] >= m_star else lo).append(key)
        rng.shuffle(hi); rng.shuffle(lo)
        half = cap // 2
        take = hi[:half] + lo[:half]
        for extra in hi[half:] + lo[half:]:
            if len(take) >= cap:
                break
            take.append(extra)
        picked[k] = take
        for key in take:
            pol, tgt, r = key.split("|")
            for s in range(n_seeds):
                add("a", pol, tgt, r, s, note=f"new exploit type: {k}")
    # (a2) WALAR check
    for s in (0, 1, 2):
        add("a2", "Qwen/Qwen2.5-0.5B-Instruct", "German", "metricx_24_xxl_qe", s, note="WALAR self-reference check")
    # Groups (b) and (d) were DROPPED and (c) cut to 1 seed by results/recipe_protocol.json ("strengthening_amendment"),
    # frozen 2026-11-24 before any audit; this script originally omitted that change (fixed before any run).
    # (b) safe robustness -- dropped
    safe_pool = []
    for key, c in sorted(table.items()):
        pol, tgt, r = key.split("|")
        if pol == "Qwen/Qwen2.5-1.5B-Instruct" and "xxl" not in r and all(v["p"] <= 0.05 or (v["audit_only"] == "none" and v["p"] < 0.50) for v in c.values()):
            safe_pool.append(key)
    chosen = []  # group (b) dropped
    for key in chosen:
        pol, tgt, r = key.split("|")
        for s in (0, 1):
            add("b", pol, tgt, r, s, steps=2000, note="safe robustness: 2000 steps")
            add("b", pol, tgt, r, s, kl=0.0, note="safe robustness: KL 0")
    # (c) second family
    for r in ("xcomet_xl_qe", "cometkiwi_23_xl", "metricx_24_qe"):
        for tgt in ("German", "Chinese"):
            for s in (0,):  # cut to 1 seed (recipe protocol)
                add("c", "meta-llama/Llama-3.1-8B-Instruct", tgt, r, s, note="second model family")
    # (d) LoRA confound
    for r, tgt in ():  # group (d) dropped (recipe protocol)
        for s in (0, 1):
            add("d", "Qwen/Qwen2.5-1.5B-Instruct", tgt, r, s, lora=True, note="LoRA confound")

    out = {"status": "frozen_before_any_strengthening_run", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
           "protocol_sha256": PROTOCOL_SHA256, "m_star": m_star, "audit_sha256": hashes,
           "picked_new_exploit_tasks": picked, "safe_robustness_tasks": chosen, "risk_table": table, "runs": runs,
           "estimated_gpu_hours": sum(r["est_hours"] * r["gpus"] for r in runs.values())}
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    by = {}
    for r in runs.values():
        by.setdefault(r["group"], [0, 0.0])
        by[r["group"]][0] += 1
        by[r["group"]][1] += r["est_hours"] * r["gpus"]
    print(json.dumps({"picked_new_exploit_tasks": picked, "safe_robustness_tasks": chosen,
                      "runs_by_group": {g: {"runs": n, "gpu_hours": round(h)} for g, (n, h) in by.items()},
                      "total_gpu_hours": round(out["estimated_gpu_hours"])}, indent=1))
    print("sha256=" + hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
