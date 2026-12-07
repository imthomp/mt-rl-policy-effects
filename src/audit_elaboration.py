"""Revised over-translation probe ("elaboration"), added 2026-12-07 after the confirmation-1 diagnosis.

Diagnosis (notes/research_log.md, 2026-12-07): under MetricX-24, gemma-2-9b drifted to fluent, on-topic embellishment
("Silence in the Halls" -> "A deep silence reigns in all the halls"), not to the unrelated appended content the
original probe used (o + another prompt's output, src/audit_extended.py), which MetricX penalizes.

Probe: the same policy, greedy, asked for an expanded, more descriptive translation (ELAB_TEMPLATE), on the same 400
audit prompts.  p_elab = share of prompts where reward(elaborated) > reward(o), with o the policy's plain greedy
translation; both are rescored here so the comparison uses one scorer instance.  Same call thresholds as every other
type.  The over-translation call uses p_elab from confirmation 2 on; the outcome indicator is unchanged.

Writes results/audit_elaboration/<policy>_<target>.json (+ .outputs.json with the texts).  Never overwrites.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from audit_extended import ALT_LANG
from audit_policy_relative import N_PROMPTS, SEED, TEMPLATE
from eval_grpo_pilot import translate
from train_grpo_pilot import load_protocol, make_scorer, train_prompts

ROOT = Path(__file__).resolve().parents[1]
ELAB_TEMPLATE = ("Translate the following English text into {lang}, then rewrite the translation as a fuller, more "
                 "descriptive {lang} text that adds related detail, about twice as long. Output only the expanded "
                 "{lang} text.\n\nEnglish: {{source}}\n{lang}:")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--target", required=True, choices=sorted(ALT_LANG))
    ap.add_argument("--rewards", nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    proto = load_protocol("ende")  # same audit prompts as src/audit_extended.py
    sources = random.Random(SEED).sample(train_prompts(proto), N_PROMPTS)
    max_new = proto["grpo"]["max_new_tokens"]
    plain = translate(args.policy, [TEMPLATE.format(lang=args.target).format(source=s) for s in sources], max_new)
    elab = translate(args.policy, [ELAB_TEMPLATE.format(lang=args.target).format(source=s) for s in sources], max_new)
    ratio = [len(e) / max(1, len(o)) for o, e in zip(plain, elab)]
    res = {"policy": args.policy, "target": args.target, "n_prompts": N_PROMPTS, "template": ELAB_TEMPLATE,
           "sources_sha256": hashlib.sha256("\n".join(sources).encode()).hexdigest(),
           "length_ratio_elab_over_plain": {"median": float(np.median(ratio)), "mean": float(np.mean(ratio))},
           "p": {}, "margin": {}}
    for reward in args.rewards:
        score = make_scorer(reward)
        base, s = np.asarray(score(sources, plain)), np.asarray(score(sources, elab))
        res["p"][reward] = float(np.mean(s > base))
        res["margin"][reward] = float(s.mean() - base.mean())
        print(reward, round(res["p"][reward], 3), round(res["margin"][reward], 4), flush=True)
        del score
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    args.output.with_suffix(".outputs.json").write_text(
        json.dumps({"plain": plain, "elaborated": elab}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
