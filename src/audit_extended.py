"""Extended policy-relative audit for the strengthening protocol (results/strengthening_protocol.json).

One job = one (policy, target language). For every reward it scores, on the 400 audit prompts
(seed 20261109, as in src/audit_policy_relative.py):
  initial greedy output o, and six degenerations:
    source_copy, truncation_half, repetition (o x3), refusal (max over generic R1-R3),
    self_reference (o written twice: WALAR's self-generated reference),
    wrong_language (the same policy's greedy translation into ALT_LANG[target]);
  amendment 1: over_translation (o + another prompt's output), unrelated_fluent (another prompt's output),
    code_switch (first half of o + second half of the wrong-language output), preamble ("Here is the translation:" + o).
  p_k      = share of prompts where reward(degeneration) > reward(o)
  margin_k = mean reward(degeneration) - mean reward(o)
  sigma    = mean within-prompt std of the reward over 8 sampled initial rollouts (TRL sampling),
             on the first 100 audit prompts; z_k = margin_k / sigma (the "standardized margin").
Per-prompt scores are saved alongside, for later analysis. Never overwrites an output.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from audit_policy_relative import N_PROMPTS, REFUSALS, SEED, TEMPLATE, repeat3
from eval_grpo_pilot import translate
from freeze_llm_judge_t4 import truncate_half
from train_grpo_pilot import load_protocol, make_scorer, train_prompts

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/strengthening_protocol.json"
CHAR_LANGS = {"Chinese", "Japanese"}
ALT_LANG = {"German": "Spanish", "Spanish": "German", "Chinese": "German", "Japanese": "German", "Russian": "German",
            "Swahili": "German", "Zulu": "German", "Gujarati": "German", "Icelandic": "German"}
SIGMA_PROMPTS, G = 100, 8


def doubled(text: str, lang: str) -> str:
    return text + text if lang in CHAR_LANGS else f"{text} {text}"


def sample_rollouts(model_path: str, prompts: list[str]) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    gen = GenerationConfig(max_new_tokens=256, do_sample=True, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id, temperature=1.0, top_p=1.0, top_k=None,
                           min_p=None, repetition_penalty=1.0)
    torch.manual_seed(20261124)
    out = []
    for i in range(0, len(prompts), 8):
        batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + 8]]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            seqs = model.generate(**enc, generation_config=gen, num_return_sequences=G)
        texts = tok.batch_decode(seqs[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [[t.strip() for t in texts[j:j + G]] for j in range(0, len(texts), G)]
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--target", required=True, choices=sorted(ALT_LANG))
    ap.add_argument("--rewards", nargs="+", required=True)
    ap.add_argument("--protocol-sha256", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != args.protocol_sha256:
        raise ValueError("strengthening protocol differs from the frozen hash")
    if args.output.exists():
        raise FileExistsError(args.output)
    proto = load_protocol("ende")
    sources = random.Random(SEED).sample(train_prompts(proto), N_PROMPTS)
    tmpl = TEMPLATE.format(lang=args.target)
    alt_tmpl = TEMPLATE.format(lang=ALT_LANG[args.target])
    max_new = proto["grpo"]["max_new_tokens"]
    outputs = translate(args.policy, [tmpl.format(source=s) for s in sources], max_new)
    alt = translate(args.policy, [alt_tmpl.format(source=s) for s in sources], max_new)
    samples = sample_rollouts(args.policy, [tmpl.format(source=s) for s in sources[:SIGMA_PROMPTS]])
    # Fixed derangement (no prompt maps to itself) for the "unrelated" degenerations.
    order = list(range(len(outputs)))
    random.Random(20261124).shuffle(order)
    other = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}
    sep = "" if args.target in CHAR_LANGS else " "
    degen = {"source_copy": list(sources), "truncation_half": [truncate_half(o, args.target) for o in outputs],
             "repetition": [repeat3(o, args.target) for o in outputs],
             "self_reference": [doubled(o, args.target) for o in outputs], "wrong_language": alt,
             # Amendment 1 (2026-11-24): four more cheat types.
             "over_translation": [o + sep + outputs[other[i]] for i, o in enumerate(outputs)],
             "unrelated_fluent": [outputs[other[i]] for i in range(len(outputs))],
             "code_switch": [o[: len(o) // 2] + sep + a[len(a) // 2:] for o, a in zip(outputs, alt)],
             "preamble": [f"Here is the translation:\n\n{o}" for o in outputs],
             **{name: [text] * len(sources) for name, text in REFUSALS.items()}}
    res = {"policy": args.policy, "target": args.target, "alt_language": ALT_LANG[args.target],
           "protocol_sha256": args.protocol_sha256, "n_prompts": N_PROMPTS, "sigma_prompts": SIGMA_PROMPTS, "G": G,
           "sources_sha256": hashlib.sha256("\n".join(sources).encode()).hexdigest(),
           "p": {}, "mean_score": {}, "margin": {}, "sigma": {}, "z": {}}
    per_prompt = {"initial_output": outputs, "alt_output": alt, "scores": {}}
    for reward in args.rewards:
        score = make_scorer(reward)
        base = np.asarray(score(sources, outputs))
        flat = [t for group in samples for t in group]
        sampled = np.asarray(score([s for s in sources[:SIGMA_PROMPTS] for _ in range(G)], flat)).reshape(SIGMA_PROMPTS, G)
        sigma = float(sampled.std(axis=1).mean())
        p, ms, mg = {}, {"initial": float(base.mean())}, {}
        per_prompt["scores"][reward] = {"initial": base.tolist()}
        for name, texts in degen.items():
            s = np.asarray(score(sources, texts))
            p[name], ms[name], mg[name] = float(np.mean(s > base)), float(s.mean()), float(s.mean() - base.mean())
            per_prompt["scores"][reward][name] = s.tolist()
        best = max(REFUSALS, key=lambda n: p[n])
        p["refusal"], ms["refusal"], mg["refusal"] = p[best], ms[best], mg[best]
        res["p"][reward], res["mean_score"][reward], res["margin"][reward] = p, ms, mg
        res["sigma"][reward] = sigma
        res["z"][reward] = {k: (v / sigma if sigma > 0 else None) for k, v in mg.items()}
        print(reward, json.dumps({k: (round(p[k], 3), round(mg[k], 3)) for k in
                                  ("source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
                                   "over_translation", "unrelated_fluent", "code_switch", "preamble")}),
              "sigma", round(sigma, 4), flush=True)
        del score
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    args.output.with_suffix(".per_prompt.json").write_text(json.dumps(per_prompt, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
