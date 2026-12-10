"""Anchor ablation, GPU part (pre-registered in results/anchor_ablation_prereg.json, 2026-12-10).

1. Translates the 400 audit prompts (seed 20261109, as in src/audit_extended.py) into every confirmation target with
   facebook/nllb-200-3.3B (beam 4, max 256 new tokens).
2. Scores those anchor translations with MetricX-24 QE and CometKiwi-22, the confirmation rewards.
3. Rescores the revised over-translation probe's elaborated outputs per prompt (the elaboration audit saved only the
   texts and the aggregate p) for the confirmation-2 policy.
Writes results/anchor_ablation/scores.json.  Never overwrites.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
from pathlib import Path

from audit_policy_relative import N_PROMPTS, SEED
from train_grpo_pilot import load_protocol, make_scorer, train_prompts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/anchor_ablation/scores.json"
NLLB = "facebook/nllb-200-3.3B"
CODES = {"Gujarati": "guj_Gujr", "Icelandic": "isl_Latn", "Japanese": "jpn_Jpan", "Russian": "rus_Cyrl",
         "Spanish": "spa_Latn", "Swahili": "swh_Latn"}
REWARDS = ["metricx_24_qe", "cometkiwi_22"]
ELAB_POLICY = "Mistral-7B-Instruct-v0.3"


def nllb(sources: list[str], target: str) -> list[str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NLLB, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB, torch_dtype=torch.bfloat16).cuda().eval()
    out = []
    for i in range(0, len(sources), 16):
        enc = tok(sources[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(CODES[target]),
                                 num_beams=4, max_new_tokens=256)
        out += [t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)]
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    sources = random.Random(SEED).sample(train_prompts(load_protocol("ende")), N_PROMPTS)
    sha = hashlib.sha256("\n".join(sources).encode()).hexdigest()
    ref = json.loads((ROOT / f"results/audit_extended/{ELAB_POLICY}_Icelandic.json").read_text())["sources_sha256"]
    if sha != ref:
        raise AssertionError("audit prompts differ from the saved audits")
    anchors = {t: nllb(sources, t) for t in CODES}
    elab = {t: json.loads((ROOT / f"results/audit_elaboration/{ELAB_POLICY}_{t}.outputs.json").read_text())["elaborated"]
            for t in ("Icelandic", "Japanese", "Russian", "Spanish", "Swahili")}
    res = {"anchor_model": NLLB, "sources_sha256": sha, "anchor_text": anchors, "anchor_scores": {}, "elab_scores": {}}
    for reward in REWARDS:
        score = make_scorer(reward)
        res["anchor_scores"][reward] = {t: [float(x) for x in score(sources, a)] for t, a in anchors.items()}
        res["elab_scores"][reward] = {t: [float(x) for x in score(sources, e)] for t, e in elab.items()}
        del score
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        print(reward, "done", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
