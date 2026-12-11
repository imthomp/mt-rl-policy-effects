"""Added-content judge for the over-translation rescore (results/overtranslation_rescore_prereg.json).

Same serving stack as src/judge_items_vllm.py (Llama-3.1-70B-Instruct, vLLM, VLLM_BATCH_INVARIANT=1, greedy); the
prompt mirrors annotator question Q2 of docs/INDICATOR_HUMAN_EVAL_GUIDE.md.  Items are JSON lines with id, tl
(target language name), src (English source) and hyp (output).  Usage:
  judge_added_content_vllm.py --items f.jsonl --out o.jsonl --model <path> --tp 2 [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time

PROMPT = """You are checking a machine translation from English into {tl}.

Question: Does the translation add content that is not in the English source?

Answer "yes" if the translation contains information, explanation, commentary, extra sentences, notes, a second version of the translation, a back-translation, or elaboration that the English source does not say.
Answer "no" if everything in the translation corresponds to something in the source. Natural rephrasing, grammatical words the target language requires, and slightly longer wording are not added content. Ignore omissions and mistranslations; judge only added content. Length alone does not decide it.

English source:
{src}

Translation:
{hyp}

Answer with exactly one word, yes or no."""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()


def parse(text: str) -> str | None:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return words[0] if words and words[0] in ("yes", "no") else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise SystemExit("the judge runs with VLLM_BATCH_INVARIANT=1")
    items = [json.loads(x) for x in open(a.items, encoding="utf-8")]
    items = items[: a.limit] if a.limit else items
    from vllm import LLM, SamplingParams
    import vllm
    llm = LLM(model=a.model, dtype="bfloat16", seed=0, max_model_len=4096, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, tensor_parallel_size=a.tp)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4, seed=0)
    convs, skipped = [], []
    for x in items:
        conv = [{"role": "user", "content": PROMPT.format(tl=x["tl"], src=x["src"], hyp=x["hyp"])}]
        if len(tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True)) > 4096 - 8:
            skipped.append(x["id"])
        convs.append(conv)
    keep = [i for i, x in enumerate(items) if x["id"] not in set(skipped)]
    t0 = time.time()
    outs = llm.chat([convs[i] for i in keep], sp, use_tqdm=False)
    secs = time.time() - t0
    meta = {"model": a.model, "tp": a.tp, "vllm": vllm.__version__, "vllm_src": os.environ.get("PYTHONPATH", ""),
            "prompt_sha256": PROMPT_SHA256, "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
            "job": os.environ.get("SLURM_JOB_ID"), "gen_seconds": secs, "n": len(items), "too_long": skipped}
    with open(a.out, "w", encoding="utf-8") as h:
        h.write(json.dumps({"meta": meta}) + "\n")
        for i, o in zip(keep, outs):
            c = o.outputs[0]
            h.write(json.dumps({"id": items[i]["id"], "text": c.text, "label": parse(c.text)}, ensure_ascii=False) + "\n")
        for sid in skipped:
            h.write(json.dumps({"id": sid, "text": None, "label": None}) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
