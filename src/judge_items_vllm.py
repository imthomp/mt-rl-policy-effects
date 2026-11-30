"""Run the frozen LLM judge (results/judge_protocol.json) over judge items with vLLM in batch-invariant mode.

Runs in the vllm-batch-invariance environment (VLLM_BATCH_INVARIANT=1 set by the launcher).  The prompt is
prompt A of ~/projects/vllm-batch-invariance/src/mtvar_gen.py, copied verbatim; the score is its GEMBA-MQM-style
rule from src/mtvar_score.py.  Usage:
  judge_items_vllm.py --items f.jsonl --out o.jsonl --model <path> --tp 2 [--limit N] [--max-num-seqs K]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time

JUDGE = """You are an expert annotator of translation quality (MQM). Identify the errors in the {tl} translation of the English source below. For each error, write one line in the form
<severity>: <category> - <short explanation>
where severity is critical, major or minor and category is one of accuracy, fluency, terminology, style, locale convention, other. If the translation has no errors, write exactly: no-error

English source:
{src}

{tl} translation:
{hyp}

Errors:"""
PROMPT_SHA256 = hashlib.sha256(JUDGE.encode()).hexdigest()


def mqm(text: str) -> int:
    """GEMBA-MQM-style score from the judge output: -(25 critical + 5 major + 1 minor); no category named -> 0."""
    n = {"critical": 0, "major": 0, "minor": 0}
    for line in (text or "").lower().splitlines():
        line = re.sub(r"^[\s\-\*•\d\.\)]+", "", line)
        for sev in n:
            if line.startswith(sev):
                n[sev] += 1
                break
    return -(25 * n["critical"] + 5 * n["major"] + n["minor"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    a = ap.parse_args()
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise SystemExit("the frozen judge runs with VLLM_BATCH_INVARIANT=1")
    items = [json.loads(x) for x in open(a.items, encoding="utf-8")]
    items = items[: a.limit] if a.limit else items
    from vllm import LLM, SamplingParams
    import vllm
    llm = LLM(model=a.model, dtype="bfloat16", seed=0, max_model_len=4096, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, tensor_parallel_size=a.tp, max_num_seqs=a.max_num_seqs)
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0)
    convs = [[{"role": "user", "content": JUDGE.format(tl=x["tl"], src=x["src"], hyp=x["hyp"])}] for x in items]
    t0 = time.time()
    outs = llm.chat(convs, sp, use_tqdm=False)
    secs = time.time() - t0
    meta = {"model": a.model, "tp": a.tp, "max_num_seqs": a.max_num_seqs, "vllm": vllm.__version__,
            "vllm_src": os.environ.get("PYTHONPATH", ""), "prompt_sha256": PROMPT_SHA256,
            "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"), "job": os.environ.get("SLURM_JOB_ID"),
            "gen_seconds": secs, "n": len(items)}
    with open(a.out, "w", encoding="utf-8") as h:
        h.write(json.dumps({"meta": meta}) + "\n")
        for x, o in zip(items, outs):
            c = o.outputs[0]
            h.write(json.dumps({"id": x["id"], "text": c.text, "mqm": mqm(c.text),
                                "token_sha": hashlib.sha256(json.dumps(list(c.token_ids)).encode()).hexdigest(),
                                "finish": c.finish_reason}, ensure_ascii=False) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
