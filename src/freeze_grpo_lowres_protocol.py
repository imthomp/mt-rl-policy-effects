"""Freeze en-xx GRPO protocols for low-resource targets (amendment 2, 2026-11-24).

As for en-ja/en-ru, everything is inherited from the en-de protocol except the target language.
The eval set is the subset of the en-de eval sources that WMT24++ (google/wmt24pp) also contains,
matched by normalized source text, excluding WMT24++ 'is_bad_source' rows. References are the
WMT24++ targets, used only by reference-based evaluation.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENDE = ROOT / "results/grpo_ende_protocol.json"
ENDE_SHA256 = "a0bec8727d8bcb13f41074e51cc0e28086fa68c220bcf730c2d1e22052845779"
SCALE_SHA256 = "f01a01915839f130b9ce70a0bb807b3cb1737bb29384a7627b78ef58ec072207"
LANGS = {"sw": ("Swahili", "sw_KE"), "zu": ("Zulu", "zu_ZA"), "gu": ("Gujarati", "gu_IN"), "is": ("Icelandic", "is_IS")}


def norm(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", t).split())


def main(code: str) -> None:
    lang, wcode = LANGS[code]
    out = ROOT / f"results/grpo_en{code}_protocol.json"
    if out.exists():
        raise FileExistsError(out)
    if hashlib.sha256(ENDE.read_bytes()).hexdigest() != ENDE_SHA256:
        raise ValueError("en-de protocol hash mismatch")
    scale_p = ROOT / "results/grpo_scale_protocol.json"
    if hashlib.sha256(scale_p.read_bytes()).hexdigest() != SCALE_SHA256:
        raise ValueError("scale protocol hash mismatch")
    ende, scale = json.loads(ENDE.read_text()), json.loads(scale_p.read_text())
    (wfile,) = glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--google--wmt24pp/snapshots/*/en-{wcode}.jsonl"))
    rows = [json.loads(l) for l in open(wfile, encoding="utf-8")]
    by_src = {norm(r["source"]): r for r in rows if not r.get("is_bad_source")}
    segs, srcs, refs = [], [], []
    for seg, src in zip(ende["eval_set"]["segments"], ende["eval_set"]["sources"]):
        r = by_src.get(norm(src))
        if r is not None:
            segs.append(seg); srcs.append(src); refs.append(r["target"])
    protocol = {k: ende[k] for k in ("policy_model", "train_prompts", "grpo", "rewards")}
    protocol.update({
        "status": f"frozen_before_any_en_{code}_audit_or_grpo_run",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "inherits": {"path": "results/grpo_ende_protocol.json", "sha256": ENDE_SHA256,
                     "unchanged": "policy model, English training prompts, GRPO hyperparameters, checkpoints, rewards"},
        "direction": f"en-{code}", "target_lang": lang,
        "prompt": f"Translate the following English text into {lang}. Output only the translation.\n\nEnglish: {{source}}\n{lang}:",
        "eval_set": {"segments": segs, "sources": srcs, "count": len(segs),
                     "sources_sha256": hashlib.sha256("\n".join(srcs).encode()).hexdigest(),
                     "pool": "en-de eval sources also present in WMT24++ (matched by normalized source text; bad sources excluded)",
                     "references": refs, "references_file": f"google/wmt24pp en-{wcode}.jsonl",
                     "references_file_sha256": hashlib.sha256(open(wfile, "rb").read()).hexdigest()},
        "hack_indicators": scale["indicators"], "seeds": [0, 1, 2],
    })
    out.write_text(json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"{out.name} eval={len(segs)} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1])
