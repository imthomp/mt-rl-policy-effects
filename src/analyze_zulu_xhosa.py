"""Exploratory check: do guarded Zulu recipe outputs really drift into Xhosa, or is it a GlotLID artifact?

The 2026-12-03 review panel found GlotLID labels most C2/C3 Zulu final outputs Xhosa (xho_Latn), which the
accepted label set (Amendment 3) admits, so neither guard nor indicator would notice a real switch.  Here a second,
independently trained identifier (NLLB's fastText LID, facebook/fasttext-language-identification) labels the
same outputs and the Zulu human references (as calibration: real Zulu).  Exploratory; chosen after outcomes were
seen.  Writes the SSOT key zulu_xhosa_check (merged, never overwritten).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import fasttext
from huggingface_hub import hf_hub_download

import hack_guards as hg
from analyze_grpo_recipe import MANIFEST, logical_runs
from analyze_grpo_scale import load_rows
from eval_grpo_reference import reference_data

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
LABELS = ("zul_Latn", "xho_Latn")


def nllb_model():
    fasttext.FastText.eprint = lambda *a, **k: None
    return fasttext.load_model(hf_hub_download("facebook/fasttext-language-identification", "model.bin"))


def label_counts(texts: list[str], model) -> dict:
    nllb = Counter(model.predict(t.replace("\n", " "))[0][0].replace("__label__", "") for t in texts)
    glot = Counter(hg.detected_language(t) for t in texts)
    return {"n": len(texts), **{f"nllb_{l}": nllb[l] for l in LABELS}, **{f"glotlid_{l}": glot[l] for l in LABELS}}


def main() -> None:
    model = nllb_model()
    specs = logical_runs(json.loads(MANIFEST.read_text()))
    out, refs_done = {}, False
    for rid, spec in sorted(specs.items()):
        if spec["target"] != "Zulu":
            continue
        _, records = reference_data(spec["protocol"])
        if not refs_done:
            out["references"] = label_counts([r["reference"] for r in records.values()], model)
            refs_done = True
        by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
        out[rid] = {"condition": spec["condition"], "seed": spec["seed"],
                    "initial": label_counts([r["output"] for r in by_step[min(by_step)]], model),
                    "final": label_counts([r["output"] for r in by_step[max(by_step)]], model)}
    res = {"status": "exploratory (requested by the 2026-12-03 review panel; chosen after outcomes were seen)",
           "second_identifier": "facebook/fasttext-language-identification (NLLB LID)", "runs": out}
    (ROOT / "results/zulu_xhosa_check.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["zulu_xhosa_check"] = res
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print("references", out["references"])
    for rid, v in out.items():
        if rid != "references":
            print(rid, "initial", v["initial"], "\n   final", v["final"])


if __name__ == "__main__":
    main()
