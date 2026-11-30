"""Build the LLM-judge items for the recipe (results/judge_protocol.json).

One item per unique (language, segment, translation) among the step-0 and final evaluation outputs of every
recipe cell (C1-C4, both seeds; C5 once its runs exist) in the judge languages.  Writes
artifacts/judge/items_<tag>.jsonl (judge input; no condition labels) and artifacts/judge/map_<tag>.json
(cell/step/segment -> item id, used only by the analysis).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analyze_grpo_recipe import ARTIFACTS, MANIFEST, logical_runs
from analyze_grpo_scale import load_rows
from eval_grpo_reference import reference_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/judge"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="recipe")
    ap.add_argument("--with-c5", action="store_true")
    a = ap.parse_args()
    protocol = json.loads((ROOT / "results/judge_protocol.json").read_text())
    langs = protocol["languages"]
    specs = {k: v for k, v in logical_runs(json.loads(MANIFEST.read_text())).items() if v["target"] in langs}
    if a.with_c5:
        c5 = json.loads((ROOT / "results/recipe_allguards_runs.json").read_text())["runs"]
        specs.update({k: {**v, "artifact": ARTIFACTS / "grpo_allguards" / k} for k, v in c5.items() if v["target"] in langs})
    items, index, mapping = [], {}, {}
    records = {}
    for run_id, spec in sorted(specs.items()):
        if spec["protocol"] not in records:
            records[spec["protocol"]] = reference_data(spec["protocol"])[1]
        by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
        for label, step in (("initial", min(by_step)), ("final", max(by_step))):
            for row in by_step[step]:
                src = records[spec["protocol"]][row["segment_key"]]["source"]
                key = (spec["target"], row["segment_key"], row["output"])
                if key not in index:
                    index[key] = len(items)
                    items.append({"id": len(items), "tl": spec["target"], "src": src, "hyp": row["output"]})
                mapping[f"{run_id}|{label}|{row['segment_key']}"] = index[key]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"items_{a.tag}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    (OUT / f"map_{a.tag}.json").write_text(json.dumps(mapping) + "\n")
    digest = hashlib.sha256((OUT / f"items_{a.tag}.jsonl").read_bytes()).hexdigest()
    print(f"{len(specs)} cells, {len(mapping)} cell-step-segment rows, {len(items)} unique items; items sha256 {digest}")


if __name__ == "__main__":
    main()
