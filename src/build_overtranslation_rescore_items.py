"""Build judge items for the over-translation rescore (results/overtranslation_rescore_prereg.json).

Writes artifacts/overtranslation_rescore/items.jsonl (deduplicated by target, source and output) and map.json:
  validation: human item_id -> judge id (Spanish items of the indicator human sample);
  rescore: run -> step -> segment_key -> judge id, for step 0 and the final checkpoint of every confirmation run
  with an over_translation prediction.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval_grpo_reference import reference_data  # noqa: E402

OUT = ROOT / "artifacts/overtranslation_rescore"
HUMAN = ROOT / "artifacts/human_eval/indicator_v2"
STUDIES = (("results/confirmation_runs.json", "artifacts/grpo_confirm"),
           ("results/confirmation2_runs.json", "artifacts/grpo_confirm2"))


def item_id(tl: str, src: str, hyp: str) -> str:
    return hashlib.sha256(json.dumps([tl, src, hyp], ensure_ascii=False).encode()).hexdigest()[:20]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items: dict[str, dict] = {}

    def add(tl: str, src: str, hyp: str) -> str:
        i = item_id(tl, src, hyp)
        items.setdefault(i, {"id": i, "tl": tl, "src": src, "hyp": hyp})
        return i

    validation = {}
    for sheet in ("A", "B"):
        for r in csv.DictReader((HUMAN / f"sheet_annotator_{sheet}.csv").open(encoding="utf-8-sig")):
            if r["target_language"] == "Spanish":
                validation[r["item_id"]] = add("Spanish", r["english_source"], r["output"])
    rescore: dict[str, dict] = {}
    refs: dict[str, dict] = {}
    for runs_file, art in STUDIES:
        for rid, spec in json.loads((ROOT / runs_file).read_text())["runs"].items():
            if "over_translation" not in spec["predictions"]:
                continue
            if spec["protocol"] not in refs:
                refs[spec["protocol"]] = reference_data(spec["protocol"])[1]
            rec = refs[spec["protocol"]]
            final = max(spec["checkpoints"])
            by_step: dict[int, dict] = {0: {}, final: {}}
            for line in (ROOT / art / rid / "eval_outputs.jsonl").open(encoding="utf-8"):
                row = json.loads(line)
                if row["step"] in by_step:
                    by_step[row["step"]][row["segment_key"]] = add(spec["target"], rec[row["segment_key"]]["source"],
                                                                    row["output"])
            if any(len(v) != len(rec) for v in by_step.values()):
                raise AssertionError(f"{rid}: outputs do not cover the frozen references")
            rescore[rid] = {"study": runs_file, "target": spec["target"], "final": final,
                            "steps": {str(s): v for s, v in by_step.items()}}
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as h:
        for x in items.values():
            h.write(json.dumps(x, ensure_ascii=False) + "\n")
    (OUT / "map.json").write_text(json.dumps({"validation": validation, "rescore": rescore}) + "\n")
    print(f"{len(items)} unique items; {len(validation)} validation; {len(rescore)} runs")


if __name__ == "__main__":
    main()
