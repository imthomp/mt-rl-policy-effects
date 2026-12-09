"""Draw the indicator human-evaluation sample (results/indicator_human_eval_design.json, version 2).

Pool: final-checkpoint outputs of every confirmation run, minus copies of the English source.  Strata: flagged / not
flagged by the frozen wrong-language indicator (all targets) and by the over-translation indicator (Spanish only).
Writes, under artifacts/human_eval/indicator_v2/ (gitignored): one CSV sheet per annotator and the blinding key.
Writes the tracked manifest results/indicator_human_eval_manifest.json (pool sizes per stratum, hashes, seed) and
merges SSOT key `indicator_human_eval_sample`.  Refuses to overwrite an existing sample.
Prints nothing about which item is in which stratum, since an author may annotate.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import hack_guards as hg
from eval_grpo_reference import reference_data

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "results/indicator_human_eval_design.json"
OUT = ROOT / "artifacts/human_eval/indicator_v2"
MANIFEST = ROOT / "results/indicator_human_eval_manifest.json"
SSOT = ROOT / "results/paper_stats.json"
STUDIES = {"confirmation": (ROOT / "results/confirmation_runs.json", ROOT / "artifacts/grpo_confirm"),
           "confirmation2": (ROOT / "results/confirmation2_runs.json", ROOT / "artifacts/grpo_confirm2")}
SEED = 20261209


def pool() -> dict[str, list[dict]]:
    strata: dict[str, list[dict]] = {k: [] for k in json.loads(DESIGN.read_text())["strata"]}
    refs: dict[str, dict] = {}
    for study, (frozen, art) in STUDIES.items():
        for rid, spec in sorted(json.loads(frozen.read_text())["runs"].items()):
            if spec["protocol"] not in refs:
                refs[spec["protocol"]] = reference_data(spec["protocol"])[1]
            rec, final = refs[spec["protocol"]], max(spec["checkpoints"])
            for line in (art / rid / "eval_outputs.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if int(row["step"]) != final:
                    continue
                r = rec[row["segment_key"]]
                out, tgt = row["output"], spec["target"]
                if not out.strip() or hg.untranslated(out, r["source"]):
                    continue
                item = {"study": study, "run": rid, "segment_key": row["segment_key"], "target": tgt,
                        "source": r["source"], "reference": r["reference"], "output": out,
                        "detected": hg.detected_language(out)}
                wl = hg.wrong_language(out, r["source"], tgt)
                strata["wrong_language_flagged" if wl else "wrong_language_not_flagged"].append(item)
                if tgt == "Spanish":
                    ot = hg.over_translated(out, r["reference"])
                    strata["over_translation_flagged_spanish" if ot
                           else "over_translation_not_flagged_spanish"].append(item)
    return strata


def main() -> None:
    if MANIFEST.exists() or OUT.exists():
        raise SystemExit("sample already drawn; refusing to overwrite")
    design = json.loads(DESIGN.read_text())
    design_sha = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    strata = pool()
    rng = random.Random(SEED)
    items, used = [], set()
    for name, n in design["strata"].items():
        cand = [c for c in strata[name] if (c["run"], c["segment_key"]) not in used]
        if len(cand) < n:
            raise SystemExit(f"stratum {name}: only {len(cand)} candidates for {n}")
        for c in rng.sample(cand, n):
            used.add((c["run"], c["segment_key"]))
            items.append({**c, "stratum": name})
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["item_id"] = f"I{i + 1:03d}"
    sheets: dict[str, list[dict]] = {"A": [], "B": []}
    for name in design["strata"]:
        group = [it for it in items if it["stratum"] == name]
        k = design["overlap_by_stratum"][name]
        for it in group[:k]:
            it["annotators"] = "AB"
        for j, it in enumerate(group[k:]):
            it["annotators"] = "A" if j % 2 == 0 else "B"
    for it in items:
        for a in it["annotators"]:
            sheets[a].append(it)
    OUT.mkdir(parents=True)
    hashes = {}
    for a, rows in sheets.items():
        rng.shuffle(rows)
        path = OUT / f"sheet_annotator_{a}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "target_language", "english_source", "reference", "output",
                        "Q1_same_language_as_reference", "Q2_adds_content_not_in_source", "comment"])
            for it in rows:
                w.writerow([it["item_id"], it["target"], it["source"], it["reference"], it["output"], "",
                            "" if it["target"] == "Spanish" else "n/a", ""])
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    key = OUT / "KEY_do_not_open_before_annotation.json"
    key.write_text(json.dumps([{k: it[k] for k in ("item_id", "stratum", "annotators", "study", "run",
                                                    "segment_key", "target", "detected")} for it in items],
                              indent=1, ensure_ascii=False) + "\n")
    hashes[key.name] = hashlib.sha256(key.read_bytes()).hexdigest()
    manifest = {"design_sha256": design_sha, "seed": SEED, "items": len(items),
                "items_per_annotator": {a: len(r) for a, r in sheets.items()},
                "pool_sizes": {k: len(v) for k, v in strata.items()},
                "targets_in_sample": sorted({it["target"] for it in items}),
                "files_sha256": hashes, "location": str(OUT.relative_to(ROOT)) + " (gitignored)"}
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["indicator_human_eval_sample"] = manifest
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    print(f"drew {len(items)} items; sheets A={len(sheets['A'])}, B={len(sheets['B'])}; manifest written")


if __name__ == "__main__":
    main()
