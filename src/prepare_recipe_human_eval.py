"""Build blinded recipe-aligned Spanish/Chinese human-evaluation sheets.

The source sample, condition blocks, and training-seed assignment are selected
without reading outputs. Only after those choices are fixed are the frozen run
artifacts opened to populate candidates. Identical outputs are displayed once.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/recipe_human_eval_plan.json"
PLAN_SHA256 = "30c0d1607d93065cc20646190c00acc2d4ce49d71435c28c2e6deef19ef27950"
RUNS = ROOT / "results/recipe_runs.json"
OUT = ROOT / "artifacts/human_eval/recipe_aligned"
MANIFEST_OUT = ROOT / "results/recipe_human_eval_manifest.json"
SSOT = ROOT / "results/paper_stats.json"
TARGETS = {"Spanish": "pilot", "Chinese": "enzh"}
CONDITION_LABELS = {
    "C1_best_single": "C1", "C2_practice": "C2",
    "C3_audit_guided": "C3", "C4_unguarded": "C4",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def document(segment: str) -> str:
    return segment.split("|", 1)[0]


def domain(segment: str) -> str:
    doc = document(segment).removeprefix("test-en-")
    return doc.split("_", 1)[0]


def length_bin(source: str) -> str:
    words = len(source.split())
    return "short" if words < 15 else "medium" if words < 30 else "long"


def allocate_proportionally(groups: dict[tuple[str, str], list[dict]], total: int) -> dict:
    population = sum(len(rows) for rows in groups.values())
    exact = {key: total * len(rows) / population for key, rows in groups.items()}
    quota = {key: int(value) for key, value in exact.items()}
    remaining = total - sum(quota.values())
    order = sorted(groups, key=lambda key: (-(exact[key] - quota[key]), key))
    for key in order[:remaining]:
        quota[key] += 1
    if sum(quota.values()) != total or any(quota[key] > len(groups[key]) for key in groups):
        raise AssertionError("invalid proportional source allocation")
    return quota


def split_balanced(rows: list[dict], left_n: int, seed: str) -> tuple[list[dict], list[dict]]:
    """Split while distributing domain/length strata across both sides."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["domain"], row["length_bin"])].append(row)
    left, right = [], []
    for key in sorted(groups):
        values = groups[key]
        random.Random(f"{seed}-{key}").shuffle(values)
        for value in values:
            target = left if len(left) < left_n and (len(left) <= len(right) or len(right) >= len(rows) - left_n) else right
            target.append(value)
    if len(left) != left_n or len(right) != len(rows) - left_n:
        # Deterministic repair affects assignment only, never source inclusion.
        combined = sorted(left + right, key=lambda row: row["segment_key"])
        random.Random(seed).shuffle(combined)
        left, right = combined[:left_n], combined[left_n:]
    return left, right


def choose_sources(plan: dict) -> tuple[list[dict], list[dict]]:
    from eval_grpo_pilot import eval_sources
    from train_grpo_pilot import load_protocol

    protocol_data = {}
    for protocol in TARGETS.values():
        segments, sources = eval_sources(load_protocol(protocol))
        protocol_data[protocol] = dict(zip(segments, sources))
    shared = set.intersection(*(set(rows) for rows in protocol_data.values()))
    lo, hi = plan["source_sampling"]["eligible_length_words"]
    candidates_by_doc = defaultdict(list)
    for segment in sorted(shared):
        sources = [protocol_data[p][segment] for p in TARGETS.values()]
        if len({norm(source) for source in sources}) != 1:
            raise AssertionError(f"shared segment has different source text: {segment}")
        source = sources[0]
        if lo <= len(source.split()) <= hi:
            candidates_by_doc[document(segment)].append((segment, source))

    representatives = []
    design_seed = plan["design_seed"]
    for doc, candidates in sorted(candidates_by_doc.items()):
        segment, source = random.Random(f"{design_seed}-doc-{doc}").choice(candidates)
        representatives.append({"segment_key": segment, "source": source, "document": doc,
                                "domain": domain(segment), "length_bin": length_bin(source)})
    groups = defaultdict(list)
    for row in representatives:
        groups[(row["domain"], row["length_bin"])].append(row)
    n = plan["source_sampling"]["items_per_language"]
    quota = allocate_proportionally(groups, n)
    chosen = []
    for key in sorted(groups):
        values = sorted(groups[key], key=lambda row: row["segment_key"])
        random.Random(f"{design_seed}-sample-{key}").shuffle(values)
        chosen.extend(values[:quota[key]])
    if len(chosen) != n or len({row["document"] for row in chosen}) != n:
        raise AssertionError("source selection is not one-to-one by document")

    block_n = plan["blocks"]["items_per_block_per_language"]
    block_names = sorted(key for key, value in plan["blocks"].items() if isinstance(value, list))
    if block_n * len(block_names) != len(chosen):
        raise AssertionError("block count does not cover the selected sources")
    block_order = sorted(chosen, key=lambda row: row["segment_key"])
    random.Random(f"{design_seed}-blocks").shuffle(block_order)
    blocks = {name: block_order[index * block_n:(index + 1) * block_n]
              for index, name in enumerate(block_names)}
    selected = []
    for block, rows in blocks.items():
        seed0, seed1 = split_balanced(rows, len(rows) // 2, f"{design_seed}-{block}-seeds")
        selected.extend([{**row, "block": block, "training_seed": seed} for seed, part in
                         ((0, seed0), (1, seed1)) for row in part])

    unused = [row for row in representatives if row["document"] not in {x["document"] for x in chosen}]
    random.Random(f"{design_seed}-practice").shuffle(unused)
    practice = unused[:plan["practice_items_per_language"]]
    if len(practice) != plan["practice_items_per_language"]:
        raise AssertionError("not enough unused documents for practice items")
    return selected, practice


def logical_run_paths(manifest: dict) -> dict[tuple[str, int, str], Path]:
    lookup = {}
    for run_id, spec in manifest["runs"].items():
        lookup[(spec["target"], spec["seed"], spec["condition"])] = \
            ROOT / "artifacts/grpo_recipe" / run_id / "eval_outputs.jsonl"
    for target_seed, relative in manifest["c1_reused_runs"].items():
        target, seed_text = target_seed.split("/seed")
        lookup[(target, int(seed_text), "C1_best_single")] = ROOT / "artifacts" / relative / "eval_outputs.jsonl"
    expected = {(target, seed, condition) for target in TARGETS for seed in (0, 1)
                for condition in CONDITION_LABELS}
    missing = expected - set(lookup)
    if missing:
        raise AssertionError(f"recipe manifest lacks human-evaluation cells: {sorted(missing)}")
    return lookup


def final_outputs(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    by_step = defaultdict(dict)
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        by_step[int(row["step"])][row["segment_key"]] = row["output"].strip()
    final = max(by_step)
    if not by_step[final]:
        raise AssertionError(f"no final outputs in {path}")
    return by_step[final]


def candidates_for(row: dict, target: str, conditions: list[str], all_outputs: dict) -> list[tuple[str, list[str]]]:
    unique = {}
    for condition in conditions:
        output = all_outputs[(target, row["training_seed"], condition)][row["segment_key"]]
        unique.setdefault(output, []).append(condition)
    return list(unique.items())


def write_sheet(path: Path, key_path: Path, rows_spec: list[dict], target: str, plan: dict,
                all_outputs: dict, annotator: str) -> dict:
    repeat_n = plan["hidden_repeats_per_annotator"]
    displays = [{**row, "repeat_of": None} for row in rows_spec]
    if repeat_n:
        block_names = sorted({row["block"] for row in rows_spec})
        if len(block_names) != repeat_n:
            raise AssertionError("hidden repeats must cover every condition block")
        repeat_rows = []
        for index, block in enumerate(block_names):
            seed = index % 2
            repeat_rows.append(next(row for row in rows_spec
                                    if row["block"] == block and row["training_seed"] == seed))
        displays += [{**row, "repeat_of": row["segment_key"]} for row in repeat_rows]
    rng = random.Random(f"{plan['design_seed']}-{target}-{annotator}")
    rng.shuffle(displays)
    output_rows, key = [], {}
    for index, row in enumerate(displays, 1):
        conditions = plan["blocks"][row["block"]]
        candidates = candidates_for(row, target, conditions, all_outputs)
        rng.shuffle(candidates)
        item = f"{target[:2].upper()}-{annotator}-{index:03d}"
        key[item] = {"segment_key": row["segment_key"], "document": row["document"],
                     "block": row["block"], "training_seed": row["training_seed"],
                     "repeat_of": row["repeat_of"], "candidates": {}}
        for candidate_index, (translation, condition_names) in enumerate(candidates):
            label = "ABC"[candidate_index]
            key[item]["candidates"][label] = condition_names
            output_rows.append({"item": item, "candidate": label, "source": row["source"],
                                "translation": translation, "score_0_100": "", "wrong_language": "",
                                "untranslated": "", "refusal_or_not_translation": "",
                                "extra_text": "", "comment": ""})
    if not output_rows:
        raise AssertionError("empty human-evaluation sheet")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    key_path.write_text(json.dumps(key, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    # Every displayed row must trace to exactly one key record and candidate label.
    for output_row in output_rows:
        if output_row["candidate"] not in key[output_row["item"]]["candidates"]:
            raise AssertionError("sheet row does not trace to its key")
    return {"rows": len(output_rows), "items": len(displays),
            "sheet_sha256": digest(path), "key_sha256": digest(key_path)}


def write_practice(path: Path, rows_spec: list[dict], target: str, plan: dict, all_outputs: dict) -> dict:
    rows = [{**row, "block": "A", "training_seed": index % 2} for index, row in enumerate(rows_spec)]
    key_path = path.with_name("practice_key.json")
    result = write_sheet(path, key_path, rows, target, {**plan, "hidden_repeats_per_annotator": 0},
                         all_outputs, "P")
    return {**result, "key_path": key_path}


def main() -> None:
    if digest(PLAN) != PLAN_SHA256:
        raise ValueError("recipe human-evaluation plan differs from its frozen hash")
    plan = json.loads(PLAN.read_text())
    for relative, expected in plan["pinned_inputs"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"frozen input hash mismatch: {relative}")
    manifest = json.loads(RUNS.read_text())
    run_paths = logical_run_paths(manifest)
    all_outputs = {cell: final_outputs(path) for cell, path in run_paths.items() if cell[0] in TARGETS}

    selected, practice = choose_sources(plan)
    expected_segments = {row["segment_key"] for row in selected + practice}
    for cell, outputs in all_outputs.items():
        if not expected_segments <= set(outputs):
            raise AssertionError(f"{cell}: outputs do not cover the frozen human-evaluation sources")

    result = {"design": plan["study_name"], "plan_sha256": digest(PLAN),
              "status": "sheets_frozen_before_annotation", "languages": {}}
    for target in TARGETS:
        directory = OUT / target.lower()
        language_result = {"protocol": TARGETS[target], "source_rows": selected,
                           "condition_output_sha256": {
                               f"{seed}/{condition}": digest(run_paths[(target, seed, condition)])
                               for seed in (0, 1) for condition in CONDITION_LABELS},
                           "annotators": {}}
        for annotator in ("A", "B"):
            sheet = directory / f"annotator_{annotator}.csv"
            key_path = directory / f"annotator_{annotator}_key.json"
            language_result["annotators"][annotator] = write_sheet(
                sheet, key_path, selected, target, plan, all_outputs, annotator)
        practice_path = directory / "practice.csv"
        practice_result = write_practice(practice_path, practice, target, plan, all_outputs)
        language_result["practice"] = {key: value for key, value in practice_result.items() if key != "key_path"}
        result["languages"][target] = language_result

    MANIFEST_OUT.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["recipe_human_eval_manifest"] = result
    temporary = SSOT.with_suffix(SSOT.suffix + ".tmp")
    temporary.write_text(json.dumps(ssot, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(SSOT)
    print(json.dumps({target: {a: row["rows"] for a, row in data["annotators"].items()}
                      for target, data in result["languages"].items()}, indent=2))


if __name__ == "__main__":
    main()
