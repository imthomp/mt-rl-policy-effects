"""Validate and analyze completed recipe-aligned human-evaluation sheets."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/recipe_human_eval_plan.json"
PLAN_SHA256 = "30c0d1607d93065cc20646190c00acc2d4ce49d71435c28c2e6deef19ef27950"
# Amendment 1 (written before any sheet or rating existed): the pooled analysis clusters by English source.
AMENDMENT = ROOT / "results/recipe_human_eval_amendment_1.json"
AMENDMENT_SHA256 = "ba2f420d2242426a98b6d0af0e59f32e0da5fb306c31eb96d01171eb4daebca5"
MANIFEST = ROOT / "results/recipe_human_eval_manifest.json"
OUT = ROOT / "artifacts/human_eval/recipe_aligned"
RESULT = ROOT / "results/recipe_human_eval_result.json"
SSOT = ROOT / "results/paper_stats.json"
FIXED_COLUMNS = ("item", "candidate", "source", "translation")
FLAGS = ("wrong_language", "untranslated", "refusal_or_not_translation", "extra_text")
COMPARISONS = {
    "primary_C3_minus_C1": ("C3_audit_guided", "C1_best_single"),
    "secondary_C3_minus_C2": ("C3_audit_guided", "C2_practice"),
    "mechanistic_C3_minus_C4": ("C3_audit_guided", "C4_unguarded"),
    "auxiliary_C2_minus_C1": ("C2_practice", "C1_best_single"),
    "auxiliary_C4_minus_C1": ("C4_unguarded", "C1_best_single"),
    "auxiliary_C4_minus_C2": ("C4_unguarded", "C2_practice"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_score(value: str) -> float | None:
    if not value.strip():
        return None
    score = float(value)
    if not 0 <= score <= 100:
        raise ValueError(f"score outside 0-100: {value!r}")
    return score


def parse_flag(value: str) -> int:
    clean = value.strip()
    if clean in ("", "0"):
        return 0
    if clean == "1":
        return 1
    raise ValueError(f"flag must be blank, 0, or 1: {value!r}")


def load_annotator(target: str, annotator: str, manifest: dict, max_missing: float) -> dict:
    directory = OUT / target.lower()
    template_path = directory / f"annotator_{annotator}.csv"
    completed_path = directory / "completed" / f"annotator_{annotator}.csv"
    key_path = directory / f"annotator_{annotator}_key.json"
    if digest(template_path) != manifest["languages"][target]["annotators"][annotator]["sheet_sha256"]:
        raise AssertionError(f"{target}/{annotator}: template hash mismatch")
    if digest(key_path) != manifest["languages"][target]["annotators"][annotator]["key_sha256"]:
        raise AssertionError(f"{target}/{annotator}: key hash mismatch")
    template, completed = read_csv(template_path), read_csv(completed_path)
    if len(template) != len(completed):
        raise AssertionError(f"{target}/{annotator}: completed row count differs from template")
    key = json.loads(key_path.read_text())
    records = []
    for expected, observed in zip(template, completed):
        if any(expected[column] != observed[column] for column in FIXED_COLUMNS):
            raise AssertionError(f"{target}/{annotator}: annotator changed a fixed field")
        item, candidate = observed["item"], observed["candidate"]
        if item not in key or candidate not in key[item]["candidates"]:
            raise AssertionError(f"{target}/{annotator}: row lacks key provenance")
        score = parse_score(observed["score_0_100"])
        records.append({"item": item, "candidate": candidate,
                        "segment_key": key[item]["segment_key"], "document": key[item]["document"],
                        "repeat_of": key[item]["repeat_of"],
                        "conditions": key[item]["candidates"][candidate], "score": score,
                        "flags": {name: parse_flag(observed[name]) for name in FLAGS}})
    study = [record for record in records if record["repeat_of"] is None]
    completed_scores = [record["score"] for record in study if record["score"] is not None]
    missing_rate = 1 - len(completed_scores) / len(study)
    excluded = missing_rate > max_missing or (completed_scores and np.std(completed_scores) == 0)
    reason = "missingness" if missing_rate > max_missing else "invariant_scores" if excluded else None
    return {"target": target, "annotator": annotator, "records": records,
            "missing_rate": missing_rate, "excluded": excluded, "exclusion_reason": reason,
            "completed_sha256": digest(completed_path)}


def rating_maps(annotator: dict) -> tuple[dict, dict]:
    raw, flags = {}, {}
    study_scores = [record["score"] for record in annotator["records"]
                    if record["repeat_of"] is None and record["score"] is not None]
    mean, std = float(np.mean(study_scores)), float(np.std(study_scores))
    for record in annotator["records"]:
        if record["repeat_of"] is not None or record["score"] is None:
            continue
        for condition in record["conditions"]:
            cell = (record["segment_key"], condition)
            if cell in raw:
                raise AssertionError(f"duplicate study rating cell: {cell}")
            raw[cell] = {"score": record["score"], "z": (record["score"] - mean) / std,
                         "document": record["document"]}
            flags[cell] = record["flags"]
    return raw, flags


def bootstrap_difference(rows: list[dict], samples: int, seed: int) -> dict:
    values = np.array([row["difference"] for row in rows], dtype=float)
    if not len(values):
        raise AssertionError("comparison has no paired ratings")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return {"n_sources": len(rows), "mean_difference": float(values.mean()),
            "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "wins": int((values > 0).sum()), "ties": int((values == 0).sum()),
            "losses": int((values < 0).sum())}


def pooled_source_bootstrap(rows: list[dict], samples: int, seed: int) -> dict:
    """Pooled languages, resampling English sources: a drawn source brings every language's difference."""
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["segment_key"]].append(row["difference"])
    if not by_source:
        raise AssertionError("comparison has no paired ratings")
    sources = sorted(by_source)
    total = np.array([sum(by_source[s]) for s in sources], dtype=float)
    count = np.array([len(by_source[s]) for s in sources], dtype=float)
    values = np.array([row["difference"] for row in rows], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sources), size=(samples, len(sources)))
    weights = np.stack([np.bincount(d, minlength=len(sources)) for d in draws]).astype(float)
    means = (weights @ total) / (weights @ count)
    return {"n_sources": len(sources), "n_language_observations": len(rows),
            "mean_difference": float(values.mean()),
            "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "wins": int((values > 0).sum()), "ties": int((values == 0).sum()),
            "losses": int((values < 0).sum()),
            "unit": "English source cluster (amendment 1)"}


def agreement(annotators: list[dict]) -> dict:
    maps = [rating_maps(annotator)[0] for annotator in annotators]
    common = sorted(set(maps[0]) & set(maps[1]))
    a = np.array([maps[0][cell]["score"] for cell in common])
    b = np.array([maps[1][cell]["score"] for cell in common])
    correlation = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else None
    winner = {}
    for name, (left, right) in COMPARISONS.items():
        signs = []
        segments = sorted({cell[0] for cell in common})
        for segment in segments:
            if all((segment, condition) in mapping for mapping in maps for condition in (left, right)):
                differences = [mapping[(segment, left)]["score"] - mapping[(segment, right)]["score"]
                               for mapping in maps]
                signs.append(np.sign(differences[0]) == np.sign(differences[1]))
        winner[name] = {"n_sources": len(signs), "agreement": float(np.mean(signs)) if signs else None}

    repeat_differences = []
    for annotator in annotators:
        main = {}
        repeats = []
        for record in annotator["records"]:
            if record["score"] is None:
                continue
            for condition in record["conditions"]:
                if record["repeat_of"] is None:
                    main[(record["segment_key"], condition)] = record["score"]
                else:
                    repeats.append((record["repeat_of"], condition, record["score"]))
        repeat_differences += [abs(score - main[(segment, condition)])
                               for segment, condition, score in repeats if (segment, condition) in main]
    return {"common_condition_scores": len(common), "pearson_r": correlation,
            "paired_winner": winner, "hidden_repeat_mean_absolute_difference":
            float(np.mean(repeat_differences)) if repeat_differences else None,
            "hidden_repeat_condition_scores": len(repeat_differences)}


def analyze_language(annotators: list[dict], plan: dict) -> dict:
    included = [annotator for annotator in annotators if not annotator["excluded"]]
    if not included:
        raise AssertionError("all annotators were excluded")
    maps = [rating_maps(annotator) for annotator in included]
    averaged_raw, averaged_z = {}, {}
    cells = set.union(*(set(raw) for raw, _ in maps))
    for cell in cells:
        raw_values = [raw[cell]["score"] for raw, _ in maps if cell in raw]
        z_values = [raw[cell]["z"] for raw, _ in maps if cell in raw]
        averaged_raw[cell], averaged_z[cell] = float(np.mean(raw_values)), float(np.mean(z_values))

    def comparisons(values: dict) -> tuple[dict, dict[str, list[dict]]]:
        result, rows_by_comparison = {}, {}
        for index, (name, (left, right)) in enumerate(COMPARISONS.items()):
            segments = sorted({cell[0] for cell in values})
            rows = [{"segment_key": segment,
                     "difference": values[(segment, left)] - values[(segment, right)]}
                    for segment in segments if (segment, left) in values and (segment, right) in values]
            rows_by_comparison[name] = rows
            result[name] = bootstrap_difference(rows, plan["analysis"]["bootstrap_resamples"],
                                                plan["analysis"]["bootstrap_seed"] + index)
        return result, rows_by_comparison

    raw_result, raw_rows = comparisons(averaged_raw)
    z_result, _ = comparisons(averaged_z)
    flag_rates = {}
    for condition in sorted({cell[1] for cell in cells}):
        observations = defaultdict(list)
        for _, flag_map in maps:
            for cell, row_flags in flag_map.items():
                if cell[1] == condition:
                    for flag, value in row_flags.items():
                        observations[flag].append(value)
        flag_rates[condition] = {flag: float(np.mean(values)) for flag, values in observations.items()}
    return {"annotators": [{key: value for key, value in annotator.items() if key != "records"}
                            for annotator in annotators],
            "raw_score_comparisons": raw_result, "z_score_sensitivity": z_result,
            "flag_rates": flag_rates, "agreement": agreement(included) if len(included) == 2 else None,
            "paired_rows": raw_rows}


def main() -> None:
    if digest(PLAN) != PLAN_SHA256:
        raise ValueError("recipe human-evaluation plan differs from its frozen hash")
    if digest(AMENDMENT) != AMENDMENT_SHA256:
        raise ValueError("recipe human-evaluation amendment differs from its frozen hash")
    if json.loads(AMENDMENT.read_text())["amends"] != {"results/recipe_human_eval_plan.json": PLAN_SHA256}:
        raise AssertionError("human-evaluation amendment does not pin the frozen plan")
    plan, manifest = json.loads(PLAN.read_text()), json.loads(MANIFEST.read_text())
    if manifest["plan_sha256"] != PLAN_SHA256:
        raise AssertionError("sheet manifest does not pin the frozen plan")
    max_missing = 0.10
    if "more than 10%" not in plan["analysis"]["exclusions"]:
        raise AssertionError("analysis exclusion threshold differs from the frozen plan")
    languages = {}
    for target in sorted(manifest["languages"]):
        annotators = [load_annotator(target, name, manifest, max_missing) for name in ("A", "B")]
        languages[target] = analyze_language(annotators, plan)

    pooled = {}
    for index, name in enumerate(COMPARISONS):
        rows = [row for language in languages.values() for row in language["paired_rows"][name]]
        pooled[name] = pooled_source_bootstrap(rows, plan["analysis"]["bootstrap_resamples"],
                                            plan["analysis"]["bootstrap_seed"] + 100 + index)
    for language in languages.values():
        del language["paired_rows"]
    result = {"status": "complete", "plan_sha256": digest(PLAN),
              "manifest_sha256": digest(MANIFEST), "languages": languages,
              "amendment_sha256": digest(AMENDMENT),
              "contrast_roles": json.loads(AMENDMENT.read_text())["changes"]["multiplicity"],
              "pooled_supplementary": pooled}
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["recipe_human_eval"] = result
    temporary = SSOT.with_suffix(SSOT.suffix + ".tmp")
    temporary.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    temporary.replace(SSOT)
    print(json.dumps({target: row["raw_score_comparisons"] for target, row in languages.items()}, indent=2))


if __name__ == "__main__":
    main()
