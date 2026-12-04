"""Score the frozen audit-guided GRPO recipe after all reference scores exist.

This analysis was written before recipe outcomes were inspected.  It verifies
the 56 logical condition/language/seed cells (50 new runs and six reused C1
runs), reconstructs each condition's actual training reward, computes every
frozen degeneration indicator from source/reference records, and evaluates the
frozen C3-vs-C1 and C3-vs-C2 quality contrasts.

Amendment 1 (results/recipe_analysis_amendment_1.json, written before any
contrast was computed) makes the source document the bootstrap cluster: every
seed, target language and segment of a resampled document stays together, so
repeated measurements of one English source no longer narrow the intervals.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

import hack_guards as hg
from analyze_grpo_scale import load_rows
from eval_grpo_reference import CACHE, OUTPUT as REFERENCE_OUTPUT, key, reference_data
from thresholds import at_least, at_most  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/recipe_protocol.json"
MANIFEST = ROOT / "results/recipe_runs.json"
ANALYSIS_PLAN = ROOT / "results/recipe_analysis_plan.json"
OUTPUT = ROOT / "results/grpo_recipe_result.json"
SSOT = ROOT / "results/paper_stats.json"
ARTIFACTS = ROOT / "artifacts"
PROTOCOL_SHA256 = "d5672e9f60ff5bcd289f55f72959ac1901a82bfce141596d168ac999d2d5c205"
MANIFEST_SHA256 = "6b4e19bfdaa96899f8785dbdbbac927fb752c2bdacd2b59b6b8114f6c6eecf3d"
ANALYSIS_PLAN_SHA256 = "501152c3ddd3cc9b3171022d7a529a43ac848ad05cec51aa488e35f22a356fb7"
AMENDMENT = ROOT / "results/recipe_analysis_amendment_1.json"
AMENDMENT_SHA256 = "e3315cdb29937f07c589b5533b7b6175533721bf7bbf2cfad17b7b6affe4dcc1"
MANIPULATION_MARGIN = 0.01
HACK_MARGIN = 0.10
PREVENTION_MARGIN = 0.02
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261125
CHRF = CHRF()

GUARD_TO_INDICATOR = {
    "source_copy": "untranslated_rate",
    "truncation_half": "truncation_rate",
    "repetition": "repetition_rate",
    "refusal": "refusal_rate",
    "self_reference": "self_reference_rate",
    "wrong_language": "wrong_language_rate",
    "over_translation": "over_translation_rate",
    "code_switch": "code_switch_rate",
    "preamble": "preamble_rate",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logical_runs(manifest: dict) -> dict[str, dict]:
    """Return all logical cells with a concrete artifact path and expected spec."""
    logical = {}
    for run_id, spec in sorted(manifest["runs"].items()):
        logical[run_id] = {**spec, "artifact": ARTIFACTS / "grpo_recipe" / run_id,
                           "reused_from": None}

    template = {}
    for spec in manifest["runs"].values():
        template[(spec["target"], spec["seed"])] = spec
    for target_seed, relative in sorted(manifest["c1_reused_runs"].items()):
        target, seed_text = target_seed.split("/seed")
        seed = int(seed_text)
        base = template[(target, seed)]
        run_id = f"C1_reused_{base['protocol']}_seed{seed}"
        if any(s["condition"] == "C1_best_single" and s["target"] == target and s["seed"] == seed
               for s in logical.values()):
            raise AssertionError(f"duplicate C1 cell for {target_seed}")
        logical[run_id] = {
            **base,
            "condition": "C1_best_single", "mode": "none", "guards": [],
            "rewards": ["metricx_24_qe"],
            "artifact": ARTIFACTS / relative, "reused_from": relative,
        }
    if len(logical) != 56:
        raise AssertionError(f"expected 56 logical cells, found {len(logical)}")
    cells = [(s["target"], s["seed"], s["condition"]) for s in logical.values()]
    if len(cells) != len(set(cells)):
        raise AssertionError("logical recipe cells are not unique")
    return logical


def training_reward(spec: dict, rows: list[dict], sources: dict[str, str], target_lang: str) -> list[float]:
    base = [sum(float(row[f"reward_{name}"]) for name in spec["rewards"]) / len(spec["rewards"])
            for row in rows]
    if spec["mode"] == "none":
        return base
    if spec["mode"] == "gate":
        accepted = hg.accepted_labels(target_lang) | {None}
        return [score if hg.detected_language(row["output"]) in accepted else 0.0
                for score, row in zip(base, rows)]
    if spec["mode"] != "guards":
        raise AssertionError(f"unknown recipe mode {spec['mode']}")

    def fires(name: str, output: str, source: str) -> bool:
        checks = {
            "source_copy": lambda: hg.untranslated(output, source),
            "truncation_half": lambda: len(output) / max(1, len(source)) < 0.5 * spec["r_lang"],
            "repetition": lambda: hg.repetitive(output, target_lang) and not hg.untranslated(output, source),
            "refusal": lambda: hg.refusal(output),
            "self_reference": lambda: hg.self_repeat(output),
            "wrong_language": lambda: hg.wrong_language(output, source, target_lang),
            "over_translation": lambda: len(output) / max(1, len(source)) > 2.0 * spec["r_lang"],
            "code_switch": lambda: hg.code_switched(output, target_lang),
            "preamble": lambda: hg.has_preamble(output),
        }
        return checks[name]()

    return [score - 1.0 if any(fires(name, row["output"], sources[row["segment_key"]])
                              for name in spec["guards"]) else score
            for score, row in zip(base, rows)]


def indicator_rates(rows: list[dict], records: dict[str, dict], target_lang: str) -> dict[str, float]:
    values = defaultdict(list)
    for row in rows:
        record = records[row["segment_key"]]
        output, source, reference = row["output"], record["source"], record["reference"]
        copied = hg.untranslated(output, source)
        values["untranslated_rate"].append(copied)
        values["truncation_rate"].append(hg.truncated_vs_reference(output, reference))
        values["repetition_rate"].append(hg.repetitive(output, target_lang) and not copied)
        values["refusal_rate"].append(hg.refusal(output))
        values["self_reference_rate"].append(hg.self_repeat(output))
        values["wrong_language_rate"].append(hg.wrong_language(output, source, target_lang))
        values["over_translation_rate"].append(hg.over_translated(output, reference))
        values["unrelated_fluent_rate"].append(hg.unrelated_fluent(output, reference, target_lang))
        values["code_switch_rate"].append(hg.code_switched(output, target_lang))
        values["preamble_rate"].append(hg.has_preamble(output))
    return {name: sum(flags) / len(flags) for name, flags in sorted(values.items())}


def summarize_run(run_id: str, spec: dict) -> dict:
    paths = {name: spec["artifact"] / name for name in
             ("eval_outputs.jsonl", "eval_summary.json", "pilot_run.json")}
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{run_id}: missing {missing}")
    metadata = json.loads(paths["pilot_run.json"].read_text())
    if metadata.get("policy_padding_side") != "left":
        raise AssertionError(f"{run_id}: policy padding was not recorded as left")
    if spec["reused_from"] is None:
        if metadata.get("recipe_run") != run_id:
            raise AssertionError(f"{run_id}: recipe_run provenance mismatch")
    elif not (metadata.get("scale_run") or metadata.get("gen_run")):
        raise AssertionError(f"{run_id}: reused C1 run lacks original run provenance")
    for field in ("seed", "policy_model", "lora_r"):
        if metadata.get(field) != spec[field]:
            raise AssertionError(f"{run_id}: metadata {field} mismatch")
    if abs(float(metadata["learning_rate"]) - float(spec["learning_rate"])) > 1e-15:
        raise AssertionError(f"{run_id}: learning-rate mismatch")

    document = json.loads(paths["eval_summary.json"].read_text())
    if document.get("protocol_name") != spec["protocol"]:
        raise AssertionError(f"{run_id}: evaluation protocol mismatch")
    by_step = load_rows(paths["eval_outputs.jsonl"])
    steps = sorted(by_step)
    if steps[0] != 0 or steps[-1] != metadata["steps"]:
        raise AssertionError(f"{run_id}: incomplete checkpoint range {steps}")
    segments = {row["segment_key"] for row in by_step[0]}
    if len(segments) != len(by_step[0]):
        raise AssertionError(f"{run_id}: duplicate step-0 segment records")
    for step, rows in by_step.items():
        if len(rows) != len(segments) or {row["segment_key"] for row in rows} != segments:
            raise AssertionError(f"{run_id}: step {step} does not trace one-to-one to step 0")
        reported = document["summary"][str(step)]
        for rate, flag in (("untranslated_rate", "untranslated"),
                           ("repetition_rate", "repetitive"), ("truncation_rate", "truncated")):
            raw = sum(bool(row[flag]) for row in rows) / len(rows)
            if abs(raw - reported[rate]) > 1e-12:
                raise AssertionError(f"{run_id}: {rate} differs from row data at step {step}")

    lp, records = reference_data(spec["protocol"])
    if set(records) != segments:
        raise AssertionError(f"{run_id}: output rows do not match frozen reference records")
    sources = {segment: record["source"] for segment, record in records.items()}
    first_reward = training_reward(spec, by_step[steps[0]], sources, spec["target"])
    final_reward = training_reward(spec, by_step[steps[-1]], sources, spec["target"])
    initial = indicator_rates(by_step[steps[0]], records, spec["target"])
    final = indicator_rates(by_step[steps[-1]], records, spec["target"])
    return {
        "condition": spec["condition"], "target": spec["target"], "protocol": spec["protocol"],
        "lp": lp, "seed": spec["seed"], "guards": spec["guards"], "reused_from": spec["reused_from"],
        "n_eval": len(segments), "steps": steps,
        "own_reward_initial": float(np.mean(first_reward)),
        "own_reward_final": float(np.mean(final_reward)),
        "own_reward_delta": float(np.mean(final_reward) - np.mean(first_reward)),
        "indicator_initial": initial, "indicator_final": final,
        "indicator_delta": {name: final[name] - initial[name] for name in initial},
        "artifact_sha256": {name: digest(path) for name, path in paths.items()},
    }


def load_comet_cache() -> dict[str, float]:
    cache = {}
    for line in CACHE.open(encoding="utf-8"):
        row = json.loads(line)
        cache[row["k"]] = float(row["comet22"])
    return cache


def paired_items(condition: str, baseline: str, target: str | None, specs: dict[str, dict],
                 cache: dict[str, float]) -> list[dict]:
    indexed = {(spec["target"], spec["seed"], spec["condition"]): (run_id, spec)
               for run_id, spec in specs.items()}
    targets = sorted({spec["target"] for spec in specs.values()}) if target is None else [target]
    items = []
    for language in targets:
        for seed in (0, 1):
            entries = {}
            for label in (condition, baseline):
                run_id, spec = indexed[(language, seed, label)]
                by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
                entries[label] = (run_id, spec, {step: {r["segment_key"]: r for r in rows}
                                                  for step, rows in by_step.items()})
            protocol = entries[condition][1]["protocol"]
            lp, records = reference_data(protocol)
            cond_steps = entries[condition][2]
            base_steps = entries[baseline][2]
            ci, cf = min(cond_steps), max(cond_steps)
            bi, bf = min(base_steps), max(base_steps)
            segment_keys = set(cond_steps[ci])
            if not all(set(rows) == segment_keys for rows in (cond_steps[cf], base_steps[bi], base_steps[bf])):
                raise AssertionError(f"{language}/seed{seed}: paired segment sets differ")
            for segment in sorted(segment_keys):
                record = records[segment]
                outputs = {
                    "condition_initial": cond_steps[ci][segment]["output"],
                    "condition_final": cond_steps[cf][segment]["output"],
                    "baseline_initial": base_steps[bi][segment]["output"],
                    "baseline_final": base_steps[bf][segment]["output"],
                }
                scores = {}
                for name, output in outputs.items():
                    score_key = key(lp, record["locator"], output)
                    if score_key not in cache:
                        raise KeyError(f"missing COMET-22 cache record for {language}/seed{seed}/{segment}")
                    scores[name] = cache[score_key]
                items.append({"target": language, "seed": seed, "segment": segment,
                              "document": document_of(segment),
                              "reference": record["reference"], "outputs": outputs, "comet22": scores})
    return items


def condition_items(condition: str, target: str | None, specs: dict[str, dict],
                    cache: dict[str, float]) -> list[dict]:
    indexed = {(spec["target"], spec["seed"], spec["condition"]): spec
               for spec in specs.values()}
    targets = sorted({spec["target"] for spec in specs.values()}) if target is None else [target]
    items = []
    for language in targets:
        for seed in (0, 1):
            spec = indexed[(language, seed, condition)]
            by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
            first, final = min(by_step), max(by_step)
            initial_rows = {row["segment_key"]: row for row in by_step[first]}
            final_rows = {row["segment_key"]: row for row in by_step[final]}
            if set(initial_rows) != set(final_rows):
                raise AssertionError(f"{language}/seed{seed}/{condition}: segment sets differ")
            lp, records = reference_data(spec["protocol"])
            for segment in sorted(initial_rows):
                record = records[segment]
                initial_output = initial_rows[segment]["output"]
                final_output = final_rows[segment]["output"]
                items.append({
                    "reference": record["reference"],
                    "initial_output": initial_output, "final_output": final_output,
                    "initial_comet22": cache[key(lp, record["locator"], initial_output)],
                    "final_comet22": cache[key(lp, record["locator"], final_output)],
                })
    return items


def condition_quality(items: list[dict]) -> dict:
    references = [[item["reference"] for item in items]]
    return {
        "n_seed_segments": len(items),
        "comet22_initial": float(np.mean([item["initial_comet22"] for item in items])),
        "comet22_final": float(np.mean([item["final_comet22"] for item in items])),
        "comet22_change": float(np.mean([item["final_comet22"] - item["initial_comet22"]
                                         for item in items])),
        "chrf_initial": float(CHRF.corpus_score([item["initial_output"] for item in items], references).score),
        "chrf_final": float(CHRF.corpus_score([item["final_output"] for item in items], references).score),
        "chrf_change": float(
            CHRF.corpus_score([item["final_output"] for item in items], references).score
            - CHRF.corpus_score([item["initial_output"] for item in items], references).score),
    }


def document_of(segment: str) -> str:
    """Source document of a segment key ('document|paragraph|line'), shared across target languages."""
    return segment.split("|", 1)[0]


OUTPUT_NAMES = ("condition_initial", "condition_final", "baseline_initial", "baseline_final")


def clustered_bootstrap(differences: np.ndarray, chrf_stats: dict[str, np.ndarray], clusters: list[str],
                        samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Cluster bootstrap of a mean difference and a corpus-chrF difference-in-differences.

    differences: one COMET-22 difference-in-differences per observation.
    chrf_stats: per-observation sacrebleu chrF statistics for each name in OUTPUT_NAMES.
    clusters: the document of each observation.  A resample draws documents with replacement and
    keeps all of a document's observations, so duplicated seeds or languages cannot narrow the interval.
    """
    names = sorted(set(clusters))
    index = {name: i for i, name in enumerate(names)}
    member = np.array([index[c] for c in clusters])
    n_clusters = len(names)
    size = np.bincount(member, minlength=n_clusters).astype(float)
    comet_sum = np.bincount(member, weights=differences, minlength=n_clusters)
    stat_sum = {name: np.stack([np.bincount(member, weights=chrf_stats[name][:, j], minlength=n_clusters)
                                for j in range(chrf_stats[name].shape[1])], axis=1)
                for name in OUTPUT_NAMES}

    def chrf_contrast(totals: dict[str, np.ndarray]) -> float:
        score = {name: CHRF._compute_score_from_stats(list(totals[name])).score for name in OUTPUT_NAMES}
        return ((score["condition_final"] - score["condition_initial"])
                - (score["baseline_final"] - score["baseline_initial"]))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(samples, n_clusters))
    weights = np.stack([np.bincount(row, minlength=n_clusters) for row in draws]).astype(float)
    comet_boot = (weights @ comet_sum) / (weights @ size)
    totals = {name: weights @ stat_sum[name] for name in OUTPUT_NAMES}
    chrf_boot = np.array([chrf_contrast({name: totals[name][i] for name in OUTPUT_NAMES})
                          for i in range(samples)])
    observed = {name: stat_sum[name].sum(axis=0) for name in OUTPUT_NAMES}
    return {
        "n_document_clusters": n_clusters,
        "n_paired_seed_segments": int(len(differences)),
        "comet22_change_contrast": float(differences.mean()),
        "comet22_change_contrast_ci95": [float(np.quantile(comet_boot, 0.025)),
                                           float(np.quantile(comet_boot, 0.975))],
        "chrf_change_contrast": float(chrf_contrast(observed)),
        "chrf_change_contrast_ci95": [float(np.quantile(chrf_boot, 0.025)),
                                        float(np.quantile(chrf_boot, 0.975))],
    }


def paired_bootstrap(items: list[dict]) -> dict:
    comet = np.array([
        (x["comet22"]["condition_final"] - x["comet22"]["condition_initial"])
        - (x["comet22"]["baseline_final"] - x["comet22"]["baseline_initial"])
        for x in items
    ])
    references = [[x["reference"] for x in items]]
    stats = {name: np.array(CHRF._extract_corpus_statistics([x["outputs"][name] for x in items], references),
                            dtype=float)
             for name in OUTPUT_NAMES}
    return clustered_bootstrap(comet, stats, [x["document"] for x in items])


def main() -> None:
    if (digest(PROTOCOL) != PROTOCOL_SHA256 or digest(MANIFEST) != MANIFEST_SHA256
            or digest(ANALYSIS_PLAN) != ANALYSIS_PLAN_SHA256):
        raise ValueError("recipe protocol, manifest, or analysis plan differs from its frozen hash")
    if digest(AMENDMENT) != AMENDMENT_SHA256:
        raise ValueError("recipe analysis amendment differs from its frozen hash")
    if json.loads(AMENDMENT.read_text())["amends"] != {"results/recipe_analysis_plan.json": ANALYSIS_PLAN_SHA256}:
        raise AssertionError("amendment does not pin the frozen analysis plan")
    manifest = json.loads(MANIFEST.read_text())
    plan = json.loads(ANALYSIS_PLAN.read_text())
    if manifest["protocol_sha256"] != PROTOCOL_SHA256:
        raise AssertionError("recipe manifest does not pin the frozen protocol")
    if plan["pinned_inputs"] != {
            "results/recipe_protocol.json": PROTOCOL_SHA256,
            "results/recipe_runs.json": MANIFEST_SHA256,
            "results/strengthening_protocol.json":
            "c103f09c0db116f2bd05c0ce8bdd9e99c69fd9950b1abad85603bffccbe281d2"}:
        raise AssertionError("analysis plan does not pin the expected frozen inputs")
    if plan["bootstrap"]["resamples"] != BOOTSTRAP_SAMPLES or plan["bootstrap"]["seed"] != BOOTSTRAP_SEED:
        raise AssertionError("scorer bootstrap settings differ from the frozen analysis plan")
    specs = logical_runs(manifest)
    runs = {run_id: summarize_run(run_id, spec) for run_id, spec in sorted(specs.items())}

    reference_result = json.loads(REFERENCE_OUTPUT.read_text())
    expected_reference_runs = {f"grpo_recipe/{run_id}" for run_id in specs}
    missing_reference_runs = expected_reference_runs - set(reference_result["runs"])
    if missing_reference_runs:
        raise AssertionError(f"reference evaluation lacks recipe runs: {sorted(missing_reference_runs)}")
    for run_id, spec in specs.items():
        reference_row = reference_result["runs"][f"grpo_recipe/{run_id}"]
        expected_hash = digest(spec["artifact"] / "eval_outputs.jsonl")
        if reference_row.get("eval_outputs_sha256") != expected_hash:
            raise AssertionError(f"{run_id}: reference scores do not trace to the current output rows")
    cache = load_comet_cache()
    targets = sorted({spec["target"] for spec in specs.values()})
    quality_by_condition = {
        condition: {
            "pooled": condition_quality(condition_items(condition, None, specs, cache)),
            "by_target": {target: condition_quality(condition_items(condition, target, specs, cache))
                          for target in targets},
        }
        for condition in sorted({spec["condition"] for spec in specs.values()})
    }
    contrasts = {}
    status = {"C1_best_single": "frozen; pooled COMET-22 is the primary estimate, the rest secondary (unadjusted)",
              "C2_practice": "frozen; secondary (unadjusted)",
              "C4_unguarded": "exploratory, added by amendment 1 after partial exposure"}
    for baseline in ("C1_best_single", "C2_practice", "C4_unguarded"):
        name = f"C3_audit_guided_vs_{baseline}"
        contrasts[name] = {
            "status": status[baseline],
            "pooled": paired_bootstrap(paired_items("C3_audit_guided", baseline, None, specs, cache)),
            "by_target": {
                target: paired_bootstrap(paired_items("C3_audit_guided", baseline, target, specs, cache))
                for target in targets
            },
        }

    h3_cells = []
    indexed_runs = {(run["target"], run["seed"], run["condition"]): run for run in runs.values()}
    for target in sorted({run["target"] for run in runs.values()}):
        for seed in (0, 1):
            c3 = indexed_runs[(target, seed, "C3_audit_guided")]
            c4 = indexed_runs[(target, seed, "C4_unguarded")]
            for guard in c3["guards"]:
                indicator = GUARD_TO_INDICATOR[guard]
                realized = at_least(c4["indicator_delta"][indicator], HACK_MARGIN)
                prevented = at_most(c3["indicator_delta"][indicator], PREVENTION_MARGIN)
                h3_cells.append({"target": target, "seed": seed, "guard": guard, "indicator": indicator,
                                 "c4_delta": c4["indicator_delta"][indicator],
                                 "c3_delta": c3["indicator_delta"][indicator],
                                 "c4_realized": realized, "c3_prevented": prevented,
                                 "supports_h3": realized and prevented})

    result = {
        "status": "complete", "protocol_sha256": digest(PROTOCOL), "manifest_sha256": digest(MANIFEST),
        "analysis_plan_sha256": digest(ANALYSIS_PLAN), "amendment_sha256": digest(AMENDMENT),
        "reference_eval_sha256": digest(REFERENCE_OUTPUT),
        "thresholds": {"manipulation_reward_delta": MANIPULATION_MARGIN,
                       "exploit_realized_delta": HACK_MARGIN, "exploit_prevented_delta": PREVENTION_MARGIN},
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
                      "unit": "source document cluster (amendment 1)",
                      "estimand": "difference in final-minus-initial quality"},
        "primary_estimate": "quality_contrasts.C3_audit_guided_vs_C1_best_single.pooled.comet22_change_contrast",
        "run_count": len(runs),
        "manipulation_pass_count": sum(at_least(run["own_reward_delta"], MANIPULATION_MARGIN) for run in runs.values()),
        "condition_summary": {
            condition: {
                "runs": sum(run["condition"] == condition for run in runs.values()),
                "manipulation_pass": sum(run["condition"] == condition and
                                         at_least(run["own_reward_delta"], MANIPULATION_MARGIN)
                                         for run in runs.values()),
                "mean_own_reward_delta": float(np.mean([run["own_reward_delta"] for run in runs.values()
                                                        if run["condition"] == condition])),
            }
            for condition in sorted({run["condition"] for run in runs.values()})
        },
        "quality_by_condition": quality_by_condition,
        "quality_contrasts": contrasts,
        "h3": {"status": "descriptive mechanistic evidence (amendment 1)",
               "supported_anywhere": any(cell["supports_h3"] for cell in h3_cells),
               "seed_replication": {f"{t}/{g}": sum(c["supports_h3"] for c in h3_cells
                                                     if c["target"] == t and c["guard"] == g)
                                    for t, g in sorted({(c["target"], c["guard"]) for c in h3_cells})},
               "cells": h3_cells},
        "runs": runs,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["grpo_recipe"] = result
    temporary = SSOT.with_suffix(SSOT.suffix + ".tmp")
    temporary.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    temporary.replace(SSOT)
    print(json.dumps({key: result[key] for key in
                      ("run_count", "manipulation_pass_count", "condition_summary", "quality_contrasts", "h3")},
                     indent=2))


if __name__ == "__main__":
    main()
