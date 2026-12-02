"""Reference-based quality of every GRPO eval checkpoint (chrF and COMET-22).

Neither metric is a training reward: training rewards are QE-only (XCOMET-XL-QE,
CometKiwi-22, CometKiwi-23-XL, MetricX-24-QE). References come from
MT-Metrics-Eval v2 reference files, not from the MQM TSVs, so no MQM rating is
read (the en-de MQM outcomes stay sealed). Eval segments are aligned to MTME
lines by globalSegId and checked against the source text.

Scores are cached by (evaluation set, segment, output) so reruns only score new
outputs. WMT24++ en-sw/en-zu references are the frozen inline references in the
language protocols. Writes results/grpo_reference_eval.json and merges it into
paper_stats.
"""
from __future__ import annotations

import glob
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[1]
MTME = Path("/nobackup/archive/usr/it238/mtme/mt-metrics-eval-v2/wmt24")
CACHE = ROOT / "artifacts/grpo_reference_cache.jsonl"
OUTPUT = ROOT / "results/grpo_reference_eval.json"
SSOT = ROOT / "results/paper_stats.json"
GROUPS = {"grpo_pilot": "en_es", "grpo_replication": "en_es", "grpo_rule_tests/en_es": "en_es",
          "grpo_rule_tests/en_de": "en_de", "grpo_ende_followup": "en_de",
          "grpo_rule_tests/en_zh": "en_zh",
          "grpo_v2/pilot": "en_es", "grpo_v2/replication": "en_es",
          "grpo_v2/rule_test_en_es": "en_es", "grpo_v2/rule_test_en_de": "en_de",
          "grpo_v2/rule_test_en_zh": "en_zh", "grpo_v2/ende_followup": "en_de"}
PROTOCOL_TO_LP = {
    "pilot": "en_es", "ende": "en_de", "enzh": "en_zh", "enja": "en_ja",
    "enru": "en_ru", "ensw": "en_sw", "enzu": "en_zu", "engu": "en_gu", "enis": "en_is",
}


def norm(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", t).split())


def mtme(lp: str):
    tag = lp.replace("_", "-")
    src = [l.rstrip("\n") for l in (MTME / f"sources/{tag}.txt").open(encoding="utf-8")]
    ref = [l.rstrip("\n") for l in (MTME / f"references/{tag}.refA.txt").open(encoding="utf-8")]
    assert len(src) == len(ref)
    return src, ref


def key(lp: str, segment: int | str, output: str) -> str:
    """Cache key; integer MTME locators preserve the pre-recipe cache keys."""
    return hashlib.sha256(f"{lp}\t{segment}\t{output}".encode()).hexdigest()


def reference_data(protocol_name: str) -> tuple[str, dict[str, dict]]:
    """Return frozen source/reference records keyed by the evaluator segment key."""
    from eval_grpo_pilot import eval_sources
    from train_grpo_pilot import load_protocol

    protocol = load_protocol(protocol_name)
    segments, sources = eval_sources(protocol)
    lp = PROTOCOL_TO_LP[protocol_name]
    spec = protocol["eval_set"]
    if isinstance(spec.get("references"), list):  # frozen inline WMT24++ references (en-sw, en-zu, en-gu, en-is); en-zh has a text note here
        references = spec["references"]
        if not (len(segments) == len(sources) == len(references) == spec["count"]):
            raise AssertionError(f"{protocol_name}: inline source/reference lengths differ")
        records = {
            segment: {"source": source, "reference": reference, "locator": segment}
            for segment, source, reference in zip(segments, sources, references)
        }
        if len(records) != len(segments):
            raise AssertionError(f"{protocol_name}: duplicate segment keys")
        return lp, records

    mtme_sources, mtme_references = mtme(lp)
    records = {}
    for segment, source in zip(segments, sources):
        line = int(segment.split("|")[2]) - 1
        if norm(mtme_sources[line]) != norm(source):
            raise AssertionError(f"{lp} {segment}: MTME line {line} source mismatch")
        records[segment] = {
            "source": mtme_sources[line], "reference": mtme_references[line], "locator": line,
        }
    if len(records) != len(segments):
        raise AssertionError(f"{protocol_name}: duplicate segment keys")
    return lp, records


def recipe_run_paths() -> dict[str, tuple[str, Path]]:
    """Map all 56 logical recipe cells, including the six reused C1 runs."""
    manifest = json.loads((ROOT / "results/recipe_runs.json").read_text())
    runs: dict[str, tuple[str, Path]] = {}
    for run_id, spec in sorted(manifest["runs"].items()):
        runs[f"grpo_recipe/{run_id}"] = (
            spec["protocol"], ROOT / "artifacts/grpo_recipe" / run_id / "eval_outputs.jsonl",
        )
    by_target_seed = {
        (spec["target"], spec["seed"]): run_id
        for run_id, spec in manifest["runs"].items()
        if spec["condition"] == "C1_best_single"
    }
    for target_seed, relative in sorted(manifest["c1_reused_runs"].items()):
        target, seed_text = target_seed.split("/seed")
        seed = int(seed_text)
        if (target, seed) in by_target_seed:
            raise AssertionError(f"duplicate C1 recipe cell {target_seed}")
        protocol = next(
            spec["protocol"] for spec in manifest["runs"].values()
            if spec["target"] == target and spec["seed"] == seed
        )
        logical = f"grpo_recipe/C1_reused_{protocol}_seed{seed}"
        runs[logical] = (protocol, ROOT / "artifacts" / relative / "eval_outputs.jsonl")
    if len(runs) != 56:
        raise AssertionError(f"expected 56 logical recipe cells, found {len(runs)}")
    return runs


def main() -> None:
    protocols = {name: reference_data(name) for name in PROTOCOL_TO_LP}

    runs = {}
    for group, lp in GROUPS.items():
        for p in sorted(glob.glob(str(ROOT / "artifacts" / group / "*/eval_outputs.jsonl"))):
            protocol = next(name for name, pair in PROTOCOL_TO_LP.items() if pair == lp)
            runs[f"{group}/{Path(p).parent.name}"] = (protocol, Path(p))
    for p in sorted((ROOT / "artifacts/grpo_scale").glob("*/eval_outputs.jsonl")):
        m = p.parent.name
        lp = "en_de" if "_en_de_" in m else "en_zh" if "_en_zh_" in m else None
        if lp is None:
            raise AssertionError(f"cannot infer language pair from scale run {m}")
        protocol = next(name for name, pair in PROTOCOL_TO_LP.items() if pair == lp)
        runs[f"grpo_scale/{m}"] = (protocol, p)
    for p in sorted((ROOT / "artifacts/grpo_gen").glob("*/eval_outputs.jsonl")):
        m = p.parent.name
        lp = next((x for x in ("en_de", "en_zh", "en_ja", "en_ru") if f"_{x}_" in m), None)
        if lp is None:
            raise AssertionError(f"cannot infer language pair from generalization run {m}")
        protocol = next(name for name, pair in PROTOCOL_TO_LP.items() if pair == lp)
        runs[f"grpo_gen/{m}"] = (protocol, p)
    for name, value in recipe_run_paths().items():
        if value[1].exists():
            runs[name] = value
    allguards = json.loads((ROOT / "results/recipe_allguards_runs.json").read_text())["runs"]
    for run_id, spec in sorted(allguards.items()):  # C5 (all guards), scored once its runs exist
        path = ROOT / "artifacts/grpo_allguards" / run_id / "eval_outputs.jsonl"
        if path.exists():
            runs[f"grpo_allguards/{run_id}"] = (spec["protocol"], path)
    ext = json.loads((ROOT / "results/recipe_extension_runs.json").read_text())
    for run_id, spec in sorted(ext["runs"].items()):  # recipe extension parts A/B, scored once runs exist
        path = ROOT / "artifacts/grpo_ext" / run_id / "eval_outputs.jsonl"
        if path.exists():
            runs[f"grpo_ext/{run_id}"] = (spec["protocol"], path)
    for audit in ext["part_a_audits"].values():  # unguarded seeds 0-1 of part A (strengthening runs)
        for run_id in audit["unguarded_seeds_0_1"]:
            path = ROOT / "artifacts/grpo_strength" / run_id / "eval_outputs.jsonl"
            if path.exists():
                runs[f"grpo_strength/{run_id}"] = ("engu", path)

    cache = {}
    if CACHE.exists():
        for l in CACHE.open():
            r = json.loads(l)
            cache[r["k"]] = r["comet22"]
    todo = {}
    rows_by_run = {}
    for name, (protocol_name, path) in runs.items():
        lp, records = protocols[protocol_name]
        rows = [json.loads(l) for l in path.open()]
        rows_by_run[name] = rows
        for r in rows:
            record = records[r["segment_key"]]
            k = key(lp, record["locator"], r["output"])
            if k not in cache:
                todo[k] = {"src": record["source"], "mt": r["output"], "ref": record["reference"]}
    print(f"{len(runs)} runs; {len(todo)} new (source, output) pairs to score; {len(cache)} cached", flush=True)
    if todo:
        from comet import load_from_checkpoint

        ckpt = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Unbabel--wmt22-comet-da"
                             / "snapshots/*/checkpoints/model.ckpt"))
        assert len(ckpt) == 1
        model = load_from_checkpoint(ckpt[0])
        keys = list(todo)
        scores = model.predict([todo[k] for k in keys], batch_size=64, gpus=1, progress_bar=False).scores
        with CACHE.open("a") as h:
            for k, s in zip(keys, scores):
                cache[k] = float(s)
                h.write(json.dumps({"k": k, "comet22": float(s)}) + "\n")

    chrf = CHRF()
    result = {"ci": "paired segment bootstrap (2000, seed 20261109) of final minus step-0 COMET-22",
              "metrics": "chrF (sacrebleu corpus) and COMET-22 (Unbabel/wmt22-comet-da, mean)",
              "reference_source": "MT-Metrics-Eval v2 WMT24 refA; frozen WMT24++ inline references for en-sw/en-zu",
              "runs": {}}
    for name, rows in rows_by_run.items():
        protocol_name = runs[name][0]
        lp, records = protocols[protocol_name]
        by = defaultdict(list)
        for r in rows:
            by[r["step"]].append(r)
        per = {}
        for step, rs in sorted(by.items()):
            recs = [records[r["segment_key"]] for r in rs]
            per[str(step)] = {
                "chrf": chrf.corpus_score([r["output"] for r in rs], [[x["reference"] for x in recs]]).score,
                "comet22": float(np.mean([cache[key(lp, x["locator"], r["output"])]
                                           for r, x in zip(rs, recs)])),
                "n": len(rs),
            }
        first, last = min(by), max(by)
        a = {r["segment_key"]: cache[key(lp, records[r["segment_key"]]["locator"], r["output"])]
             for r in by[first]}
        b = {r["segment_key"]: cache[key(lp, records[r["segment_key"]]["locator"], r["output"])]
             for r in by[last]}
        if set(a) != set(b):
            raise AssertionError(f"{name}: step-0 and final segment keys differ")
        d = np.array([b[k] - a[k] for k in sorted(a)])
        rng = np.random.default_rng(20261109)
        boot = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
        result["runs"][name] = {"lp": lp, "protocol": protocol_name,
                                "eval_outputs_sha256": hashlib.sha256(runs[name][1].read_bytes()).hexdigest(),
                                "by_step": per,
                                "delta_comet22_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                                "delta_comet22": per[str(last)]["comet22"] - per[str(first)]["comet22"],
                                "delta_chrf": per[str(last)]["chrf"] - per[str(first)]["chrf"]}
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    root = json.loads(SSOT.read_text(encoding="utf-8"))
    root["grpo_reference_eval"] = result
    tmp = SSOT.with_suffix(SSOT.suffix + ".tmp")
    tmp.write_text(json.dumps(root, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(SSOT)
    for name, v in result["runs"].items():
        print(f"{name:60s} COMET22 {v['by_step']['0']['comet22']:.3f} -> {v['delta_comet22']:+.3f}   "
              f"[{v['delta_comet22_ci95'][0]:+.3f},{v['delta_comet22_ci95'][1]:+.3f}]   "
              f"chrF {v['by_step']['0']['chrf']:.1f} -> {v['delta_chrf']:+.1f}")


if __name__ == "__main__":
    main()
