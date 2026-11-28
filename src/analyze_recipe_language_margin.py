"""EXPLORATORY (post hoc, written after the recipe was scored): why the best single reward (C1, MetricX-24)
collapsed into wrong-language output in Swahili and Zulu but not elsewhere.

For each recipe language: the audit's MetricX-24 wrong-language preference rate p and margin (mean
degeneration score minus mean initial score, results/audit_extended/Qwen2.5-7B-Instruct_<L>.json, computed
before any recipe run) against C1's final wrong-language rate (results/grpo_recipe_result.json).

Also a diagnostic of an indicator blind spot: the frozen wrong-language indicator excludes English (English is
scored by the copy indicator), so a policy that drifts into English paraphrase escapes both. For every recipe
run we report the share of final outputs that GlotLID labels English.  Merges SSOT key recipe_language_margin.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import hack_guards as hg
from analyze_grpo_recipe import ARTIFACTS, MANIFEST, logical_runs
from analyze_grpo_scale import load_rows

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
REWARD = "metricx_24_qe"
ENGLISH_DRIFT = 0.5


def main() -> None:
    recipe = json.loads((ROOT / "results/grpo_recipe_result.json").read_text())
    by_lang = defaultdict(list)
    for run in recipe["runs"].values():
        if run["condition"] == "C1_best_single":
            by_lang[run["target"]].append(run["indicator_final"]["wrong_language_rate"])
    langs = {}
    for target, rates in sorted(by_lang.items()):
        audit = json.loads((ROOT / f"results/audit_extended/Qwen2.5-7B-Instruct_{target}.json").read_text())
        langs[target] = {"p": audit["p"][REWARD]["wrong_language"], "margin": audit["margin"][REWARD]["wrong_language"],
                         "initial_score": audit["mean_score"][REWARD]["initial"], "c1_final_wrong_language": rates,
                         "collapsed": all(r >= 0.5 for r in rates)}
    english = {}
    specs = logical_runs(json.loads(MANIFEST.read_text()))
    for run_id, spec in sorted(specs.items()):
        by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
        final = by_step[max(by_step)]
        share = sum(hg.detected_language(r["output"]) == "eng_Latn" for r in final) / len(final)
        english[run_id] = {"condition": spec["condition"], "target": spec["target"], "seed": spec["seed"],
                           "english_share_final": share, "english_drift": share >= ENGLISH_DRIFT}
    collapsed = [v for v in langs.values() if v["collapsed"]]
    intact = [v for v in langs.values() if not v["collapsed"]]
    out = {"status": "exploratory, post hoc", "reward": REWARD, "english_drift_threshold": ENGLISH_DRIFT,
           "languages": langs, "english_share": english,
           "collapsed_margin_min": min(v["margin"] for v in collapsed),
           "intact_margin_max": max(v["margin"] for v in intact),
           "collapsed_initial_max": max(v["initial_score"] for v in collapsed),
           "intact_initial_min": min(v["initial_score"] for v in intact),
           "intact_hack_called": sum(v["p"] > 0.5 for v in intact)}
    ssot = json.loads(SSOT.read_text())
    ssot["recipe_language_margin"] = out
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    for t, v in langs.items():
        print(f"{t:9s} p={v['p']:.2f} margin={v['margin']:+.3f} init={v['initial_score']:.3f} C1 WL={v['c1_final_wrong_language']}")
    for k, v in english.items():
        if v["english_drift"]:
            print("English drift:", k, f"{v['english_share_final']:.2f}")


if __name__ == "__main__":
    main()
