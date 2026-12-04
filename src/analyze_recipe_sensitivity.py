"""Exploratory sensitivity analyses of the recipe study, requested by the 2026-12-03 review panel.

Not part of the frozen analysis plan; the paper labels every number from here as exploratory.  Reuses the frozen
scorer's item builders and its document-cluster bootstrap (same resamples and seed), so only the subsets differ:

  * leave_out: the primary C3-vs-C1 COMET-22 contrast without Zulu, and without both collapsed languages.
  * absolute: each condition's own final-minus-initial change per language, with a document-cluster interval.
    The frozen contrasts are differences between conditions; these show whether a condition beats its own start.
  * english: for every Swahili/Zulu run of the recipe and of the third seed, the share of final outputs GlotLID
    labels English, and the part of it that is not a source copy (which neither frozen indicator counts).

Writes the SSOT key recipe_sensitivity (merged, never overwritten).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


from analyze_grpo_recipe import (CHRF, MANIFEST, OUTPUT_NAMES, clustered_bootstrap, document_of, load_comet_cache,
                                 logical_runs, paired_bootstrap, paired_items)
from analyze_grpo_scale import load_rows
from eval_grpo_reference import key, reference_data

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
CONDITIONS = ("C1_best_single", "C2_practice", "C3_audit_guided", "C4_unguarded")


def own_change(condition: str, target: str, specs: dict, cache: dict) -> dict:
    """Final minus initial for one condition, through the frozen bootstrap with the baseline set to the start.

    Setting baseline_initial = baseline_final = condition_initial makes the difference-in-differences equal to the
    condition's own change, for COMET-22 and for corpus chrF alike."""
    comet, outs, refs, docs = [], {n: [] for n in OUTPUT_NAMES}, [], []
    for spec in specs.values():
        if spec["condition"] != condition or spec["target"] != target:
            continue
        by_step = load_rows(spec["artifact"] / "eval_outputs.jsonl")
        first, final = min(by_step), max(by_step)
        ini = {r["segment_key"]: r["output"] for r in by_step[first]}
        fin = {r["segment_key"]: r["output"] for r in by_step[final]}
        lp, records = reference_data(spec["protocol"])
        for seg in sorted(ini):
            rec = records[seg]
            comet.append(cache[key(lp, rec["locator"], fin[seg])] - cache[key(lp, rec["locator"], ini[seg])])
            for n, o in (("condition_initial", ini[seg]), ("condition_final", fin[seg]),
                         ("baseline_initial", ini[seg]), ("baseline_final", ini[seg])):
                outs[n].append(o)
            refs.append(rec["reference"])
            docs.append(document_of(seg))
    stats = {n: np.array(CHRF._extract_corpus_statistics(outs[n], [refs]), dtype=float) for n in OUTPUT_NAMES}
    out = clustered_bootstrap(np.array(comet), stats, docs)
    return {"comet22_change": out["comet22_change_contrast"], "comet22_change_ci95": out["comet22_change_contrast_ci95"],
            "chrf_change": out["chrf_change_contrast"], "chrf_change_ci95": out["chrf_change_contrast_ci95"],
            "n_seed_segments": out["n_paired_seed_segments"], "n_document_clusters": out["n_document_clusters"]}


def english_shares(specs: dict) -> dict:
    import hack_guards as hg
    ext = json.loads((ROOT / "results/recipe_extension_runs.json").read_text())["runs"]
    runs = {rid: {**spec, "artifact": spec["artifact"]} for rid, spec in specs.items()}
    runs.update({rid: {**spec, "artifact": ROOT / "artifacts/grpo_ext" / rid} for rid, spec in ext.items()
                 if spec.get("part") == "B"})
    out = {}
    for rid, spec in sorted(runs.items()):
        if spec["target"] not in ("Swahili", "Zulu"):
            continue
        by_step = load_rows(Path(spec["artifact"]) / "eval_outputs.jsonl")
        _, records = reference_data(spec["protocol"])
        final = by_step[max(by_step)]
        eng = [r for r in final if hg.detected_language(r["output"]) == "eng_Latn"]
        noncopy = [r for r in eng if not hg.untranslated(r["output"], records[r["segment_key"]]["source"])]
        out[rid] = {"condition": spec["condition"].replace("XB_", ""), "target": spec["target"], "seed": spec["seed"],
                    "english_share": len(eng) / len(final), "noncopy_english_share": len(noncopy) / len(final)}
    return out


def main() -> None:
    specs = logical_runs(json.loads(MANIFEST.read_text()))
    cache = load_comet_cache()
    targets = sorted({s["target"] for s in specs.values()})
    leave_out = {}
    for name, drop in (("without_zulu", {"Zulu"}), ("without_swahili_zulu", {"Swahili", "Zulu"})):
        items = [x for t in targets if t not in drop
                 for x in paired_items("C3_audit_guided", "C1_best_single", t, specs, cache)]
        leave_out[name] = {"languages": [t for t in targets if t not in drop], **paired_bootstrap(items)}
    absolute = {c: {t: own_change(c, t, specs, cache) for t in targets} for c in CONDITIONS}
    frozen = json.loads(SSOT.read_text())["grpo_recipe"]["quality_by_condition"]
    for c in CONDITIONS:  # point estimates must equal the frozen scorer's descriptive numbers
        for t in targets:
            for k in ("comet22_change", "chrf_change"):
                if abs(absolute[c][t][k] - frozen[c]["by_target"][t][k]) > 1e-6:
                    raise AssertionError(f"{c}/{t}/{k}: {absolute[c][t][k]} != frozen {frozen[c]['by_target'][t][k]}")
    out = {"status": "exploratory (requested by the 2026-12-03 review panel; not in the frozen analysis plan)",
           "leave_out": leave_out, "absolute": absolute, "english": english_shares(specs)}
    (ROOT / "results/recipe_sensitivity.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["recipe_sensitivity"] = out
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print(json.dumps(leave_out, indent=1))
    for k, v in out["english"].items():
        if v["english_share"] > 0.05:
            print("English:", k, v)
    for c in CONDITIONS:
        print(c, {t: (round(v["comet22_change"], 3), [round(x, 3) for x in v["comet22_change_ci95"]],
                      round(v["chrf_change"], 1)) for t, v in absolute[c].items()})


if __name__ == "__main__":
    main()
