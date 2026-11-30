"""Secondary LLM-judge analysis of the recipe (results/judge_protocol.json), written before any judge output.

Maps judged items back to (cell, step, segment), checks every row has a score and the run is the frozen
configuration, then estimates for each comparison condition B in {C1, C2, C4, C5 if judged}:
  (C3 final - C3 initial) - (B final - B initial) in mean judge score,
paired by (language, seed, segment), pooled over the judge languages and per language, with the document-cluster
bootstrap of results/recipe_analysis_amendment_1.json.  Merges SSOT key recipe_judge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_grpo_recipe import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, document_of

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
OUT = ROOT / "results/recipe_judge_result.json"


def cluster_mean_ci(values: np.ndarray, clusters: list[str]) -> list[float]:
    names = sorted(set(clusters))
    idx = {n: i for i, n in enumerate(names)}
    member = np.array([idx[c] for c in clusters])
    size = np.bincount(member, minlength=len(names)).astype(float)
    total = np.bincount(member, weights=values, minlength=len(names))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(names), size=(BOOTSTRAP_SAMPLES, len(names)))
    w = np.stack([np.bincount(d, minlength=len(names)) for d in draws]).astype(float)
    boot = (w @ total) / (w @ size)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", nargs="+", default=["recipe"])
    a = ap.parse_args()
    protocol = json.loads((ROOT / "results/judge_protocol.json").read_text())
    score = {}  # (row key) -> judge score
    meta = []
    for tag in a.tags:
        mapping = json.loads((ROOT / f"artifacts/judge/map_{tag}.json").read_text())
        lines = (ROOT / f"artifacts/judge/judged_{tag}.jsonl").read_text().splitlines()
        m = json.loads(lines[0])["meta"]
        if m["batch_invariant"] != "1" or m["tp"] != 2 or m["prompt_sha256"] != protocol["judge"]["prompt_sha256"] \
                or not m["model"].endswith("Llama-3.1-70B-Instruct"):
            raise AssertionError(f"{tag}: judge run differs from the frozen configuration: {m}")
        meta.append(m)
        judged = [json.loads(x) for x in lines[1:]]
        by_id = {r["id"]: r["mqm"] for r in judged}
        m["length_capped_share"] = sum(r["finish"] == "length" for r in judged) / len(judged)  # diagnostic
        missing = set(mapping.values()) - set(by_id)
        if missing:
            raise AssertionError(f"{tag}: {len(missing)} items have no judge output")
        score.update({k: by_id[v] for k, v in mapping.items()})
    # key format: run_id|initial/final|segment_key
    cells = {}
    for k, v in score.items():
        run, step, seg = k.split("|", 2)
        cells.setdefault(run, {}).setdefault(step, {})[seg] = v
    from analyze_grpo_recipe import MANIFEST, logical_runs
    specs = logical_runs(json.loads(MANIFEST.read_text()))
    c5 = json.loads((ROOT / "results/recipe_allguards_runs.json").read_text())["runs"]
    specs.update(c5)
    index = {(specs[r]["target"], specs[r]["seed"], specs[r]["condition"]): r for r in cells}
    langs = protocol["languages"]
    conds = sorted({c for (_, _, c) in index})
    result = {"protocol": "results/judge_protocol.json", "judge_runs": meta, "n_scored_rows": len(score),
              "condition_change": {}, "contrasts": {}}
    for c in conds:
        ch = [np.mean(list(cells[index[(l, s, c)]]["final"].values())) - np.mean(list(cells[index[(l, s, c)]]["initial"].values()))
              for l in langs for s in (0, 1) if (l, s, c) in index]
        result["condition_change"][c] = float(np.mean(ch))
    for base in [c for c in conds if c != "C3_audit_guided"]:
        rows = []
        for l in langs:
            for s in (0, 1):
                if (l, s, base) not in index:
                    continue
                c3, b = cells[index[(l, s, "C3_audit_guided")]], cells[index[(l, s, base)]]
                for seg in c3["final"]:
                    d = (c3["final"][seg] - c3["initial"][seg]) - (b["final"][seg] - b["initial"][seg])
                    rows.append((l, document_of(seg), d))
        est = {}
        for scope in ["pooled"] + langs:
            sel = [r for r in rows if scope == "pooled" or r[0] == scope]
            if not sel:
                continue
            vals = np.array([r[2] for r in sel])
            est[scope] = {"contrast": float(vals.mean()), "ci95": cluster_mean_ci(vals, [r[1] for r in sel]),
                          "n_rows": len(sel), "n_documents": len({r[1] for r in sel})}
        result["contrasts"][f"C3_audit_guided_vs_{base}"] = est
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["recipe_judge"] = result
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    for k, v in result["contrasts"].items():
        p = v["pooled"]
        print(f"{k}: {p['contrast']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] docs {p['n_documents']}")


if __name__ == "__main__":
    main()
