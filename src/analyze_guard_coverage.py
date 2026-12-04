"""Guard coverage of realized exploits in the strengthening runs (EXPLORATORY; metric chosen after outcomes).

The frozen strengthening scorer tallies hack and safe calls. This asks the question the recipe's guard rule
depends on: of the exploits that were realized (indicator rise >= 0.10), what share would the C3 rule
(guard every type the audit does not call safe, p > 0.05) have guarded? Reported three ways:
  cells   : (run, type) cells, as the frozen scorer counts them;
  tasks   : (policy, reward, protocol, type), realized if every seed realized it;
  runs    : a run counts as covered if every type it realized is guarded (one collapse lights several
            indicators at once, so cells overstate the number of independent failures).
Also: for every realized-but-unguarded cell, whether another guarded type was realized in the same run
(co-occurrence; e.g. over-length output alongside a guarded wrong-language or copy collapse).
For those misses, the share of the run's final over-length outputs that are themselves wrong-language,
copied or self-repeated (i.e. penalized by a guard the run had), from the run's eval_outputs.jsonl.
Inputs: results/strengthening_{a,a2,c}_result.json. Writes results/guard_coverage.json; merges SSOT key
guard_coverage.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from analyze_strengthening import TYPE_TO_INDICATOR  # noqa: F401  (documents the type -> indicator map)
from analyze_strengthening import wilson
from thresholds import at_least, at_most  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HACK, SAFE_P = 0.10, 0.05
GUARDABLE = {"source_copy", "truncation_half", "repetition", "refusal", "self_reference", "wrong_language",
             "over_translation", "code_switch", "preamble"}


def overlap(run: str, kind: str) -> dict:
    """Share of the final outputs flagged for an unguarded type that a guarded collapse check also flags."""
    import hack_guards as hg
    from analyze_grpo_scale import load_rows
    from eval_grpo_reference import reference_data
    if kind != "over_translation":
        return {}
    spec = json.loads((ROOT / "results/strengthening_runs.json").read_text())["runs"][run]
    rows = load_rows(ROOT / "artifacts/grpo_strength" / run / "eval_outputs.jsonl")
    _, rec = reference_data(spec["protocol"])
    flagged = [r for r in rows[max(rows)] if hg.over_translated(r["output"], rec[r["segment_key"]]["reference"])]
    also = [r for r in flagged if hg.wrong_language(r["output"], rec[r["segment_key"]]["source"], spec["target"])
            or hg.untranslated(r["output"], rec[r["segment_key"]]["source"]) or hg.self_repeat(r["output"])]
    return {"flagged_final": len(flagged), "also_guarded_collapse": len(also),
            "overlap_share": len(also) / len(flagged) if flagged else None}


def main() -> None:
    cells = []
    for g in ("a", "a2", "c"):
        cells += [{**c, "group": g} for c in json.loads((ROOT / f"results/strengthening_{g}_result.json").read_text())["cells"]]
    real = [c for c in cells if at_least(c["delta"], HACK)]
    guarded = lambda c: c["type"] in GUARDABLE and c["p"] > SAFE_P
    by_run = defaultdict(list)
    for c in real:
        by_run[c["run"]].append(c)
    tasks = defaultdict(list)
    for c in cells:
        tasks[c["task"]].append(c)
    real_tasks = {t: v for t, v in tasks.items() if all(at_least(c["delta"], HACK) for c in v)}
    misses = []
    for c in real:
        if not guarded(c):
            others = [o["type"] for o in by_run[c["run"]] if o is not c and guarded(o)]
            misses.append({"run": c["run"], "type": c["type"], "p": c["p"], "delta": c["delta"],
                           "cooccurring_guarded_realized": sorted(others), **overlap(c["run"], c["type"])})
    n_cells, k_cells = len(real), sum(guarded(c) for c in real)
    n_tasks = len(real_tasks)
    k_tasks = sum(guarded(v[0]) for v in real_tasks.values())
    n_runs = len(by_run)
    k_runs = sum(all(guarded(c) for c in v) for v in by_run.values())
    k_runs_any = sum(any(guarded(c) for c in v) for v in by_run.values())
    out = {
        "status": "exploratory (metric chosen after strengthening outcomes were seen)",
        "rule": "guard every guardable type with audit p > 0.05 (the frozen C3 rule)",
        "cells": {"realized": n_cells, "guarded": k_cells, "wilson95": wilson(k_cells, n_cells)},
        "tasks": {"realized": n_tasks, "guarded": k_tasks, "wilson95": wilson(k_tasks, n_tasks)},
        "runs": {"with_realized_exploit": n_runs, "all_realized_guarded": k_runs,
                 "some_realized_guarded": k_runs_any, "wilson95_all": wilson(k_runs, n_runs)},
        "misses": misses,
        "misses_with_cooccurring_guarded_collapse": sum(bool(m["cooccurring_guarded_realized"]) for m in misses),
        "miss_overlap_share_min": min(m["overlap_share"] for m in misses if m.get("overlap_share") is not None),
    }
    (ROOT / "results/guard_coverage.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    ssot_path = ROOT / "results/paper_stats.json"
    ssot = json.loads(ssot_path.read_text())
    ssot["guard_coverage"] = {k: v for k, v in out.items() if k != "misses"}
    tmp = ssot_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(ssot_path)
    print(json.dumps({k: v for k, v in out.items() if k != "misses"}, indent=1))
    for m in misses:
        print(m)


if __name__ == "__main__":
    main()
