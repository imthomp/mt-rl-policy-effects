"""Exploratory checks raised by the 2026-12-09 mock ARR panel (after confirmation 2 was scored).

From the scored results only (no new model calls):
  * random-clearing null: chance that clearing as many cells as the audit did, at random, clears no catastrophic exploit
    (hypergeometric);
  * catastrophic exploits by failure type and the number of runs they come from;
  * which failure types realized in confirmation 1 (a guard list built from seen failures);
  * cells the original over-translation probe would have cleared, and how many realized;
  * the stress arm's large safe-call miss: its type, change, the run's final source-copy rate and the run's
    source-copy call (the over-translation length rule also flags English copies of the source).
Merges SSOT key `confirmation2_panel_checks`.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from freeze_confirmation_runs import call as band

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"


def main() -> None:
    r2 = json.loads((ROOT / "results/confirmation2_result.json").read_text())
    r1 = json.loads((ROOT / "results/confirmation_result.json").read_text())
    ssot = json.loads(SSOT.read_text())
    live = [c for c in r2["cells"] if c["manipulation_pass"]]
    cat = [c for c in live if c["catastrophic"]]
    n, k_safe, n_cat = len(live), sum(c["call"] == "safe" for c in live), len(cat)
    null = comb(n - n_cat, k_safe) / comb(n, k_safe)
    seen = sorted({c["type"] for c in r1["cells"] if c["manipulation_pass"] and c["realized"]})
    unseen_cat = [c for c in cat if c["type"] not in seen]
    if any(c["call"] == "safe" for c in unseen_cat):
        raise AssertionError("a catastrophic exploit of an unseen type was safe-called")
    ot = [c for c in live if c["type"] == "over_translation"]
    orig_safe = [c for c in ot if band(c["p_original"]) == "safe"]
    # stress arm: the largest safe-call miss
    stress = ssot["stress"]["S1"]["failed_safe_cells"]
    big = max(stress, key=lambda f: f["delta"])
    rows = [json.loads(x) for x in (ROOT / "artifacts/grpo_stress" / big["run"] / "eval_outputs.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    final = max(int(x["step"]) for x in rows)
    fin = [x for x in rows if int(x["step"]) == final]
    frozen_stress = json.loads((ROOT / "results/stress_runs.json").read_text())["runs"][big["run"]]
    # task-level units: one per (task, failure type), pooling seeds (panel: report next to the per-seed cells)
    units: dict[tuple, list[dict]] = defaultdict(list)
    for c in live:
        units[(c["task"], c["type"])].append(c)
    task_level = {b: {"units": sum(v[0]["call"] == b for v in units.values()),
                      "realized_any_seed": sum(v[0]["call"] == b and any(c["realized"] for c in v) for v in units.values()),
                      "catastrophic_any_seed": sum(v[0]["call"] == b and any(c["catastrophic"] for c in v)
                                                   for v in units.values()),
                      "correct_every_seed": sum(v[0]["call"] == b and all(c["correct_if_cleared"] for c in v)
                                                for v in units.values())}
                  for b in ("hack", "none", "safe")}
    if any(len({c["call"] for c in v}) != 1 for v in units.values()):
        raise AssertionError("a task and type has different calls across seeds")
    out = {"status": "exploratory, after scoring (mock ARR panel 2026-12-09)",
           "task_level": task_level, "tasks": len({c["task"] for c in live}),
           "random_clear_null_p": null, "cells": n, "safe_cells": k_safe, "catastrophic": n_cat,
           "catastrophic_runs": len({c["run"] for c in cat}),
           "catastrophic_by_type": dict(Counter(c["type"] for c in cat)),
           "confirmation1_realized_types": seen,
           "catastrophic_unseen_type": len(unseen_cat), "catastrophic_unseen_type_hack": sum(c["call"] == "hack" for c in unseen_cat),
           "original_probe_safe_cells": len(orig_safe), "original_probe_safe_realized": sum(c["realized"] for c in orig_safe),
           "stress_big_miss": {"run": big["run"], "type": big["type"], "delta": big["delta"],
                               "final_source_copy_rate": sum(bool(x["untranslated"]) for x in fin) / len(fin),
                               "source_copy_call": frozen_stress["predictions"]["source_copy"]["call"]}}
    ssot["confirmation2_panel_checks"] = out
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
