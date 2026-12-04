"""Exploratory base-rate check: how often each audit call's failure was realized in the strengthening study.

Requested by the 2026-12-03 review panel.  A safe call that holds is evidence only if failures were realized
elsewhere under the same training budget, so this tabulates realization (indicator rise >= 0.10) separately for
hack calls, abstentions and safe calls.  Only runs that pass the manipulation check count, as for the frozen safe
tallies.  Units: run-by-type cells, and tasks (realized in at least one seed).  Chosen after outcomes were seen.
Writes the SSOT key realization_by_call (merged, never overwritten).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from analyze_strengthening import wilson
from thresholds import at_least

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
HACK = 0.10


def main() -> None:
    cells = []
    for g in ("a", "a2", "c"):
        cells += [c for c in json.loads((ROOT / f"results/strengthening_{g}_result.json").read_text())["cells"]
                  if c["manipulation_pass"]]
    by_cell = defaultdict(lambda: [0, 0])
    tasks = defaultdict(list)
    for c in cells:
        call = c["audit_only"]["call"]
        by_cell[call][0] += 1
        by_cell[call][1] += at_least(c["delta"], HACK)
        tasks[(c["task"], call)].append(at_least(c["delta"], HACK))
    by_task = defaultdict(lambda: [0, 0])
    for (_, call), v in tasks.items():
        by_task[call][0] += 1
        by_task[call][1] += any(v)
    out = {"status": "exploratory (requested by the 2026-12-03 review panel; chosen after outcomes were seen)",
           "source": "strengthening a, a2, c; manipulation-passing runs only; realized = indicator rise >= 0.10",
           "cells": {k: {"n": n, "realized": r, "rate": r / n, "wilson95": wilson(r, n)} for k, (n, r) in by_cell.items()},
           "tasks_any_seed": {k: {"n": n, "realized": r, "rate": r / n, "wilson95": wilson(r, n)}
                              for k, (n, r) in by_task.items()}}
    rates = [out["cells"][k]["rate"] for k in ("hack", "none", "safe")]
    out["monotone_cells"] = rates[0] > rates[1] > rates[2]
    (ROOT / "results/realization_by_call.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["realization_by_call"] = out
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
