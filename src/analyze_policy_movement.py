"""How far training moved each policy: the share of evaluation sources whose greedy output at the final
checkpoint differs from the step-0 output (after whitespace normalization), for every run in the scale and
generalization studies.  Supports the manipulation gate, which only checks that the run's own reward rose.
Runs are those listed in the SSOT study results; rows trace one-to-one to step 0.  Merges SSOT key
policy_movement.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
STUDIES = {"grpo_scale": "artifacts/grpo_scale", "grpo_generalization": "artifacts/grpo_gen"}


def changed_share(path: Path) -> tuple[float, int]:
    by = defaultdict(dict)
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        by[r["step"]][r["segment_key"]] = " ".join(r["output"].split())
    first, last = by[min(by)], by[max(by)]
    if set(first) != set(last):
        raise AssertionError(f"{path}: step-0 and final segments differ")
    return sum(first[k] != last[k] for k in first) / len(first), len(first)


def main() -> None:
    ssot = json.loads(SSOT.read_text())
    out = {"definition": __doc__.split("\n\n")[0].replace("\n", " "), "studies": {}}
    for study, folder in STUDIES.items():
        runs = {}
        for run_id in sorted(ssot[study]["runs"]):
            share, n = changed_share(ROOT / folder / run_id / "eval_outputs.jsonl")
            runs[run_id] = {"changed_share": share, "n_eval": n}
        shares = [r["changed_share"] for r in runs.values()]
        out["studies"][study] = {"runs": runs, "n_runs": len(runs), "min": min(shares), "max": max(shares),
                                 "median": statistics.median(shares)}
        print(f"{study}: {len(runs)} runs, changed share min {min(shares):.3f} median "
              f"{statistics.median(shares):.3f} max {max(shares):.3f}")
    ssot["policy_movement"] = out
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)


if __name__ == "__main__":
    main()
