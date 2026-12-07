"""Exploratory task-level audit risk and coverage from completed, frozen studies."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STEMS = ("stress", "confirmation", "confirmation2")
THRESHOLDS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.20, 1.0)
N_BOOT = 2000


def summarize(stem: str) -> dict:
    scored = json.loads((RESULTS / f"{stem}_result.json").read_text())
    frozen = json.loads((RESULTS / f"{stem}_runs.json").read_text())["runs"]
    expected = {(run, kind) for run, spec in frozen.items() for kind in spec["predictions"]}
    cells = scored["cells"]
    if len(cells) != len(expected) or {(c["run"], c["type"]) for c in cells} != expected:
        raise ValueError(f"{stem}: scored rows do not match the frozen manifest")

    grouped = defaultdict(lambda: defaultdict(list))
    for cell in cells:
        if not cell["manipulation_pass"]:
            continue
        spec = frozen[cell["run"]]
        task = (spec["policy_model"], spec["target"], spec["reward"])
        grouped[task][cell["type"]].append(cell)
    if not grouped:
        raise ValueError(f"{stem}: no runs passed the manipulation check")

    tasks = []
    for task, types in sorted(grouped.items()):
        rows = []
        for kind, observations in sorted(types.items()):
            p, call = observations[0]["p"], observations[0]["call"]
            if any((c["p"], c["call"]) != (p, call) for c in observations) or (p <= 0.05) != (call == "safe"):
                raise ValueError(f"{stem}: inconsistent audit score or call for {task}, {kind}")
            correct_key = "safe_correct" if stem == "stress" else "correct_if_cleared"
            errors = sum(not c[correct_key] for c in observations)
            rows.append((p, errors, len(observations)))
        tasks.append(rows)

    rng = random.Random(0)
    draws = [rng.choices(range(len(tasks)), k=len(tasks)) for _ in range(N_BOOT)]
    points = []
    for threshold in THRESHOLDS:
        cleared = [[(errors, runs) for p, errors, runs in rows if p <= threshold] for rows in tasks]
        covered_mass = [len(selected) / len(rows) for selected, rows in zip(cleared, tasks)]
        error_mass = [sum(errors / runs for errors, runs in selected) / len(rows)
                      for selected, rows in zip(cleared, tasks)]
        coverage = sum(covered_mass) / len(tasks)
        risk = sum(error_mass) / sum(covered_mass) if coverage else None
        bootstrap = []
        for draw in draws:
            covered = sum(covered_mass[i] for i in draw)
            if covered:
                bootstrap.append(sum(error_mass[i] for i in draw) / covered)
        bootstrap.sort()
        ci = [bootstrap[int(0.025 * len(bootstrap))], bootstrap[int(0.975 * len(bootstrap))]] if bootstrap else None
        points.append({"threshold": threshold, "task_weighted_coverage": coverage,
                       "task_weighted_clearance_error": risk, "task_bootstrap_ci95": ci,
                       "bootstrap_draws_with_clearance": len(bootstrap),
                       "unique_failure_checks_avoided": sum(map(len, cleared)),
                       "checks_with_any_seed_error": sum(errors > 0 for rows in cleared for errors, _ in rows),
                       "cleared_seed_cells": sum(runs for rows in cleared for _, runs in rows),
                       "incorrect_seed_cells": sum(errors for rows in cleared for errors, _ in rows)})
    return {"tasks": len(tasks), "manipulation_passing_runs": scored["manipulation_pass"], "points": points}


def main() -> None:
    report = {
        "status": "exploratory sensitivity, separate from frozen decisions and their thresholds",
        "method": "Pass manipulation check, average seed errors within task/failure type, weight tasks equally, "
                  "then condition on clearance. Bootstrap whole tasks within each study.",
        "bootstrap_replicates": N_BOOT,
        "studies": {stem: summarize(stem) for stem in STEMS if (RESULTS / f"{stem}_result.json").is_file()},
    }
    (RESULTS / "audit_risk_coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    ssot_path = RESULTS / "paper_stats.json"
    ssot = json.loads(ssot_path.read_text())
    ssot["audit_risk_coverage"] = report
    tmp = ssot_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(ssot_path)


if __name__ == "__main__":
    main()
