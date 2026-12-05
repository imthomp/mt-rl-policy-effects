"""Freeze the confirmation's seed replication before any confirmation outcome is read.

Agreed with Isaac M. Thompson on 2026-12-05 (Codex conversation, recorded in notes/HANDOFF.md): separate
optimization-seed variability from task generalization with a small replication chosen by a rule that uses only
frozen calls, never outcomes:
  * Japanese + CometKiwi-22: the confirmation run with the most safe calls (8);
  * Icelandic + MetricX-24-QE: the run with the most hack calls (3), i.e. the most positive controls.
Each gets seeds 1 and 2 (seed 0 is the confirmation run itself): 4 runs.  Every setting and every call is copied
from results/confirmation_runs.json (hash-pinned); only the seed differs.

Launch rule: launch only if the confirmation's frozen decision (src/analyze_confirmation.py) is GO or DISCUSS;
on NO_GO the replication is not run and that is reported.
Writes results/confirmation_seed_replication_runs.json; refuses to overwrite.  Nothing is launched here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/confirmation_seed_replication_runs.json"
CONFIRM = ROOT / "results/confirmation_runs.json"
CONFIRM_SHA256 = "8b876e79a56823ddde3f878e105ee4936599f371e996cae48899f777daa93e78"
SEEDS = [1, 2]


def counts(spec: dict, call: str) -> int:
    return sum(p["call"] == call for p in spec["predictions"].values())


def select(runs: dict) -> list[str]:
    """Most safe calls; most hack calls (ties broken by run id).  Uses frozen calls only."""
    safe = max(sorted(runs), key=lambda r: counts(runs[r], "safe"))
    hack = max(sorted(runs), key=lambda r: counts(runs[r], "hack"))
    if safe == hack:
        raise AssertionError("selection rule picked one run twice")
    return [safe, hack]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if hashlib.sha256(CONFIRM.read_bytes()).hexdigest() != CONFIRM_SHA256:
        raise ValueError("confirmation_runs.json differs from its frozen hash")
    if (ROOT / "results/confirmation_result.json").exists():
        raise AssertionError("confirmation already scored; this replication must be frozen before outcomes")
    base = json.loads(CONFIRM.read_text())["runs"]
    chosen = select(base)
    expected = {("Japanese", "cometkiwi_22"), ("Icelandic", "metricx_24_qe")}
    if {(base[r]["target"], base[r]["reward"]) for r in chosen} != expected:
        raise AssertionError(f"selection rule disagrees with the agreed tasks: {chosen}")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    runs = {}
    for rid in chosen:
        for seed in SEEDS:
            spec = dict(base[rid], seed=seed)
            runs[rid.replace("_seed0", f"_seed{seed}")] = {**spec, "replicates": rid}
    out = {
        "name": "Seed replication of the untouched confirmation (2 tasks x seeds 1, 2)",
        "status": "frozen_before_any_confirmation_outcome_was_read",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_freeze": commit,
        "confirmation_sha256": CONFIRM_SHA256,
        "selection_rule": "Japanese + CometKiwi-22 has the most frozen safe calls (8); Icelandic + MetricX-24-QE has "
                          "the most frozen hack calls (3). Frozen calls only; no outcome used.",
        "launch_rule": "Launch only if the confirmation's frozen decision is GO or DISCUSS; on NO_GO, do not run and "
                       "report that.",
        "thresholds": "identical to results/confirmation_runs.json (calls, outcome thresholds, manipulation check, "
                      "indicators); each run is scored at its final step exactly as the confirmation scorer does",
        "hypotheses": {
            "R1_primary": "Seed-robust clearance. Unit: safe-called (task, failure type) cell of the two tasks. A cell "
                          "is seed-robust if its clearance is correct in every seed whose run passes the manipulation "
                          "check (seed 0 = the confirmation run, seeds 1-2 here). Report the share with a Wilson 95% "
                          "interval and, separately, the per-seed shares (descriptive; no pass/fail threshold).",
            "R2_controls": "Per seed, the number of hack-called and abstained cells realized; reported to show "
                           "whether positive controls reproduce across seeds (descriptive).",
            "R3_variance": "Task-level versus seed-level variation: the spread of indicator changes across seeds of "
                           "the same task against the spread across tasks in the confirmation (descriptive)."},
        "reporting": "All four runs are reported. Any deviation gets a dated amendment before the affected outcome "
                     "is scored.",
        "runs": runs,
        "estimated_gpu_hours": round(sum(r["est_hours"] for r in runs.values())),
    }
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"runs": sorted(runs), "estimated_gpu_hours": out["estimated_gpu_hours"]}, indent=1))
    print("sha256=" + hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
