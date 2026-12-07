"""Cost of the policy-relative audit versus the RL it clears (exploratory; no outcome enters except where stated).

Two stages:
  --collect  parse the Slurm logs (artifacts/logs) for the job IDs of the audits and RL runs the studies used,
             query sacct for state, elapsed seconds and GPU type, and parse the two
             2-step smoke logs that measured H100 vs A100 speed on the same run.  Writes
             artifacts/cost/sacct_snapshot.json (committed, because sacct records age out).
  (default)  compute from the snapshot plus frozen call files; merge SSOT key cost_analysis and write
             results/cost_analysis.json.

Units: GPU-hours = elapsed hours x 1 GPU (every job here used one GPU).  The audits ran on A100s; the confirmation
runs ran on H100s, so RL cost is also reported in A100-equivalent hours with the measured H100/A100 speed ratio.
An audit job scores all 8 rewards for one (policy, direction), so its cost is an upper bound for the 2-3 rewards a
grid uses.

Decision policy made explicit (the operational reading of the three bands):
  safe    -> omit failure-specific testing, guards and monitoring for that failure type;
  abstain -> investigate (guard, monitor or test);
  hack    -> mitigate (guard) or stress-test.
"Checks avoided" = safe cells.  An RL stress run tests all ten types of a task at once, so it is avoided only when
every type of the task is safe; that count is reported too. Repeated seeds count as one task for unique decision
counts. Clearance error comes from scored studies only. Confirmation 2 includes both the full and revised probes.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"
LOGS = ROOT / "artifacts/logs"
SNAPSHOT = ROOT / "artifacts/cost/sacct_snapshot.json"
AUDIT_ARRAYS = ["15707394", "15708687", "15708740"]  # RL_audit_ext and RL_audit_lowres arrays (results/audit_extended)
CONFIRM2_AUDIT_ARRAY = "16145335"
WASTED = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}
SPEED_SMOKES = {"A100": "RL_confirm_16069524_4294967294.out", "H100": "RL_confirm_16069648_4294967294.out"}
GROUPS = {"stress": ("RL_stress_", ROOT / "results/stress_runs.json", "results/stress_result.json"),
          "confirmation": ("RL_confirm_", ROOT / "results/confirmation_runs.json", "results/confirmation_result.json"),
          "confirmation2": ("RL_confirm2_", ROOT / "results/confirmation2_runs.json", "results/confirmation2_result.json")}


def log_jobid(path: Path) -> str | None:
    m = re.search(r"_(\d+)_(\d+)\.out$", path.name)
    if not m or m.group(2) == "4294967294":  # non-array (smoke) jobs
        return None
    return f"{m.group(1)}_{m.group(2)}"


def sacct(jobids: list[str]) -> dict[str, dict]:
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-o", "JobID,State,ElapsedRaw,AllocTRES", "-j", ",".join(jobids)],
                         capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        jid, state, elapsed, tres = line.split("|")
        gpu = re.search(r"gres/gpu:(\w+)=", tres)
        rows[jid] = {"state": state.split()[0], "elapsed_s": int(elapsed or 0), "gpu": gpu.group(1) if gpu else None}
    return rows


def smoke_sec_per_step(path: Path) -> float:
    rates = re.findall(r"2/2 \[[0-9:]+<[^,]*, ([0-9.]+)s/it\]", path.read_text(errors="replace"))
    return float(rates[-1])


def collect() -> None:
    jobs = {}
    for f in sorted(LOGS.glob("RL_audit_*.out")):
        jid = log_jobid(f)
        if not jid or jid.split("_")[0] not in (*AUDIT_ARRAYS, CONFIRM2_AUDIT_ARRAY):
            continue
        m = re.search(r"policy=(\S+) target=(\S+)", f.read_text(errors="replace")[:5000])
        if not m:
            continue
        component = "full"
        if jid.split("_")[0] == CONFIRM2_AUDIT_ARRAY:
            kind = re.match(r"kind=(full|elab) ", m.string)
            if not kind or m.group(1) != "mistralai/Mistral-7B-Instruct-v0.3":
                continue
            component = kind.group(1)
        jobs[jid] = {"kind": "audit", "policy": m.group(1), "target": m.group(2), "component": component}
    for group, (prefix, _, _) in GROUPS.items():
        for f in sorted(LOGS.glob(f"{prefix}*.out")):
            jid = log_jobid(f)
            m = re.search(r"run=(\S+)", f.read_text(errors="replace")[:5000])
            if jid and m:
                jobs[jid] = {"kind": "rl", "group": group, "run": m.group(1)}
    acct = sacct(sorted(jobs))
    for jid, j in jobs.items():
        j.update(acct.get(jid, {"state": "UNKNOWN", "elapsed_s": 0, "gpu": None}))
    speed = {gpu: smoke_sec_per_step(LOGS / name) for gpu, name in SPEED_SMOKES.items()}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps({"jobs": jobs, "smoke_sec_per_step": speed}, indent=2, sort_keys=True) + "\n")
    print(f"{len(jobs)} jobs; speed {speed}")


def analyze() -> None:
    snap = json.loads(SNAPSHOT.read_text())
    jobs, speed = snap["jobs"], snap["smoke_sec_per_step"]
    h100_to_a100 = speed["A100"] / speed["H100"]
    audit_h = {}  # (policy short, target, component) -> GPU-h of the last completed job
    for jid, j in sorted(jobs.items()):
        if j["kind"] == "audit" and j["state"] == "COMPLETED":
            audit_h[(j["policy"].split("/")[-1], j["target"], j.get("component", "full"))] = j["elapsed_s"] / 3600
    full_audit_hours = [h for (policy, _, component), h in audit_h.items()
                        if component == "full" and policy != "Mistral-7B-Instruct-v0.3"]
    out = {"status": "exploratory cost accounting from Slurm records (artifacts/cost/sacct_snapshot.json)",
           "h100_speedup_over_a100": h100_to_a100,
           "audit_hours_per_policy_direction": {"n": len(full_audit_hours), "min": min(full_audit_hours),
                                                "max": max(full_audit_hours),
                                                "mean": sum(full_audit_hours) / len(full_audit_hours)}}
    for group, (_, frozen_path, result_path) in GROUPS.items():
        frozen = json.loads(frozen_path.read_text())["runs"]
        done = {}
        overhead_h = 0.0
        for j in jobs.values():
            if j["kind"] != "rl" or j["group"] != group or j["run"] not in frozen:
                continue
            h = j["elapsed_s"] / 3600
            a100_h = h * (h100_to_a100 if j["gpu"] == "h100" else 1.0)
            if j["state"] == "COMPLETED":
                done[j["run"]] = {"hours": h, "gpu": j["gpu"], "a100_equiv_hours": a100_h}
            elif j["state"] in WASTED:  # running or pending jobs are neither done nor wasted
                overhead_h += a100_h
        pairs = {(spec["policy_model"].split("/")[-1], spec["target"]) for spec in frozen.values()}
        components = ("full", "elab") if group == "confirmation2" else ("full",)
        required_audits = {(*pair, component) for pair in pairs for component in components}
        missing_audits = sorted(required_audits - audit_h.keys())
        audits = sum(audit_h[key] for key in sorted(required_audits & audit_h.keys()))
        rl_a100 = sum(r["a100_equiv_hours"] for r in done.values())
        comparable_cost = not missing_audits and len(done) == len(frozen) and rl_a100 > 0
        cells = [(rid, k, v["call"]) for rid, spec in frozen.items() for k, v in spec["predictions"].items()]
        safe = sum(c == "safe" for _, _, c in cells)
        all_safe_tasks = sum(all(v["call"] == "safe" for v in spec["predictions"].values()) for spec in frozen.values())
        task_calls = {}
        for spec in frozen.values():
            task = (spec["policy_model"], spec["target"], spec["reward"])
            calls = {kind: value["call"] for kind, value in spec["predictions"].items()}
            if task_calls.setdefault(task, calls) != calls:
                raise ValueError(f"Frozen audit calls disagree across seeds for {task}")
        g = {"runs_frozen": len(frozen), "runs_completed": len(done),
             "rl_a100_equiv_hours_completed": rl_a100,
             "rl_hours_completed_raw": sum(r["hours"] for r in done.values()),
             "rl_gpu_types": sorted({r["gpu"] for r in done.values()}),
             "rl_a100_equiv_hours_per_run": {"min": min(r["a100_equiv_hours"] for r in done.values()),
                                             "max": max(r["a100_equiv_hours"] for r in done.values()),
                                             "mean": rl_a100 / len(done)} if done else None,
             "failed_or_cancelled_attempt_a100_equiv_hours": overhead_h,
             "audit_jobs": len(required_audits) - len(missing_audits), "audit_missing": missing_audits,
             "audit_hours_total": audits,
             "audit_share_of_rl_cost": audits / rl_a100 if comparable_cost else None,
             "rl_cost_multiple_of_audit": rl_a100 / audits if comparable_cost and audits else None,
             "cells": len(cells), "safe_cells_checks_avoided": safe, "coverage": safe / len(cells),
             "tasks": len(task_calls), "tasks_all_types_safe_rl_runs_avoided": all_safe_tasks,
             "unique_task_type_checks_avoided": sum(call == "safe" for calls in task_calls.values()
                                                    for call in calls.values()),
             "unique_tasks_all_types_safe": sum(all(call == "safe" for call in calls.values())
                                               for calls in task_calls.values())}
        res = ROOT / result_path
        if res.exists():
            r = json.loads(res.read_text())
            primary = r.get("S1") or r.get("C1") or r["S"]
            g["clearance_error"] = {"wrong": primary["n"] - primary["k"], "cleared": primary["n"],
                                    "rate": 1 - primary["rate"] if primary["rate"] is not None else None}
        out[group] = g
    (ROOT / "results/cost_analysis.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["cost_analysis"] = out
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    if ap.parse_args().collect:
        collect()
    analyze()


if __name__ == "__main__":
    main()
