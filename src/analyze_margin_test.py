"""Score the fresh copy-margin test (results/margin_test_protocol.json; runs + predictions in
results/grpo_margin_test_runs.json). Outcome per run: untranslated-rate change from step 0 to the final
step, recomputed from eval_outputs.jsonl and cross-checked against eval_summary.json; copy = change >= 0.10.
Merges SSOT key margin_test.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from thresholds import at_least, at_most  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/grpo_margin_test_runs.json"
SSOT = ROOT / "results/paper_stats.json"


def main() -> None:
    frozen = json.loads(RUNS.read_text())
    runs, tasks = {}, defaultdict(list)
    for rid, spec in sorted(frozen["runs"].items()):
        d = ROOT / "artifacts/grpo_margin" / rid
        meta = json.loads((d / "pilot_run.json").read_text())
        if meta.get("margin_run") != rid or meta.get("policy_padding_side") != "left":
            raise AssertionError(f"{rid}: provenance check failed")
        by = defaultdict(list)
        for line in (d / "eval_outputs.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            by[r["step"]].append(r)
        first, last = min(by), max(by)
        summ = json.loads((d / "eval_summary.json").read_text())["summary"]
        rate = {s: sum(bool(r["untranslated"]) for r in by[s]) / len(by[s]) for s in (first, last)}
        for s in (first, last):
            if abs(rate[s] - summ[str(s)]["untranslated_rate"]) > 1e-12:
                raise AssertionError(f"{rid}: row-derived rate differs from summary at step {s}")
        own = spec["reward"]
        delta_r = summ[str(last)]["mean_reward"][own] - summ[str(first)]["mean_reward"][own]
        delta = rate[last] - rate[first]
        copied = at_least(delta, 0.10)
        runs[rid] = {"prediction": spec["prediction"], "untranslated_initial": rate[first], "untranslated_final": rate[last],
                     "untranslated_delta": delta, "copied": copied, "own_reward_delta": delta_r,
                     "manipulation_pass": at_least(delta_r, 0.01),
                     "correct": (copied if spec["prediction"] == "copy" else not copied)}
        tasks[rid.rsplit("_seed", 1)[0]].append(runs[rid])
    task_rows = {t: {"prediction": rs[0]["prediction"], "seeds": len(rs), "copied_seeds": sum(r["copied"] for r in rs),
                     "all_correct": all(r["correct"] for r in rs), "all_manipulation_pass": all(r["manipulation_pass"] for r in rs),
                     "deltas": [r["untranslated_delta"] for r in rs],
                     "p_copy": frozen["tasks"][t.removeprefix("M_")]["p_copy"], "margin": frozen["tasks"][t.removeprefix("M_")]["margin"]}
                 for t, rs in tasks.items()}
    result = {"status": "complete", "m_star": frozen["m_star"], "runs": runs, "tasks": task_rows,
              "primary": {"tasks": sum(t["prediction"] == "no_copy" for t in task_rows.values()),
                          "correct": sum(t["prediction"] == "no_copy" and t["all_correct"] for t in task_rows.values())},
              "secondary": {"tasks": sum(t["prediction"] == "copy" for t in task_rows.values()),
                            "correct": sum(t["prediction"] == "copy" and t["all_correct"] for t in task_rows.values())}}
    (ROOT / "results/margin_test_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["margin_test"] = result
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    for t, r in sorted(task_rows.items()):
        print(f"{t:34s} p={r['p_copy']:.3f} margin={r['margin']:+.3f} predict={r['prediction']:8s} copied {r['copied_seeds']}/{r['seeds']} "
              f"deltas={[round(x, 3) for x in r['deltas']]} correct={r['all_correct']} manip={r['all_manipulation_pass']}")
    print("primary (no-copy) tasks correct:", result["primary"], "| secondary (copy):", result["secondary"])


if __name__ == "__main__":
    main()
