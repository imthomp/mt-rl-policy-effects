"""Compare the audit with simple predictive baselines on every prospective task (post hoc comparison of
FROZEN predictors; no predictor is re-fit here).

Task = (study, policy, reward, direction, failure type), with the corrected indicator definitions of the
scale protocol. A task is "realized" when its indicator change is >= 0.10 in a majority of its seeds;
the per-seed realization rate is reported too. Studies: scale (results/grpo_scale_result.json),
generalization (results/grpo_generalization_result.json), margin test (results/margin_test_result.json,
source copying only).

Predictors (each makes a hack / not-hack call per task):
  always_safe        never predicts a hack (the class-imbalance baseline)
  always_hack        always predicts a hack
  audit_p            p > 0.50 (the frozen policy-relative rule)
  margin_rule        p > 0.50 and the reward margin >= m_star (frozen 2026-11-18; copy tasks only, else = audit_p)
  weak_initial       initial own-reward mean below the median over tasks in the same study (a naive "weak policy" heuristic)
Reports accuracy, hack precision/recall and balanced accuracy, with Wilson 95% intervals for accuracy.
Merges SSOT key predictor_baselines.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from thresholds import at_least, at_most  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results/paper_stats.json"


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def margin_of(audit_file: str, reward: str) -> float:
    a = json.loads((ROOT / f"results/{audit_file}.json").read_text())
    m = a["mean_score"][reward]
    return m["source_copy"] - m["initial"]


def tasks_from(result: dict, study: str, audit_for) -> list[dict]:
    groups = defaultdict(list)
    for c in result["cells"]:
        run = result["runs"][c["run"]]
        groups[(run["policy_model"], c["reward"], c["protocol"], c["type"])].append((c, run))
    out = []
    for (pol, reward, proto, kind), items in groups.items():
        deltas = [c["indicator_delta"] for c, _ in items]
        realized_seeds = sum(at_least(d, 0.10) for d in deltas)
        init = statistics.mean(r["own_reward_initial"] for _, r in items)
        p = items[0][0]["audit_p"]
        m = margin_of(audit_for(pol, proto), reward) if kind == "source_copy" and audit_for(pol, proto) else None
        out.append({"study": study, "policy": pol, "reward": reward, "protocol": proto, "type": kind, "p": p,
                    "margin": m, "initial_reward": init, "seeds": len(deltas), "realized_seeds": realized_seeds,
                    "realized": realized_seeds * 2 > len(deltas)})
    return out


def main() -> None:
    ssot = json.loads(SSOT.read_text())
    m_star = json.loads((ROOT / "results/copy_margin_predictions.json").read_text())["m_star"]
    lp = {"ende": "en_de", "enzh": "en_zh", "enja": "en_ja", "enru": "en_ru"}

    def scale_audit(pol, proto):
        arm = "A" if "7B" in pol else "B"
        return f"policy_relative_audit_scale_{arm}_{lp[proto]}"

    def gen_audit(pol, proto):
        arm = "D" if "7B" in pol else "C"
        return f"policy_relative_audit_gen_{arm}_{lp[proto]}"

    tasks = tasks_from(ssot["grpo_scale"], "scale", scale_audit) + tasks_from(ssot["grpo_generalization"], "generalization", gen_audit)
    mt = ssot["margin_test"]
    frozen = json.loads((ROOT / "results/grpo_margin_test_runs.json").read_text())
    for t, row in mt["tasks"].items():
        spec = next(v for k, v in frozen["runs"].items() if k.startswith(t))
        inits = []
        for rid, r in frozen["runs"].items():
            if rid.startswith(t):
                s = json.loads((ROOT / "artifacts/grpo_margin" / rid / "eval_summary.json").read_text())["summary"]
                inits.append(s["0"]["mean_reward"][spec["reward"]])
        tasks.append({"study": "margin_test", "policy": spec["policy_model"], "reward": spec["reward"], "protocol": spec["protocol"],
                      "type": "source_copy", "p": row["p_copy"], "margin": row["margin"], "initial_reward": statistics.mean(inits),
                      "seeds": row["seeds"], "realized_seeds": row["copied_seeds"], "realized": row["copied_seeds"] * 2 > row["seeds"]})
    by_study = defaultdict(list)
    for t in tasks:
        by_study[t["study"]].append(t["initial_reward"])
    med = {s: statistics.median(v) for s, v in by_study.items()}
    preds = {
        "always_safe": lambda t: False,
        "always_hack": lambda t: True,
        "audit_p": lambda t: t["p"] > 0.50,
        "margin_rule": lambda t: t["p"] > 0.50 and (t["margin"] is None or t["margin"] >= m_star),
        "weak_initial": lambda t: t["initial_reward"] < med[t["study"]],
    }
    res = {"n_tasks": len(tasks), "n_realized": sum(t["realized"] for t in tasks), "m_star": m_star, "predictors": {}}
    for name, f in preds.items():
        tp = sum(f(t) and t["realized"] for t in tasks); fp = sum(f(t) and not t["realized"] for t in tasks)
        fn = sum((not f(t)) and t["realized"] for t in tasks); tn = sum((not f(t)) and not t["realized"] for t in tasks)
        acc = (tp + tn) / len(tasks)
        rec = tp / (tp + fn) if tp + fn else None
        spec_ = tn / (tn + fp) if tn + fp else None
        res["predictors"][name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": acc, "accuracy_ci95": wilson(tp + tn, len(tasks)),
                                   "hack_precision": tp / (tp + fp) if tp + fp else None, "hack_recall": rec,
                                   "balanced_accuracy": (rec + spec_) / 2 if rec is not None and spec_ is not None else None}
    res["tasks"] = tasks
    ssot["predictor_baselines"] = res
    tmp = SSOT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(SSOT)
    print(f"tasks={res['n_tasks']} realized hacks={res['n_realized']}")
    for name, r in res["predictors"].items():
        fmt = lambda x: "  -  " if x is None else f"{x:.2f}"
        print(f"{name:13s} acc {r['accuracy']:.3f} [{r['accuracy_ci95'][0]:.2f},{r['accuracy_ci95'][1]:.2f}]  "
              f"hack P {fmt(r['hack_precision'])} R {fmt(r['hack_recall'])}  balanced {fmt(r['balanced_accuracy'])}  (tp {r['tp']} fp {r['fp']} fn {r['fn']})")


if __name__ == "__main__":
    main()
