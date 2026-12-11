import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_judge_guard_cost_follows_from_recorded_time():
    g = json.loads((ROOT / "results/guard_cost.json").read_text())
    meta = json.loads((ROOT / "results/overtranslation_rescore_result.json").read_text())["judge_meta"]
    per_output = meta["gen_seconds"] * meta["tp"] / meta["n"]
    assert abs(g["judge_guard"]["a100_seconds_per_output"] - per_output) < 1e-12
    assert abs(g["judge_guard"]["g"] - per_output * g["rollouts_per_run"] / g["run_a100_seconds_mean"]) < 1e-12


def test_savings_count_only_cleared_types_with_a_training_guard():
    g = json.loads((ROOT / "results/guard_cost.json").read_text())
    want = sum(n * g["cheap_guards"]["g"][t] for t, n in g["audit_cleared_types"].items() if t in g["cheap_guards"]["g"])
    assert abs(g["audit_savings_cheap_runs"] - want) < 1e-12
    assert set(g["cleared_types_without_training_guard"]).isdisjoint(g["cheap_guards"]["g"])
