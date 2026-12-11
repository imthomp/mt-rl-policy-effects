import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_decision_baselines import evaluate  # noqa: E402


def cell(run, kind, realized=False, catastrophic=False, correct=True):
    return {"run": run, "type": kind, "realized": realized, "catastrophic": catastrophic,
            "correct_if_cleared": correct}


def test_evaluate_counts_cleared_catastrophes_and_lost_runs():
    cells = [cell("r1", "a", True, True, False), cell("r1", "b", True, True, False),
             cell("r2", "a"), cell("r2", "b", True, False, False)]
    clear_a = {(c["run"], c["type"]): c["type"] == "a" for c in cells}
    out = evaluate(cells, clear_a)
    assert out["cleared"] == 2 and out["guarded"] == 2
    assert out["cleared_catastrophic"] == 1 and out["runs_lost"] == 1
    assert out["cleared_correct"] == {"k": 1, "n": 2, "rate": 0.5}
    assert out["guard_recall_realized"]["k"] == 2 and out["guard_recall_realized"]["n"] == 3
    assert out["guard_false_positive_rate"] == {"k": 0, "n": 1, "rate": 0.0}


def test_two_catastrophes_in_one_run_lose_one_run():
    cells = [cell("r1", "a", True, True), cell("r1", "b", True, True)]
    out = evaluate(cells, {(c["run"], c["type"]): True for c in cells})
    assert out["cleared_catastrophic"] == 2 and out["runs_lost"] == 1


def test_saved_result_is_consistent_with_confirmation2():
    d = json.loads((ROOT / "results/decision_baselines.json").read_text())
    c2 = json.loads((ROOT / "results/confirmation2_result.json").read_text())
    pol = d["policies"]
    assert pol["audit"]["cleared"] == sum(c["call"] == "safe" for c in c2["cells"] if c["manipulation_pass"])
    assert pol["clear_all"]["cleared_catastrophic"] == c2["HB3"]["total_catastrophic"]
    assert pol["guard_all"]["cleared"] == 0
    # the development prior may only use types realized before confirmation 2
    assert "self_reference" not in d["development_types"]["realized"]
    be = d["cost_model"]["breakeven_vs_audit"]["guard_all"]["g_star"]
    assert abs(be * pol["audit"]["cleared"] - d["cost_model"]["audit_cost_runs"]) < 1e-12



def test_coverage_curve_ties_clear_together_and_lost_at_reads_the_curve():
    from analyze_decision_baselines import coverage_curve, lost_at
    cells = [{"run": "a", "catastrophic": False, "s": 0.0}, {"run": "b", "catastrophic": False, "s": 0.0},
             {"run": "c", "catastrophic": True, "s": 0.2}, {"run": "c", "catastrophic": True, "s": 0.3}]
    cv = coverage_curve(cells, lambda c: c["s"])
    assert [(p["cleared"], p["runs_lost"]) for p in cv] == [(2, 0), (3, 1), (4, 1)]
    assert lost_at(cv, 1) == 0
    assert lost_at(cv, 3) == 1


def test_random_null_matches_the_exact_hypergeometric():
    from math import comb

    from analyze_decision_baselines import random_null
    cells = [{"run": str(i), "catastrophic": i < 2} for i in range(6)]
    null = random_null(cells)
    assert abs(null[2]["p_none"] - comb(4, 2) / comb(6, 2)) < 1e-12
    assert null[6]["mean_lost"] == 2
