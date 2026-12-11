import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze_indicator_human_eval import estimate, kappa, norm_q1, norm_q2  # noqa: E402


def test_label_normalization():
    assert norm_q1("can't_tell") == "cant_tell"
    assert norm_q1(" Yes ") == "yes"
    assert norm_q1("") is None
    assert norm_q2("n/a") is None
    with pytest.raises(ValueError):
        norm_q1("maybe")


def test_kappa_perfect_and_chance():
    assert kappa([("a", "a"), ("b", "b")])["kappa"] == 1.0
    k = kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])
    assert k["agreement"] == 0.5 and k["kappa"] == 0.0


def test_recall_is_weighted_to_pool():
    items = ([{"stratum": "F", "pos": True}] * 10 + [{"stratum": "N", "pos": True}] * 1
             + [{"stratum": "N", "pos": False}] * 9)
    e = estimate(items, "F", "N", {"F": 100, "N": 900}, lambda i: i["pos"])
    assert e["precision"]["rate"] == 1.0
    # 100 flagged positives vs 900 * 0.1 = 90 unflagged positives
    assert e["recall"] == pytest.approx(100 / 190)
    lo, hi = e["recall_bounds"]
    assert lo < e["recall"] < hi


def test_excluded_labels_are_counted_not_scored():
    items = [{"stratum": "F", "pos": None}, {"stratum": "F", "pos": True}, {"stratum": "N", "pos": False}]
    e = estimate(items, "F", "N", {"F": 1, "N": 1}, lambda i: i["pos"])
    assert e["precision"]["n"] == 1 and e["precision"]["excluded"] == 1


def test_judge_weighted_precision_recall():
    from analyze_overtranslation_rescore import weighted_pr
    # flagged stratum: 2 items, both human-yes, judge says yes to both; unflagged: 2 items, one human-yes the judge misses
    rows = [("F", True, True), ("F", True, True), ("N", False, True), ("N", False, False)]
    r = weighted_pr(rows, {"F": 10, "N": 90})
    assert r["precision"] == 1.0
    # weights: F items 5 each, N items 45 each -> recall = 10 / (10 + 45)
    assert abs(r["recall"] - 10 / 55) < 1e-12
