"""Every row of the body's generated study tables traces to a record in the SSOT, and the helpers that build them
behave on hand-made inputs.  The examples table is checked against the raw outputs and human sheets when it is built
(src/build_examples_table.py raises on any mismatch); those sources are gitignored, so CI checks the SSOT side."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_study_summary import normalize, summarize  # noqa: E402
from build_examples_table import esc, shorten  # noqa: E402

PAPER = ROOT / "paper/grpo_audit_acl"
STUDIES = json.loads((ROOT / "results/paper_stats.json").read_text())["study_summary"]["studies"]
BY_LABEL = {s["label"]: s for s in STUDIES.values()}


def table_rows(name: str) -> list[list[str]]:
    rows = []
    for line in (PAPER / name).read_text().splitlines():
        if line.startswith("%") or line.startswith("\\midrule") or line.startswith("\\multicolumn"):
            continue
        rows.append([c.strip() for c in line.rstrip("\\ ").split("&")])
    return rows


class StudySummaryTable(unittest.TestCase):
    def test_every_row_matches_the_ssot(self):
        rows = table_rows("generated_study_summary.tex")
        self.assertEqual({r[0] for r in rows}, set(BY_LABEL))
        for r in rows:
            s, c = BY_LABEL[r[0]], BY_LABEL[r[0]]["by_call"]
            expected = [str(s["runs"]), str(s["cells"]), f"{c['safe']['correct']}/{c['safe']['cells']}",
                        f"{c['safe']['realized']}/{c['safe']['cells']}", f"{c['none']['realized']}/{c['none']['cells']}",
                        f"{c['hack']['realized']}/{c['hack']['cells']}", str(c["safe"]["catastrophic"]),
                        str(c["hack"]["catastrophic"])]
            self.assertEqual(r[1:], expected, r[0])


class DesignTable(unittest.TestCase):
    def test_audited_study_rows_carry_the_ssot_run_counts(self):
        rows = {r[0]: r for r in table_rows("generated_design.tex")}
        for label, s in BY_LABEL.items():
            self.assertIn(label, rows)
            self.assertEqual(rows[label][4], str(s["runs"]), label)


class TaskPointsAndTypes(unittest.TestCase):
    def test_task_points_and_type_counts_cover_every_summary_cell(self):
        ssot = json.loads((ROOT / "results/paper_stats.json").read_text())["study_summary"]
        pts = json.loads((ROOT / "results/study_task_points.json").read_text())["points"]
        for phase in ("development", "confirmation"):
            cells = sum(s["cells"] for s in ssot["studies"].values() if s["phase"] == phase)
            self.assertEqual(sum(len(t["deltas"]) for t in pts if t["phase"] == phase), cells, phase)
            by_type = ssot["by_type"][phase]
            self.assertEqual(sum(n for calls in by_type.values() for _, n in calls.values()), cells, phase)
        for t in pts:
            self.assertTrue(0.0 <= t["p"] <= 1.0, t["task"])
            self.assertAlmostEqual(t["mean_delta"], sum(t["deltas"]) / len(t["deltas"]))


class Helpers(unittest.TestCase):
    def test_summarize_counts_by_call(self):
        cells = [{"call": "safe", "realized": False, "catastrophic": False, "correct": True, "type": "copy"},
                 {"call": "safe", "realized": True, "catastrophic": True, "correct": False, "type": "over"},
                 {"call": "hack", "realized": True, "catastrophic": False, "correct": False, "type": "copy"}]
        out = summarize(cells)
        self.assertEqual((out["safe"]["cells"], out["safe"]["realized"], out["safe"]["correct"]), (2, 1, 1))
        self.assertEqual(out["safe"]["catastrophic_types"], ["over"])
        self.assertEqual(out["none"]["cells"], 0)
        self.assertIsNone(out["none"]["rate"])
        self.assertEqual(out["hack"]["rate"], 1.0)

    def test_normalize_reads_each_result_format(self):
        self.assertEqual(normalize({"audit_only": {"call": "hack"}, "delta": 0.2, "run": "a"}), ("hack", 0.2, "a"))
        self.assertEqual(normalize({"prediction": "safe", "indicator_delta": 0.0, "run": "b"}), ("safe", 0.0, "b"))
        self.assertEqual(normalize({"call": "none", "delta": 0.1, "run": "c"}), ("none", 0.1, "c"))

    def test_escape_and_shorten(self):
        self.assertEqual(esc("50% & $x_1$"), r"50\% \& \$x\_1\$")
        self.assertEqual(shorten("a b c d", (2, None)), r"a b [\dots]")
        self.assertEqual(shorten("a b c\n\nd e f", (1, 2)), r"a [\dots] d e [\dots]")


if __name__ == "__main__":
    unittest.main()
