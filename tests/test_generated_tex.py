"""Generated TeX never contains a double-escaped macro (\\\\Name), which LaTeX prints as a line break plus the
literal name. Found twice in generated_chronology.tex (TypesAdded, TypesEarly) by reportkit and the review panel."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOUBLE = re.compile(r"\\\\[A-Za-z]")


class GeneratedTexTest(unittest.TestCase):
    def test_no_double_escaped_macros(self):
        files = sorted(ROOT.glob("paper/*/generated*.tex"))
        self.assertTrue(files)
        for f in files:
            for n, line in enumerate(f.read_text().splitlines(), 1):
                self.assertIsNone(DOUBLE.search(line), f"{f.relative_to(ROOT)}:{n}: {line}")


if __name__ == "__main__":
    unittest.main()
