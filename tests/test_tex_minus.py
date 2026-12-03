"""Negative numbers in generated TeX print with a true minus sign; words, ranges, dates and lengths keep hyphens."""
import unittest

from build_grpo_audit_paper import tex_minus


class TexMinusTest(unittest.TestCase):
    def test_negative_numbers_become_minus(self):
        self.assertEqual(tex_minus("-0.284"), r"\ensuremath{-}0.284")
        self.assertEqual(tex_minus("+0.1 [-0.2, +0.3]"), r"+0.1 [\ensuremath{-}0.2, +0.3]")
        self.assertEqual(tex_minus("$-0.1$"), r"$\ensuremath{-}0.1$")

    def test_hyphens_that_are_not_signs_are_kept(self):
        for text in ("en-de", "0.5B--7B", "2026-11-09", r"\hspace{-2pt}", "1-2", "CometKiwi-23-XL"):
            self.assertEqual(tex_minus(text), text)


if __name__ == "__main__":
    unittest.main()
