"""Flag numeric literals and spelled-out number words in hand-authored LaTeX sources."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


NUMBER = re.compile(r"(?<![A-Za-z\\])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
NUMBER_WORD = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|hundred|thousand|million|"
    r"twice|thrice|dozen)\b", re.IGNORECASE)
# Reviewed number-word exceptions: each is structural (a name, or a count of items listed in the
# same sentence), not a claim about data.  Add an entry only with its reason.
WORD_EXCEPTIONS = (
    re.compile(r"three-band"),                       # the rule's name: hack / abstain / safe bands
    re.compile(r"two reference-based automatic"),    # the two metrics are named in the same sentence
    re.compile(r"two candidate explanations"),       # enumerated as "The first" / "The second"
    re.compile(r"the two halves"),                   # definition of the self-reference indicator
)
STRUCTURAL_EXCEPTIONS = (
    # Model and hardware names are identifiers, not data claims.
    re.compile(r"\b(?:CometKiwi|MetricX|COMET|NLLB)-\d+(?:-[A-Za-z]+)?"),
    re.compile(r"\b(?:A|H|B)\d00\b"),
    # Column widths in tabular specs are layout, not data.
    re.compile(r"p\{\d+(?:\.\d+)?cm\}"),
    re.compile(r"\\documentclass\[11pt\]"),
    re.compile(r"\\usepackage\[utf8\]\{inputenc\}"),
    # Page geometry and spacing are document layout, not empirical claims.
    re.compile(r"\\usepackage\[margin=[^]]+\]\{geometry\}"),
    re.compile(r"\\setlength\{\\(?:parindent|parskip)\}\{[^}]+\}"),
    re.compile(r"\\setlist\[itemize\]\{[^}]+\}"),
    re.compile(r"\\vspace\{[^}]+\}"),
    # LaTeX's [1] here declares the number of command arguments.
    re.compile(r"\\newcommand\{\\field\}\[1\]\{.*\}"),
    re.compile(r"\\newcommand\{\\purpose\}\[1\]\{.*\}"),
    re.compile(r"\\cite[a-zA-Z*]*\{[^}]+\}"),
    # Mathematical zero vector in an analytic identity, not an empirical quantity.
    re.compile(r"\\mathbf\{0\}"),
    # LaTeX table column span, a structural layout argument.
    re.compile(r"\\multicolumn\{\d+\}"),
    re.compile(r"\\cmidrule(?:\([lr]+\))?\{\d+-\d+\}"),
    # The confidence level fixed by the frozen analysis plans, a convention rather than a result.
    re.compile(r"\[95\\% CI\]"),
    re.compile(r"Wilson 95\\%"),
    # Table padding is a typographic dimension, not a data-derived claim.
    re.compile(r"\\setlength\{\\tabcolsep\}\{\d+(?:\.\d+)?pt\}"),
)


def candidates(path: Path) -> list[str]:
    findings = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = re.split(r"(?<!\\)%", raw_line, maxsplit=1)[0]  # an escaped \% is text, not a comment
        stripped = line
        for pattern in STRUCTURAL_EXCEPTIONS:
            stripped = pattern.sub("", stripped)
        for match in NUMBER.finditer(stripped):
            findings.append(f"{path}:{line_number}: {match.group(0)}: {raw_line.strip()}")
        words = stripped
        for pattern in WORD_EXCEPTIONS:
            words = pattern.sub("", words)
        for match in NUMBER_WORD.finditer(words):
            findings.append(f"{path}:{line_number}: word '{match.group(0)}': {raw_line.strip()}")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    findings = [finding for path in args.paths for finding in candidates(path)]
    if findings:
        raise SystemExit("Candidate hardcoded numeric literals or number words:\n" + "\n".join(findings))
    print("No candidate hardcoded numeric literals or number words in hand-authored TeX.")


if __name__ == "__main__":
    main()
