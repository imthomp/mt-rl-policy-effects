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
    re.compile(r"two confirmations"),                # the two named studies, Confirmation 1 and 2
    re.compile(r"two baselines that need no audit"), # named B1 and B2 in the same sentence
    re.compile(r"one or two short questions"),       # verbatim annotator instruction (Appendix app:guidelines)
)
STRUCTURAL_EXCEPTIONS = (
    # Model and hardware names are identifiers, not data claims.
    re.compile(r"\b(?:CometKiwi|MetricX|COMET|NLLB)-\d+(?:-[A-Za-z]+)?"),
    re.compile(r"\b(?:A|H|B)\d00\b"),
    re.compile(r"\b(?:Llama|Gemma)-\d+(?:\.\d+)?\b"),        # policy family names, e.g. Llama-3.1
    # TikZ colour mixes and lengths in style definitions are drawing layout.
    re.compile(r"\b(?:black|gray|white)!\d+"),
    re.compile(r"-?\d*\.?\d+(?:cm|pt)\b(?=[,}\]])"),
    # Study names (results/confirmation_runs.json, results/confirmation2_runs.json), not quantities.
    re.compile(r"\b[Cc]onfirmation(?: |~)[12]\b"),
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
    re.compile(r"central 95\\% of"),               # percentile band of a seeded random null
    # Table padding is a typographic dimension, not a data-derived claim.
    re.compile(r"\\setlength\{\\tabcolsep\}\{\d+(?:\.\d+)?pt\}"),
    # Slide layout (paper/class_slides): widths, spacing, aspect ratio, colour mix and frame titles are typography.
    re.compile(r"-?\d*\.?\d+\\(?:textwidth|linewidth|textheight)"),
    re.compile(r"\\\\\[-?\d*\.?\d+em\]"),
    re.compile(r"\\documentclass\[aspectratio=\d+,\d+pt\]\{beamer\}"),
    re.compile(r"\\newcommand\{\\(?:hl|source|bignum|card)\}\[\d\]\{.*\}"),
    re.compile(r"\bResult [12]:"),
    re.compile(r"\bLectures? \d+(?:--\d+)?"),        # course lecture numbers (citations)
    re.compile(r"\\fontsize\{\d+\}\{\d+\}"),
    re.compile(r"\bPhase [123]\b"),                  # names of the talk's three study phases
    re.compile(r"\\fixcard\{[^}]*\}\{[^}]*\}\{[\d.]+cm\}"),
    re.compile(r"\\renewcommand\{\\arraystretch\}\{[\d.]+\}"),
    re.compile(r"\\definecolor\{\w+\}\{HTML\}\{[0-9A-Fa-f]{6}\}"),
    re.compile(r"\\setlength\{\\itemsep\}\{[\d.]+em\}"),
    re.compile(r"\\newcommand\{\\card\}\[\d\]\{.*\}"),
    # Class report (paper/class_report): style-file name, course number, model and dataset identifiers.
    re.compile(r"\\usepackage\[preprint\]\{neurips_\d+\}"),
    re.compile(r"CS 401R"),
    re.compile(r"\bQwen\d+(?:\.\d+)?"),
    re.compile(r"\bWMT\d+\b"),
    # Math notation: subscript indices, the indicator 1, and an average's 1/N are symbols, not results.
    re.compile(r"_\{?[0-9][0-9,a-z]*\}?"),
    re.compile(r"\\mathbb\{1\}"),
    re.compile(r"\\frac\{1\}\{N\}"),
    re.compile(r"\\sum_\{n=1\}"),
)


def candidates(path: Path) -> list[str]:
    findings = []
    in_tikz = False
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = re.split(r"(?<!\\)%", raw_line, maxsplit=1)[0]  # an escaped \% is text, not a comment
        # TikZ drawing coordinates are layout, not data; node text inside a picture must still use macros,
        # so a picture line is checked only after its coordinates, sizes and option values are removed.
        if r"\begin{tikzpicture}" in line and not line.lstrip().startswith(r"\newcommand"):
            in_tikz = True
        if in_tikz:
            line = re.sub(r"\([^()]*\)|\[[^\]]*\]|-?\d*\.?\d+(?:cm|mm|pt|em|ex)\b", "", line)
        if r"\end{tikzpicture}" in raw_line or not in_tikz:
            in_tikz = False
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
