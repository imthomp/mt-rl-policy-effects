"""Export the \\note{} blocks in paper/class_slides/main.tex to speaker_notes.md, expanding the generated macros.

Numbers come from the same generated .tex macro files the slides use; nothing is typed by hand here.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "paper/class_slides"
MACRO_FILES = [ROOT / "paper/grpo_audit_acl/generated_stats.tex", ROOT / "paper/class_report/generated_class.tex",
               SLIDES / "generated_slides.tex", SLIDES / "generated_bandit.tex"]


def macros() -> dict[str, str]:
    out = {}
    for f in MACRO_FILES:
        for name, val in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", f.read_text(), re.M):
            out[name] = val
    return out


def pct(m: re.Match, mac: dict) -> str:
    return f"{round(100 * float(mac[m.group(1)]))}%"


def clean(text: str, mac: dict) -> str:
    text = re.sub(r"\\pctval\{\\(\w+)\}", lambda m: pct(m, mac), text)
    text = re.sub(r"\\pctfrac\{\\(\w+)\}\{\\(\w+)\}",
                  lambda m: f"{round(100 * float(mac[m.group(1)]) / float(mac[m.group(2)]))}%", text)
    for _ in range(3):  # macros may expand to other macros
        text = re.sub(r"\\(\w+)\{\}", lambda m: mac.get(m.group(1), m.group(0)), text)
        text = re.sub(r"\\(\w+)(?![A-Za-z])", lambda m: mac.get(m.group(1), m.group(0)), text)
    text = text.replace("``", "\u201c").replace("''", "\u201d").replace("--", "\u2013").replace("\\%", "%")
    text = re.sub(r"\\(?:begin|end)\{itemize\}", "", text)
    text = re.sub(r"\s*\\item\s+", "\n- ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def group(text: str, start: int) -> tuple[str, int]:
    """Return the contents of the balanced {...} group opening at text[start] and the index after it."""
    if text[start] != "{":
        raise ValueError(f"expected '{{' at {start}")
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{" and text[j - 1] != "\\":
            depth += 1
        elif text[j] == "}" and text[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:j], j + 1
    raise ValueError("unbalanced braces")


def main() -> None:
    mac = macros()
    src = (SLIDES / "main.tex").read_text()
    src = src[src.index("\\begin{document}"):]
    lines = ["# Speaker notes: When a Translator Learns to Fool Its Grader", "",
             "Generated from the \\note{} blocks in main.tex by scripts/export_speaker_notes.py. "
             "Edits made here are overwritten on rebuild, so change main.tex instead.", ""]
    starts = [m for m in re.finditer(r"\\begin\{frame\}|\\phaseslide(?=\{)", src)]
    for n, m in enumerate(starts, 1):
        end = starts[n].start() if n < len(starts) else len(src)
        seg = src[m.start():end]
        if seg.startswith("\\phaseslide"):
            name, k = group(seg, len("\\phaseslide"))
            question, _ = group(seg, k)
            title = f"{name}: {question} (divider slide)"
        else:
            k = len("\\begin{frame}")
            title = group(seg, k)[0] if seg[k] == "{" else "Title slide"
        at = seg.find("\\note{")
        note = clean(group(seg, at + len("\\note"))[0], mac) if at >= 0 else "(no notes)"
        lines += [f"## {n}. {clean(title, mac)}", "", note, ""]
    (SLIDES / "speaker_notes.md").write_text("\n".join(lines))
    print(f"wrote {len(starts)} slides to {SLIDES / 'speaker_notes.md'}")


if __name__ == "__main__":
    main()
