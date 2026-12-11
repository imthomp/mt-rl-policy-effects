"""Build the anonymized code-and-data supplement for ARR review: dist/supplement_anonymous.zip.

Starts from tracked files only (git ls-files), keeps what a reviewer needs to inspect or rerun the analyses,
drops material that identifies the authors or is unrelated to this paper, redacts identifying strings in what
remains, and refuses to finish if any identifying string survives.  Redaction changes some hash-pinned frozen
files; the generated README lists them.
"""
from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"
KEEP_PREFIXES = ("src/", "tests/", "scripts/", "results/", "figures/", "paper/grpo_audit_acl/",
                 "docs/INDICATOR_HUMAN_EVAL_GUIDE.md", "requirements-rl.txt", "requirements-data.txt",
                 "artifacts/overtranslation_rescore/", "pyproject.toml", "LICENSE")
DROP = (re.compile(r"^scripts/slurm/"), re.compile(r"^scripts/build_class_copy\.py$"),
        re.compile(r"^scripts/build_anonymous_supplement\.py$"),
        re.compile(r"^paper/grpo_audit_acl/responsible_nlp_checklist\.md$"),
        re.compile(r"^paper/grpo_audit_acl/main\.pdf$"))
# (pattern, replacement); order matters (longest first).  The cited AmanaMT paper keeps its author line in
# references.bib, as in the submitted PDF (third-person self-citation).
REDACT = [
    (re.compile(r"/nobackup/autodelete/usr/it238"), "$SCRATCH"),
    (re.compile(r"/home/it238"), "$HOME"),
    (re.compile(r"\bit238\b"), "anon"),
    (re.compile(r"isaacmthomp(@gmail\.com)?"), "anonymous"),
    (re.compile(r"\bimthomp\b"), "anonymous"),
    (re.compile(r"Isaac M\. Thompson|Isaac Thompson"), "Anonymous Author"),
    (re.compile(r"Eric K\. Ringger|Eric Ringger|Dr\. Ringger|Ringger"), "Anonymous Advisor"),
    (re.compile(r"Dr\. Killian|Killian"), "Anonymous"),
    (re.compile(r"Brigham Young University"), "Anonymous University"),
    (re.compile(r"\bBYU\b"), "ANON"),
    (re.compile(r"\bORC\b"), "cluster"),  # the institution's research-computing office
    (re.compile(r"\bIsaac\b(?! Caswell)"), "Anonymous"),
]
CHECK = re.compile(r"it238|imthomp|isaacmthomp|Ringger|Killian|Brigham|\bBYU\b|\bORC\b|\bIsaac\b(?! Caswell)"
                   r"|Thompson(?!-2026-amanamt)", re.I)
BIB_ALLOWED = re.compile(r"Thompson, Isaac M\.|Isaac M\. Thompson|thompson-2026-amanamt|Thompson")


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return [f for f in out.splitlines() if f.startswith(KEEP_PREFIXES) and not any(d.search(f) for d in DROP)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    files, changed, leftovers = tracked(), [], []
    target = OUT / "supplement_anonymous.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            data = (ROOT / f).read_bytes()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                z.writestr(f, data)
                continue
            new = text
            is_bib = f.endswith("references.bib")
            for pat, rep in REDACT:
                if is_bib and pat.pattern.startswith("Isaac M"):
                    continue  # keep the cited author line of the self-citation
                new = pat.sub(rep, new)
            for m in CHECK.finditer(new):
                line = new[max(0, new.rfind("\n", 0, m.start())):new.find("\n", m.end())]
                if is_bib and BIB_ALLOWED.search(line):
                    continue
                leftovers.append(f"{f}: {line.strip()[:120]}")
            if new != text:
                changed.append(f)
            z.writestr(f, new)
        z.writestr("README_SUPPLEMENT.md", readme(len(files), changed))
    if leftovers:
        target.unlink()
        raise SystemExit("identifying strings remain:\n" + "\n".join(leftovers[:40]))
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {len(files)} files, {len(changed)} redacted)")


def readme(n: int, changed: list[str]) -> str:
    pinned = [f for f in changed if f.startswith("results/") and f.endswith(".json")]
    return f"""# Anonymized supplement

Code, frozen protocols, per-run results and paper source for the submission (anonymized for review; {n} files).

- `src/`: training, audit, scoring and analysis code; `src/build_grpo_audit_paper.py` regenerates every number
  in the paper from `results/` into `paper/grpo_audit_acl/generated_*.tex`.
- `results/`: frozen protocol and prediction files (hash-pinned) and every analysis result;
  `results/paper_stats.json` is the single source of the paper's numbers.
- `tests/`: unit and regression tests (`python -m pytest -q`).
- `docs/INDICATOR_HUMAN_EVAL_GUIDE.md`: the full annotator guide (Appendix E of the paper).
- Omitted: cluster job scripts, raw model checkpoints and generation logs (too large), the training-prompt
  subset of OPUS-100 (rebuild with the data scripts), and annotator sheets.

For anonymity, author names, the institution and file-system paths were redacted in {len(changed)} files.
{len(pinned)} of them are hash-pinned frozen files, so the scripts that verify those hashes will refuse to run
until the originals are restored at de-anonymization.  For the same reason the frozen-hash test
(`tests/test_confirmation.py::DecisionTest::test_frozen_hashes_agree`) fails in this bundle; every other test passes.
Redacted hash-pinned files:
""" + "".join(f"- `{f}`\n" for f in pinned)


if __name__ == "__main__":
    main()
